"""DJI Ryze Tello EDU multi-waypoint DirectRLEnv controlled via Tello SDK ``rc a b c d`` actions."""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply_inverse

from drone_env.tello_env_cfg import TelloEDUWaypointsEnvCfg
from drone_env.tello_rc import action_to_tello_rc_command, tello_flight_controller_step
from drone_env.waypoints import advance_waypoints, generate_waypoint_paths


class TelloEDUWaypointsEnv(DirectRLEnv):
    """Tello EDU quadcopter flying sequential 3D waypoints via Tello SDK ``rc a b c d`` sticks."""

    cfg: TelloEDUWaypointsEnvCfg

    def __init__(self, cfg: TelloEDUWaypointsEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        n, d = self.num_envs, self.device
        self._rc_actions = torch.zeros(n, 4, device=d)
        self._prev_rc_actions = torch.zeros(n, 4, device=d)
        self._rc_filtered = torch.zeros(n, 4, device=d)
        self._thrust = torch.zeros(n, 1, 3, device=d)
        self._moment = torch.zeros(n, 1, 3, device=d)

        k = self.cfg.num_waypoints
        self._waypoints_w = torch.zeros(n, k, 3, device=d)
        self._wp_idx = torch.zeros(n, dtype=torch.long, device=d)
        self._wp_count = torch.zeros(n, dtype=torch.long, device=d)
        self._prev_dist = torch.zeros(n, device=d)
        self._completed_path = torch.zeros(n, dtype=torch.bool, device=d)

        self._body_id, _ = self._robot.find_bodies("body")
        mass_tensor = torch.as_tensor(self._robot.data.default_mass, device=d, dtype=torch.float32)
        self._robot_mass = float(mass_tensor[0].sum().item())
        self._gravity_mag = float(torch.linalg.vector_norm(torch.tensor(self.sim.cfg.gravity)).item())

        self._active_marker, self._path_marker = self._create_waypoint_markers()

        self._ep_sums = {
            "waypoints_reached": torch.zeros(n, device=d),
            "path_completed": torch.zeros(n, device=d),
            "dist_to_wp": torch.zeros(n, device=d),
            "heading_cos": torch.zeros(n, device=d),
        }

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        src, dest = "/World/envs/env_0", "/World/envs/env_{}"
        pos = cloner.grid_transforms(self.scene.num_envs, self.scene.cfg.env_spacing)[0]
        plan = cloner.clone_plan_from_env_0(src, dest, self.scene.num_envs, pos, global_paths=("/World/ground",))
        cloner.replicate(plan)
        if "physx" in self.scene.physics_backend:
            self.scene.filter_collisions(global_prim_paths=[])

        self.scene.articulations["robot"] = self._robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2200.0, color=(0.90, 0.90, 0.90))
        light_cfg.func("/World/Light", light_cfg)

    def _create_waypoint_markers(self) -> tuple[VisualizationMarkers, VisualizationMarkers]:
        active_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/ActiveWaypoint",
            markers={
                "active": sim_utils.SphereCfg(
                    radius=0.13,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.10, 0.95, 0.25),
                        emissive_color=(0.05, 0.45, 0.10),
                        roughness=0.4,
                    ),
                )
            },
        )
        path_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/UpcomingWaypoints",
            markers={
                "upcoming": sim_utils.SphereCfg(
                    radius=0.07,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.15, 0.65, 1.0),
                        emissive_color=(0.05, 0.25, 0.45),
                        roughness=0.5,
                    ),
                )
            },
        )
        return VisualizationMarkers(active_cfg), VisualizationMarkers(path_cfg)

    def _update_markers(self) -> None:
        env_arange = torch.arange(self.num_envs, device=self.device)
        active_pos = self._waypoints_w[env_arange, self._wp_idx]
        self._active_marker.visualize(translations=active_pos)
        if self.num_envs <= 4:
            self._path_marker.visualize(translations=self._waypoints_w.reshape(-1, 3))

    def _current_and_next_wp_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        env_arange = torch.arange(self.num_envs, device=self.device)
        k = self.cfg.num_waypoints
        curr_wp = self._waypoints_w[env_arange, self._wp_idx]
        next_idx = (self._wp_idx + 1) % k if self.cfg.loop_path else (self._wp_idx + 1).clamp(max=k - 1)
        next_wp = self._waypoints_w[env_arange, next_idx]
        return curr_wp, next_wp

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_rc_actions.copy_(self._rc_actions)
        self._rc_actions.copy_(actions.clamp(-1.0, 1.0))

        curr_wp, _ = self._current_and_next_wp_w()
        pos_w = torch.as_tensor(self._robot.data.root_pos_w, device=self.device)
        self._prev_dist.copy_(torch.linalg.vector_norm(curr_wp - pos_w, dim=-1))

    def _apply_action(self) -> None:
        # Runs at 100 Hz (every physics substep): smooths RC command & runs Tello onboard FC.
        dt = self.sim.cfg.dt
        alpha = dt / max(self.cfg.rc_filter_tau + dt, 1e-4)
        self._rc_filtered.lerp_(self._rc_actions, alpha)

        lin_vel_b = torch.as_tensor(self._robot.data.root_lin_vel_b, device=self.device)
        ang_vel_b = torch.as_tensor(self._robot.data.root_ang_vel_b, device=self.device)
        proj_grav_b = torch.as_tensor(self._robot.data.projected_gravity_b, device=self.device)

        thrust_z, moments = tello_flight_controller_step(
            rc_action=self._rc_filtered,
            lin_vel_b=lin_vel_b,
            ang_vel_b=ang_vel_b,
            projected_gravity_b=proj_grav_b,
            mass=self._robot_mass,
            gravity=self._gravity_mag,
            max_xy_speed=self.cfg.max_xy_speed,
            max_z_speed=self.cfg.max_z_speed,
            max_yaw_rate=self.cfg.max_yaw_rate,
            max_tilt_rad=math.radians(self.cfg.max_tilt_deg),
            thrust_to_weight=self.cfg.thrust_to_weight,
        )
        self._thrust[:, 0, 2] = thrust_z
        self._moment[:, 0, :] = moments

        self._robot.permanent_wrench_composer.reset()
        self._robot.permanent_wrench_composer.add_forces_and_torques(
            forces=self._thrust,
            torques=self._moment,
            body_ids=self._body_id,
            is_global=False,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w, device=self.device)
        quat_w = torch.as_tensor(self._robot.data.root_quat_w, device=self.device)
        lin_vel_b = torch.as_tensor(self._robot.data.root_lin_vel_b, device=self.device)
        ang_vel_b = torch.as_tensor(self._robot.data.root_ang_vel_b, device=self.device)
        proj_grav_b = torch.as_tensor(self._robot.data.projected_gravity_b, device=self.device)

        curr_wp_w, next_wp_w = self._current_and_next_wp_w()
        curr_wp_b = quat_apply_inverse(quat_w, curr_wp_w - pos_w)
        next_wp_b = quat_apply_inverse(quat_w, next_wp_w - pos_w)

        obs = torch.cat(
            (lin_vel_b, ang_vel_b, proj_grav_b, curr_wp_b, next_wp_b, self._rc_actions),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w, device=self.device)
        quat_w = torch.as_tensor(self._robot.data.root_quat_w, device=self.device)
        curr_wp_w, _ = self._current_and_next_wp_w()
        dist = torch.linalg.vector_norm(curr_wp_w - pos_w, dim=-1)

        # Camera-heading alignment: cosine between drone nose (+X_body) and horizontal vector to waypoint.
        curr_wp_b = quat_apply_inverse(quat_w, curr_wp_w - pos_w)
        xy_norm = torch.hypot(curr_wp_b[:, 0], curr_wp_b[:, 1]).clamp_min(1e-4)
        heading_cos = torch.where(xy_norm > 0.20, curr_wp_b[:, 0] / xy_norm, torch.ones_like(xy_norm))

        reached, completed = advance_waypoints(
            self._wp_idx,
            self._wp_count,
            dist,
            num_waypoints=self.cfg.num_waypoints,
            reach_radius=self.cfg.waypoint_radius,
            loop_path=self.cfg.loop_path,
        )
        self._completed_path |= completed
        if reached.any():
            self._update_markers()
            if self.num_envs <= 4 and reached[0]:
                cmd_str = action_to_tello_rc_command(self._rc_actions[0])
                print(
                    f"[TELLO WAYPOINT] step={self.common_step_counter} "
                    f"t={self.common_step_counter * self.step_dt:.2f}s "
                    f"reached=#{self._wp_count[0].item()} next={self._wp_idx[0].item()}/{self.cfg.num_waypoints} "
                    f"sdk='{cmd_str}' heading_cos={heading_cos[0].item():+.2f}",
                    flush=True,
                )

        progress = torch.where(reached, torch.zeros_like(dist), self._prev_dist - dist)
        pos_shaping = 1.0 - torch.tanh(dist / 0.8)
        act_rate = (self._rc_actions - self._prev_rc_actions).square().sum(dim=-1)
        crashed = self._is_out_of_bounds(pos_w)

        reward = (
            self.cfg.progress_weight * progress
            + self.cfg.pos_shaping_weight * pos_shaping * self.step_dt
            + self.cfg.heading_align_weight * heading_cos.clamp(min=0.0) * self.step_dt
            + self.cfg.waypoint_bonus * reached.float()
            + self.cfg.action_rate_penalty * act_rate
            + self.cfg.crash_penalty * crashed.float()
        )

        self._ep_sums["waypoints_reached"].copy_(self._wp_count.float())
        self._ep_sums["path_completed"].copy_(self._completed_path.float())
        self._ep_sums["dist_to_wp"].copy_(dist)
        self._ep_sums["heading_cos"].copy_(heading_cos)
        return reward

    def _is_out_of_bounds(self, pos_w: torch.Tensor) -> torch.Tensor:
        rel = pos_w - self.scene.env_origins
        xy_dist = torch.hypot(rel[:, 0], rel[:, 1])
        return (
            (rel[:, 2] < self.cfg.min_height)
            | (rel[:, 2] > self.cfg.max_height)
            | (xy_dist > self.cfg.max_xy_radius)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = torch.as_tensor(self._robot.data.root_pos_w, device=self.device)
        terminated = self._is_out_of_bounds(pos_w)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        self.extras["log"] = {
            "Task/waypoints_reached": self._ep_sums["waypoints_reached"][env_ids].mean(),
            "Task/path_completed_frac": self._ep_sums["path_completed"][env_ids].mean(),
            "Task/final_dist_to_wp": self._ep_sums["dist_to_wp"][env_ids].mean(),
            "Task/heading_cos": self._ep_sums["heading_cos"][env_ids].mean(),
        }

        super()._reset_idx(env_ids)

        root_state = torch.as_tensor(self._robot.data.default_root_state, device=self.device)[env_ids].clone()
        root_state[:, :3] = self.scene.env_origins[env_ids]
        root_state[:, 2] += 1.0
        root_state[:, 7:13] = 0.0
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)

        joint_pos = torch.as_tensor(self._robot.data.default_joint_pos, device=self.device)[env_ids]
        joint_vel = torch.as_tensor(self._robot.data.default_joint_vel, device=self.device)[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        local_paths = generate_waypoint_paths(
            num_envs=len(env_ids),
            num_waypoints=self.cfg.num_waypoints,
            device=self.device,
            mode=self.cfg.path_mode,
            xy_range=self.cfg.waypoint_xy_range,
            z_range=self.cfg.waypoint_z_range,
            min_spacing=self.cfg.waypoint_min_spacing,
        )
        self._waypoints_w[env_ids] = local_paths + self.scene.env_origins[env_ids].unsqueeze(1)
        self._wp_idx[env_ids] = 0
        self._wp_count[env_ids] = 0
        self._completed_path[env_ids] = False
        self._rc_actions[env_ids] = 0.0
        self._prev_rc_actions[env_ids] = 0.0
        self._rc_filtered[env_ids] = 0.0

        self._update_markers()
