"""Environment and RSL-RL PPO configurations for the Crazyflie multi-waypoint drone prototype."""
from __future__ import annotations

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from drone_env.config_io import apply_active_section


@configclass
class DroneWaypointsEnvCfg(DirectRLEnvCfg):
    """Simple Crazyflie 3D multi-waypoint path-following DirectRLEnv config."""

    # Timing: 100 Hz physics, 50 Hz RL control, 15 s episode (750 steps).
    decimation: int = 2
    episode_length_s: float = 15.0

    # Spaces: 4 actions [thrust, mx, my, mz]; 19 obs [lin_vel(3), ang_vel(3), g_b(3), curr_wp_b(3), next_wp_b(3), prev_act(4)].
    action_space: int = 4
    observation_space: int = 19
    state_space: int = 0

    # Simulation & Scene
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 100.0,
        render_interval=2,
        physics=PhysxCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=6.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    robot_cfg: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Quadcopter actuation scaling
    thrust_to_weight: float = 1.9
    moment_scale: float = 0.01

    # Multi-waypoint path settings
    num_waypoints: int = 6
    path_mode: str = "mixed"  # "random", "circle", "figure8", or "mixed"
    loop_path: bool = True
    waypoint_xy_range: tuple[float, float] = (-2.0, 2.0)
    waypoint_z_range: tuple[float, float] = (0.6, 2.0)
    waypoint_min_spacing: float = 0.85
    waypoint_radius: float = 0.25

    # Flight safety bounds (local to env origin)
    min_height: float = 0.10
    max_height: float = 3.50
    max_xy_radius: float = 4.50

    # Reward weights (simple & general)
    progress_weight: float = 5.0
    pos_shaping_weight: float = 1.5
    waypoint_bonus: float = 15.0
    ang_vel_penalty: float = -0.02
    action_rate_penalty: float = -0.01
    crash_penalty: float = -10.0

    def __post_init__(self):
        super().__post_init__()
        apply_active_section(self, "env")
        self.sim.render_interval = self.decimation
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(4.5, -4.5, 3.2), lookat=(0.0, 0.0, 1.2))
        if self.scene.num_envs >= 8192:
            self.sim.physics.gpu_total_aggregate_pairs_capacity = max(
                getattr(self.sim.physics, "gpu_total_aggregate_pairs_capacity", 16384),
                max(2**16, self.scene.num_envs * 4),
            )


@configclass
class DroneWaypointsPPOCfg(RslRlOnPolicyRunnerCfg):
    """Fast, clean RSL-RL PPO config for Crazyflie multi-waypoint flight."""

    num_steps_per_env: int = 24
    max_iterations: int = 600
    save_interval: int = 50
    experiment_name: str = "drone_waypoints_crazyflie"
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        apply_active_section(self, "ppo")
