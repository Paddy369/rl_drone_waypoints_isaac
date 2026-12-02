"""Environment and RSL-RL PPO configs for the DJI Ryze Tello EDU RC multi-waypoint task."""
from __future__ import annotations

import math
from pathlib import Path

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from drone_env.config_io import apply_active_section

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TELLO_USD = str(
    REPO_ROOT / "assets" / "tello_edu" / "usd" / "tello_edu.usd" / "tello_edu" / "tello_edu.usda"
)


def make_tello_edu_cfg(usd_path: str = DEFAULT_TELLO_USD) -> ArticulationCfg:
    """ArticulationCfg for the 87 g DJI Ryze Tello EDU with 4 spinning propellers."""
    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
                linear_damping=0.25,   # realistic indoor aerodynamic drag
                angular_damping=0.05,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),
            joint_pos={".*": 0.0},
            joint_vel={
                "m1_joint": 180.0,
                "m2_joint": -180.0,
                "m3_joint": -180.0,
                "m4_joint": 180.0,
            },
        ),
        actuators={
            "props": ImplicitActuatorCfg(
                joint_names_expr=["m[1-4]_joint"],
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )


@configclass
class TelloEDUWaypointsEnvCfg(DirectRLEnvCfg):
    """DJI Ryze Tello EDU flying 3D multi-waypoint paths via Tello SDK ``rc a b c d`` actions."""

    # Timing: 100 Hz onboard FC/physics, 20 Hz RC command streaming (matches real Wi-Fi UDP Tello SDK).
    decimation: int = 5
    episode_length_s: float = 20.0

    # Spaces: 4 RC actions [a (L/R), b (F/B), c (U/D), d (Yaw)] in [-1, 1] -> [-100, 100]; 19-dim body obs.
    action_space: int = 4
    observation_space: int = 19
    state_space: int = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 100.0,
        render_interval=5,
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
    robot_cfg: ArticulationCfg = make_tello_edu_cfg()

    # Tello EDU onboard RC flight controller specs
    max_xy_speed: float = 1.8          # m/s (realistic indoor Tello EDU speed)
    max_z_speed: float = 1.0           # m/s vertical climb/descent
    max_yaw_rate: float = 1.8          # rad/s (~103 deg/s)
    max_tilt_deg: float = 22.0         # deg max bank/pitch angle
    rc_filter_tau: float = 0.12        # s first-order Wi-Fi/FC response lag
    thrust_to_weight: float = 1.9

    # Multi-waypoint path settings
    num_waypoints: int = 6
    path_mode: str = "mixed"           # "random", "circle", "figure8", or "mixed"
    loop_path: bool = True
    waypoint_xy_range: tuple[float, float] = (-2.0, 2.0)
    waypoint_z_range: tuple[float, float] = (0.6, 2.0)
    waypoint_min_spacing: float = 0.85
    waypoint_radius: float = 0.25

    # Flight safety bounds (local to env origin)
    min_height: float = 0.12
    max_height: float = 3.50
    max_xy_radius: float = 4.50

    # Simple, clean reward weights
    progress_weight: float = 5.0
    pos_shaping_weight: float = 1.5
    heading_align_weight: float = 0.40  # points Tello front camera (+X) toward active waypoint
    waypoint_bonus: float = 15.0
    action_rate_penalty: float = -0.05
    crash_penalty: float = -10.0

    def __post_init__(self):
        super().__post_init__()
        apply_active_section(self, "env")
        self.sim.render_interval = self.decimation
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(4.2, -4.2, 3.0), lookat=(0.0, 0.0, 1.2))
        self.max_tilt_rad = math.radians(self.max_tilt_deg)
        if self.scene.num_envs >= 8192:
            self.sim.physics.gpu_total_aggregate_pairs_capacity = max(
                getattr(self.sim.physics, "gpu_total_aggregate_pairs_capacity", 16384),
                max(2**16, self.scene.num_envs * 4),
            )


@configclass
class TelloEDUWaypointsPPOCfg(RslRlOnPolicyRunnerCfg):
    """Fast RSL-RL PPO config for Tello EDU RC multi-waypoint flight."""

    num_steps_per_env: int = 24
    max_iterations: int = 500
    save_interval: int = 50
    experiment_name: str = "drone_waypoints_tello_edu_rc"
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
