"""DJI Ryze Tello EDU SDK 2.0 ``rc a b c d`` command mapping & onboard flight controller.

Pure-PyTorch module (no Isaac Sim dependency) so both unit tests and a real-hardware
Wi-Fi UDP Tello SDK runner can share the exact same ``rc a b c d`` action mapping.

Coordinate convention (Isaac Lab / ROS FLU body frame: +X forward, +Y left, +Z up):
  - ``a`` (index 0, ``[-100, 100]``): left / right   (+100 = fly right  = -Y_body)
  - ``b`` (index 1, ``[-100, 100]``): forward / back (+100 = fly forward = +X_body)
  - ``c`` (index 2, ``[-100, 100]``): up / down      (+100 = climb up    = +Z_body)
  - ``d`` (index 3, ``[-100, 100]``): yaw            (+100 = clockwise   = -Z_body)
"""
from __future__ import annotations

import math

import torch


def action_to_tello_rc_ints(action: torch.Tensor) -> tuple[int, int, int, int]:
    """Convert a single 4-dim normalized policy action in ``[-1, 1]`` to Tello SDK ints ``[-100, 100]``."""
    vals = action.detach().clamp(-1.0, 1.0).mul(100.0).round().to(torch.int64).tolist()
    return int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])


def action_to_tello_rc_command(action: torch.Tensor) -> str:
    """Format a normalized 4-dim policy action as a Tello SDK 2.0 UDP command string."""
    a, b, c, d = action_to_tello_rc_ints(action)
    return f"rc {a} {b} {c} {d}"


def rc_action_to_body_setpoints(
    rc_action: torch.Tensor,
    *,
    max_xy_speed: float = 1.8,
    max_z_speed: float = 1.0,
    max_yaw_rate: float = 1.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map normalized Tello ``[a, b, c, d]`` in ``[-1, 1]`` to FLU body velocity & yaw-rate setpoints.

    Returns ``(vel_des_b [N, 3], yaw_rate_des [N])``.
    """
    rc = rc_action.clamp(-1.0, 1.0)
    vx_des = rc[:, 1] * max_xy_speed       # +b -> forward (+X)
    vy_des = -rc[:, 0] * max_xy_speed      # +a -> right (-Y)
    vz_des = rc[:, 2] * max_z_speed        # +c -> up (+Z)
    wz_des = -rc[:, 3] * max_yaw_rate      # +d -> clockwise (-Z)
    return torch.stack((vx_des, vy_des, vz_des), dim=-1), wz_des


def tello_flight_controller_step(
    *,
    rc_action: torch.Tensor,
    lin_vel_b: torch.Tensor,
    ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    mass: float,
    gravity: float = 9.81,
    max_xy_speed: float = 1.8,
    max_z_speed: float = 1.0,
    max_yaw_rate: float = 1.8,
    max_tilt_rad: float = math.radians(22.0),
    kp_xy: float = 4.0,
    kp_z: float = 5.0,
    kp_att: float = 0.042,
    kd_att: float = 0.0029,
    kp_yaw: float = 0.0024,
    thrust_to_weight: float = 1.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cascaded Tello EDU onboard flight controller: ``rc [a,b,c,d]`` -> body ``(thrust_z, moments)``.

    Models the real Tello EDU's stabilized velocity + attitude hold loop:
      1. Converts RC sticks to body-frame velocity & yaw-rate targets.
      2. Maps horizontal velocity errors into bounded roll/pitch tilt angles (self-leveling at rc=0).
      3. Tracks vertical velocity via tilt-compensated collective thrust along body ``+Z``.
      4. Tracks roll/pitch angles and yaw rate via body moments ``(Mx, My, Mz)``.
    """
    vel_des_b, wz_des = rc_action_to_body_setpoints(
        rc_action,
        max_xy_speed=max_xy_speed,
        max_z_speed=max_z_speed,
        max_yaw_rate=max_yaw_rate,
    )

    vel_err = vel_des_b - lin_vel_b
    ax_cmd = kp_xy * vel_err[:, 0]
    ay_cmd = kp_xy * vel_err[:, 1]
    az_cmd = kp_z * vel_err[:, 2]

    # Current roll/pitch from body-frame projected gravity g_b = R^T (0, 0, -1):
    #   +pitch (nose down) -> +g_b_x, accelerates +X
    #   +roll  (right wing down) -> -g_b_y, accelerates -Y
    neg_gz = (-projected_gravity_b[:, 2]).clamp_min(0.15)
    pitch_cur = torch.atan2(projected_gravity_b[:, 0], neg_gz)
    roll_cur = torch.atan2(-projected_gravity_b[:, 1], neg_gz)

    pitch_des = torch.atan2(ax_cmd, torch.full_like(ax_cmd, gravity)).clamp(-max_tilt_rad, max_tilt_rad)
    roll_des = torch.atan2(-ay_cmd, torch.full_like(ay_cmd, gravity)).clamp(-max_tilt_rad, max_tilt_rad)

    # Tilt-compensated collective thrust along body +Z.
    weight = mass * gravity
    cos_tilt = (-projected_gravity_b[:, 2]).clamp(0.70, 1.0)
    thrust_z = (mass * (gravity + az_cmd) / cos_tilt).clamp(0.15 * weight, thrust_to_weight * weight)

    # Attitude PD (roll, pitch) + yaw-rate P controller.
    mx = (kp_att * (roll_des - roll_cur) - kd_att * ang_vel_b[:, 0]).clamp(-0.025, 0.025)
    my = (kp_att * (pitch_des - pitch_cur) - kd_att * ang_vel_b[:, 1]).clamp(-0.025, 0.025)
    mz = (kp_yaw * (wz_des - ang_vel_b[:, 2])).clamp(-0.015, 0.015)

    moments = torch.stack((mx, my, mz), dim=-1)
    return thrust_z, moments
