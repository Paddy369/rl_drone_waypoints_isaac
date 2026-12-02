"""Pure-PyTorch 3D multi-waypoint path generator and progression logic (no Isaac Sim dependency)."""
from __future__ import annotations

import math

import torch


def generate_waypoint_paths(
    num_envs: int,
    num_waypoints: int,
    device: torch.device,
    *,
    mode: str = "mixed",
    xy_range: tuple[float, float] = (-2.0, 2.0),
    z_range: tuple[float, float] = (0.6, 2.0),
    min_spacing: float = 0.85,
) -> torch.Tensor:
    """Generate ``(num_envs, num_waypoints, 3)`` local 3D waypoint paths.

    Supported ``mode`` values:
      - ``"random"``: random 3D waypoints with minimum consecutive spacing
      - ``"circle"``: 3D tilted circular/helical loop around the origin
      - ``"figure8"``: 3D lemniscate (figure-8) path with altitude modulation
      - ``"mixed"``: 50% random, 25% circle, 25% figure-8 for strong generalization
    """
    if num_waypoints < 2:
        raise ValueError(f"num_waypoints must be >= 2, got {num_waypoints}")

    if mode == "random":
        return _sample_random_paths(num_envs, num_waypoints, device, xy_range, z_range, min_spacing)
    if mode == "circle":
        return _sample_circle_paths(num_envs, num_waypoints, device, xy_range, z_range)
    if mode == "figure8":
        return _sample_figure8_paths(num_envs, num_waypoints, device, xy_range, z_range)
    if mode == "mixed":
        paths = _sample_random_paths(num_envs, num_waypoints, device, xy_range, z_range, min_spacing)
        u = torch.rand(num_envs, device=device)
        circ_mask = (u >= 0.50) & (u < 0.75)
        fig8_mask = u >= 0.75
        if circ_mask.any():
            paths[circ_mask] = _sample_circle_paths(
                int(circ_mask.sum().item()), num_waypoints, device, xy_range, z_range
            )
        if fig8_mask.any():
            paths[fig8_mask] = _sample_figure8_paths(
                int(fig8_mask.sum().item()), num_waypoints, device, xy_range, z_range
            )
        return paths
    raise ValueError(f"Unknown path mode '{mode}'. Expected random, circle, figure8, or mixed.")


def _sample_random_paths(
    n: int,
    k: int,
    device: torch.device,
    xy_range: tuple[float, float],
    z_range: tuple[float, float],
    min_spacing: float,
) -> torch.Tensor:
    paths = torch.empty(n, k, 3, device=device)
    paths[:, 0, 0].uniform_(xy_range[0], xy_range[1])
    paths[:, 0, 1].uniform_(xy_range[0], xy_range[1])
    paths[:, 0, 2].uniform_(z_range[0], z_range[1])

    for wp in range(1, k):
        cand = torch.empty(n, 3, device=device)
        cand[:, 0].uniform_(xy_range[0], xy_range[1])
        cand[:, 1].uniform_(xy_range[0], xy_range[1])
        cand[:, 2].uniform_(z_range[0], z_range[1])
        for _ in range(16):
            dist = torch.linalg.vector_norm(cand - paths[:, wp - 1], dim=-1)
            bad = dist < min_spacing
            if not bad.any():
                break
            m = int(bad.sum().item())
            cand[bad, 0] = torch.empty(m, device=device).uniform_(xy_range[0], xy_range[1])
            cand[bad, 1] = torch.empty(m, device=device).uniform_(xy_range[0], xy_range[1])
            cand[bad, 2] = torch.empty(m, device=device).uniform_(z_range[0], z_range[1])
        paths[:, wp] = cand
    return paths


def _sample_circle_paths(
    n: int,
    k: int,
    device: torch.device,
    xy_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    max_r = 0.85 * min(abs(xy_range[0]), abs(xy_range[1]))
    radius = torch.empty(n, 1, device=device).uniform_(0.55 * max_r, max_r)
    phase = torch.empty(n, 1, device=device).uniform_(-math.pi, math.pi)
    direction = torch.where(torch.rand(n, 1, device=device) < 0.5, 1.0, -1.0)
    z_mid = 0.5 * (z_range[0] + z_range[1])
    z_amp = 0.35 * (z_range[1] - z_range[0])
    z_base = torch.empty(n, 1, device=device).uniform_(z_mid - 0.15, z_mid + 0.15)
    z_tilt = torch.empty(n, 1, device=device).uniform_(-z_amp, z_amp)

    angles = phase + direction * torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / k), k, device=device)[None, :]
    x = radius * torch.cos(angles)
    y = radius * torch.sin(angles)
    z = (z_base + z_tilt * torch.sin(angles)).clamp(z_range[0], z_range[1])
    return torch.stack((x, y, z), dim=-1)


def _sample_figure8_paths(
    n: int,
    k: int,
    device: torch.device,
    xy_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    max_r = 0.90 * min(abs(xy_range[0]), abs(xy_range[1]))
    scale_x = torch.empty(n, 1, device=device).uniform_(0.60 * max_r, max_r)
    scale_y = torch.empty(n, 1, device=device).uniform_(0.45 * max_r, 0.80 * max_r)
    rot = torch.empty(n, 1, device=device).uniform_(-math.pi, math.pi)
    z_mid = 0.5 * (z_range[0] + z_range[1])
    z_amp = 0.30 * (z_range[1] - z_range[0])

    t = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / k), k, device=device)[None, :].expand(n, -1)
    u = scale_x * torch.sin(t)
    v = scale_y * torch.sin(2.0 * t)
    cos_r, sin_r = torch.cos(rot), torch.sin(rot)
    x = cos_r * u - sin_r * v
    y = sin_r * u + cos_r * v
    z = (z_mid + z_amp * torch.cos(t)).clamp(z_range[0], z_range[1])
    return torch.stack((x, y, z), dim=-1)


def advance_waypoints(
    wp_idx: torch.Tensor,
    wp_count: torch.Tensor,
    dist_to_curr: torch.Tensor,
    *,
    num_waypoints: int,
    reach_radius: float,
    loop_path: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance ``wp_idx`` and ``wp_count`` in-place for envs within ``reach_radius``.

    Returns ``(reached_now, path_completed_now)`` boolean masks.
    """
    reached = dist_to_curr < reach_radius
    if not reached.any():
        return reached, torch.zeros_like(reached)

    prev_count = wp_count.clone()
    wp_count[reached] += 1
    completed = reached & (prev_count < num_waypoints) & (wp_count >= num_waypoints)

    if loop_path:
        wp_idx[reached] = (wp_idx[reached] + 1) % num_waypoints
    else:
        wp_idx[reached] = (wp_idx[reached] + 1).clamp(max=num_waypoints - 1)
    return reached, completed
