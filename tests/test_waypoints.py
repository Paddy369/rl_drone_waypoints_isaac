"""Pure-PyTorch unit tests for multi-waypoint generation, advancement, and JSON/CLI wiring."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from drone_env.config_io import format_run_dir_name, load_json_config
from drone_env.tello_rc import (
    action_to_tello_rc_command,
    rc_action_to_body_setpoints,
    tello_flight_controller_step,
)
from drone_env.waypoints import advance_waypoints, generate_waypoint_paths


class DroneWaypointsTests(unittest.TestCase):
    def test_all_path_modes_shapes_and_bounds(self):
        for mode in ("random", "circle", "figure8", "mixed"):
            paths = generate_waypoint_paths(
                num_envs=64,
                num_waypoints=6,
                device=torch.device("cpu"),
                mode=mode,
                xy_range=(-2.0, 2.0),
                z_range=(0.6, 2.0),
                min_spacing=0.85,
            )
            self.assertEqual(tuple(paths.shape), (64, 6, 3))
            self.assertTrue((paths[..., 0].abs() <= 2.01).all().item())
            self.assertTrue((paths[..., 1].abs() <= 2.01).all().item())
            self.assertTrue((paths[..., 2] >= 0.59).all().item())
            self.assertTrue((paths[..., 2] <= 2.01).all().item())

    def test_random_path_respects_min_spacing(self):
        paths = generate_waypoint_paths(
            num_envs=128,
            num_waypoints=5,
            device=torch.device("cpu"),
            mode="random",
            min_spacing=0.85,
        )
        diffs = torch.linalg.vector_norm(paths[:, 1:] - paths[:, :-1], dim=-1)
        self.assertGreater(diffs.min().item(), 0.80)

    def test_waypoint_advancement_and_looping(self):
        wp_idx = torch.tensor([0, 5, 2], dtype=torch.long)
        wp_count = torch.tensor([0, 5, 2], dtype=torch.long)
        dist = torch.tensor([0.10, 0.20, 0.80])

        reached, completed = advance_waypoints(
            wp_idx, wp_count, dist, num_waypoints=6, reach_radius=0.25, loop_path=True
        )
        self.assertEqual(reached.tolist(), [True, True, False])
        self.assertEqual(completed.tolist(), [False, True, False])
        self.assertEqual(wp_idx.tolist(), [1, 0, 2])
        self.assertEqual(wp_count.tolist(), [1, 6, 2])

    def test_json_preset_and_iter_first_naming(self):
        for fname in ("drone_waypoints.json", "tello_edu_rc_waypoints.json"):
            data = load_json_config(REPO_ROOT / "configs" / fname)
            self.assertEqual(data["env"]["num_waypoints"], 6)
        ts = datetime(2026, 12, 2, 12, 15, 0)
        self.assertEqual(
            format_run_dir_name("tello_edu_rc_waypoints", iter_num=1, now=ts),
            "iter01_tello_edu_rc_waypoints_2026-12-02_12-15-00",
        )

    def test_tello_sdk_rc_command_and_flight_controller_signs(self):
        # Verify exact Tello SDK 2.0 string formatting
        cmd = action_to_tello_rc_command(torch.tensor([0.5, -0.25, 1.0, -0.8]))
        self.assertEqual(cmd, "rc 50 -25 100 -80")

        # Verify FLU sign conventions: +a=right(-Y), +b=forward(+X), +c=up(+Z), +d=CW(-Z)
        vel, wz = rc_action_to_body_setpoints(
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
            max_xy_speed=2.0,
            max_z_speed=1.0,
            max_yaw_rate=1.5,
        )
        torch.testing.assert_close(vel[0], torch.tensor([0.0, -2.0, 0.0]))
        torch.testing.assert_close(vel[1], torch.tensor([2.0, 0.0, 0.0]))
        torch.testing.assert_close(vel[2], torch.tensor([0.0, 0.0, 1.0]))
        self.assertAlmostEqual(wz[3].item(), -1.5, places=5)

        # Verify zero RC holds exact hover weight with zero moments when level & stationary
        grav = torch.tensor([[0.0, 0.0, -1.0]]).repeat(5, 1)
        zeros = torch.zeros(5, 3)
        rc = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],  # hover
            [1.0, 0.0, 0.0, 0.0],  # roll right -> +Mx (right wing down)
            [0.0, 1.0, 0.0, 0.0],  # pitch forward -> +My (nose down)
            [0.0, 0.0, 1.0, 0.0],  # climb -> thrust > mg
            [0.0, 0.0, 0.0, 1.0],  # yaw CW -> -Mz
        ])
        thrust, moments = tello_flight_controller_step(
            rc_action=rc,
            lin_vel_b=zeros,
            ang_vel_b=zeros,
            projected_gravity_b=grav,
            mass=0.087,
            gravity=9.81,
        )
        self.assertAlmostEqual(thrust[0].item(), 0.087 * 9.81, places=4)
        torch.testing.assert_close(moments[0], torch.zeros(3), atol=1e-6, rtol=0)
        self.assertGreater(moments[1, 0].item(), 0.0)   # +Mx rolls right
        self.assertGreater(moments[2, 1].item(), 0.0)   # +My pitches nose down -> +X
        self.assertGreater(thrust[3].item(), 0.087 * 9.81)  # climb thrust > weight
        self.assertLess(moments[4, 2].item(), 0.0)      # -Mz yaws clockwise


if __name__ == "__main__":
    unittest.main()
