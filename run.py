"""Launcher for the 3D multi-waypoint RL drone prototype (DJI Ryze Tello EDU RC & Crazyflie).

Supports optional JSON config overrides (``--config``) and sortable iter-first run
directory naming (``--iter 1 --run_name ...``).

Examples (run from /home/pmayer1/IsaacLab):
    # Train DJI Ryze Tello EDU with Tello SDK 'rc a b c d' control
    ./isaaclab.sh -p /home/pmayer1/isaac_projects/rl_drone_waypoints_isaac/run.py train \\
        --drone tello \\
        --config /home/pmayer1/isaac_projects/rl_drone_waypoints_isaac/configs/tello_edu_rc_waypoints.json \\
        --iter 1 --rl_library rsl_rl

    # Visual playback in Kit
    ./isaaclab.sh -p /home/pmayer1/isaac_projects/rl_drone_waypoints_isaac/run.py play \\
        --drone tello --rl_library rsl_rl --num_envs 1 --viz kit \\
        --checkpoint /home/pmayer1/IsaacLab/logs/rsl_rl/drone_waypoints_tello_edu_rc/.../model_499.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

DRONE_REGISTRY = {
    "tello": (
        "Isaac-TelloEDU-RC-Waypoints-Direct-v0",
        "drone_env.tello_env:TelloEDUWaypointsEnv",
        "drone_env.tello_env_cfg:TelloEDUWaypointsEnvCfg",
        "drone_env.tello_env_cfg:TelloEDUWaypointsPPOCfg",
    ),
    "crazyflie": (
        "Isaac-Crazyflie-Waypoints-Direct-v0",
        "drone_env.env:DroneWaypointsEnv",
        "drone_env.env_cfg:DroneWaypointsEnvCfg",
        "drone_env.env_cfg:DroneWaypointsPPOCfg",
    ),
}


def register_tasks(gym_module) -> None:
    for task_id, entry_point, env_cfg, ppo_cfg in DRONE_REGISTRY.values():
        gym_module.register(
            id=task_id,
            entry_point=entry_point,
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": env_cfg,
                "rsl_rl_cfg_entry_point": ppo_cfg,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("mode", choices=("zero", "random", "train", "play"))
    parser.add_argument("--drone", choices=tuple(DRONE_REGISTRY.keys()), default="tello")
    parser.add_argument("--config", default=None, help="Optional JSON parameter override file.")
    parser.add_argument("--iter", dest="iter_num", type=int, default=None, help="Iter number prefix.")
    parser.add_argument("--lab-root", default=str(Path.cwd()))
    args, forwarded = parser.parse_known_args()

    task_id = DRONE_REGISTRY[args.drone][0]
    root = Path(args.lab_root).expanduser().resolve()
    scripts = {
        "zero": "scripts/environments/zero_agent.py",
        "random": "scripts/environments/random_agent.py",
        "train": "scripts/reinforcement_learning/train.py",
        "play": "scripts/reinforcement_learning/play.py",
    }
    entry = root / scripts[args.mode]
    if not entry.is_file():
        raise SystemExit(f"Missing {entry}. Set --lab-root to your IsaacLab checkout.")

    repo_root = str(Path(__file__).resolve().parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if str(entry.parent) not in sys.path:
        sys.path.insert(0, str(entry.parent))

    from drone_env.config_io import (
        extract_run_name_arg,
        format_run_dir_name,
        install_rsl_rl_run_dir_hook,
        set_active_config,
    )

    json_cfg = set_active_config(args.config) if args.config else None

    if args.mode == "train":
        cli_name, forwarded = extract_run_name_arg(forwarded)
        json_run = (json_cfg or {}).get("run", {})
        resolved_iter = args.iter_num if args.iter_num is not None else json_run.get("iter")
        resolved_name = cli_name if cli_name is not None else json_run.get("run_name")
        if resolved_iter is not None or resolved_name:
            formatted = format_run_dir_name(run_name=resolved_name, iter_num=resolved_iter)
            install_rsl_rl_run_dir_hook(formatted)
            print(f"[RUN] Using iter-first run directory name: {formatted}", flush=True)

    import gymnasium as gym

    register_tasks(gym)
    sys.argv = [str(entry), "--task", task_id, *forwarded]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
