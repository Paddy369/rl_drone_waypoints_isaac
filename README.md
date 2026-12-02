# RL Drone Waypoints Prototype (Isaac Lab)

Standalone Isaac Lab 3.0 RL prototype (`DirectRLEnv` + RSL-RL PPO) supporting two quadcopters flying sequential 3D multi-waypoint paths (random 3D courses, tilted circles, and 3D figure-8 loops):

1. **DJI Ryze Tello EDU (`--drone tello`, default):** Custom `87 g`, `98×92.5×41 mm` Tello EDU USD asset (white canopy, charcoal chassis, 4 spinning 3-inch props, front camera nose) driven via **Tello SDK 2.0 `rc a b c d` commands** (`[-100, 100]` at `20 Hz`) through a realistic `100 Hz` cascaded onboard flight controller.
2. **Bitcraze Crazyflie 2.x (`--drone crazyflie`):** Isaac Lab's built-in `27 g` nano-quadcopter (`cf2x.usd`) controlled directly via collective thrust + 3D body moments (`50 Hz`).

---

## Verified Environment & Dependencies

This project has **no extra third-party pip dependencies** beyond Isaac Sim + Isaac Lab with the `rsl_rl` RL backend. Exact tested stack:

| Component | Verified Version / Details |
| --- | --- |
| **OS** | Ubuntu 22.04.5 LTS (`x86_64`) |
| **GPU / Driver** | NVIDIA RTX GPU (tested on RTX 5090 32 GB, Driver `595.99.02`, CUDA `12.8`; any RTX GPU with ≥ 8 GB VRAM works by lowering `--num_envs`) |
| **Isaac Sim** | `6.1.0` (`6.1.0-rc.26+release.49347.2d230af4.gl`) |
| **Isaac Lab** | `3.0.0` (`develop` branch, commit `e86463df8`, `isaaclab 6.1.18`) |
| **Python** | `3.12.13` (bundled inside Isaac Sim `_isaac_sim/python.sh`) |
| **PyTorch** | `2.11.0+cu128` (bundled) |
| **RSL-RL** | `rsl-rl-lib 5.4.1` (installed via Isaac Lab `--install rsl_rl`) |
| **Gymnasium / Warp** | `gymnasium 1.2.1`, `warp-lang 1.17.0`, `tensorboard` (bundled) |

> **Compatibility note:** Isaac Lab **3.0** uses `(x, y, z, w)` quaternions, `DirectRLEnv` with `cloner.replicate`, and `Articulation.permanent_wrench_composer`. Older Isaac Lab 1.x/2.x checkouts use different quaternion ordering and `set_external_force_and_torque` APIs.

---

## Installation on a New Machine

### Step 1 — Install NVIDIA Driver & Isaac Sim 6.1
1. Install a recent NVIDIA Linux driver supporting CUDA 12.8+ (verify with `nvidia-smi`).
2. Download and extract **NVIDIA Isaac Sim 6.1** (e.g., to `~/isaacsim_6_1`).

### Step 2 — Install Isaac Lab 3.0 + RSL-RL
```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
git checkout develop   # Verified at commit e86463df8 (Isaac Lab 3.0.0)

# Link your Isaac Sim installation inside IsaacLab
ln -s ~/isaacsim_6_1 _isaac_sim

# Install Isaac Lab extensions and the RSL-RL backend
./isaaclab.sh --install rsl_rl
```

### Step 3 — Clone / Copy This Project
```bash
mkdir -p ~/isaac_projects
# Clone or copy rl_drone_waypoints_isaac into ~/isaac_projects/rl_drone_waypoints_isaac
export ISAACLAB_DIR="$HOME/IsaacLab"
export DRONE_REPO="$HOME/isaac_projects/rl_drone_waypoints_isaac"
```

### Step 4 — Verify Installation (Fast Unit Tests, No Simulator Startup)
Runs in `< 1 s` and verifies waypoint path generation, Tello SDK `rc a b c d` formatting, FLU sign conventions, hover stability, and JSON config presets:
```bash
"$ISAACLAB_DIR/_isaac_sim/python.sh" -m unittest discover -s "$DRONE_REPO/tests" -v
```

### Step 5 — Rebuild the Tello EDU USD Asset *(Optional)*
The converted Tello EDU USD is already stored in `assets/tello_edu/usd/`. Only run this if you copied the repo without `assets/tello_edu/usd/` or edited mass/dimensions in [tools/build_tello_edu.py](tools/build_tello_edu.py):
```bash
python3 "$DRONE_REPO/tools/build_tello_edu.py"

cd "$ISAACLAB_DIR"
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  "$DRONE_REPO/assets/tello_edu/tello_edu.urdf" \
  "$DRONE_REPO/assets/tello_edu/usd/tello_edu.usd" \
  --joint_target_type none --joint_stiffness 0.0 --joint_damping 0.0
```
*(Crazyflie uses Isaac Lab's built-in `CRAZYFLIE_CFG` and downloads `cf2x.usd` automatically on first run.)*

---

## Project Structure

```text
rl_drone_waypoints_isaac/
├── run.py                            # Launcher (--drone tello|crazyflie, --config JSON, --iter)
├── configs/
│   ├── tello_edu_rc_waypoints.json   # Tello EDU RC parameters (speeds, tilt, path mode, PPO)
│   └── drone_waypoints.json          # Crazyflie parameters
├── assets/tello_edu/                 # Generated Tello EDU URDF & Isaac-ready USD
├── tools/
│   └── build_tello_edu.py            # Rebuilds Tello EDU URDF (87 g, 4 rotors, front camera)
├── drone_env/
│   ├── config_io.py                  # JSON override loader + iter-first run directory naming
│   ├── waypoints.py                  # Pure-PyTorch 3D path generator (random, circle, figure-8, mixed)
│   ├── tello_rc.py                   # Tello SDK 'rc a b c d' formatter & onboard FC (pure PyTorch)
│   ├── tello_env_cfg.py              # Tello EDU DirectRLEnvCfg & RSL-RL PPO cfg
│   ├── tello_env.py                  # Tello EDU RC DirectRLEnv + live waypoint markers
│   ├── env_cfg.py                    # Crazyflie DirectRLEnvCfg & PPO cfg
│   └── env.py                        # Crazyflie DirectRLEnv
└── tests/
    └── test_waypoints.py             # Pure-PyTorch unit tests (paths + Tello RC SDK sign checks)
```

---

## Tello SDK 2.0 `rc a b c d` Mapping

The Tello EDU policy outputs 4 actions `[a, b, c, d] ∈ [-1, 1]` at `20 Hz`, directly converted via `drone_env.tello_rc.action_to_tello_rc_command(action)` to `"rc a b c d"` (`[-100, 100]`):
- `a`: left/right (`+100` = fly right, `-Y` in FLU body frame)
- `b`: forward/backward (`+100` = fly forward, `+X` in FLU body frame)
- `c`: up/down (`+100` = climb up, `+Z` in FLU body frame)
- `d`: yaw (`+100` = rotate clockwise, `-Z` in FLU body frame)

## Observations (19-dim, Body Frame)

Both tasks feed the policy a compact, rotation-invariant 19-dim body-frame observation vector:
- `lin_vel_b` (3): body-frame linear velocity `(m/s)`
- `ang_vel_b` (3): body-frame angular velocity `(rad/s)`
- `projected_gravity_b` (3): gravity direction in body frame (roll/pitch tilt without gimbal lock)
- `curr_wp_b` (3): vector from drone to the **current active waypoint**
- `next_wp_b` (3): vector from drone to the **next look-ahead waypoint** (enables smooth cornering)
- `last_action` (4): previous action (`rc [a, b, c, d]` for Tello, `[thrust, mx, my, mz]` for Crazyflie)

## Reward Structure

The reward is intentionally simple and general so the drone learns smooth, fast multi-waypoint flight on its own without overfitting to a specific path shape.

At each policy step (`dt = 0.05 s` for Tello EDU RC, `dt = 0.02 s` for Crazyflie):

| Term | Formula | Tello EDU RC Weight | Crazyflie Weight | Purpose |
| --- | --- | ---: | ---: | --- |
| **Waypoint progress** | `prev_dist - dist` (zeroed on waypoint switch) | `+5.0` | `+5.0` | Dense gradient pulling the drone directly toward the active waypoint without jump spikes when advancing |
| **Proximity shaping** | `(1 - tanh(dist / 0.8)) * dt` | `+1.5` | `+1.5` | Smooth near-target guidance inside the final ~0.8 m |
| **Waypoint reached bonus** | `1.0` when `dist < waypoint_radius (0.25 m)` | **`+15.0`** | **`+15.0`** | Primary milestone reward; advances to next waypoint (and loops the 6-waypoint path) |
| **Camera heading alignment** | `max(0, cos(nose_+X, wp_xy)) * dt` *(Tello only, `xy > 0.2 m`)* | `+0.40` | — | Gently encourages Tello's forward camera (`+X`) to face the active waypoint using yaw stick `d` |
| **Action smoothness** | `‖a - prev_a‖²` (`* dt` on Crazyflie) | `-0.05` | `-0.01` | Prevents jittery stick/motor oscillation |
| **Angular velocity damping** | `‖ang_vel_b‖² * dt` *(Crazyflie only)* | — | `-0.02` | Stabilizes raw thrust/moment attitude control (Tello handles this inside its onboard FC) |
| **Crash / out-of-bounds** | `1.0` if `z < min_h`, `z > 3.5 m`, or `r_xy > 4.5 m` | **`-10.0`** | **`-10.0`** | Terminates episode on ground contact or leaving the flight volume |

All weights and flight limits can be edited directly in [configs/tello_edu_rc_waypoints.json](configs/tello_edu_rc_waypoints.json) or [configs/drone_waypoints.json](configs/drone_waypoints.json) without modifying Python code.

---

## Training Guide

Always launch `run.py` from inside `$ISAACLAB_DIR` (or pass `--lab-root "$ISAACLAB_DIR"`). Logs and checkpoints are written to `$ISAACLAB_DIR/logs/rsl_rl/<experiment_name>/`.

### Quick Start Training
```bash
cd "$ISAACLAB_DIR"

# DJI Ryze Tello EDU (Tello SDK 'rc a b c d' control, ~2.5 min on RTX 5090 @ 4096 envs)
./isaaclab.sh -p "$DRONE_REPO/run.py" train \
  --drone tello \
  --config "$DRONE_REPO/configs/tello_edu_rc_waypoints.json" \
  --iter 1 --rl_library rsl_rl

# Bitcraze Crazyflie 2.x (low-level thrust + moments, ~1.5 min on RTX 5090 @ 4096 envs)
./isaaclab.sh -p "$DRONE_REPO/run.py" train \
  --drone crazyflie \
  --config "$DRONE_REPO/configs/drone_waypoints.json" \
  --iter 1 --rl_library rsl_rl
```

### Useful Training Options & Tips
- **Scaling `--num_envs` to your GPU VRAM:** Override the JSON default right on the CLI (precedence is `Python defaults < JSON --config < CLI flags`):
  - `8 GB VRAM`: `--num_envs 1024`
  - `12 GB VRAM`: `--num_envs 2048`
  - `16–32 GB VRAM`: `--num_envs 4096` (or `8192` when GPU is dedicated)
- **Sortable run names:** Passing `--iter 2 --run_name fast_fig8` creates `iter02_fast_fig8_<YYYY-MM-DD_HH-MM-SS>/` so runs sort naturally by iteration.
- **Resuming from a checkpoint:** Add `--resume --checkpoint <path/to/model_499.pt>` and increase `--max_iterations` to continue training an existing policy.
- **Customizing paths / drone speed:** Edit [configs/tello_edu_rc_waypoints.json](configs/tello_edu_rc_waypoints.json) (e.g., `num_waypoints`, `path_mode`: `"random"` / `"circle"` / `"figure8"` / `"mixed"`, `waypoint_xy_range`, `max_xy_speed`, `max_tilt_deg`). Invalid keys raise a clear `KeyError` immediately.
- **Live TensorBoard monitoring:**
  ```bash
  "$ISAACLAB_DIR/_isaac_sim/python.sh" -m tensorboard.main \
    --logdir "$ISAACLAB_DIR/logs/rsl_rl/drone_waypoints_tello_edu_rc"
  ```
  Key scalars to watch: `Task/path_completed_frac` (target `1.0`), `Task/waypoints_reached`, `Train/mean_episode_length` (near `399` for Tello / `749` for Crazyflie means zero crashes), and `Task/heading_cos`.

---

## Running & Visualizing Trained Models

Use `--num_envs 1 --viz kit` to watch the drone fly through live glowing spheres (**green** = active target waypoint, **cyan** = upcoming path) while printing live `[TELLO WAYPOINT]` logs with the exact Tello SDK `rc a b c d` wire command.

### DJI Ryze Tello EDU (RC SDK `rc a b c d`)
```bash
cd "$ISAACLAB_DIR"
./isaaclab.sh -p "$DRONE_REPO/run.py" play \
  --drone tello --rl_library rsl_rl --num_envs 1 --viz kit \
  --checkpoint "$ISAACLAB_DIR/logs/rsl_rl/drone_waypoints_tello_edu_rc/iter01_tello_edu_rc_waypoints_2026-12-02_12-32-51/model_499.pt"
```

### Bitcraze Crazyflie 2.x
```bash
cd "$ISAACLAB_DIR"
./isaaclab.sh -p "$DRONE_REPO/run.py" play \
  --drone crazyflie --rl_library rsl_rl --num_envs 1 --viz kit \
  --checkpoint "$ISAACLAB_DIR/logs/rsl_rl/drone_waypoints_crazyflie/iter01_crazyflie_waypoints_2026-12-02_12-16-34/model_599.pt"
```

### Quick Sanity Modes (No Checkpoint Needed)
- **Hover test (`rc 0 0 0 0`):** Verifies the Tello EDU onboard flight controller hovers level automatically:
  ```bash
  ./isaaclab.sh -p "$DRONE_REPO/run.py" zero --drone tello --num_envs 1 --viz kit
  ```
- **Test specific path shapes during playback:** Pass `--config my_eval.json` with `"env": {"path_mode": "figure8", "num_waypoints": 8}` alongside `play` to evaluate the trained policy on a specific course without retraining.
- **Headless playback (no GUI / SSH):** Omit `--viz kit` to evaluate on a headless server and read waypoint logs directly from stdout.

---

## Troubleshooting

- **`PxgCudaDeviceMemoryAllocator failed to allocate` (CUDA OOM):** Check `nvidia-smi` for other processes holding VRAM (e.g., local LLMs / Ollama or another Kit window) and reduce `--num_envs` (e.g., `--num_envs 2048` or `1024`).
- **`Modules: ['pxr', ...] loaded before SimulationApp`:** Never import `drone_env.tello_env` or `drone_env.env` inside `drone_env/__init__.py`; Isaac Lab must instantiate `SimulationApp` before any `pxr`/`cloner` modules are imported.
- **First launch is slow (~30–60 s):** Warp JIT-compiles physics kernels on a cold cache and Isaac Sim caches USD assets under `/tmp`; subsequent runs start in `~7–10 s`.
