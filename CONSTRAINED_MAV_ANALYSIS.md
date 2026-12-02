# Forensic RL & Simulation Analysis: `IoT-Lab-Minden/Constrained_MAV_Navigation`

**Repository audited:** `https://github.com/IoT-Lab-Minden/Constrained_MAV_Navigation`  
**Target agent & config:** `AgentRobotConf` (`Unity/Assets/Prefabs/Agents/AgentRobotConf.prefab`), `KinematicSimulationModel`, `Python/config/Tello.yaml`

---

## 1. Executive Summary — Symptom-to-Root-Cause Map

The three reported failure modes (**stalling in front of waypoints**, **overshooting**, and **flying slowly**) are **not** just a hyperparameter tuning issue. They are the mathematically rational equilibrium of several interacting **code bugs**, **reward traps**, **control-delay/observability gaps**, and **broken curriculum settings**.

| Observed Symptom | Primary Root Causes (Verified in Code) |
| :--- | :--- |
| **Stays still / stalls in front of waypoints** | 1. **`OrientationReward(4.0)` triggers a `-8.0` penalty when crossing a `TOWARDS_WAYPOINT` disc** (vs. `+1.0` hit reward → net **`-7.0`** for passing through!).<br>2. **Zero time pressure** (no per-step time penalty, `OnParcoursFinished` `+20` reward is commented out, timeout is 1,000 steps/waypoint away → $\gamma^{1000} \approx 4\times 10^{-5}$).<br>3. **Non-conservative `DistanceReward`** yields positive reward for small oscillations in front of a waypoint.<br>4. **Wafer-thin (`0.04 m`) dual-collider waypoint gate** with an `OnTriggerExit` state bug and unobserved gate normal. |
| **Overshoots waypoints** | 1. **Physics bug in `KinematicSimulationModel.cs:72` blocks active braking & lateral corrections** whenever `v >= maxVel * \|input\|` (forces passive drag coasting of `~1.06 m` from `1.1 m/s`).<br>2. **~400–500 ms total loop latency** (`0.25 s` state delay + `10 Hz` state sampling + `0.10 s` decision period + `0.15 s` action delay) with **1-frame observations** (`NumStackedVectorObservations: 1`) and **no action-delay queue** in observations.<br>3. **No `nextWaypoint` look-ahead** in `CollectObservations` + `250–350 ms` `pendingHitQueue` delay before the target switches.<br>4. **`CorridorCBF`** runs on stale state & enforces the **old** corridor for `250–350 ms` after a waypoint hit, fighting turns.<br>5. **Delayed obs vs. undelayed reward mismatch** (`useDelayedObservationState = true`, `useDelayedRewardState = false`). |
| **Flies slowly** | 1. **Survival speed equilibrium:** With `flightRadius` concentrated at `0.20–0.22 m` (`U^6 + 0.2`), broken braking, and `~0.5 s` blind lag, the only speed where stopping distance fits inside a `0.20 m` corridor is `0.15–0.30 m/s`.<br>2. **No incentive to finish fast:** `DistanceReward` pays the exact same `+1.65` total whether traversed in 20 steps or 200 steps, while moving fast risks `-8.0` orientation flips, `MaxSpeedCBF` throttling at `0.9 * maxSpeed`, and corridor drift.<br>3. **`KinematicSimulationModel.cs:48` yaw bug** compares *linear* velocity against `maxAngularVelocity * \|rx\|`, blocking fine yaw adjustments at higher speed. |

---

## 2. Critical Code & Physics Bugs

### 2.1 Active Braking & Moderate Steering Are Blocked by Physics (`KinematicSimulationModel.cs:70-75`)

```csharp
// Unity/Assets/Scripts/Tello/SimulationModels/KinematicSimulationModel.cs:68-82
Vector3 input = new Vector3(controllerState.ly, controllerState.ry, -controllerState.lx);

float currentMaxLinearVelocity = parameters.GetMaxLinearVelocity() * Mathf.Abs(input.magnitude);

if (velocity.magnitude < currentMaxLinearVelocity)
{
    velocity += drone.transform.rotation * (input * parameters.GetLinearAcceleration() * dt);
}

// linear drag
velocity -= parameters.GetLinearDragCoefficient() /** velocity.magnitude*/ * velocity * dt;
```

**Why this breaks flight control:**
- With `KinematicStaticDroneParameters.asset`: `maxLinearVelocity = 1.109 m/s`, `linearAcceleration = 2.123 m/s²`, `linearDragCoefficient = 1.043 s⁻¹`.
- The guard `if (velocity.magnitude < currentMaxLinearVelocity)` blocks **all** thrust — **including reverse braking thrust and perpendicular lateral corrections** — whenever `|input| <= velocity.magnitude / maxLinearVelocity`.
- **Concrete example:**
  - Drone approaches a waypoint at `v = 0.90 m/s`.
  - Policy commands moderate reverse braking `input = (-0.5, 0, 0)` (or a `0.5` sideways correction to stay in the corridor).
  - `currentMaxLinearVelocity = 1.109 * 0.5 = 0.555 m/s`.
  - Since `0.90 < 0.555` is **`false`**, **zero acceleration is applied!** The command is completely ignored.
  - Even full reverse braking (`|input| = 1.0`) is blocked on any tick where `v >= 1.109 m/s`.
- Consequently, the drone can only slow down via passive linear drag:
  $$d_{\text{coast}} = \frac{v_0}{c_{\text{drag}}} = \frac{1.109}{1.043} \approx \mathbf{1.06\text{ m}}$$
  Trying to hit a **`0.20 m`** waypoint gate when moderate braking does nothing causes severe **overshoot**, forcing the RL policy to **fly slowly** so `velocity.magnitude` stays low enough that control inputs actually register.

**Fix:** Model Tello RC velocity tracking properly (e.g., first-order velocity tracking toward `v_target = R * clamp(input, 1) * maxVel`, or always allow acceleration when `Dot(accelWorld, velocity) < 0` / toward `v_target`):
```csharp
Vector3 input = Vector3.ClampMagnitude(new Vector3(controllerState.ly, controllerState.ry, -controllerState.lx), 1f);
Vector3 targetVel = drone.transform.rotation * (input * parameters.GetMaxLinearVelocity());
Vector3 velError = targetVel - velocity;
float maxDeltaV = parameters.GetLinearAcceleration() * dt;
velocity += Vector3.ClampMagnitude(velError, maxDeltaV);
velocity = Vector3.ClampMagnitude(velocity, parameters.GetMaxLinearVelocity());
```
*(Or keep drag + apply acceleration unconditionally, clamping `velocity` to `maxLinearVelocity` after integration — letting drag naturally create equilibrium speed without blocking reverse/lateral thrust!)*

---

### 2.2 Yaw Update Compares Linear Speed to Angular Speed & Mixes Units (`KinematicSimulationModel.cs:46-59`)

```csharp
// KinematicSimulationModel.cs:46-59
float currentMaxAngularVelocity = parameters.GetMaxAngularVelocity() * Mathf.Abs(controllerState.rx);

if (velocity.magnitude < currentMaxAngularVelocity) // BUG: linear velocity vs angular velocity!
{
    angularVelocity += controllerState.rx * parameters.GetAngularAcceleration() * dt;
}
angularVelocity -= angularVelocity * parameters.GetAngularDragCoefficient() * dt;
angularVelocity = Mathf.Clamp(angularVelocity, -parameters.GetMaxAngularVelocity(), parameters.GetMaxAngularVelocity());
yaw += angularVelocity * Mathf.Rad2Deg * dt;
```

Two bugs in 14 lines:
1. **Wrong variable (`velocity.magnitude` instead of `Mathf.Abs(angularVelocity)`):** Fine yaw corrections with `|rx| < velocity.magnitude / maxAngularVelocity` are completely ignored whenever the drone is moving linearly.
2. **Unit mismatch (`rad/s` vs `deg/s`):** `angularVelocity` is integrated in **rad/s** (`angularAcceleration = 4.35 rad/s²`, `angularDragCoefficient = 2.52` → terminal speed `1.73 rad/s ≈ 99 deg/s`, and line 59 multiplies by `Mathf.Rad2Deg`), whereas `maxAngularVelocity = 96.27034` in `KinematicStaticDroneParameters.asset` is in **deg/s** (`~1.68 rad/s`). Because `96.27` is 57× too large in rad/s, line 57's clamp never activates and stick-proportional angular speed capping is completely broken.

---

### 2.3 Waypoint Trigger Gate Geometry & `OnTriggerExit` State Bug (`ComplexWaypoint.cs:38-88`)

```csharp
// Unity/Assets/Scripts/Parcours/Waypoints/ComplexWaypoint.cs:38-65, 84-88
public override void SetTriggerRadius(float triggerRadius) {
    GetComponent<SphereCollider>().radius = triggerRadius;
    GetComponent<BoxCollider>().size = new Vector3(0.04f, 2*triggerRadius, 2*triggerRadius);
}

private void OnTriggerEnter(Collider other) {
    if (!closeObjects.Contains(other.gameObject)) {
        closeObjects.Add(other.gameObject);
    } else {
        // ... triggers waypoint hit!
    }
}

private void OnTriggerExit(Collider other) {
    closeObjects.Remove(other.gameObject);
    droneObjects.Remove(other);
}
```

**Why this causes stalling & missed hits:**
1. **Wafer-thin (`4 cm`) plane intersection with unobserved normal:** A waypoint is not a sphere — the drone must simultaneously intersect a `SphereCollider(r)` and a **`0.04 m` thick** `BoxCollider` disc oriented along the bisector of `(prev -> curr)` and `(curr -> next)`. The agent **never observes the waypoint's orientation/normal**, so hovering near `distance ≈ 0.05–0.10 m` in front of the thin plane never registers a hit.
2. **Broken collider reference counting:** `closeObjects` is a `List<GameObject>` checked with `Contains()`, not a per-collider overlap count!
   - Drone enters `SphereCollider` → added to `closeObjects`.
   - Drone touches `BoxCollider` while waypoint is not active, or grazes the edge and exits *one* collider while remaining inside the *other* → `OnTriggerExit` removes `other.gameObject` from `closeObjects`.
   - When the drone re-enters the second collider (still inside the first), `closeObjects.Contains()` is now `false` — so it **silently fails to trigger the waypoint** unless the drone backs completely out of *both* colliders and tries again.

**Fix:** Replace the dual-collider `OnTriggerEnter` hack with deterministic geometric distance/plane-crossing checks in `FixedUpdate` (e.g., `Vector3.Distance(dronePos, wpPos) <= flightRadius`, or segment-vs-disc intersection using previous and current tick positions).

---

### 2.4 Observation Frame Mismatch: `localVelocity` Is Rotated 90° Relative to Waypoint & Actions (`AgentRobotConf.cs:95 vs 136`)

In `KinematicSimulationModel.cs:68`, the drone's nose (`pitch` / `actions[0]`) points along local **`+X`** and right (`roll` / `actions[1]`) points along local **`-Z`** (matching the 90°-rotated 3D mesh).
- `droneToWayPoint` (`AgentRobotConf.cs:95`) and `desiredOrientation` (`lines 108-119`) use `Quaternion.Inverse(droneState.rotation) * vec` → forward is **`+X`**, right is **`-Z`**.
- **`localVelocity` (`AgentRobotConf.cs:136`)** adds an extra 90° Y rotation:
  ```csharp
  Vector3 localVelocity = Quaternion.AngleAxis(90, Vector3.up) * Quaternion.Inverse(droneState.rotation) * linearVelocity;
  ```
  In Unity's left-handed coordinate system, rotating `(vx, vy, vz)` by `+90°` around `+Y` maps `(+vx, vy, vz) → (+vz, vy, -vx)`.
  - Flying straight toward the waypoint (`droneToWayPoint = (+d, 0, 0)` using `actions[0] = +1`) produces **`localVelocity = (0, 0, -v)`** instead of `(+v, 0, 0)`.
- While a 512-unit MLP can eventually learn a fixed coordinate permutation, it unnecessarily degrades sample efficiency and makes braking/velocity-to-position coupling harder to generalize.

Also note a latent **`NullReferenceException`** in `AgentRobotConf.cs:129`: line 90 guards `if (waypoint)`, but line 129 unconditionally accesses `waypoint.transform.position`.

---

## 3. Reward Function & MDP Design Flaws

The reward stack in `AgentRobotConf.cs:34-41` is:
```csharp
overallReward = new SummedReward("Overall", 
    new HitWaypointReward(1.0f),
    new DistanceReward(1.1f),
    new OrientationReward(4.0f),
    new MaxSpeedReward(0.5f),
    new InCorridorReward(0.03f),
    new ActionChangeReward(0.5f)
);
```

### 3.1 Smoking Gun for Stalling: `OrientationReward(4.0)` Punishes Flying Through Waypoints With `-8.0`!

Look at `OrientationReward.cs:23-25, 37, 55` together with `RLAgenticController.cs:219-224, 309`:

1. For `DroneOrientationType.TOWARDS_WAYPOINT`, `desiredOrientation = normalize(waypoint.pos - drone.pos)` (projected to XZ), and:
   $$r_{\text{orient}} = 4.0 \cdot (\theta_t - \theta_{t-1}), \quad \theta = \hat{d}_{\text{desired}} \cdot \hat{f}_{\text{drone}} \in [-1, +1]$$
2. Because `DecisionPeriod = 5` (`0.10 s` per decision step) and `useDelayedRewardState = false` (`AgentRobotConf.prefab:57`), trace what happens when the drone flies through a `TOWARDS_WAYPOINT` disc at `0.8 m/s` (`0.08 m` per decision step):
   - **Step $t-1$:** Drone is `0.03 m` in front of waypoint $k$, nose aligned → `theta = +1.0`.
   - **Physics substeps 1–5:** On substep 2, drone crosses waypoint $k$'s trigger → `Parcours` advances `currentWayPoint` to $k+1$ and sets `hitWaypoint = true`. On substeps 3–5, drone continues `0.05 m` **past** waypoint $k$.
   - **Step $t$ (`OnActionReceived` → `CalculateReward(actions, hitWaypoint: true)`):**
     - `GetCurrentRewardWaypoint()` (`RLAgenticController.cs:222`) returns `parcours.GetPreviousWayPoint()` — i.e., **waypoint $k$**!
     - `GetRewardDroneState()` returns the drone's **current** position — **`0.05 m` PAST waypoint $k$**!
     - `OrientationReward` sees `parcoursState.currentWaypoint == this.currentWaypoint` (still waypoint $k$!), so it does **NOT** reset `previousTheta`.
     - `waypoint_k.pos - drone.pos` now points **180° backwards** → `theta` jumps from **`+1.0` to `-1.0`**!
     - `OrientationReward` awards **`4.0 × (-1.0 - 1.0) = -8.0`**!
     - `HitWaypointReward` awards **`+1.0`**!
     - **Net reward for hitting the waypoint = `-7.0`!!**
3. **Even at dead-center (`dx ≈ 0, dz ≈ 0`):** Setting `desiredOrientation.y = 0` produces `Vector3.zero`, so `theta = 0` → instant **`-4.0` penalty** just for reaching the center of the waypoint! (The exact same singularity occurs for `TOWARDS_POINT` when flying near the randomized look-at point in `RandomParcoursGenerator.cs:61`.)
4. Similarly, in **`DistanceReward.cs:35`**, on that same hit step the drone's distance to waypoint $k$ increased from `0.03 m` to `0.05 m`, giving a **negative** distance reward on the hit step!

**Why this directly causes stalling in front of waypoints:**
- Stopping `0.05–0.15 m` in front of a waypoint yields `r ≈ 0` per step (`theta = +1.0`, zero action change, zero speed error).
- Crossing the waypoint yields **`-7.0`** (or `-4.0` at center)!
- The optimal RL policy literally learns to **park directly in front of waypoints** rather than pass through them.

---

### 3.2 Zero Time Pressure, Missing Terminal Rewards & Non-Conservative `DistanceReward`

1. **Commented-out completion bonus (`AgentRobotConf.cs:380-384`):**
   ```csharp
   protected override void OnParcoursFinished(ActionBuffers actions) {
       //AddReward(20.0f);
       episodeLogger.Add("reward/finished", 20.0f);
   }
   ```
   Finishing the entire parcours grants **`0.0`** reward!
2. **Missing failure penalty & disabled reset (`AgentRobotConf.cs:393-398`, `AgentRobotConf.prefab:61`):**
   ```csharp
   protected override void OnParcoursFailed(ActionBuffers actions) {
       ...
       episodeLogger.Add("reward/failure", -10.0f); // Logged to CSV only — NO AddReward(-10.0f)!
   }
   ```
   And `enableResetOnFailure: 0` in `AgentRobotConf.prefab:61` disables failure resets altogether during training!
3. **Invisible timeout (`RLAgenticController.cs:333`):**
   Timeout only triggers after `1000 * (currentWaypointIndex + 1)` decision steps (**100 seconds per waypoint!**). With `gamma = 0.99`, the `-10.0` timeout penalty 1,000 steps away has a discounted value of:
   $$-10 \times 0.99^{1000} \approx \mathbf{-0.00043}$$
   Hovering in front of a waypoint for 100 seconds is virtually free.
4. **Non-conservative `DistanceReward` (`DistanceReward.cs:35-38`):**
   ```csharp
   float distanceDelta = previousDistance - distanceToWaypoint;
   float normalizedDistance = Mathf.Clamp01(distanceToWaypoint / segmentLength);
   float proximityWeight = 1f + (1f - normalizedDistance);
   var distanceReward = (distanceDelta / segmentLength) * proximityWeight;
   ```
   Because `proximityWeight` is evaluated at the *post-step* distance $d_t$ rather than as an exact potential difference $\Phi(d_t) - \Phi(d_{t-1})$:
   - Moving closer $d_1 \to d_2$ ($d_2 < d_1$) earns $\frac{d_1 - d_2}{L}(2 - \frac{d_2}{L})$.
   - Moving back $d_2 \to d_1$ loses $\frac{d_1 - d_2}{L}(2 - \frac{d_1}{L})$.
   - **Net reward for a full back-and-forth cycle:**
     $$R_{\text{cycle}} = \frac{(d_1 - d_2)^2}{L^2} > 0$$
   Every forward-and-back oscillation in front of a waypoint generates positive net reward! And even without oscillating, traversing a segment slowly pays the exact same `+1.65` cumulative `DistanceReward` as traversing it fast.

---

### 3.3 `ActionChangeReward(0.5)` — Dual Hazard (Either Aliased to 0, or Crushes Braking)

```csharp
// ActionChangeReward.cs:33-35
float actionChangeMagnitude = Vector4.Distance(previousActionVector, currentActionVector);
previousActions = actions;
return -1 * actionChangeMagnitude;
```

1. **ML-Agents `ActionSegment<float>` aliasing bug:** In Unity ML-Agents (`com.unity.ml-agents 3.0.0`), `ActionBuffers` wraps a reused backing `float[]` array (`m_Info.storedActions`). Storing `previousActions = actions` copies the struct wrapper, **not** the float values — so on step 2+, when ML-Agents overwrites the backing buffer in-place, `previousActions` and `actions` can alias the same array (silently zeroing `ActionChangeReward`). Always copy into a `Vector4` (same for `lastActions` in `AgentRobotConf.cs:377`).
   - *Quick check:* Look at `Reward/ActionChange` in TensorBoard. If it is identically `0` after step 1, aliasing is active.
2. **If not aliased (or once fixed):** Weight `0.5f` on L2 action delta is **far too large** relative to `HitWaypointReward(1.0f)`. A single full braking reversal (`+1 → -1`) costs `-0.5 × 2.0 = -1.0` (wiping out an entire waypoint reward), and a 4-axis corner maneuver costs `-1.0` to `-1.5` per step. That strongly encourages moving slowly with near-zero stick changes.

---

### 3.4 Wrong Termination Type (`EpisodeInterrupted()` on Failures)

In `RLAgenticController.cs:344-355`, both **timeout** (which also adds `-10.0`) and **task failure (`HasFailedTarget`)** call `EpisodeInterrupted()` instead of `EndEpisode()`.
- In ML-Agents PPO, `EpisodeInterrupted()` tells GAE to **bootstrap** the terminal value $V(s_T)$ (appropriate *only* for neutral time-limit truncation with **no** terminal penalty).
- Calling `EpisodeInterrupted()` on a true failure (or simultaneously with `AddReward(-10.0f)`) corrupts value estimates around corridor boundaries and timeouts. Use `EndEpisode()` for failures and penalized timeouts; use `EpisodeInterrupted()` only for unpenalized time truncation.

---

## 4. Latency, Partial Observability & CBF Interference

### 4.1 400–500 ms Blind Loop Latency Inside a 0.20 m Corridor

From the training prefabs and delay configs:
- `DroneSimulationFixedDelayKinematic.prefab` (referenced by `AgentRobotConf.prefab:53`):
  - `stateUpdateRate = 10 Hz` (`0–100 ms` sampling hold)
  - `StateDelayFixed.asset`: **`0.25 s`** (`250 ms`) *(or `0.23–0.25 s ± 0.03 s` in `StateDelay.asset`)*
  - `ActionDelayFixed.asset`: **`0.15 s`** (`150 ms`) *(or `0.14–0.17 s ± 0.03 s` in `ActionDelay.asset`)*
- `AgentRobotConf.prefab`: `DecisionPeriod = 5` at `50 Hz` physics (`0.10 s` decision period).
- **Total reaction latency (physics event → observed → decision → actuator):** **`0.40 – 0.50 s`**.

Now compare stopping distance to corridor width:
- In `RandomParcoursGenerator.cs:40-44` and `CircleParcoursGenerator.cs:50-54`:
  ```csharp
  float radiusValue = 1.0f;
  for (int i = 0; i < 6; i++) radiusValue *= UnityEngine.Random.value;
  float flightRadius = radiusValue + 0.2f;
  ```
  The product of 6 uniform random numbers has mean `0.0156` and median `0.0033` — so **>90% of training corridors have `flightRadius ≈ 0.20–0.22 m`!**
- Even **after fixing braking** (`a = 2.12 m/s²`), stopping distance from speed $v$ under latency $\tau = 0.50\text{ s}$ is:
  $$d_{\text{stop}}(v) = v\tau + \frac{v^2}{2a}$$
  - At $v = 1.0\text{ m/s}$: $d_{\text{stop}} = 0.50 + 0.24 = \mathbf{0.74\text{ m}}$ (**3.7× the corridor radius!**; `1.46 m` with broken braking!)
  - To keep $d_{\text{stop}} \le 0.20\text{ m}$ without look-ahead, speed must be **$v \le 0.35\text{ m/s}$**!

**And the observation space makes it a severe POMDP:**
- `NumStackedVectorObservations: 1` (`AgentRobotConf.prefab:76`) — completely memoryless!
- Only **1** `lastActions` is observed, even though **2–4 previous actions** are still sitting inside the `0.15 s` action delay + `0.25 s` state delay pipeline!
- **`nextWaypoint` is never observed** (`RLAgenticController` tracks `nextWaypoint`, but `AgentRobotConf.CollectObservations` omits it!). The agent has **zero warning** where the corridor turns after the current waypoint.
- **Corridor deviation is an unsigned scalar** (`sin(angle) * |aToDrone|`, `AgentRobotConf.cs:133`), giving the agent no idea *which direction* returns to the centerline.

### 4.2 Delayed Observation vs. Undelayed Reward Mismatch (`RLAgenticController.cs:364-388`)

In `AgentRobotConf.prefab:57-58`, `useDelayedObservationState = 1` while `useDelayedRewardState = 0`.
- For **250–350 ms after hitting waypoint $k$**, `pendingHitQueue` has not popped yet:
  - The **policy observes** waypoint $k$ (now behind the drone) and stale position/velocity.
  - The **reward grades** the drone against waypoint $k+1$ using real position/velocity!
- So immediately after every waypoint hit, obeying the observation causes the drone to steer *backward* toward waypoint $k$, which is actively penalized against waypoint $k+1$.

### 4.3 CBF Interference & Off-Policy Action Mismatch (`CBFHandler.cs`, `CorridorCBF.cs`, `MaxSpeedCBF.cs`)

1. **Always-on CBFs create off-policy PPO bias:** Because `Tello.yaml:74` keeps `cbfs_active = 1.0` from step 0, `CBFHandler.ApplyCBFs` silently overrides the policy's action $a_{\text{raw}} \to a_{\text{CBF}}$ before sending it to the drone, while PPO computes policy gradients using $\log \pi(a_{\text{raw}} | s)$ and `lastActions` records $a_{\text{raw}}$. The policy never sees what action actually executed!
2. **`CorridorCBF` enforces the OLD corridor after waypoint hits:** `CorridorCBF` shrinks the corridor by `safetyMargin = 0.5` (`r_CBF = 0.10 m` on `0.20 m` corridors) and uses `GetObservedDroneState()` + `GetCurrentObservedWaypoint()`. For `250–350 ms` after crossing waypoint $k$, `CorridorCBF` keeps projecting controls onto the **old** segment axis, actively blocking the drone from turning into the next corridor!
3. **`MaxSpeedCBF` triggers early (`0.9 * maxSpeed`) & unnecessarily scales lateral thrust by `/ 1.10f` (`MaxSpeedCBF.cs:7, 28`):** Even when trying to turn laterally near `0.9 * maxSpeed`, it attenuates steering authority.

---

## 5. ML-Agents Training Config (`Python/config/Tello.yaml`) Bugs

1. **`cbfs_deactivated` lesson is broken (`Tello.yaml:66-74`):**
   ```yaml
   - name: cbfs_deactivated
     completion_criteria:
       threshold: 0.0 #0.3
     value: 1.0          # <-- BUG: identical to cbfs_activated (1.0)!
   ```
   CBFs are **never deactivated** during training.
2. **`size_modifier` curriculum is permanently trapped (`Tello.yaml:45-63`):**
   ```yaml
   - name: LargerWayPointDistances
     completion_criteria:
       measure: reward
       threshold: 100000  # <-- UNREACHABLE! Max episode reward is ~25–60!
   ```
   `FullSize` (`0.5–9.0`) is **100% unreachable**. The agent only ever trains on tiny `0.5–2.0 m` parcours and is out-of-distribution on larger evaluation courses.
   - *(Note: Before unlocking `FullSize` up to `9.0`, increase spacing in `EnvironmentGenerator.cs:27` from `env * 5, parcours * 5` to at least `25 m`, otherwise parallel environments will overlap!)*
3. **Unused parameter (`Tello.yaml:85`):** `waitAfterWayPoint: 40.0` is never read anywhere in the Unity C# codebase.
4. **Network & normalization (`Tello.yaml:15-24`):**
   - `normalize: true` on a non-stationary curriculum (`size_modifier` changing mid-training) shifts observation mean/variance under the policy; manual scaling (e.g., normalizing vectors by known physical bounds) is far more stable.
   - `hidden_units: 512, num_layers: 3` (~530k params) is oversized for a 17-dim state vector with only `2M` steps and `batch_size: 512`, `time_horizon: 128`. A `2 × 128` or `2 × 256` MLP with `time_horizon: 256–512` and `buffer_size: 20480` will learn faster and generalize better.

---

## 6. Prioritized Fix Checklist

Fix these in order — Priorities 1–3 alone should eliminate the stalling, overshooting, and slow crawling behavior:

### Priority 1 — Fix Physics & Waypoint Hit Logic (Must-Fix Bugs)
1. **Fix braking & yaw in `KinematicSimulationModel.cs`:**
   - Remove the `if (velocity.magnitude < currentMaxLinearVelocity)` guard so reverse braking and lateral steering always work; use velocity-tracking (`velError = targetVel - velocity`) or unconditional acceleration + drag + `ClampMagnitude`.
   - Fix `UpdateOrientation`: check `Mathf.Abs(angularVelocity)` (not `velocity.magnitude`) and convert `maxAngularVelocity` to `rad/s` (`* Mathf.Deg2Rad`).
2. **Fix waypoint detection in `ComplexWaypoint.cs`:**
   - Replace the dual-collider `closeObjects` list with a clean geometric distance check (`dist <= flightRadius`) or segment-disc intersection in `FixedUpdate`.
3. **Fix `localVelocity` frame in `AgentRobotConf.cs:136`:**
   - Remove `Quaternion.AngleAxis(90, Vector3.up)` so `localVelocity` shares the exact same body frame as `droneToWayPoint` and actions. Also guard `if (waypoint == null)` before line 129.

### Priority 2 — Redesign the Reward Function (Eliminate Stalling & Crawling)
1. **Fix `OrientationReward` singularity & weight:**
   - Never apply `OrientationReward` on the hit step (`if (parcoursState.hitWaypoint) return 0f;`), and **zero out `OrientationReward` when horizontal distance `< 0.25 m` (or `< flightRadius`)** for `TOWARDS_WAYPOINT` / `TOWARDS_POINT` so the 180° flip near the target cannot happen!
   - Better yet, replace `4.0 * (theta - prevTheta)` with a bounded per-step alignment reward or much smaller weight (e.g., `0.05–0.15 * theta` or `0.5 * (theta - prevTheta)`), ensuring it can **never** overpower `HitWaypointReward`!
2. **Make `DistanceReward` a true potential & add time pressure:**
   - Use an exact potential difference (e.g., `w_prog * (prevDist - currDist)`) without the non-conservative post-step `proximityWeight`, **and/or** add a small **per-step time penalty** (`-0.01` to `-0.02` per step) + a larger **`HitWaypointReward` (`+5.0` to `+10.0`)** + re-enable **`OnParcoursFinished` (`+20.0`)**!
   - Tighten timeout from `1000` steps/waypoint to a realistic budget (e.g., `150–250` steps/waypoint = `15–25 s`).
3. **Fix `ActionChangeReward` aliasing & weight:**
   - Store `previousActions` as a `Vector4` (copying the 4 floats explicitly), and lower weight from `0.5` to **`0.02–0.05`** (squared L2 `-(Δu)²`) so braking and cornering aren't penalized more than hitting a waypoint.
4. **Fix failure handling:**
   - Actually call `AddReward(-10.0f)` inside `OnParcoursFailed`, enable `enableResetOnFailure` (after an initial warm-up phase if desired), and call **`EndEpisode()`** (not `EpisodeInterrupted()`) on failures.

### Priority 3 — Make the Delayed Corridor Task Markovian (Fix Overshooting)
1. **Add look-ahead & signed corridor geometry to `CollectObservations` (`AgentRobotConf.cs`):**
   - Add **`nextWaypoint` relative position** in drone local frame (`3` floats) so the policy can pre-brake and pre-turn before corners!
   - Replace the unsigned scalar cross-track error (`AgentRobotConf.cs:133`) with the **3D vector from the drone to the closest point on the corridor centerline** in drone local frame (and optionally the corridor tangent vector) so the policy knows *which way* to push back toward center.
   - Add the **last `K = 4–5` executed actions** (covering the `0.15 s + 0.25 s = 0.40 s` round-trip latency at `10 Hz`!) or enable `NumStackedVectorObservations: 4` so the policy can implicitly predict current state from delayed observations + in-flight actions.
2. **Sync waypoint switching / delay handling:**
   - During training, train first with **`0` delay** (or curriculum-ramped delay) and **`cbfs_active = 0`** so the RL policy learns clean agile corridor tracking on its own.
   - Once adding delay (`0.15 s` / `0.25 s`), either include the `4–5`-step action buffer in observations or run a lightweight kinematic state predictor (Smith predictor) for both observations and CBFs!
   - Don't hold back `currentWaypoint` in `pendingHitQueue` for `CorridorCBF` — switching the CBF corridor immediately upon crossing (or blending corridors inside the overlap sphere around each waypoint) prevents the CBF from fighting turns.

### Priority 4 — Fix `Tello.yaml` Curriculum & PPO Hyperparameters
1. Fix `cbfs_deactivated` to **`value: 0.0`** (and train without CBFs first, or penalize CBF intervention `lastCBFTriggered` so the policy stays inside the safe set by itself).
2. Fix `LargerWayPointDistances` `threshold` from `100000` to an achievable value (or use `measure: progress`, e.g., `0.5`), and increase `EnvironmentGenerator` spacing before enabling `size_modifier > 2.5`.
3. Consider `hidden_units: 256`, `num_layers: 2`, `normalize: false` (with explicit observation scaling/clipping), and a less extreme `flightRadius` sampling distribution (`U^2` instead of `U^6`, or curriculum-shrinking radius from `0.6 m` down to `0.2 m`).
