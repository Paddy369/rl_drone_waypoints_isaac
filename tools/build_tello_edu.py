"""Generate a physically accurate DJI Ryze Tello EDU URDF (87 g, 98x92.5x41 mm, 4 rotors + camera).

Run this script to write ``assets/tello_edu/tello_edu.urdf``, then convert to USD via
Isaac Lab's ``scripts/tools/convert_urdf.py``.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "assets" / "tello_edu"
URDF_PATH = OUT_DIR / "tello_edu.urdf"

# DJI Ryze Tello EDU real-world physical specs:
# - Total takeoff weight (with battery + prop guards): 87 g (0.087 kg)
# - Frame footprint: 98 mm x 92.5 mm x 41 mm, motor-to-motor diagonal ~119 mm (x/y = +-0.042 m)
# - Propeller diameter: 76 mm (radius 0.038 m), surrounded by lightweight prop guards.
TELLO_URDF = """<?xml version="1.0"?>
<robot name="tello_edu">
  <material name="tello_white">
    <color rgba="0.94 0.95 0.97 1.0"/>
  </material>
  <material name="tello_charcoal">
    <color rgba="0.14 0.15 0.17 1.0"/>
  </material>
  <material name="tello_accent">
    <color rgba="0.08 0.55 0.95 1.0"/>
  </material>
  <material name="tello_prop">
    <color rgba="0.22 0.24 0.28 0.85"/>
  </material>

  <link name="body">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.083"/>
      <inertia ixx="6.8e-5" ixy="0.0" ixz="0.0" iyy="6.8e-5" iyz="0.0" izz="1.2e-4"/>
    </inertial>

    <!-- Collision hull covering frame + guards -->
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.16 0.16 0.041"/>
      </geometry>
    </collision>

    <!-- Lower charcoal electronics/battery chassis -->
    <visual>
      <origin xyz="0 0 -0.004" rpy="0 0 0"/>
      <geometry>
        <box size="0.082 0.048 0.022"/>
      </geometry>
      <material name="tello_charcoal"/>
    </visual>

    <!-- Iconic Tello white top canopy -->
    <visual>
      <origin xyz="0 0 0.011" rpy="0 0 0"/>
      <geometry>
        <box size="0.078 0.044 0.010"/>
      </geometry>
      <material name="tello_white"/>
    </visual>

    <!-- Front camera housing & blue lens ring (+X = forward nose) -->
    <visual>
      <origin xyz="0.044 0 0.000" rpy="0 1.5707963 0"/>
      <geometry>
        <cylinder radius="0.008" length="0.008"/>
      </geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="0.0485 0 0.000" rpy="0 1.5707963 0"/>
      <geometry>
        <cylinder radius="0.0055" length="0.002"/>
      </geometry>
      <material name="tello_accent"/>
    </visual>

    <!-- Diagonal motor arms -->
    <visual>
      <origin xyz="0 0 -0.002" rpy="0 0 0.785398"/>
      <geometry>
        <box size="0.125 0.009 0.007"/>
      </geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="0 0 -0.002" rpy="0 0 -0.785398"/>
      <geometry>
        <box size="0.125 0.009 0.007"/>
      </geometry>
      <material name="tello_charcoal"/>
    </visual>

    <!-- 4 Motor pods + landing feet -->
    <visual>
      <origin xyz="0.042 0.042 -0.003" rpy="0 0 0"/>
      <geometry><cylinder radius="0.006" length="0.024"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="0.042 -0.042 -0.003" rpy="0 0 0"/>
      <geometry><cylinder radius="0.006" length="0.024"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="-0.042 0.042 -0.003" rpy="0 0 0"/>
      <geometry><cylinder radius="0.006" length="0.024"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="-0.042 -0.042 -0.003" rpy="0 0 0"/>
      <geometry><cylinder radius="0.006" length="0.024"/></geometry>
      <material name="tello_charcoal"/>
    </visual>

    <!-- Side prop-guard outer rails (visual frame silhouette) -->
    <visual>
      <origin xyz="0.082 0.042 0.006" rpy="0 0 0"/>
      <geometry><box size="0.004 0.068 0.008"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="0.082 -0.042 0.006" rpy="0 0 0"/>
      <geometry><box size="0.004 0.068 0.008"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="-0.082 0.042 0.006" rpy="0 0 0"/>
      <geometry><box size="0.004 0.068 0.008"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
    <visual>
      <origin xyz="-0.082 -0.042 0.006" rpy="0 0 0"/>
      <geometry><box size="0.004 0.068 0.008"/></geometry>
      <material name="tello_charcoal"/>
    </visual>
  </link>

  <!-- 4 Spinning 3-inch propellers (1 g each -> total 87 g) -->
  <link name="prop_fl">
    <inertial><origin xyz="0 0 0"/><mass value="0.001"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="2e-7"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><box size="0.074 0.008 0.002"/></geometry><material name="tello_prop"/></visual>
  </link>
  <joint name="m1_joint" type="continuous">
    <parent link="body"/><child link="prop_fl"/>
    <origin xyz="0.042 0.042 0.011" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>

  <link name="prop_fr">
    <inertial><origin xyz="0 0 0"/><mass value="0.001"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="2e-7"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><box size="0.074 0.008 0.002"/></geometry><material name="tello_prop"/></visual>
  </link>
  <joint name="m2_joint" type="continuous">
    <parent link="body"/><child link="prop_fr"/>
    <origin xyz="0.042 -0.042 0.011" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>

  <link name="prop_rl">
    <inertial><origin xyz="0 0 0"/><mass value="0.001"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="2e-7"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><box size="0.074 0.008 0.002"/></geometry><material name="tello_prop"/></visual>
  </link>
  <joint name="m3_joint" type="continuous">
    <parent link="body"/><child link="prop_rl"/>
    <origin xyz="-0.042 0.042 0.011" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>

  <link name="prop_rr">
    <inertial><origin xyz="0 0 0"/><mass value="0.001"/><inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="2e-7"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><box size="0.074 0.008 0.002"/></geometry><material name="tello_prop"/></visual>
  </link>
  <joint name="m4_joint" type="continuous">
    <parent link="body"/><child link="prop_rr"/>
    <origin xyz="-0.042 -0.042 0.011" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
</robot>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    URDF_PATH.write_text(TELLO_URDF, encoding="utf-8")
    print(f"Wrote Tello EDU URDF -> {URDF_PATH}")


if __name__ == "__main__":
    main()
