"""G7P conveyor AMR constants and mjlab entity configuration.

The robot has four steered, driven wheel modules (swerve drive). The MJCF and the
drive parameters come from the G7P MuJoCo simulator. Values marked ESTIMATE have no
measured or documented source.
"""

import math
from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg, IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

G7P_XML: Path = Path(__file__).parent / "xmls" / "g7p_conveyor.xml"
assert G7P_XML.exists()


def get_spec() -> mujoco.MjSpec:
  """Load a fresh copy of the G7P conveyor MJCF specification."""
  return mujoco.MjSpec.from_file(str(G7P_XML))


##
# Drive geometry (robot configuration files).
##

WHEEL_NAMES = ("fl", "rl", "fr", "rr")
WHEEL_JOINT_NAMES = tuple(f"wheel_{n}" for n in WHEEL_NAMES)
STEER_JOINT_NAMES = tuple(f"steer_{n}" for n in WHEEL_NAMES)
WHEELBASE = 0.372
TRACK_WIDTH = 0.2388
WHEEL_RADIUS = 0.067
WHEEL_POSITIONS = (
  (WHEELBASE / 2, TRACK_WIDTH / 2),
  (-WHEELBASE / 2, TRACK_WIDTH / 2),
  (WHEELBASE / 2, -TRACK_WIDTH / 2),
  (-WHEELBASE / 2, -TRACK_WIDTH / 2),
)
"""Steering axis (x, y) in the base frame, ordered like ``WHEEL_NAMES``."""

FOOTPRINT = (0.8, 0.75)
"""Length and width of the conveyor version (conveyor proposal)."""

##
# Sensors. Poses are in the base frame (x forward, y left, z up, origin on the floor
# under the middle of the wheels) and repeat the sites of the MJCF.
##

LIDAR_MOUNTS = {
  "front": (0.199, 0.15, 0.232, math.radians(45.0)),
  "rear": (-0.199, -0.15, 0.232, math.radians(-135.0)),
}
"""x, y, z (m) and yaw (rad) of the two Vanjee WLR-719E.

Static transforms base_chassis_link -> front_laser / back_laser of the robot's
``ros1_agv7p_hw_bringup.launch``."""
LIDAR_HALF_FOV = math.radians(130.0)
"""The driver passes on the beams from 230 to 130 degrees through 0, which is straight
out of the sensor (``vanjee_lidar_sdk/config/config_front.yaml``)."""
LIDAR_ANGLE_INCREMENT = math.radians(0.2)
LIDAR_RANGE = (0.05, 40.0)
"""Nearest and farthest echo (m). The driver would pass on up to 50 m, the sensor
detects up to 40 m (WLR-719E manual)."""
LIDAR_RATE = 20.0
"""Scans per second of each lidar (WLR-719E manual)."""

BARCODE_READER_POS = (0.2738, 0.0, 0.31)
"""Cognex DataMan 80 behind the window in the front face, looking ahead. ESTIMATE of
the G7P simulator, read off the product picture."""
BARCODE_READ_RATE = 100.0
"""How often ``barcode_ros2`` polls the reader's serial line (Hz)."""
DISTANCE_SENSOR_POS = {"left": (0.402, 0.27, 0.657), "right": (0.402, -0.27, 0.657)}
"""Pepperl+Fuchs OMD10M-R200 in the front of the conveyor module, looking ahead.
ESTIMATE of the G7P simulator, read off the proposal's pictures. The PLC bridge
publishes their readings when they change, not at a fixed rate."""
SIDE_CAMERA_POS = (0.0, -0.2238, 0.306)
"""RealSense D455 (front_camera_link) on the right side, looking right, upside down.
Its IMU is the ``imu_real`` site."""

##
# Rates of the robot's software (Hz).
##

CONTROL_RATE = 20.0
"""Nav2 ``controller_frequency`` and ``update_rate`` of ``motor_control_node``: how
often a new velocity command is computed and how often the wheel modules get one."""
SMOOTHER_RATE = 50.0
"""Nav2 velocity smoother, ``smoothing_frequency``."""
ODOMETRY_RATE = 20.0
"""``frequency`` of the EKF that fuses wheel odometry and IMU (``ekf.yaml``)."""

##
# Velocity smoother of the conveyor version (robot navigation scenario
# ``with_conveyor_footprint_scenario``), for (vx, vy, wz).
##

MAX_VELOCITY = (0.7, 0.15, 0.4)
MIN_VELOCITY = (-0.1, -0.15, -0.4)
MAX_ACCEL = (0.4, 0.05, 0.2)
MAX_DECEL = (0.4, 0.05, 0.4)

STEER_LIMIT = math.radians(135.0)
"""Steering range used by the robot's motor controller."""
STEER_RATE = 2200.0 / 31.0 * 2.0 * math.pi / 60.0
"""Steering speed of a position move in rad/s (2200 motor rpm, 31:1)."""

##
# Actuators.
##

_RPM = 2.0 * math.pi / 60.0
# Wheel drive drawing: 10 Nm rated at 150 rpm, no torque left at 170 rpm.
WHEEL_NO_LOAD_SPEED = 170.0 * _RPM
_WHEEL_DROOP = 10.0 / (20.0 * _RPM)
WHEEL_FRICTIONLOSS = 0.6  # ESTIMATE; must match the MJCF.

G7P_WHEEL_ACTUATOR = DcMotorActuatorCfg(
  target_names_expr=("wheel_.*",),
  stiffness=0.0,
  damping=12.0,  # ESTIMATE.
  effort_limit=15.0,  # ESTIMATE: 150 % of the rated torque.
  saturation_effort=_WHEEL_DROOP * WHEEL_NO_LOAD_SPEED,
  velocity_limit=WHEEL_NO_LOAD_SPEED,
)

G7P_STEER_ACTUATOR = IdealPdActuatorCfg(
  target_names_expr=("steer_.*",),
  stiffness=600.0,  # ESTIMATE.
  damping=6.0,  # ESTIMATE.
  effort_limit=45.0,
)

##
# Entity.
##


def get_g7p_robot_cfg() -> EntityCfg:
  """Get a fresh G7P conveyor robot configuration."""
  return EntityCfg(
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(G7P_WHEEL_ACTUATOR, G7P_STEER_ACTUATOR),
    ),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0),
      joint_pos={".*": 0.0},
      joint_vel={".*": 0.0},
    ),
  )
