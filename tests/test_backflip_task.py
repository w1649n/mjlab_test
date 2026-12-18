"""Tests for the SyncAI G23 backflip task."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.actuator import DcMotorActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.backflip import mdp
from mjlab.tasks.backflip.backflip_env_cfg import ACTION_NAME, COMMAND_NAME
from mjlab.tasks.backflip.config.g23.env_cfgs import syncai_g23_backflip_env_cfg
from mjlab.tasks.registry import list_tasks

NUM_ENVS = 3


@pytest.fixture(scope="module")
def env():
  # Play mode: nominal robot, no noise, a fixed action delay of one policy step.
  cfg = syncai_g23_backflip_env_cfg(play=True)
  cfg.scene.num_envs = NUM_ENVS
  cfg.auto_reset = False
  # The safety terminations are tested through the latches they read.
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def _command(env: ManagerBasedRlEnv) -> mdp.BackflipCommand:
  command = env.command_manager.get_term(COMMAND_NAME)
  assert isinstance(command, mdp.BackflipCommand)
  return command


def _zero_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.zeros(NUM_ENVS, 12, device=env.device)


def test_task_is_registered() -> None:
  assert "Mjlab-Backflip-SyncAI-G23" in list_tasks()


def test_actor_sees_only_deployable_signals(env) -> None:
  obs, _ = env.reset()
  # Sensor packet (30), action (12), previous action (12), phase (6).
  assert obs["actor"].shape == (NUM_ENVS, 60)
  assert env.observation_manager.active_terms["actor"] == [
    "sensors",
    "actions",
    "prev_actions",
    "phase",
  ]
  assert obs["critic"].shape[1] > obs["actor"].shape[1]
  assert torch.isfinite(obs["critic"]).all()


def test_phase_runs_for_the_phase_duration_and_then_holds(env) -> None:
  env.reset()
  command = _command(env)
  start = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=env.device)
  torch.testing.assert_close(command.command[0], start)

  end = [0.0, -1.0, 1.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
  for seconds in (command.cfg.phase_duration, command.cfg.phase_duration + 0.5):
    env.episode_length_buf[:] = round(seconds / env.step_dt)
    assert command.command[0].tolist() == pytest.approx(end, abs=1e-5)


def test_rotation_on_the_hind_legs_counts_toward_the_flip(env) -> None:
  env.reset()
  command = _command(env)
  robot = env.scene["robot"]
  assert not command.cfg.flip_angle_requires_airborne
  for _ in range(10):  # Let the robot settle on its feet.
    env.step(_zero_action(env))

  def pitch_back_on_the_ground() -> None:
    velocity = torch.zeros(NUM_ENVS, 6, device=env.device)
    velocity[:, 4] = -3.0
    robot.write_root_link_velocity_to_sim(velocity)
    env.step(_zero_action(env))
    mdp.rotation_progress(env, COMMAND_NAME)

  # Not before the takeoff window opens.
  pitch_back_on_the_ground()
  assert command.max_flip_angle.tolist() == [0.0] * NUM_ENVS

  env.episode_length_buf[:] = round(command.cfg.takeoff_start / env.step_dt)
  pitch_back_on_the_ground()
  assert (command.max_flip_angle > 0.01).all()
  # A flip is only complete once the robot has left the ground.
  command.max_flip_angle[:] = command.cfg.flip_completion_angle
  pitch_back_on_the_ground()
  assert not command.was_airborne.any()
  assert not command.flip_completed.any()


def test_flip_angle_counts_backward_rotation_in_the_air(env) -> None:
  env.reset()
  command = _command(env)
  command.cfg.flip_angle_requires_airborne = True
  try:
    _check_airborne_flip_angle(env, command)
  finally:
    command.cfg.flip_angle_requires_airborne = False


def _check_airborne_flip_angle(env, command: mdp.BackflipCommand) -> None:
  robot = env.scene["robot"]
  for _ in range(10):  # Let the robot settle on its feet.
    env.step(_zero_action(env))
  env.episode_length_buf[:] = round(command.cfg.takeoff_start / env.step_dt)

  # Envs 0 and 1 are thrown into the air, pitching backward and forward. Env 2
  # stays on the ground.
  pose = robot.data.root_link_pose_w.clone()
  pose[:2, 2] += 1.0
  robot.write_root_link_pose_to_sim(pose)
  velocity = torch.zeros(NUM_ENVS, 6, device=env.device)
  velocity[0, 4] = -5.0
  velocity[1, 4] = 5.0
  robot.write_root_link_velocity_to_sim(velocity)

  progress = torch.zeros(NUM_ENVS, device=env.device)
  for _ in range(5):
    env.step(_zero_action(env))
    progress += mdp.rotation_progress(env, COMMAND_NAME)

  assert command.was_airborne.tolist() == [True, True, False]
  assert command.max_flip_angle[0] > 0.3
  assert progress[0].item() == pytest.approx(command.max_flip_angle[0].item())
  assert command.flip_angle[1] < -0.3
  assert command.max_flip_angle[1:].tolist() == [0.0, 0.0]
  assert not command.landing_detected.any()


def test_action_is_delayed_and_slew_limited(env) -> None:
  env.reset()
  robot = env.scene["robot"]
  action_term = env.action_manager.get_term(ACTION_NAME)
  assert isinstance(action_term, mdp.BackflipJointPositionAction)
  assert action_term.delay_steps.tolist() == [1] * NUM_ENVS
  knee = robot.joint_names.index("FL_Knee_joint")
  default = robot.data.default_joint_pos[0, knee].item()

  action = _zero_action(env)
  action[:, knee] = 1.0  # Asks for +0.5 rad.
  env.step(action)
  assert robot.data.joint_pos_target[0, knee].item() == pytest.approx(default)

  # One policy step later the target starts to move, at 13.5 rad/s.
  env.step(action)
  moved = robot.data.joint_pos_target[0, knee].item() - default
  assert moved == pytest.approx(13.5 * env.step_dt, abs=1e-4)
  env.step(action)
  assert robot.data.joint_pos_target[0, knee].item() == pytest.approx(default + 0.5)


def test_target_stays_inside_the_soft_joint_range(env) -> None:
  env.reset()
  robot = env.scene["robot"]
  action = torch.full((NUM_ENVS, 12), 8.0, device=env.device)
  for _ in range(20):
    env.step(action)
  upper = robot.data.soft_joint_pos_limits[..., 1]
  assert (robot.data.joint_pos_target <= upper + 1e-6).all()
  # The request beyond the range is still visible to the penalty.
  assert (mdp.joint_target_limits(env, COMMAND_NAME, ACTION_NAME) > 0.0).all()
  assert (_command(env).max_joint_target_excess > 0.0).all()


def test_safety_curriculum_tightens_the_termination_thresholds(env) -> None:
  env.reset()
  command = _command(env)
  cfg = command.cfg
  step_counter = env.common_step_counter
  cfg.safety_curriculum_start = 0.0
  try:
    half = cfg.safety_curriculum_warmup_steps + cfg.safety_curriculum_ramp_steps // 2
    done = cfg.safety_curriculum_warmup_steps + cfg.safety_curriculum_ramp_steps
    expected = {0: 0.0, cfg.safety_curriculum_warmup_steps: 0.0, half: 0.5, done: 1.0}
    for step, scale in expected.items():
      env.common_step_counter = step
      assert command.safety_scale == pytest.approx(scale)
    assert command.velocity_termination_ratio == pytest.approx(1.0)
    assert command.unsafe_body_contact_force == pytest.approx(100.0)
    # The contact termination starts at a quarter of the curriculum with 1500 N.
    env.common_step_counter = half
    assert command.velocity_termination_ratio == pytest.approx(1.25)
    assert command.enforce_body_contact
    assert command.unsafe_body_contact_force == pytest.approx(1500.0 - 1400.0 / 3.0)
    env.common_step_counter = 0
    assert not command.enforce_body_contact
  finally:
    cfg.safety_curriculum_start = 1.0
    env.common_step_counter = step_counter


def test_flight_pose_is_tucked_and_then_reaches_for_the_landing(env) -> None:
  env.reset()
  command = _command(env)
  robot = env.scene["robot"]
  hip_y = robot.joint_names.index("FL_HipY_joint")
  knee = robot.joint_names.index("FL_Knee_joint")
  hip_x = robot.joint_names.index("FL_HipX_joint")

  command.max_flip_angle[:] = torch.tensor(
    [0.0, command.cfg.tuck_end_angle - 0.1, command.cfg.tuck_end_angle + 0.1]
  )
  pose = command.air_joint_pos
  assert pose[:, hip_y].tolist() == pytest.approx([-1.25, -1.25, -0.9])
  assert pose[:, knee].tolist() == pytest.approx([2.5, 2.5, 1.8])
  # Hip abduction stays at zero in both poses.
  assert pose[:, hip_x].tolist() == pytest.approx([0.0, 0.0, 0.0])

  # After landing the stance rises from the half squat back to the default pose.
  cfg = command.cfg
  middle = 0.5 * (cfg.stand_up_start + cfg.stand_up_end)
  for time, expected in ((cfg.stand_up_start, -0.9), (middle, -0.775), (3.0, -0.65)):
    env.episode_length_buf[:] = round(time / env.step_dt)
    assert command.stance_joint_pos[0, hip_y].item() == pytest.approx(
      expected, abs=0.01
    )
  env.reset()


def test_overspeed_between_policy_steps_is_latched(env) -> None:
  env.reset()
  command = _command(env)
  robot = env.scene["robot"]
  knee = robot.joint_names.index("HR_Knee_joint")
  limit = command.joint_velocity_limits[0, knee].item()

  joint_vel = torch.zeros(NUM_ENVS, 12, device=env.device)
  joint_vel[0, knee] = 1.2 * limit
  robot.write_joint_velocity_to_sim(joint_vel)
  command.record_substep()
  robot.write_joint_velocity_to_sim(torch.zeros_like(joint_vel))
  command.record_substep()

  assert command.velocity_violation.tolist() == [True, False, False]
  assert command.max_joint_speed_ratio[0].item() == pytest.approx(1.2, abs=1e-3)


def test_motor_envelope_event_scales_the_torque_speed_curve(env) -> None:
  env.reset()
  command = _command(env)
  robot = env.scene["robot"]
  try:
    mdp.randomize_motor_envelope(env, None, COMMAND_NAME, (0.5, 0.5), (0.8, 0.8))
    for actuator in robot.actuators:
      assert isinstance(actuator, DcMotorActuator)
      assert actuator.saturation_effort is not None
      assert actuator.velocity_limit_motor is not None
      stall = actuator.saturation_effort[0, 0].item()
      no_load = actuator.velocity_limit_motor[0, 0].item()
      assert stall == pytest.approx(0.5 * actuator.cfg.saturation_effort)
      assert no_load == pytest.approx(0.8 * actuator.cfg.velocity_limit)
    assert (command.motor_torque_scale == 0.5).all()
    assert (command.motor_velocity_scale == 0.8).all()
  finally:
    mdp.randomize_motor_envelope(env, None, COMMAND_NAME)
