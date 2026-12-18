"""Register the SyncAI G23 two-leg stand tasks."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  syncai_g23_handstand_env_cfg,
  syncai_g23_handstand_front_env_cfg,
  syncai_g23_handstand_rough_env_cfg,
)
from .rl_cfg import syncai_g23_handstand_ppo_runner_cfg

# VelocityOnPolicyRunner exports an ONNX policy with every checkpoint.
register_mjlab_task(
  task_id="Mjlab-Handstand-Flat-SyncAI-G23",
  env_cfg=syncai_g23_handstand_env_cfg(),
  play_env_cfg=syncai_g23_handstand_env_cfg(play=True),
  rl_cfg=syncai_g23_handstand_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Handstand-Front-Flat-SyncAI-G23",
  env_cfg=syncai_g23_handstand_front_env_cfg(),
  play_env_cfg=syncai_g23_handstand_front_env_cfg(play=True),
  rl_cfg=syncai_g23_handstand_ppo_runner_cfg(experiment_name="g23_handstand_front"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Handstand-Rough-SyncAI-G23",
  env_cfg=syncai_g23_handstand_rough_env_cfg(),
  play_env_cfg=syncai_g23_handstand_rough_env_cfg(play=True),
  rl_cfg=syncai_g23_handstand_ppo_runner_cfg(experiment_name="g23_handstand_rough"),
  runner_cls=VelocityOnPolicyRunner,
)
