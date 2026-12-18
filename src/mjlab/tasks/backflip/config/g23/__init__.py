from mjlab.tasks.backflip.rl import BackflipOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import syncai_g23_backflip_env_cfg
from .rl_cfg import syncai_g23_backflip_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Backflip-SyncAI-G23",
  env_cfg=syncai_g23_backflip_env_cfg(),
  play_env_cfg=syncai_g23_backflip_env_cfg(play=True),
  rl_cfg=syncai_g23_backflip_ppo_runner_cfg(),
  runner_cls=BackflipOnPolicyRunner,
)
