from mjlab.tasks.registry import register_mjlab_task

from .docking_env_cfg import g7p_docking_env_cfg, g7p_docking_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Docking-G7P",
  env_cfg=g7p_docking_env_cfg(),
  play_env_cfg=g7p_docking_env_cfg(play=True),
  rl_cfg=g7p_docking_ppo_runner_cfg(),
)
