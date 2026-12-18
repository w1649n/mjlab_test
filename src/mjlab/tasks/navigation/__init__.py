from mjlab.tasks.registry import register_mjlab_task

from .navigation_env_cfg import g7p_navigation_env_cfg, g7p_navigation_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Navigation-G7P",
  env_cfg=g7p_navigation_env_cfg(),
  play_env_cfg=g7p_navigation_env_cfg(play=True),
  rl_cfg=g7p_navigation_ppo_runner_cfg(),
)
