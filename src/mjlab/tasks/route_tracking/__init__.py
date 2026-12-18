from mjlab.tasks.registry import register_mjlab_task

from .route_tracking_env_cfg import (
  g7p_route_obstacles_env_cfg,
  g7p_route_obstacles_ppo_runner_cfg,
  g7p_route_people_env_cfg,
  g7p_route_people_ppo_runner_cfg,
  g7p_route_tracking_env_cfg,
  g7p_route_tracking_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-RouteTracking-G7P",
  env_cfg=g7p_route_tracking_env_cfg(),
  play_env_cfg=g7p_route_tracking_env_cfg(play=True),
  rl_cfg=g7p_route_tracking_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-RouteTracking-Obstacles-G7P",
  env_cfg=g7p_route_obstacles_env_cfg(),
  play_env_cfg=g7p_route_obstacles_env_cfg(play=True),
  rl_cfg=g7p_route_obstacles_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-RouteTracking-People-G7P",
  env_cfg=g7p_route_people_env_cfg(),
  play_env_cfg=g7p_route_people_env_cfg(play=True),
  rl_cfg=g7p_route_people_ppo_runner_cfg(),
)
