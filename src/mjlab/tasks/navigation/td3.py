"""TD3 as in DRL-robot-navigation, for batches of parallel environments.

Networks, target smoothing, delayed policy updates and losses are those of
https://github.com/reiniscimurs/DRL-robot-navigation (``TD3/train_velodyne_td3.py``).
What differs is how the data arrives: many environments step at once, so the replay
buffer lives on the training device and every step of the environments is followed by
several updates on larger batches.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class Td3Cfg:
  hidden_dims: tuple[int, int] = (800, 600)
  discount: float = 0.995
  """Per environment step. DRL-robot-navigation uses 0.99999. With rewards for merely
  driving, a discount that close to 1 makes wandering worth more than arriving."""
  tau: float = 0.005
  policy_noise: float = 0.2
  noise_clip: float = 0.5
  policy_delay: int = 2
  learning_rate: float = 3.0e-4
  """DRL-robot-navigation uses 1e-3 with batches of 40."""
  batch_size: int = 512
  buffer_size: int = 1_000_000


class Actor(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int]):
    super().__init__()
    self.layer_1 = nn.Linear(obs_dim, hidden_dims[0])
    self.layer_2 = nn.Linear(hidden_dims[0], hidden_dims[1])
    self.layer_3 = nn.Linear(hidden_dims[1], action_dim)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    x = functional.relu(self.layer_1(obs))
    x = functional.relu(self.layer_2(x))
    return torch.tanh(self.layer_3(x))


class _QNetwork(nn.Module):
  """The action joins the observation features in the second layer."""

  def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int]):
    super().__init__()
    self.layer_1 = nn.Linear(obs_dim, hidden_dims[0])
    self.layer_2_obs = nn.Linear(hidden_dims[0], hidden_dims[1])
    self.layer_2_action = nn.Linear(action_dim, hidden_dims[1], bias=False)
    self.layer_3 = nn.Linear(hidden_dims[1], 1)

  def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    x = functional.relu(self.layer_1(obs))
    x = functional.relu(self.layer_2_obs(x) + self.layer_2_action(action))
    return self.layer_3(x).squeeze(-1)


class Critic(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, int]):
    super().__init__()
    self.q1 = _QNetwork(obs_dim, action_dim, hidden_dims)
    self.q2 = _QNetwork(obs_dim, action_dim, hidden_dims)

  def forward(
    self, obs: torch.Tensor, action: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return self.q1(obs, action), self.q2(obs, action)


class ReplayBuffer:
  """Ring buffer of transitions on one device."""

  def __init__(self, size: int, obs_dim: int, action_dim: int, device: str):
    self.size = size
    self.obs = torch.zeros(size, obs_dim, device=device)
    self.action = torch.zeros(size, action_dim, device=device)
    self.reward = torch.zeros(size, device=device)
    self.next_obs = torch.zeros(size, obs_dim, device=device)
    self.bootstrap = torch.zeros(size, device=device)
    self.count = 0
    self._next = 0

  def add(
    self,
    obs: torch.Tensor,
    action: torch.Tensor,
    reward: torch.Tensor,
    next_obs: torch.Tensor,
    bootstrap: torch.Tensor,
  ) -> None:
    """Store a batch.

    ``bootstrap`` is the factor on the value of ``next_obs``: the discount over the
    steps the transition took, or 0 if the task ended. A time-out does not end it.
    """
    index = (self._next + torch.arange(len(obs), device=self.obs.device)) % self.size
    self.obs[index] = obs
    self.action[index] = action
    self.reward[index] = reward
    self.next_obs[index] = next_obs
    self.bootstrap[index] = bootstrap
    self._next = int(self._next + len(obs)) % self.size
    self.count = min(self.count + len(obs), self.size)

  def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
    index = torch.randint(0, self.count, (batch_size,), device=self.obs.device)
    return (
      self.obs[index],
      self.action[index],
      self.reward[index],
      self.next_obs[index],
      self.bootstrap[index],
    )


class Td3:
  def __init__(self, obs_dim: int, action_dim: int, cfg: Td3Cfg, device: str):
    self.cfg = cfg
    self.actor = Actor(obs_dim, action_dim, cfg.hidden_dims).to(device)
    self.critic = Critic(obs_dim, action_dim, cfg.hidden_dims).to(device)
    self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
    self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
    self.actor_optimizer = torch.optim.Adam(
      self.actor.parameters(), lr=cfg.learning_rate
    )
    self.critic_optimizer = torch.optim.Adam(
      self.critic.parameters(), lr=cfg.learning_rate
    )
    self.updates = 0

  @torch.no_grad()
  def act(self, obs: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
    action = self.actor(obs)
    if noise_std > 0.0:
      action = action + noise_std * torch.randn_like(action)
    return action.clamp(-1.0, 1.0)

  def update(self, buffer: ReplayBuffer) -> dict[str, float]:
    cfg = self.cfg
    obs, action, reward, next_obs, bootstrap = buffer.sample(cfg.batch_size)
    with torch.no_grad():
      noise = (torch.randn_like(action) * cfg.policy_noise).clamp(
        -cfg.noise_clip, cfg.noise_clip
      )
      next_action = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)
      next_q = torch.minimum(*self.critic_target(next_obs, next_action))
      target = reward + bootstrap * next_q

    q1, q2 = self.critic(obs, action)
    critic_loss = functional.mse_loss(q1, target) + functional.mse_loss(q2, target)
    self.critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    self.critic_optimizer.step()
    info = {"critic_loss": critic_loss.item(), "q": q1.mean().item()}

    self.updates += 1
    if self.updates % cfg.policy_delay == 0:
      actor_loss = -self.critic.q1(obs, self.actor(obs)).mean()
      self.actor_optimizer.zero_grad(set_to_none=True)
      actor_loss.backward()
      self.actor_optimizer.step()
      info["actor_loss"] = actor_loss.item()
      with torch.no_grad():
        for net, target_net in (
          (self.actor, self.actor_target),
          (self.critic, self.critic_target),
        ):
          for param, target_param in zip(
            net.parameters(), target_net.parameters(), strict=True
          ):
            target_param.lerp_(param, cfg.tau)
    return info

  def state_dict(self) -> dict[str, object]:
    return {
      "actor": self.actor.state_dict(),
      "critic": self.critic.state_dict(),
      "actor_target": self.actor_target.state_dict(),
      "critic_target": self.critic_target.state_dict(),
      "actor_optimizer": self.actor_optimizer.state_dict(),
      "critic_optimizer": self.critic_optimizer.state_dict(),
      "updates": self.updates,
    }


class Collector:
  """Steps the environments with a held action and resets those that finish.

  One decision lasts ``action_repeat`` environment steps. The robot's velocity
  smoother lets a single 20 Hz step change the command so little that the critic
  cannot tell actions apart; a held action has a visible effect.

  The environment must have ``auto_reset=False``, so that the observation at the end
  of an episode is that episode's last one.
  """

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    outcomes: tuple[str, ...],
    action_repeat: int = 1,
    discount: float = 1.0,
    group: str = "actor",
  ):
    assert not env.cfg.auto_reset
    self.env = env
    self.outcomes = outcomes
    self.action_repeat = action_repeat
    self.discount = discount
    self.group = group
    self.obs: torch.Tensor = self._group(env.reset()[0])
    """Observation for the next decision."""
    self._return = torch.zeros(env.num_envs, device=env.device)
    self._episodes: list[tuple[torch.Tensor, ...]] = []

  def step(
    self, action: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns what the transition from ``obs`` needs besides ``action``.

    The observation it led to, the discounted reward along the way and the factor on
    the value of that observation. A transition stops where its episode ends; the
    steps left over already belong to the next episode and are not part of it.
    """
    env = self.env
    reward = torch.zeros(env.num_envs, device=env.device)
    factor = torch.ones_like(reward)
    running = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    ended = torch.zeros_like(running)
    next_obs = self.obs
    for _ in range(self.action_repeat):
      obs, step_reward, terminated, timed_out, _ = env.step(action)
      obs = self._group(obs)
      reward += running * factor * step_reward
      factor = torch.where(running, factor * self.discount, factor)
      next_obs = torch.where(running[:, None], obs, next_obs)
      ended |= running & terminated
      self._return += step_reward
      done = terminated | timed_out
      if done.any():
        done_ids = done.nonzero().flatten()
        # The first term that fired names the outcome.
        fired = torch.stack(
          [env.termination_manager.get_term(n)[done_ids] for n in self.outcomes], dim=1
        )
        self._episodes.append(
          (
            done_ids,
            fired.long().argmax(dim=1),
            env.episode_length_buf[done_ids].clone(),
            self._return[done_ids].clone(),
          )
        )
        self._return[done_ids] = 0.0
        obs = self._group(env.reset(env_ids=done_ids)[0])
        running &= ~done
    self.obs = obs
    return next_obs, reward, torch.where(ended, 0.0, factor)

  def _group(self, obs: object) -> torch.Tensor:
    # The environment reuses its buffers, so keep a copy.
    return cast("dict[str, torch.Tensor]", obs)[self.group].clone()

  def pop_episodes(self) -> tuple[torch.Tensor, ...]:
    """The episodes that finished since the last call.

    Environment index, outcome index, length in steps and return of each.
    """
    if not self._episodes:
      empty = torch.zeros(0, device=self.env.device)
      return empty.long(), empty.long(), empty.long(), empty
    episodes = tuple(torch.cat(x) for x in zip(*self._episodes, strict=True))
    self._episodes.clear()
    return episodes
