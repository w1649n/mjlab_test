"""RL configuration for the SyncAI G23 backflip task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def syncai_g23_backflip_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO settings of the reference Go2 backflip training.

  Asymmetric actor-critic without observation normalization: the observations are
  scaled in the environment. The action noise stays within [0.35, 1.5], so the
  policy keeps exploring while the safety curriculum tightens.
  """
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
        "std_range": (0.35, 1.50),
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    seed=1,
    experiment_name="g23_backflip",
    clip_actions=8.0,
    save_interval=100,
    num_steps_per_env=24,
    # 1000 iterations to discover the flip, 3000 while the safety curriculum
    # ramps up, 1000 under the full safety envelope.
    max_iterations=5_000,
  )
