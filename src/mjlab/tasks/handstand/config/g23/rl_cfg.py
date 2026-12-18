"""RL configuration for the SyncAI G23 two-leg stand tasks."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def syncai_g23_handstand_ppo_runner_cfg(
  experiment_name: str = "g23_handstand",
) -> RslRlOnPolicyRunnerCfg:
  """PPO settings of the reference (LeggedRobotCfgPPO), with mjlab's normalizer."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    # Wide enough for the stand pose at action scale 0.25 (see env_cfgs).
    clip_actions=10.0,
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=20_000,
  )
