"""Export a G7P route-tracking checkpoint for the robot's ROS 2 policy node.

  uv run python scripts/export_g7p_route_policy.py \
    --checkpoint logs/rsl_rl/g7p_route_obstacles/<run>/model_<iteration>.pt

Three files are written to ``--out`` (default: ``policy_export/<experiment>_<iter>``):

  policy.onnx  "obs" [N, obs_dim] -> "actions" [N, 3], observation normalizer inside.
  policy.npz   The same numbers as arrays (mean, std, eps, w0, b0, ...), for running
               the policy with numpy alone.
  policy.json  What the node must know: observation layout, action scale, limits.

Only the actor is rebuilt, from the checkpoint and the ``params`` directory of its run.
The settings therefore are those the checkpoint was trained with, even if the task
configuration in the source tree has changed since.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml
from rsl_rl.modules import EmpiricalNormalization

REPO_ROOT = Path(__file__).resolve().parents[1]
OPSET_VERSION = 17
# The checkpoint does not store it, so take the value the normalizer was built with.
NORMALIZER_EPS: float = (
  inspect.signature(EmpiricalNormalization.__init__).parameters["eps"].default
)


class Actor(torch.nn.Module):
  """Observation normalizer and MLP that give the mean action of the policy."""

  def __init__(self, state: dict[str, torch.Tensor]) -> None:
    super().__init__()
    self.mean: torch.Tensor
    self.std: torch.Tensor
    self.register_buffer("mean", state["obs_normalizer._mean"].clone())
    self.register_buffer("std", state["obs_normalizer._std"].clone())
    indices = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.")})
    self.layers: list[torch.nn.Linear] = []
    for i in indices:
      weight, bias = state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]
      linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
      linear.load_state_dict({"weight": weight, "bias": bias})
      self.layers.append(linear)
    self.linears = torch.nn.ModuleList(self.layers)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    x = (obs - self.mean) / (self.std + NORMALIZER_EPS)
    for linear in self.layers[:-1]:
      x = torch.nn.functional.elu(linear(x))
    return self.layers[-1](x)


class _ParamsLoader(yaml.SafeLoader):
  """Reads tuples as lists and replaces other python objects by None."""


_ParamsLoader.add_multi_constructor(
  "tag:yaml.org,2002:python/tuple",
  lambda loader, _suffix, node: loader.construct_sequence(node),
)
_ParamsLoader.add_multi_constructor(
  "tag:yaml.org,2002:python/", lambda _loader, _suffix, _node: None
)


def load_params(path: Path) -> dict[str, Any]:
  return yaml.load(path.read_text(), Loader=_ParamsLoader)


def build_metadata(
  env: dict[str, Any], checkpoint: Path, iteration: int, actor: Actor
) -> dict[str, Any]:
  twist = env["actions"]["twist"]
  obstacles = env["commands"].get("obstacles")
  terms = env["observations"]["actor"]["terms"]
  return {
    "source_checkpoint": str(checkpoint),
    "iteration": iteration,
    "obs_dim": actor.mean.shape[1],
    "action_dim": actor.layers[-1].out_features,
    "observation_terms": list(terms),
    "control_dt": float(env["decimation"]) * float(env["sim"]["mujoco"]["timestep"]),
    "route_spacing": float(env["commands"]["route"]["spacing"]),
    "preview_distances": list(terms["route_preview"]["params"]["distances"]),
    "action_scale": list(twist["scale"]),
    "min_velocity": list(twist["min_velocity"]),
    "max_velocity": list(twist["max_velocity"]),
    "trained_max_accel": list(twist["max_accel"]),
    # A single number in runs from before the per-axis limits.
    "trained_max_decel": twist["max_decel"],
    "min_nominal_speed": twist.get("min_nominal_speed", 0.0),
    "scan_sectors": int(obstacles["num_sectors"]) if obstacles else 0,
    "scan_range": float(obstacles["scan_range"]) if obstacles else 0.0,
    "footprint": list(obstacles["footprint"]) if obstacles else None,
  }


def numpy_policy(arrays: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
  """Run the policy from the arrays of ``policy.npz``."""
  x = (obs - arrays["mean"]) / (arrays["std"] + arrays["eps"])
  count = sum(key.startswith("w") for key in arrays)
  for n in range(count):
    x = x @ arrays[f"w{n}"].T + arrays[f"b{n}"]
    if n < count - 1:
      x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
  return x


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, help="Output directory.")
  parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
  args = parser.parse_args()

  checkpoint_path: Path = args.checkpoint.resolve()
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  params = checkpoint_path.parent / "params"
  env = load_params(params / "env.yaml")
  agent = load_params(params / "agent.yaml")
  actor_cfg = agent["actor"]
  if actor_cfg["activation"] != "elu" or not actor_cfg["obs_normalization"]:
    raise SystemExit("Only ELU actors with observation normalization are supported.")
  if "twist" not in env["actions"]:
    raise SystemExit("Not a G7P route-tracking run: it has no 'twist' action.")

  iteration = int(checkpoint["iter"])
  out: Path = args.out or (
    REPO_ROOT / "policy_export" / f"{agent['experiment_name']}_{iteration}"
  )
  names = ("policy.onnx", "policy.npz", "policy.json")
  existing = [name for name in names if (out / name).exists()]
  if existing and not args.force:
    raise SystemExit(f"{out} already holds {existing}; pass --force to overwrite.")
  out.mkdir(parents=True, exist_ok=True)

  actor = Actor(checkpoint["actor_state_dict"]).eval()
  hidden = [linear.out_features for linear in actor.layers[:-1]]
  if hidden != list(actor_cfg["hidden_dims"]):
    raise SystemExit(f"Checkpoint layers {hidden} do not match agent.yaml.")
  obs_dim = actor.mean.shape[1]

  torch.onnx.export(
    actor,
    (torch.zeros(1, obs_dim),),
    str(out / "policy.onnx"),
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    opset_version=OPSET_VERSION,
    dynamo=False,
  )

  arrays: dict[str, np.ndarray] = {
    "mean": actor.mean.numpy(),
    "std": actor.std.numpy(),
    "eps": np.asarray(NORMALIZER_EPS, dtype=np.float32),
  }
  for n, linear in enumerate(actor.layers):
    arrays[f"w{n}"] = linear.weight.detach().numpy()
    arrays[f"b{n}"] = linear.bias.detach().numpy()
  np.savez(out / "policy.npz", **arrays)  # type: ignore[arg-type]

  metadata = build_metadata(env, checkpoint_path, iteration, actor)
  (out / "policy.json").write_text(json.dumps(metadata, indent=2) + "\n")

  # The written files must reproduce the checkpoint.
  obs = torch.randn(256, obs_dim) * 2.0
  with torch.no_grad():
    expected = actor(obs).numpy()
  session = ort.InferenceSession(
    str(out / "policy.onnx"), providers=["CPUExecutionProvider"]
  )
  onnx_error = np.abs(session.run(["actions"], {"obs": obs.numpy()})[0] - expected)
  with np.load(out / "policy.npz") as saved:
    numpy_error = np.abs(numpy_policy(dict(saved), obs.numpy()) - expected)
  print(f"iteration {iteration}: obs {obs_dim} -> actions {metadata['action_dim']}")
  print(f"observation terms: {metadata['observation_terms']}")
  print(f"max abs difference to torch: onnx {onnx_error.max():.2e}", end="")
  print(f", numpy {numpy_error.max():.2e}")
  if max(onnx_error.max(), numpy_error.max()) > 1.0e-4:
    raise SystemExit("The exported files do not reproduce the checkpoint.")
  print(f"written: {out}")


if __name__ == "__main__":
  main()
