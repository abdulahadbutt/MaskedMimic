# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""ONNX export for MaskedMimic transformer policies.

Exports a ProtoMotions MaskedMimic transformer policy (e.g. transformer_bm.py)
to a unified ONNX model **without** running a simulator.

The exported model uses the inference path (prior + trunk) only — the VAE
encoder is training-only and is not included.  A ``vae_noise`` tensor must be
supplied as an ONNX input at each step to enable stochastic sampling from the
prior's latent distribution.

Typical ONNX inputs after exporting a transformer_bm checkpoint::

    current_dof_pos              [1, num_dofs]
    current_dof_vel              [1, num_dofs]
    current_anchor_rot           [1, 4]          # IMU quaternion (xyzw)
    current_root_local_ang_vel   [1, 3]          # gyroscope in anchor frame
    current_rigid_body_pos       [1, num_bodies, 3]   # FK result
    current_rigid_body_rot       [1, num_bodies, 4]   # FK result (xyzw)
    masked_mimic_ref_pos         [1, steps, num_bodies, 3]
    masked_mimic_ref_rot         [1, steps, num_bodies, 4]
    masked_mimic_target_bodies_masks  [1, steps * n_cond_bodies * 2]
    masked_mimic_time_offsets    [1, steps]
    masked_mimic_target_poses_masks  [1, steps]
    historical_dof_pos           [1, hist, num_dofs]
    historical_dof_vel           [1, hist, num_dofs]
    historical_root_local_ang_vel [1, hist, 3]
    historical_root_rot          [1, hist, 4]
    historical_anchor_rot        [1, hist, 4]
    historical_actions           [1, hist, num_dofs]
    vae_noise                    [1, vae_latent_dim]

Usage
-----
::

    python deployment/export_masked_mimic_onnx.py \\
        --checkpoint exps/my_exp/last.ckpt \\
        --output     exps/my_exp/compiled_models/

Outputs
-------
``<output>/unified_pipeline.onnx``
    The exported ONNX model.

``<output>/unified_pipeline.yaml``
    Deployment contract with input/output shape metadata.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# ---------------------------------------------------------------------------
# Mock context helpers for ONNX tracing
# ---------------------------------------------------------------------------


class _MockCurrent:
    """Current robot state (from IMU + joint encoders + FK)."""

    def __init__(self, num_envs: int, num_dofs: int, num_bodies: int):
        import torch
        import torch.nn.functional as F

        # Reduced-coords obs inputs
        self.dof_pos = torch.randn(num_envs, num_dofs)
        self.dof_vel = torch.randn(num_envs, num_dofs)
        self.anchor_rot = F.normalize(torch.randn(num_envs, 4), dim=-1)
        self.anchor_pos = torch.randn(num_envs, 3)
        self.root_local_ang_vel = torch.randn(num_envs, 3)
        # Full-body FK results (for masked_mimic_target_poses computation)
        self.rigid_body_pos = torch.randn(num_envs, num_bodies, 3)
        self.rigid_body_rot = F.normalize(
            torch.randn(num_envs, num_bodies, 4), dim=-1
        )


class _MockMaskedMimic:
    """Sparse conditioning context (from motion library + masking policy)."""

    def __init__(
        self,
        num_envs: int,
        num_masked_future_steps: int,
        num_bodies: int,
        num_conditionable_bodies: int,
    ):
        import torch
        import torch.nn.functional as F

        # Reference body poses at sparse future times
        self.ref_pos = torch.randn(num_envs, num_masked_future_steps, num_bodies, 3)
        self.ref_rot = F.normalize(
            torch.randn(num_envs, num_masked_future_steps, num_bodies, 4), dim=-1
        )
        # Which bodies are conditioned: [envs, steps * n_cond_bodies * 2]
        mask_size = num_masked_future_steps * num_conditionable_bodies * 2
        self.target_bodies_masks = torch.ones(num_envs, mask_size, dtype=torch.bool)
        # Which future timesteps are visible: [envs, steps]
        self.target_poses_masks = torch.ones(
            num_envs, num_masked_future_steps, dtype=torch.bool
        )
        # Time offsets from current step: [envs, steps]
        self.time_offsets = torch.rand(num_envs, num_masked_future_steps)


class _MockHistorical:
    """Historical state buffer (maintained by deployment runtime)."""

    def __init__(self, num_envs: int, history_steps: int, num_dofs: int):
        import torch
        import torch.nn.functional as F

        # Reduced-coords history (for historical_pose_obs)
        self.dof_pos = torch.randn(num_envs, history_steps, num_dofs)
        self.dof_vel = torch.randn(num_envs, history_steps, num_dofs)
        self.root_local_ang_vel = torch.randn(num_envs, history_steps, 3)
        self.root_rot = F.normalize(
            torch.randn(num_envs, history_steps, 4), dim=-1
        )
        self.anchor_rot = F.normalize(
            torch.randn(num_envs, history_steps, 4), dim=-1
        )
        # Action history (for previous_actions obs; full buffer, sliced internally)
        self.actions = torch.randn(num_envs, history_steps, num_dofs)


class MockContext:
    """Minimal stand-in for EnvContext used only during ONNX export tracing."""

    def __init__(
        self,
        num_envs: int,
        num_dofs: int,
        num_bodies: int,
        num_conditionable_bodies: int,
        num_masked_future_steps: int,
        history_steps: int,
        control_dt: float,
    ):
        self.current = _MockCurrent(num_envs, num_dofs, num_bodies)
        self.masked_mimic = _MockMaskedMimic(
            num_envs, num_masked_future_steps, num_bodies, num_conditionable_bodies
        )
        self.historical = _MockHistorical(num_envs, history_steps, num_dofs)
        # dt is a scalar constant baked into ONNX (not an input tensor)
        self.dt = control_dt


# ---------------------------------------------------------------------------
# Policy wrapper
# ---------------------------------------------------------------------------


class MaskedMimicInferenceWrapper(torch.nn.Module):
    """Wraps MaskedMimicModel.forward_inference as a plain nn.Module.

    Takes a TensorDict with prior+trunk observations and vae_noise.
    Returns a TensorDict containing "action".
    """

    def __init__(self, model):
        import torch.nn as nn
        super().__init__()
        self.model = model

    def forward(self, tensordict):
        return self.model.forward_inference(tensordict)


# ---------------------------------------------------------------------------
# Main export logic
# ---------------------------------------------------------------------------


def export_masked_mimic(
    checkpoint: str,
    output_dir: str,
    validate: bool = True,
) -> Path:
    """Export a MaskedMimic transformer policy to a unified ONNX model.

    Parameters
    ----------
    checkpoint:
        Path to ``last.ckpt`` (or any ``*.ckpt``).
    output_dir:
        Directory where ONNX + YAML files will be written.
    validate:
        If True, run onnxruntime validation after export.

    Returns
    -------
    Path to the exported ``.onnx`` file.
    """
    import torch
    import torch.nn.functional as F
    from tensordict import TensorDict

    from protomotions.utils.export_utils import (
        ObservationExportModule,
        ActionExportModule,
        UnifiedPipelineModule,
        _generate_yaml_content,
    )
    from protomotions.utils.hydra_replacement import get_class

    checkpoint_path = Path(checkpoint)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load resolved inference configs (no simulator import required)
    # ------------------------------------------------------------------
    resolved_path = checkpoint_path.parent / "resolved_configs_inference.pt"
    if not resolved_path.exists():
        log.warning(
            "resolved_configs_inference.pt not found, falling back to "
            "resolved_configs.pt.  Domain randomization may still be active!"
        )
        resolved_path = checkpoint_path.parent / "resolved_configs.pt"
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Could not find resolved_configs*.pt in {checkpoint_path.parent}"
        )

    log.info(f"Loading configs from {resolved_path}")
    resolved = torch.load(resolved_path, map_location="cpu", weights_only=False)

    robot_config = resolved["robot"]
    env_config = resolved["env"]
    agent_config = resolved["agent"]
    simulator_config = resolved.get("simulator")

    # ------------------------------------------------------------------
    # 2. Extract dimensions
    # ------------------------------------------------------------------
    num_dofs = robot_config.kinematic_info.num_dofs
    num_bodies = len(robot_config.kinematic_info.body_names)
    body_names = list(robot_config.kinematic_info.body_names)
    joint_names = list(robot_config.kinematic_info.dof_names)
    anchor_body_name = robot_config.anchor_body_name

    trackable = robot_config.trackable_bodies_subset
    num_conditionable_bodies = (
        len(trackable) if isinstance(trackable, (list, tuple)) else num_bodies
    )

    # Get the MaskedMimic control config (key may be "masked_mimic" or "mimic")
    ctrl_cfg = env_config.control_components.get(
        "masked_mimic"
    ) or env_config.control_components.get("mimic")
    if ctrl_cfg is None:
        raise ValueError(
            "env_config.control_components must contain 'masked_mimic' or 'mimic'"
        )
    num_masked_future_steps = getattr(
        ctrl_cfg, "num_masked_future_steps", getattr(ctrl_cfg, "future_steps", 5)
    )
    if isinstance(num_masked_future_steps, int):
        pass
    else:
        num_masked_future_steps = len(num_masked_future_steps)

    history_steps = getattr(env_config, "num_state_history_steps", 3)

    # ------------------------------------------------------------------
    # 3. Resolve control timing (use MuJoCo parameters for G1 deployment)
    # ------------------------------------------------------------------
    control_dt = 0.02
    physics_dt = 0.001
    decimation = 20
    pd_target_max_accel = None
    if simulator_config is not None:
        try:
            from protomotions.simulator.factory import update_simulator_config_for_test
            mj_sim_cfg = update_simulator_config_for_test(
                current_simulator_config=simulator_config,
                new_simulator="mujoco",
                robot_config=robot_config,
            )
            physics_dt = 1.0 / mj_sim_cfg.sim.fps
            decimation = mj_sim_cfg.sim.decimation
            control_dt = physics_dt * decimation
        except Exception as e:
            log.warning(f"Could not apply sim2sim conversion: {e}")
            sim_cfg = getattr(simulator_config, "sim", None)
            if sim_cfg is not None:
                _fps = getattr(sim_cfg, "fps", None)
                _dec = getattr(sim_cfg, "decimation", None)
                if _fps and _dec:
                    physics_dt = 1.0 / _fps
                    decimation = _dec
                    control_dt = physics_dt * decimation
        _accel = getattr(simulator_config, "pd_target_max_accel", None)
        if _accel is not None:
            pd_target_max_accel = float(_accel)

    log.info(
        f"Robot: {num_dofs} DOFs, {num_bodies} bodies, "
        f"anchor={anchor_body_name}, conditionable_bodies={num_conditionable_bodies}"
    )
    log.info(
        f"MaskedMimic: {num_masked_future_steps} future steps, "
        f"{history_steps} history steps"
    )
    log.info(
        f"Timing: control_dt={control_dt}s  physics_dt={physics_dt}s  "
        f"decimation={decimation}"
    )

    # ------------------------------------------------------------------
    # 4. Instantiate the MaskedMimicModel and get its inference in_keys
    # ------------------------------------------------------------------
    ModelClass = get_class(agent_config.model._target_)
    masked_mimic_model = ModelClass(config=agent_config.model)
    masked_mimic_model.eval()

    # Inference in_keys = prior.in_keys + trunk.in_keys (minus vae_latent) + vae_noise
    all_inference_keys = set(masked_mimic_model.get_inference_in_keys())
    passthrough_keys = [k for k in all_inference_keys if k == "vae_noise"]
    # obs_keys are those that exist in env_config.observation_components
    obs_in_model_keys = all_inference_keys - set(passthrough_keys)
    log.info(f"Inference obs keys: {sorted(obs_in_model_keys)}")
    log.info(f"Passthrough keys:   {passthrough_keys}")

    # ------------------------------------------------------------------
    # 5. Filter env_config obs to only those needed for inference
    # ------------------------------------------------------------------
    actor_obs_configs = {
        k: v
        for k, v in env_config.observation_components.items()
        if k in obs_in_model_keys
    }
    missing = obs_in_model_keys - set(actor_obs_configs.keys())
    if missing:
        raise ValueError(
            f"Model needs obs keys not in env_config.observation_components: {missing}"
        )

    log.info(f"Observation components for export: {sorted(actor_obs_configs.keys())}")

    # ------------------------------------------------------------------
    # 6. Build MockContext and ObservationExportModule
    # ------------------------------------------------------------------
    mock = MockContext(
        num_envs=1,
        num_dofs=num_dofs,
        num_bodies=num_bodies,
        num_conditionable_bodies=num_conditionable_bodies,
        num_masked_future_steps=num_masked_future_steps,
        history_steps=history_steps,
        control_dt=control_dt,
    )

    obs_module = ObservationExportModule(actor_obs_configs, mock, device="cpu")
    obs_module.eval()

    obs_input_keys = obs_module.get_input_keys()
    obs_output_keys = obs_module.get_output_keys()
    log.info(f"  Context input keys:  {obs_input_keys}")
    log.info(f"  Observation outputs: {obs_output_keys}")

    # ------------------------------------------------------------------
    # 7. Materialise LazyLinear layers via a dummy forward pass
    # ------------------------------------------------------------------
    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    def _resolve(path: str, obj):
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    mock_obs_inputs = [_resolve(k, mock) for k in obs_input_keys]
    mock_vae_noise = torch.randn(1, agent_config.model.vae.vae_latent_dim)

    with torch.no_grad():
        mock_obs_out = obs_module(*mock_obs_inputs)
        obs_dict = {k: v for k, v in zip(obs_output_keys, mock_obs_out)}
        obs_dict["vae_noise"] = mock_vae_noise
        mock_td = TensorDict(obs_dict, batch_size=[1])
        masked_mimic_model(mock_td)  # materialise LazyLinear (full forward)

    log.info(
        "LazyLinear materialised with obs: "
        + ", ".join(f"{k}={v.shape[-1] if v.dim() > 1 else v.shape}" for k, v in obs_dict.items() if k != "vae_noise")
    )

    # Load prior + trunk weights (skip encoder — not used at inference)
    model_state = {
        k: v
        for k, v in ckpt["model"].items()
        if k.startswith("_prior.") or k.startswith("_trunk.")
    }
    masked_mimic_model.load_state_dict(model_state, strict=False)
    masked_mimic_model.eval()

    log.info(
        f"Prior in_keys:  {masked_mimic_model._prior.in_keys}\n"
        f"Trunk in_keys:  {masked_mimic_model._trunk.in_keys}"
    )

    # ------------------------------------------------------------------
    # 8. Build ActionExportModule
    # ------------------------------------------------------------------
    action_module = ActionExportModule(env_config.action_config, device="cpu")
    action_module.eval()

    # ------------------------------------------------------------------
    # 9. Compose UnifiedPipelineModule
    # ------------------------------------------------------------------
    policy_module = MaskedMimicInferenceWrapper(masked_mimic_model)
    policy_module.eval()

    all_policy_in_keys = list(obs_output_keys) + passthrough_keys

    unified = UnifiedPipelineModule(
        observation_module=obs_module,
        policy_module=policy_module,
        action_module=action_module,
        policy_in_keys=all_policy_in_keys,
        policy_action_key="action",
        passthrough_keys=passthrough_keys,
    )
    unified.cpu().eval()

    # ------------------------------------------------------------------
    # 10. Collect sample inputs and verify forward pass
    # ------------------------------------------------------------------
    sample_inputs = mock_obs_inputs + [mock_vae_noise]
    input_shapes = {
        **{k: list(v.shape) for k, v in zip(obs_input_keys, mock_obs_inputs)},
        **{k: list(mock_vae_noise.shape) for k in passthrough_keys},
    }

    with torch.no_grad():
        actions, pd_targets, stiffness_t, damping_t = unified(*sample_inputs)

    log.info(
        f"Forward pass OK: actions={list(actions.shape)}, "
        f"pd_targets={list(pd_targets.shape)}"
    )

    # ------------------------------------------------------------------
    # 11. Export to ONNX
    # ------------------------------------------------------------------
    def _sanitize(name: str) -> str:
        return name.replace(".", "_").replace("[", "_").replace("]", "_")

    all_input_keys = obs_input_keys + passthrough_keys
    onnx_input_names = [_sanitize(k) for k in all_input_keys]
    onnx_output_names = [
        "actions", "joint_pos_targets", "stiffness_targets", "damping_targets"
    ]

    onnx_path = output_path / "unified_pipeline.onnx"
    log.info(f"Exporting ONNX to {onnx_path} ...")
    torch.onnx.export(
        unified,
        tuple(sample_inputs),
        str(onnx_path),
        input_names=onnx_input_names,
        output_names=onnx_output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={
            **{name: {0: "batch_size"} for name in onnx_input_names},
            **{name: {0: "batch_size"} for name in onnx_output_names},
        },
        dynamo=False,
    )
    log.info(f"ONNX exported -> {onnx_path}")

    # ------------------------------------------------------------------
    # 12. Read back actual ONNX names (ONNX may rename inputs)
    # ------------------------------------------------------------------
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    actual_in_names = [inp.name for inp in session.get_inputs()]
    actual_out_names = [out.name for out in session.get_outputs()]

    sanitized_to_key = {_sanitize(k): k for k in all_input_keys}
    onnx_name_to_key: dict[str, str] = {}
    for onnx_name in actual_in_names:
        base = onnx_name
        for suffix in (".1", ".2", ".3", "_1", "_2", "_3"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        if base in sanitized_to_key:
            onnx_name_to_key[onnx_name] = sanitized_to_key[base]
        elif onnx_name in sanitized_to_key:
            onnx_name_to_key[onnx_name] = sanitized_to_key[onnx_name]
        else:
            log.warning(f"Cannot map ONNX input '{onnx_name}' to a semantic key")

    # ------------------------------------------------------------------
    # 13. Validate with onnxruntime
    # ------------------------------------------------------------------
    if validate:
        import numpy as np

        log.info("Validating with onnxruntime ...")
        key_to_tensor = {k: t for k, t in zip(all_input_keys, sample_inputs)}
        ort_inputs = {
            name: key_to_tensor[onnx_name_to_key[name]].detach().numpy()
            for name in actual_in_names
            if name in onnx_name_to_key
        }
        ort_outputs = session.run(actual_out_names, ort_inputs)

        pytorch_outputs = [
            actions.detach().numpy(),
            pd_targets.detach().numpy(),
            stiffness_t.detach().numpy(),
            damping_t.detach().numpy(),
        ]
        for i, (name, pt_out) in enumerate(zip(onnx_output_names, pytorch_outputs)):
            diff = np.abs(ort_outputs[i] - pt_out).max()
            status = "OK" if diff < 1e-4 else "WARN"
            log.info(f"  {status}  {name}: max_diff = {diff:.2e}")
        log.info("Validation complete")

    # ------------------------------------------------------------------
    # 14. Build and write YAML deployment contract
    # ------------------------------------------------------------------
    stiffness_vals = [
        float(robot_config.control.control_info[j].stiffness) for j in joint_names
    ]
    damping_vals = [
        float(robot_config.control.control_info[j].damping) for j in joint_names
    ]
    effort_limits = None
    try:
        effort_limits = [
            float(robot_config.control.control_info[j].effort) for j in joint_names
        ]
    except (AttributeError, KeyError):
        pass

    output_shapes = {
        name: list(t.shape)
        for name, t in zip(
            onnx_output_names, [actions, pd_targets, stiffness_t, damping_t]
        )
    }

    yaml_content = _generate_yaml_content(
        input_shapes={k: list(v.shape) for k, v in zip(all_input_keys, sample_inputs)},
        output_shapes=output_shapes,
        onnx_in_names=actual_in_names,
        onnx_out_names=actual_out_names,
        joint_names=joint_names,
        body_names=body_names,
        stiffness=stiffness_vals,
        damping=damping_vals,
        anchor_body=anchor_body_name,
        dt=control_dt,
    )

    control_type = getattr(
        getattr(env_config, "action_config", None), "_target_", "BUILT_IN_PD"
    ).rsplit(".", 1)[-1]

    # Full deployment contract fields, matching export_bm_tracker_onnx.py's schema
    # so that a MuJoCo/real-robot runtime driver can bootstrap from the YAML alone
    # (mjcf path, body indices, physics timing, and the ONNX-name -> semantic-key map).
    yaml_content["_runtime"] = {
        "onnx_in_names": actual_in_names,
        "onnx_out_names": actual_out_names,
        "onnx_name_to_in_key": onnx_name_to_key,
        "passthrough_keys": passthrough_keys,
        "obs_context_keys": sorted(obs_in_model_keys),
    }
    yaml_content["robot"] = {
        "mjcf_path": robot_config.asset.asset_file_name,
        "num_bodies": num_bodies,
        "num_dofs": num_dofs,
        "anchor_body_name": anchor_body_name,
        "anchor_body_index": robot_config.anchor_body_index,
        "root_body_name": body_names[0],
        "root_body_index": 0,
        "body_names": body_names,
        "joint_names": joint_names,
    }
    yaml_content["control"] = {
        "stiffness": stiffness_vals,
        "damping": damping_vals,
        "effort_limits": effort_limits,
        "pd_target_max_accel": pd_target_max_accel,
        "action_ema_alpha": 1.0,
    }
    yaml_content["timing"] = {
        "control_dt": control_dt,
        "physics_dt": physics_dt,
        "decimation": decimation,
    }
    yaml_content["metadata"] = {
        "checkpoint": str(checkpoint_path.resolve()),
        "control_type": control_type,
    }

    # Annotate with masked-mimic specific metadata
    yaml_content["masked_mimic"] = {
        "num_future_steps": num_masked_future_steps,
        "num_history_steps": history_steps,
        "num_conditionable_bodies": num_conditionable_bodies,
        "conditionable_body_names": list(
            robot_config.trackable_bodies_subset
            if isinstance(robot_config.trackable_bodies_subset, (list, tuple))
            else body_names
        ),
        "vae_latent_dim": agent_config.model.vae.vae_latent_dim,
    }

    import yaml

    yaml_path = onnx_path.with_suffix(".yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, sort_keys=False)
    log.info(f"YAML sidecar written -> {yaml_path}")

    return onnx_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args():
    p = argparse.ArgumentParser(
        description="Export a MaskedMimic transformer policy to ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint file (e.g. exps/my_exp/last.ckpt)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output directory (default: <checkpoint_dir>/compiled_models/)",
    )
    p.add_argument(
        "--no-validate",
        action="store_true",
        default=False,
        help="Skip onnxruntime validation after export",
    )
    return p.parse_args()


if __name__ == "__main__":
    import torch  # ensure torch is available at module scope for the wrapper class

    args = _parse_args()

    out = args.output
    if out is None:
        out = str(Path(args.checkpoint).parent / "compiled_models")

    onnx_file = export_masked_mimic(
        checkpoint=args.checkpoint,
        output_dir=out,
        validate=not args.no_validate,
    )
    log.info(f"\nDone!  Model exported to: {onnx_file}")
    log.info(f"YAML sidecar: {onnx_file.with_suffix('.yaml')}")
