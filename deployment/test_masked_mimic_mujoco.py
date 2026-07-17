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
"""Standalone MuJoCo inference test for MaskedMimic ONNX policies.

This is the MaskedMimic counterpart of ``test_tracker_mujoco.py`` -- a
reference implementation showing how to drive a MaskedMimic ``unified_pipeline.onnx``
(exported by ``export_masked_mimic_onnx.py``) using only raw MuJoCo state and
onnxruntime, with near-zero dependency on the ProtoMotions training framework.

MaskedMimic differs from the plain tracker in three ways that this driver has
to handle:

1. **Sparse conditioning, not dense future tracking.**  The tracker feeds a
   handful of *fixed* future reference frames every step.  MaskedMimic instead
   feeds a *masked* sparse set of target poses -- for each of
   ``num_future_steps`` slots, a per-body visibility mask says which bodies
   (translation / rotation) are actually specified.  This driver defaults to
   marking **every** conditionable body visible at every slot, which makes the
   policy behave like a full-body tracker -- the simplest way to sanity-check
   an exported checkpoint.  Pass ``--condition-bodies`` to restrict
   conditioning to a subset (e.g. just the hands/head, as in a VR/teleop
   setup) and see the policy free-run the rest of the body.
2. **A deeper history buffer** (``historical_*``, typically 32 steps for the
   G1 configs) instead of the tracker's single previous action.
3. **A VAE ``vae_noise`` input.**  Deployment always uses the *prior* branch
   (see ``MaskedMimicModel.forward_inference``); the encoder is training-only
   and not part of the export.  ``vae_noise`` still has to be supplied at
   every step to reparameterize the prior's latent distribution.

ONNX inputs (names depend on the exact experiment config; this script reads
the mapping from the YAML sidecar's ``_runtime.onnx_name_to_in_key`` rather
than hard-coding it)
--------------------------------------------------------------------------
======================================  ==============================  ==========================================
Name                                    Shape                           Source
======================================  ==============================  ==========================================
``current_dof_pos``                     ``[1, num_dofs]``               ``data.qpos[7:]``
``current_dof_vel``                     ``[1, num_dofs]``               ``data.qvel[6:]``
``current_anchor_rot``                  ``[1, 4]``                      anchor body quat (from YAML metadata)
``current_root_local_ang_vel``          ``[1, 3]``                      ``data.qvel[3:6]`` (already local frame)
``current_rigid_body_pos``              ``[1, num_bodies, 3]``          FK body positions (``data.xpos``)
``current_rigid_body_rot``              ``[1, num_bodies, 4]``          FK body rotations (``data.xquat``)
``masked_mimic_ref_pos``                ``[1, steps, num_bodies, 3]``   ``MotionPlayer`` future frames, realigned
``masked_mimic_ref_rot``                ``[1, steps, num_bodies, 4]``   ``MotionPlayer`` future frames, realigned
``masked_mimic_target_bodies_masks``    ``[1, steps * n_cond * 2]``     conditioning policy (see ``--condition-bodies``)
``masked_mimic_target_poses_masks``     ``[1, steps]``                  any-body-visible per slot
``masked_mimic_time_offsets``           ``[1, steps]``                  fixed schedule, see ``--future-step-offsets``
``historical_dof_pos``                  ``[1, hist, num_dofs]``         rolling buffer
``historical_dof_vel``                  ``[1, hist, num_dofs]``         rolling buffer
``historical_root_local_ang_vel``       ``[1, hist, 3]``                rolling buffer
``historical_root_rot``                 ``[1, hist, 4]``                rolling buffer
``historical_anchor_rot``               ``[1, hist, 4]``                rolling buffer
``historical_actions``                  ``[1, hist, num_dofs]``         rolling buffer (raw policy actions, NOT PD targets)
``vae_noise``                           ``[1, vae_latent_dim]``         sampled per ``--vae-noise-type``
======================================  ==============================  ==========================================

Only the inputs actually required by a given checkpoint are built and fed --
see ``build_onnx_inputs()``, which mirrors the tracker driver's
name-driven approach so this script works unmodified against
``transformer.py`` or ``transformer_bm.py`` derived checkpoints alike.

History buffer convention
--------------------------
Matches ``StateHistoryBuffer`` (``protomotions/envs/obs/state_history_buffer.py``):
index 0 of ``historical_*`` is the **most recent past** step (``t - dt``),
index ``H-1`` is the **oldest** (``t - H*dt``).  Initialized by repeating the
robot's starting state; ``historical_actions`` starts at zero.

Motion realignment
-------------------
Unlike the plain tracker (whose actor observations are position-invariant),
MaskedMimic's sparse target-pose observation computes an explicit position
*delta* (``target_pos - current_pos``, see ``build_sparse_target_poses`` in
``protomotions/envs/obs/target_poses.py``).  That means ``masked_mimic_ref_pos``
must already be expressed in the **same world frame** as the robot's current
state before being fed in -- otherwise a constant offset between "the motion
clip's own coordinate frame" and "the robot's actual position in the world"
leaks into the observation as a phantom target displacement.

This script computes a one-time **heading + XY position** realignment at the
start of each loop (see ``compute_pose_offset_np`` / ``apply_pose_offset_np``)
and applies it to every future reference frame it queries. Because
``set_initial_pose()`` places the simulated robot exactly at the motion's
frame-0 pose (mirroring ``test_tracker_mujoco.py``), this offset comes out
near-identity in this harness -- but the same code path is what a real-robot
deployment (arbitrary start position/heading) needs, so it is implemented in
full rather than assumed away.

Usage
-----
::

    # Full-body conditioning (MaskedMimic behaves like a tracker) -- good
    # first smoke test of a freshly exported checkpoint.
    python deployment/test_masked_mimic_mujoco.py \\
        --onnx  path/to/unified_pipeline.onnx \\
        --motion data/motions/walk.motion \\
        --cache-motion --render

    # Sparse conditioning: only specify head + both hands, let the rest of
    # the body free-run under the VAE prior.
    python deployment/test_masked_mimic_mujoco.py \\
        --onnx  path/to/unified_pipeline.onnx \\
        --motion data/motions/walk.50fps.pt \\
        --condition-bodies head,left_rubber_hand,right_rubber_hand \\
        --render

    # Headless benchmark
    python deployment/test_masked_mimic_mujoco.py \\
        --onnx  path/to/unified_pipeline.onnx \\
        --motion data/motions/walk.50fps.pt \\
        --no-realtime
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from deployment.state_utils import (
    compute_anchor_rot_np,
    compute_yaw_offset_np,
    apply_heading_offset_np,
)
from deployment.motion_utils import MotionPlayer
from deployment.test_tracker_mujoco import (
    load_mujoco_model,
    read_robot_state,
    set_initial_pose,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# ---------------------------------------------------------------------------
# Quaternion / pose realignment helpers (position-aware; state_utils only has
# the rotation-only helpers the plain tracker needs)
# ---------------------------------------------------------------------------


def _quat_rotate_np(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) *v* by quaternion(s) *q_xyzw* (forward rotation).

    Broadcasts over leading dimensions; last dim of ``q_xyzw`` and ``v`` must
    be 4 and 3 respectively.
    """
    q_w = q_xyzw[..., 3:4]
    q_vec = q_xyzw[..., :3]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.sum(q_vec * v, axis=-1, keepdims=True) * 2.0
    return a + b + c


def compute_pose_offset_np(
    robot_anchor_rot: np.ndarray,
    robot_root_pos: np.ndarray,
    motion_anchor_rot_frame0: np.ndarray,
    motion_root_pos_frame0: np.ndarray,
):
    """Compute a (heading, XY-translation) offset aligning the motion clip's
    own frame to the robot's actual current world frame.

    Returns ``(heading_offset_xyzw, xyz_offset)``.  ``xyz_offset`` only
    corrects XY; Z is left as authored in the motion (flat-ground assumption,
    matching ``test_tracker_mujoco.py``'s terrain handling).
    """
    heading_offset = compute_yaw_offset_np(robot_anchor_rot, motion_anchor_rot_frame0)
    rotated_frame0_root = _quat_rotate_np(heading_offset, motion_root_pos_frame0)
    xyz_offset = robot_root_pos.copy()
    xyz_offset[2] = rotated_frame0_root[2]  # don't touch height
    xyz_offset = xyz_offset - rotated_frame0_root
    return heading_offset, xyz_offset


def apply_pose_offset_np(
    heading_offset: np.ndarray,
    xyz_offset: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
):
    """Apply a (heading, translation) offset to arrays of body positions/rotations.

    Args:
        heading_offset: Yaw-only offset quat ``[4,]`` xyzw.
        xyz_offset: Translation ``[3,]``.
        positions: Body positions, shape ``[..., 3]``.
        rotations: Body rotations, shape ``[..., 4]`` xyzw.

    Returns:
        (aligned_positions, aligned_rotations), same shapes as input.
    """
    aligned_rot = apply_heading_offset_np(heading_offset, rotations)
    broadcast_offset = np.broadcast_to(heading_offset, positions.shape[:-1] + (4,))
    aligned_pos = _quat_rotate_np(broadcast_offset, positions) + xyz_offset
    return aligned_pos, aligned_rot


# ---------------------------------------------------------------------------
# Rolling history buffer
# ---------------------------------------------------------------------------


class HistoryBuffer:
    """Rolling per-field history, index 0 = most recent past (see module docstring).

    Mirrors ``StateHistoryBuffer``'s ``historical_*`` slice convention.
    """

    def __init__(self, num_steps: int, field_shapes: dict):
        self.num_steps = num_steps
        self._buffers = {
            name: np.zeros((num_steps, *shape), dtype=np.float32)
            for name, shape in field_shapes.items()
        }

    def reset(self, initial_values: dict):
        """Fill every history slot with *initial_values* (state fields), zero actions."""
        for name, buf in self._buffers.items():
            if name in initial_values:
                buf[:] = initial_values[name][None]
            else:
                buf[:] = 0.0

    def push(self, current_values: dict):
        """Shift history forward by one and insert *current_values* at index 0."""
        for name, buf in self._buffers.items():
            buf[1:] = buf[:-1]
            if name in current_values:
                buf[0] = current_values[name]

    def get(self, name: str) -> np.ndarray:
        """Return the buffer with a batch dim prepended: ``[1, num_steps, ...]``."""
        return self._buffers[name][None]


# ---------------------------------------------------------------------------
# Masked-mimic conditioning
# ---------------------------------------------------------------------------


def build_conditioning_mask(
    num_future_steps: int,
    num_conditionable_bodies: int,
    conditioned_body_indices: list,
) -> np.ndarray:
    """Build a target-bodies mask with the given conditionable-body subset
    visible (translation + rotation) at every future slot.

    Returns shape ``[1, num_future_steps * num_conditionable_bodies * 2]``.
    """
    mask = np.zeros((num_future_steps, num_conditionable_bodies, 2), dtype=np.float32)
    mask[:, conditioned_body_indices, :] = 1.0
    return mask.reshape(1, -1)


def query_conditioning_frames(
    player: MotionPlayer,
    frame_idx: int,
    future_frame_offsets: list,
    heading_offset: np.ndarray,
    xyz_offset: np.ndarray,
):
    """Query realigned future body pos/rot for the configured offsets.

    Returns (ref_pos [1, steps, nb, 3], ref_rot [1, steps, nb, 4]).
    """
    states = [player.get_state_at_frame(frame_idx + off) for off in future_frame_offsets]
    body_pos = np.stack([s["body_pos"] for s in states], axis=0)  # [steps, nb, 3]
    body_rot = np.stack([s["body_rot"] for s in states], axis=0)  # [steps, nb, 4]
    aligned_pos, aligned_rot = apply_pose_offset_np(
        heading_offset, xyz_offset, body_pos, body_rot
    )
    return aligned_pos[None].astype(np.float32), aligned_rot[None].astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX inputs
# ---------------------------------------------------------------------------


def build_onnx_inputs(
    robot_state: dict,
    body_pos: np.ndarray,
    history: HistoryBuffer,
    ref_pos: np.ndarray,
    ref_rot: np.ndarray,
    target_bodies_masks: np.ndarray,
    target_poses_masks: np.ndarray,
    time_offsets: np.ndarray,
    vae_noise: np.ndarray,
    onnx_name_to_key: dict,
    anchor_body_index: int,
) -> dict:
    """Assemble the ONNX input dict from raw state + conditioning + history.

    Only keys present in *onnx_name_to_key* (read from the YAML sidecar) are
    forwarded, so this works unmodified against whichever obs config a given
    checkpoint was exported with.
    """
    dof_pos = robot_state["dof_pos"]
    dof_vel = robot_state["dof_vel"]
    body_rot = robot_state["body_rot"]
    root_local_ang_vel = robot_state["root_local_ang_vel"]
    anchor_rot = compute_anchor_rot_np(body_rot, anchor_body_index)
    root_rot = body_rot[0]

    key_to_array = {
        "current.dof_pos": dof_pos[None],
        "current.dof_vel": dof_vel[None],
        "current.anchor_rot": anchor_rot[None],
        "current.root_local_ang_vel": root_local_ang_vel[None],
        "current.root_rot": root_rot[None],
        "current.rigid_body_pos": body_pos[None],
        "current.rigid_body_rot": body_rot[None],
        "historical.dof_pos": history.get("dof_pos"),
        "historical.dof_vel": history.get("dof_vel"),
        "historical.root_local_ang_vel": history.get("root_local_ang_vel"),
        "historical.root_rot": history.get("root_rot"),
        "historical.anchor_rot": history.get("anchor_rot"),
        "historical.actions": history.get("actions"),
        "masked_mimic.ref_pos": ref_pos,
        "masked_mimic.ref_rot": ref_rot,
        "masked_mimic.target_bodies_masks": target_bodies_masks,
        "masked_mimic.target_poses_masks": target_poses_masks,
        "masked_mimic.time_offsets": time_offsets,
        "vae_noise": vae_noise,
    }

    onnx_inputs = {}
    for onnx_name, sem_key in onnx_name_to_key.items():
        if sem_key in key_to_array:
            onnx_inputs[onnx_name] = key_to_array[sem_key].astype(np.float32)
        else:
            log.warning(f"No value for ONNX input '{onnx_name}' (key='{sem_key}')")
    return onnx_inputs


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run(
    onnx_path: str,
    motion_file: str,
    cache_motion: bool = False,
    num_loops: int = 1,
    render: bool = False,
    realtime: bool = True,
    action_ema_alpha: float | None = None,
    future_step_offsets: list | None = None,
    condition_bodies: str = "all",
    vae_noise_type: str = "zeros",
    seed: int = 0,
) -> None:
    onnx_path = str(onnx_path)
    yaml_path = onnx_path.replace(".onnx", ".yaml")

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)

    missing_sections = [k for k in ("robot", "timing", "_runtime", "masked_mimic") if k not in meta]
    if missing_sections:
        raise ValueError(
            f"YAML sidecar {yaml_path} is missing section(s) {missing_sections}. "
            "This driver requires the enriched deployment-contract schema "
            "(robot/timing/_runtime/masked_mimic) -- re-export with an "
            "up-to-date deployment/export_masked_mimic_onnx.py."
        )

    robot_meta = meta["robot"]
    timing = meta["timing"]
    control = meta["control"]
    runtime = meta["_runtime"]
    mm_meta = meta["masked_mimic"]

    anchor_body_index = robot_meta["anchor_body_index"]
    root_body_index = robot_meta["root_body_index"]
    num_bodies = robot_meta["num_bodies"]
    num_dofs = robot_meta["num_dofs"]
    mjcf_path = robot_meta["mjcf_path"]
    control_dt = timing["control_dt"]
    physics_dt = timing["physics_dt"]
    decimation = timing["decimation"]
    stiffness = control["stiffness"]
    damping = control["damping"]
    pd_target_max_accel = control.get("pd_target_max_accel")
    if action_ema_alpha is None:
        action_ema_alpha = control.get("action_ema_alpha", 1.0)
    onnx_name_to_key = runtime["onnx_name_to_in_key"]

    num_future_steps = mm_meta["num_future_steps"]
    num_history_steps = mm_meta["num_history_steps"]
    num_conditionable_bodies = mm_meta["num_conditionable_bodies"]
    conditionable_body_names = mm_meta["conditionable_body_names"]
    vae_latent_dim = mm_meta["vae_latent_dim"]

    if future_step_offsets is None:
        # Default: exponential-ish spread over num_future_steps slots -- a
        # reasonable stand-in for training's beta-sampled schedule. Override
        # with --future-step-offsets for a specific horizon.
        future_step_offsets = [2 ** i for i in range(num_future_steps)]
    assert len(future_step_offsets) == num_future_steps, (
        f"--future-step-offsets must have exactly {num_future_steps} entries "
        f"(got {len(future_step_offsets)})"
    )

    if condition_bodies == "all":
        conditioned_body_indices = list(range(num_conditionable_bodies))
    else:
        requested = [b.strip() for b in condition_bodies.split(",")]
        conditioned_body_indices = []
        for name in requested:
            if name not in conditionable_body_names:
                raise ValueError(
                    f"'{name}' is not a conditionable body. Options: {conditionable_body_names}"
                )
            conditioned_body_indices.append(conditionable_body_names.index(name))

    anchor_body_name = robot_meta.get("anchor_body_name", f"body_{anchor_body_index}")
    log.info(f"ONNX: {onnx_path}")
    log.info(f"MJCF: {mjcf_path}")
    log.info(
        f"Robot: {num_dofs} DOFs, {num_bodies} bodies, "
        f"anchor={anchor_body_name}[{anchor_body_index}]"
    )
    log.info(
        f"MaskedMimic: {num_future_steps} future steps @ offsets {future_step_offsets}, "
        f"{num_history_steps} history steps, vae_latent_dim={vae_latent_dim}"
    )
    log.info(
        f"Conditioning on {len(conditioned_body_indices)}/{num_conditionable_bodies} bodies: "
        f"{[conditionable_body_names[i] for i in conditioned_body_indices]}"
    )

    # ------------------------------------------------------------------
    # ONNX session
    # ------------------------------------------------------------------
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    actual_out_names = [out.name for out in session.get_outputs()]
    log.info(f"ONNX inputs:  {[inp.name for inp in session.get_inputs()]}")
    log.info(f"ONNX outputs: {actual_out_names}")

    # ------------------------------------------------------------------
    # Motion + MuJoCo setup
    # ------------------------------------------------------------------
    player = MotionPlayer(motion_file, control_dt=control_dt)

    if cache_motion:
        motion_p = Path(motion_file)
        cache_p = motion_p.parent / (motion_p.stem + ".50fps.pt")
        if not os.access(str(cache_p.parent), os.W_OK):
            cache_p = Path(onnx_path).parent / (motion_p.stem + ".50fps.pt")
        if not cache_p.exists():
            player.cache_to_file(str(cache_p))
        else:
            log.info(f"Cache already exists: {cache_p}")

    log.info(
        f"Motion: {player.total_frames} frames @ {1.0 / control_dt:.0f} Hz "
        f"(duration={player.total_frames * control_dt:.2f}s)"
    )

    model, data = load_mujoco_model(mjcf_path, stiffness, damping, physics_dt)

    viewer = None
    if render:
        try:
            from mujoco import viewer as mj_viewer

            viewer = mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
            viewer.cam.distance = 3.0
            viewer.cam.elevation = -10.0
            viewer.cam.azimuth = 180.0
            viewer.cam.trackbodyid = 1
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            log.info("Viewer launched (tracking pelvis)")
        except Exception as e:
            log.warning(f"Could not launch viewer: {e}")
            viewer = None

    rng = np.random.default_rng(seed)

    def _sample_vae_noise():
        if vae_noise_type == "zeros":
            return np.zeros((1, vae_latent_dim), dtype=np.float32)
        elif vae_noise_type == "normal":
            return rng.standard_normal((1, vae_latent_dim)).astype(np.float32)
        elif vae_noise_type == "uniform":
            return rng.random((1, vae_latent_dim)).astype(np.float32)
        raise ValueError(f"Unknown vae_noise_type: {vae_noise_type}")

    history = HistoryBuffer(
        num_history_steps,
        {
            "dof_pos": (num_dofs,),
            "dof_vel": (num_dofs,),
            "root_local_ang_vel": (3,),
            "root_rot": (4,),
            "anchor_rot": (4,),
            "actions": (num_dofs,),
        },
    )

    use_ema = action_ema_alpha < 1.0
    total_steps = 0
    total_ort_ms = 0.0
    total_sim_ms = 0.0
    max_pd_diff = 0.0

    loop_idx = 0
    while loop_idx < num_loops:
        loop_label = f"{loop_idx + 1}/{num_loops}" if num_loops < 1_000_000 else f"{loop_idx + 1}"
        log.info(f"\n--- Loop {loop_label} ---")
        set_initial_pose(model, data, player)

        vae_noise = _sample_vae_noise()
        prev_pd = None
        prev_prev_pd = None
        ema_prev_targets = None
        heading_offset = None
        xyz_offset = None
        loop_wall_start = time.perf_counter()

        for frame_idx in range(player.total_frames):
            step_wall_start = time.perf_counter()

            robot_state = read_robot_state(data, anchor_body_index, root_body_index)
            body_pos = data.xpos[1:].copy().astype(np.float32)

            if heading_offset is None:
                robot_anchor_rot = robot_state["body_rot"][anchor_body_index]
                frame0 = player.get_state_at_frame(0)
                motion_anchor_rot = frame0["body_rot"][anchor_body_index]
                heading_offset, xyz_offset = compute_pose_offset_np(
                    robot_anchor_rot, data.qpos[0:3].copy(),
                    motion_anchor_rot, frame0["body_pos"][0],
                )
                history.reset(
                    {
                        "dof_pos": robot_state["dof_pos"],
                        "dof_vel": robot_state["dof_vel"],
                        "root_local_ang_vel": robot_state["root_local_ang_vel"],
                        "root_rot": robot_state["body_rot"][root_body_index],
                        "anchor_rot": compute_anchor_rot_np(robot_state["body_rot"], anchor_body_index),
                    }
                )

            ref_pos, ref_rot = query_conditioning_frames(
                player, frame_idx, future_step_offsets, heading_offset, xyz_offset
            )
            target_bodies_masks = build_conditioning_mask(
                num_future_steps, num_conditionable_bodies, conditioned_body_indices
            )
            target_poses_masks = np.any(
                target_bodies_masks.reshape(1, num_future_steps, -1), axis=-1
            ).astype(np.float32)
            time_offsets = (np.array(future_step_offsets, dtype=np.float32) * control_dt)[None]

            onnx_inputs = build_onnx_inputs(
                robot_state=robot_state,
                body_pos=body_pos,
                history=history,
                ref_pos=ref_pos,
                ref_rot=ref_rot,
                target_bodies_masks=target_bodies_masks,
                target_poses_masks=target_poses_masks,
                time_offsets=time_offsets,
                vae_noise=vae_noise,
                onnx_name_to_key=onnx_name_to_key,
                anchor_body_index=anchor_body_index,
            )

            t0 = time.perf_counter()
            ort_out = session.run(actual_out_names, onnx_inputs)
            total_ort_ms += (time.perf_counter() - t0) * 1000.0

            raw_actions = ort_out[0].squeeze().copy()
            pd_targets = ort_out[1].squeeze().copy()

            if pd_target_max_accel is not None and prev_pd is not None and prev_prev_pd is not None:
                delta = pd_targets - prev_pd
                prev_delta = prev_pd - prev_prev_pd
                accel = delta - prev_delta
                clamped_accel = np.clip(accel, -pd_target_max_accel, pd_target_max_accel)
                pd_targets = prev_pd + prev_delta + clamped_accel

            prev_prev_pd = prev_pd
            prev_pd = pd_targets.copy()

            if use_ema:
                if ema_prev_targets is None:
                    ema_prev_targets = pd_targets.copy()
                pd_targets = action_ema_alpha * pd_targets + (1.0 - action_ema_alpha) * ema_prev_targets
                ema_prev_targets = pd_targets.copy()

            # Push *this* step's state into history for next step (index 0 =
            # 1-step-back next time), using the raw policy action (not PD targets).
            history.push(
                {
                    "dof_pos": robot_state["dof_pos"],
                    "dof_vel": robot_state["dof_vel"],
                    "root_local_ang_vel": robot_state["root_local_ang_vel"],
                    "root_rot": robot_state["body_rot"][root_body_index],
                    "anchor_rot": compute_anchor_rot_np(robot_state["body_rot"], anchor_body_index),
                    "actions": raw_actions,
                }
            )

            data.ctrl[:] = pd_targets

            t0 = time.perf_counter()
            for _ in range(decimation):
                mujoco.mj_step(model, data)
            total_sim_ms += (time.perf_counter() - t0) * 1000.0

            ref_dof_pos = player.get_state_at_frame(frame_idx)["dof_pos"]
            diff = float(np.abs(data.qpos[7:] - ref_dof_pos).max())
            if diff > max_pd_diff:
                max_pd_diff = diff

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()

            if realtime:
                elapsed = time.perf_counter() - step_wall_start
                sleep_time = control_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            total_steps += 1
            if frame_idx % 100 == 0:
                root_height = float(data.qpos[2])
                wall_elapsed = time.perf_counter() - loop_wall_start
                sim_elapsed = (frame_idx + 1) * control_dt
                speed_ratio = sim_elapsed / max(wall_elapsed, 1e-6)
                log.info(
                    f"  step={total_steps:5d}  frame={frame_idx:4d}  "
                    f"root_h={root_height:.3f}  max_ref_err={max_pd_diff:.4f}  "
                    f"speed={speed_ratio:.2f}x"
                )

        loop_idx += 1
        if viewer is not None and not viewer.is_running():
            break

    avg_ort_ms = total_ort_ms / max(total_steps, 1)
    avg_sim_ms = total_sim_ms / max(total_steps, 1)
    log.info(
        f"\n=== Done: {total_steps} steps over {loop_idx} loop(s) ===\n"
        f"  avg ONNX inference : {avg_ort_ms:.2f} ms/step\n"
        f"  avg physics        : {avg_sim_ms:.2f} ms/step\n"
        f"  max joint ref error: {max_pd_diff:.4f} rad"
    )

    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args():
    p = argparse.ArgumentParser(
        description="Run MaskedMimic ONNX policy in MuJoCo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--onnx", required=True, help="Path to unified_pipeline.onnx")
    p.add_argument("--motion", required=True, help="Path to motion .pt file (raw or cached)")
    p.add_argument("--cache-motion", action="store_true", default=False)
    p.add_argument("--loops", type=int, default=None)
    p.add_argument("--render", action="store_true", default=False)
    p.add_argument("--no-realtime", action="store_true", default=False)
    p.add_argument("--action-ema-alpha", type=float, default=None)
    p.add_argument(
        "--future-step-offsets",
        type=str,
        default=None,
        help="Comma-separated frame offsets for the conditioning schedule "
        "(must match the checkpoint's num_future_steps). Default: 2^i spread.",
    )
    p.add_argument(
        "--condition-bodies",
        type=str,
        default="all",
        help="'all' (full-body conditioning, tracker-like) or a comma-separated "
        "list of conditionable body names for sparse/partial conditioning.",
    )
    p.add_argument(
        "--vae-noise-type",
        type=str,
        default="zeros",
        choices=["zeros", "normal", "uniform"],
        help="zeros = deterministic prior mean (recommended default for testing).",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    num_loops = args.loops if args.loops is not None else (10_000_000 if args.render else 1)
    future_step_offsets = (
        [int(x) for x in args.future_step_offsets.split(",")]
        if args.future_step_offsets is not None
        else None
    )
    run(
        onnx_path=args.onnx,
        motion_file=args.motion,
        cache_motion=args.cache_motion,
        num_loops=num_loops,
        render=args.render,
        realtime=not args.no_realtime,
        action_ema_alpha=args.action_ema_alpha,
        future_step_offsets=future_step_offsets,
        condition_bodies=args.condition_bodies,
        vae_noise_type=args.vae_noise_type,
        seed=args.seed,
    )
    os._exit(0)
