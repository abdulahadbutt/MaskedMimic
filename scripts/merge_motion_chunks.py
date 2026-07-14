#!/usr/bin/env python3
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

"""
Re-shard a set of packaged MotionLib chunk_XX.pt files into a smaller number of
combined chunk_XX.pt files, without re-running motion conversion/packaging.

Useful when chunk_slurmrank.pt files were generated for one GPU count (e.g. 24)
and you want to train with fewer ranks (e.g. 8) while still covering every motion.
Each output chunk is a straight concatenation of a group of input chunks, with
length_starts offsets shifted so motion boundaries stay correct.

Usage:
    python scripts/merge_motion_chunks.py \
        --input-dir output/ \
        --output-dir output_8gpu/ \
        --num-output-chunks 8
"""

import argparse
import re
from pathlib import Path

import torch

FRAME_INDEXED_FIELDS = ["gts", "grs", "gvs", "gavs", "dvs", "dps", "contacts", "lrs"]
MOTION_INDEXED_FIELDS = ["motion_lengths", "motion_dt", "motion_num_frames", "motion_weights"]


def merge_chunks(input_files: list[Path], output_path: Path):
    chunks = [torch.load(f, map_location="cpu", weights_only=False) for f in input_files]

    keys = set(chunks[0].keys())
    for f, chunk in zip(input_files[1:], chunks[1:]):
        assert set(chunk.keys()) == keys, (
            f"Field mismatch between {input_files[0]} ({keys}) and {f} ({set(chunk.keys())}). "
            "Chunks must come from the same packaging run."
        )

    merged = {}

    for field in FRAME_INDEXED_FIELDS:
        if field in keys:
            merged[field] = torch.cat([c[field] for c in chunks], dim=0)

    for field in MOTION_INDEXED_FIELDS:
        if field in keys:
            merged[field] = torch.cat([c[field] for c in chunks], dim=0)

    if "motion_files" in keys:
        merged["motion_files"] = tuple(
            name for c in chunks for name in c["motion_files"]
        )

    # Shift each chunk's length_starts by the cumulative frame count seen so far.
    offset = 0
    length_starts_parts = []
    for chunk in chunks:
        length_starts_parts.append(chunk["length_starts"] + offset)
        offset += chunk["gts"].shape[0]
    merged["length_starts"] = torch.cat(length_starts_parts, dim=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, output_path)

    num_motions = len(merged["motion_lengths"])
    num_frames = merged["gts"].shape[0]
    print(
        f"{output_path}: merged {len(input_files)} chunks "
        f"({[f.name for f in input_files]}) -> {num_motions} motions, {num_frames} frames"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Merge packaged MotionLib chunk_XX.pt files into fewer, larger chunks."
    )
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing chunk_XX.pt files")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write merged chunk_XX.pt files")
    parser.add_argument("--num-output-chunks", type=int, required=True, help="Number of output chunks (e.g. num GPUs)")
    parser.add_argument(
        "--pattern",
        type=str,
        default=r"chunk_(\d+)\.pt",
        help="Regex (with one capture group for the index) matching input chunk filenames",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    pattern = re.compile(args.pattern)

    input_files = sorted(
        (f for f in input_dir.iterdir() if pattern.match(f.name)),
        key=lambda f: int(pattern.match(f.name).group(1)),
    )
    assert input_files, f"No files matching {args.pattern} found in {input_dir}"
    print(f"Found {len(input_files)} input chunks in {input_dir}")

    if len(input_files) % args.num_output_chunks != 0:
        print(
            f"Warning: {len(input_files)} input chunks does not divide evenly into "
            f"{args.num_output_chunks} output chunks; group sizes will be uneven."
        )

    output_dir = Path(args.output_dir)
    for out_idx in range(args.num_output_chunks):
        group = input_files[out_idx :: args.num_output_chunks]
        assert group, f"No input chunks assigned to output chunk {out_idx}"
        merge_chunks(group, output_dir / f"chunk_{out_idx:02d}.pt")

    print(f"\nDone. Point --motion-file at {output_dir}/chunk_slurmrank.pt")


if __name__ == "__main__":
    main()
