"""Save deterministic train/val/test split indices for reproducibility.

Ensures probe training and fine-tuning use IDENTICAL data splits.
Indices are derived from the HDF5 metadata (categories + labels) using
the same stratified_split logic as all other scripts.

Usage:
    python scripts/save_splits.py \
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --output data/splits/bfcl_v4_splits.npz

    # Verify existing splits match a different model's H5
    python scripts/save_splits.py \
        --h5 data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5 \
        --verify data/splits/bfcl_v4_splits.npz
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from rich.console import Console

from src.data.splits import stratified_split

console = Console()

SEEDS = [42, 1337, 2024]


def save(h5_path: str, output_path: str, seeds: list[int]):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        sample_ids = f["sample_ids"][:].astype(str)
        categories = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        N = f.attrs["num_samples"]

    console.print(f"[bold]Samples: {N}[/bold]")
    console.print(f"  Labels: {(labels==1).sum()} tool_needed / {(labels==0).sum()} no_tool")

    splits = {}
    for seed in seeds:
        train_idx, val_idx, test_idx = stratified_split(categories, labels, seed=seed)
        splits[f"train_{seed}"] = train_idx
        splits[f"val_{seed}"] = val_idx
        splits[f"test_{seed}"] = test_idx
        console.print(
            f"  Seed {seed}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}"
        )

        # Verify no overlap
        assert len(set(train_idx) & set(val_idx)) == 0, "train/val overlap!"
        assert len(set(train_idx) & set(test_idx)) == 0, "train/test overlap!"
        assert len(set(val_idx) & set(test_idx)) == 0, "val/test overlap!"
        assert len(train_idx) + len(val_idx) + len(test_idx) == N, "indices don't sum to N!"

    # Save sample_ids for cross-model verification
    np.savez(
        output,
        sample_ids=sample_ids,
        categories=categories,
        labels=labels,
        seeds=np.array(seeds),
        **splits,
    )

    # Also save as JSON for easy inspection
    meta = {
        "num_samples": int(N),
        "seeds": seeds,
        "label_distribution": {
            "tool_needed": int((labels == 1).sum()),
            "no_tool": int((labels == 0).sum()),
        },
        "splits": {
            str(seed): {
                "train": len(splits[f"train_{seed}"]),
                "val": len(splits[f"val_{seed}"]),
                "test": len(splits[f"test_{seed}"]),
            }
            for seed in seeds
        },
    }
    json_path = output.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    console.print(f"\n[green]Saved splits to {output}[/green]")
    console.print(f"[green]Saved metadata to {json_path}[/green]")


def verify(h5_path: str, splits_path: str):
    """Verify that an H5 file's samples match the saved splits."""
    data = np.load(splits_path, allow_pickle=True)
    saved_ids = data["sample_ids"]

    with h5py.File(h5_path, "r") as f:
        h5_ids = f["sample_ids"][:].astype(str)

    if np.array_equal(saved_ids, h5_ids):
        console.print(f"[green]MATCH: {h5_path} sample IDs match saved splits[/green]")
    else:
        mismatches = (saved_ids != h5_ids).sum()
        console.print(
            f"[red]MISMATCH: {mismatches}/{len(saved_ids)} sample IDs differ![/red]"
        )
        return False
    return True


def remap(h5_path: str, source_splits: str, output_path: str):
    """Re-derive split row indices for a re-extracted H5 while preserving the
    sample-id content of every split.

    Use case: H5 row order changed (e.g. `collect_hidden_states.py` now sorts
    samples by id). The sample-id SET assigned to train/val/test must NOT
    change — otherwise downstream artifacts (train_*.jsonl, LoRA adapters,
    test_ids.json) become invalid. This function:

    1. Reads the source npz, which stores `sample_ids` (row -> sample_id) and
       per-seed integer `train_42`, `val_42`, `test_42` indices.
    2. Resolves each saved index list to a list of sample_ids.
    3. Maps those sample_ids to row indices in the NEW h5_path's sample_ids.
    4. Writes the new npz with sample-id-preserving row indices.

    Result: identical sample_id partitioning, new row indices for the new H5.
    Downstream finetune jsonl, LoRA models, and test_ids.json remain valid.
    """
    src = np.load(source_splits, allow_pickle=True)
    src_sample_ids = src["sample_ids"]

    with h5py.File(h5_path, "r") as f:
        new_sample_ids = f["sample_ids"][:].astype(str)
        new_categories = f["categories"][:].astype(str)
        new_labels = f["label_irrelevance"][:].astype(int)
        N = int(f.attrs["num_samples"])

    if set(src_sample_ids.tolist()) != set(new_sample_ids.tolist()):
        only_old = set(src_sample_ids.tolist()) - set(new_sample_ids.tolist())
        only_new = set(new_sample_ids.tolist()) - set(src_sample_ids.tolist())
        raise RuntimeError(
            f"Sample-id sets differ between source npz ({len(src_sample_ids)}) "
            f"and new h5 ({len(new_sample_ids)}): "
            f"only_old={list(only_old)[:3]}... only_new={list(only_new)[:3]}..."
        )
    if len(src_sample_ids) != N:
        raise RuntimeError(f"row count mismatch: src={len(src_sample_ids)} new={N}")

    # Build sample_id -> new_row_idx map
    sid_to_newrow = {sid: i for i, sid in enumerate(new_sample_ids.tolist())}

    seeds = src["seeds"].tolist() if "seeds" in src.files else [42, 1337, 2024]
    new_splits = {}
    for seed in seeds:
        for split_name in ("train", "val", "test"):
            key = f"{split_name}_{seed}"
            old_idx = src[key]
            sids = src_sample_ids[old_idx]
            new_idx = np.array([sid_to_newrow[s] for s in sids], dtype=np.int64)
            new_splits[key] = new_idx
            console.print(
                f"  seed={seed} {split_name}: {len(new_idx)} rows "
                f"(sample-id set preserved)"
            )

    # Sanity: no overlaps, all rows accounted for
    for seed in seeds:
        tr = new_splits[f"train_{seed}"]
        va = new_splits[f"val_{seed}"]
        te = new_splits[f"test_{seed}"]
        assert len(set(tr) & set(va)) == 0, f"seed={seed} train/val overlap"
        assert len(set(tr) & set(te)) == 0, f"seed={seed} train/test overlap"
        assert len(set(va) & set(te)) == 0, f"seed={seed} val/test overlap"
        assert len(tr) + len(va) + len(te) == N, f"seed={seed} sum != N"

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        sample_ids=new_sample_ids,
        categories=new_categories,
        labels=new_labels,
        seeds=np.array(seeds),
        **new_splits,
    )

    # JSON metadata — same as save() so downstream readers don't care which mode produced this.
    meta = {
        "num_samples": int(N),
        "seeds": list(map(int, seeds)),
        "label_distribution": {
            "tool_needed": int((new_labels == 1).sum()),
            "no_tool": int((new_labels == 0).sum()),
        },
        "splits": {
            str(seed): {
                "train": len(new_splits[f"train_{seed}"]),
                "val": len(new_splits[f"val_{seed}"]),
                "test": len(new_splits[f"test_{seed}"]),
            }
            for seed in seeds
        },
        "remapped_from": str(source_splits),
        "remap_h5": str(h5_path),
    }
    json_path = output.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    console.print(f"[green]Remapped splits saved to {output}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Save/verify/remap data split indices")
    parser.add_argument("--h5", required=True, help="HDF5 file with hidden states")
    parser.add_argument("--output", default=None, help="Output .npz path (save or remap mode)")
    parser.add_argument("--verify", default=None, help="Existing .npz path (verify mode)")
    parser.add_argument(
        "--remap-from",
        default=None,
        help=(
            "Existing .npz path. Re-derives row indices for a re-extracted H5 "
            "while preserving sample-id content of every split. Requires --output."
        ),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    if args.verify:
        verify(args.h5, args.verify)
    elif args.remap_from:
        if not args.output:
            parser.error("--remap-from requires --output")
        remap(args.h5, args.remap_from, args.output)
    elif args.output:
        save(args.h5, args.output, args.seeds)
    else:
        parser.error("Either --output (save), --verify, or --remap-from must be specified")


if __name__ == "__main__":
    main()
