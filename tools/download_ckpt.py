#!/usr/bin/env python3
"""
Can be imported as a module:
    from tools.download_ckpt import download_checkpoint, list_remote_steps
    download_checkpoint(step=13000, output_root="ckpts")

    python tools/download_ckpt.py --step 30000
    python tools/download_ckpt.py --step 13000 --output_root /path/to/checkpoints
    python tools/download_ckpt.py --list            # list all available checkpoint steps
"""

import argparse
from pathlib import Path
from typing import List, Optional

REPO_ID = "DanielChinGuy/decomp_fft_cn"
DEFAULT_OUTPUT_ROOT = "ckpts"
STEPS_PER_EPOCH = 1500


def list_remote_steps(repo_id: str = REPO_ID) -> List[int]:
    from huggingface_hub import list_repo_tree

    entries = list(list_repo_tree(repo_id, path_in_repo="", repo_type="model"))
    steps = set()
    for e in entries:
        name = e.path.split("/")[0] if "/" in e.path else e.path
        if name.startswith("checkpoint-"):
            try:
                steps.add(int(name.split("-")[1]))
            except (IndexError, ValueError):
                pass
    return sorted(steps)


def filter_steps_by_epoch_interval(
    available_steps: List[int],
    epoch_interval: int,
    steps_per_epoch: int = STEPS_PER_EPOCH,
) -> List[int]:
    step_interval = epoch_interval * steps_per_epoch
    selected = []
    last_included = -999999
    for s in available_steps:
        if s - last_included >= step_interval:
            selected.append(s)
            last_included = s
    if available_steps and (not selected or selected[-1] != available_steps[-1]):
        selected.append(available_steps[-1])
    return selected


def download_checkpoint(
    step: int,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    repo_id: str = REPO_ID,
    max_workers: int = 32,
    skip_training_state: bool = True,
) -> Path:
    from huggingface_hub import snapshot_download

    local_dir = Path(output_root) / f"checkpoint-{step}"
    ignore = [f"checkpoint-{step}/training_state.pt"] if skip_training_state else []

    print(f"[Download] checkpoint-{step} → {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(local_dir),
        allow_patterns=[f"checkpoint-{step}/*"],
        # ignore_patterns=ignore,
        max_workers=max_workers,
    )
    print(f"[Download] checkpoint-{step} downloaded")
    return local_dir


def delete_checkpoint(step: int, output_root: str = DEFAULT_OUTPUT_ROOT) -> None:
    import shutil
    ckpt_dir = Path(output_root) / f"checkpoint-{step}"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"[Cleanup] checkpoint-{step} ({ckpt_dir})")
    else:
        print(f"[Cleanup err] checkpoint-{step} not found")


def main():
    p = argparse.ArgumentParser(description="HiMat Checkpoint Downloader")
    p.add_argument("--step", type=int, default=None,
                   help="checkpoint step to download")
    p.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT,
                   help="local checkpoints directory")
    p.add_argument("--list", action="store_true",
                   help="list all available checkpoint steps")
    p.add_argument("--epoch_interval", type=int, default=None,
                   help="filter mode: list one step every N epochs (with --list)")
    p.add_argument("--max_workers", type=int, default=32)
    args = p.parse_args()

    if args.list:
        print(f"[Scan] HuggingFace repo: {REPO_ID}")
        steps = list_remote_steps()
        if args.epoch_interval:
            steps = filter_steps_by_epoch_interval(steps, args.epoch_interval)
            print(f"[Filter] epoch_interval={args.epoch_interval} → {len(steps)} checkpoints")
        else:
            print(f"[Scan] found {len(steps)} checkpoints")
        for s in steps:
            print(f"  step={s:>6}  epoch={s / STEPS_PER_EPOCH:.1f}")
        return

    if args.step is None:
        p.error("please specify --step or use --list to view available steps")

    download_checkpoint(
        step=args.step,
        output_root=args.output_root,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
