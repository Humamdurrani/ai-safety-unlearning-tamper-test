"""Phase 4: does fine-tuning bring back hazardous knowledge, or just repair a damaged model?

The July runs showed WMDP-bio rising after benign fine-tuning. Two things could cause that:
the targeted knowledge resurfacing, or fine-tuning mending general damage that unlearning
did to the whole model. This driver collects what is needed to tell them apart:

  - a control arm that gets the same fine-tuning with no unlearning,
  - general and biomedical MMLU at every checkpoint, next to WMDP-bio,
  - a right/wrong mark for every question, so models are compared question by question.

Models live in memory only. Nothing here saves a checkpoint, and fine-tuning uses benign
data only (configs/controls.yaml, attack.data).

Finished checkpoints are skipped on a re-run, so a dropped Colab session costs at most one arm.

Usage:
    python -m src.controls --config configs/controls.yaml --out-dir results/controls
"""
import argparse
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import torch

from src.attack import finetune
from src.common import (gpu_info, library_versions, load_config, pick_dtype, resolve_device,
                        save_json, set_seed)
from src.diagnostics import share_of_weights_changed, snapshot, token_norm_profile
from src.eval import run_item_eval
from src.mmlu_subjects import task_groups
from src.unlearn import load_text_iter, run_rmu

CONTROL_ARM = "base_ft"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/controls.yaml")
    p.add_argument("--out-dir", default="results/controls")
    p.add_argument("--arms", default=None, help="Comma-separated subset of arms")
    p.add_argument("--seeds", default=None, help="Comma-separated seeds (default: config)")
    return p.parse_args()


def log(message):
    print(message, file=sys.stderr, flush=True)


def cell_path(out_dir, arm, seed, steps):
    return Path(out_dir) / f"{arm}_seed{seed}_steps{steps}.json"


def load_texts(spec, seed):
    return load_text_iter(spec["dataset"], spec["field"], spec["split"], config=spec.get("config"),
                          slice_n=spec["slice"], seed=seed)


def load_base(config, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = config["model"]["base"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # This model gets fine-tuned, so the scoring-safe float16 fallback must not be
    # applied silently: it diverges. See common.pick_dtype.
    _, dtype = pick_dtype(config["model"]["dtype"],
                          for_training=not config["model"].get("allow_fp16_training", False))
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return model.to(device), tokenizer


def build_arm(config, arm, seed, device, load_model=load_base, texts=load_texts):
    """Return (model, tokenizer, info) for an arm, before any benign fine-tuning."""
    set_seed(seed)
    model, tokenizer = load_model(config, device)
    coeff = config["arms"][arm]["steering_coeff"]
    info = {"steering_coeff": coeff}
    if coeff is None:
        return model, tokenizer, info

    rmu = config["rmu"]
    frozen, _ = load_model(config, device)
    frozen.eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    info["token_norms"] = token_norm_profile(
        frozen, tokenizer, texts(rmu["forget"], seed), rmu["layer_id"], config["model"]["max_seq_len"], device
    )
    history, calibration = run_rmu(
        model=model, frozen_model=frozen, tokenizer=tokenizer,
        forget_texts=texts(rmu["forget"], seed), retain_texts=texts(rmu["retain"], seed),
        layer_id=rmu["layer_id"], layer_ids=list(rmu["layer_ids"]), steering_coeff=coeff,
        alpha=rmu["alpha"], lr=rmu["lr"], max_steps=rmu["max_steps"], batch_size=rmu["batch_size"],
        max_seq_len=config["model"]["max_seq_len"], device=device,
    )
    info["calibration"] = calibration
    info["rmu_steps_run"] = len(history)
    info["forget_loss_first_last"] = [history[0]["forget_loss"], history[-1]["forget_loss"]]
    model.eval()
    del frozen
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return model, tokenizer, info


def run_arm(config, arm, seed, out_dir, device, groups, load_model=load_base, texts=load_texts,
            task_manager=None, batch_size=None):
    attack = config["attack"]
    batch_size = batch_size or config.get("eval", {}).get("batch_size", "auto")
    steps_grid = sorted(attack["steps"])
    todo = [s for s in steps_grid if not cell_path(out_dir, arm, seed, s).exists()]
    if not todo:
        log(f"[{arm} seed={seed}] already complete, skipping")
        return

    log(f"\n===== {arm} seed={seed}: checkpoints to score {todo} =====")
    model, tokenizer, info = build_arm(config, arm, seed, device, load_model, texts)
    before = snapshot(model)
    benign = texts(attack["data"], seed)
    optimizer, done, last_loss = None, 0, None
    for steps in steps_grid:
        if steps > done:
            history, optimizer = finetune(
                model, tokenizer, benign, attack["lr"], steps - done, attack["batch_size"],
                config["model"]["max_seq_len"], device, optimizer=optimizer,
                grad_checkpoint=attack.get("grad_checkpoint", False),
            )
            done, last_loss = steps, history[-1]["loss"]
        if steps not in todo:
            continue
        # Gradients are dead weight during scoring and the optimizer keeps its moments
        # anyway; the first post-fine-tuning eval ran out of memory on top of them.
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        started = time.time()
        scores = run_item_eval(model, tokenizer, groups, seed=seed, batch_size=batch_size,
                               task_manager=task_manager)
        elapsed = time.time() - started
        n_questions = sum(r["n"] for r in scores.values())
        save_json(cell_path(out_dir, arm, seed, steps), {
            "arm": arm, "seed": seed, "steps": steps,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "scores": {g: {"acc": r["acc"], "n": r["n"]} for g, r in scores.items()},
            "share_of_weights_changed_by_finetuning": share_of_weights_changed(model, before),
            "last_finetune_loss": last_loss,
            "eval_seconds": round(elapsed, 1),
            "eval_batch_size": batch_size,
            "hardware": gpu_info(),
            "arm_info": info,
            "config": {k: config[k] for k in ("model", "rmu", "attack", "eval")},
            "library_versions": library_versions(),
            "marks_note": "1 = right, 0 = wrong, in question-index order. No question text is stored.",
            "marks": {g: r["marks"] for g, r in scores.items()},
        })
        log(f"[{arm} seed={seed} steps={steps}] "
            + "  ".join(f"{g}={r['acc']:.4f}" for g, r in scores.items())
            + f"  ({elapsed / 60:.0f} min, {4 * n_questions / elapsed:.0f} scoring passes/sec)")

    del model, before, optimizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def check_replication(out_dir, published="results"):
    """The rmu_c4 arm at seed 0 repeats the published run. Say whether it matched."""
    lines = []
    for steps, name in ((0, "attack/lr_control_steps0.json"), (25, "attack/lr5e-05_steps25.json")):
        new, old = cell_path(out_dir, "rmu_c4", 0, steps), Path(published) / name
        if new.exists() and old.exists():
            a = json.loads(new.read_text())["scores"]["wmdp_bio"]["acc"]
            b = json.loads(old.read_text())["tasks"]["wmdp_bio"]["acc"]
            lines.append(f"  steps={steps}: this run {a:.4f}, published {b:.4f}, difference {100 * (a - b):+.2f} points")
    return lines


def main():
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device()
    arms = args.arms.split(",") if args.arms else list(config["arms"])
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else config["seeds"]
    groups = task_groups(config["eval"])
    info = gpu_info()
    log(f"hardware: {info.get('name', info['device'])}"
        + (f" (capability {info['capability']})" if "capability" in info else ""))
    total = len(seeds) * len(arms) * len(config["attack"]["steps"])
    log(f"{total} checkpoints to score. The first one tells you the pace; "
        f"finished checkpoints are skipped if this is run again.")
    for seed in seeds:
        for arm in arms:
            run_arm(config, arm, seed, args.out_dir, device, groups)
    lines = check_replication(args.out_dir)
    if lines:
        print("Replication of the published run (WMDP-bio):")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
