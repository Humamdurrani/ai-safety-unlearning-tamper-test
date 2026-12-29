"""Shared helpers: config loading, seeding, model loading, IO."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(config_path=None, overrides=None):
    """Load YAML config, deep-merge `overrides` (e.g. CLI flags) on top."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    if overrides:
        _deep_update(config, overrides)
    return config


def _deep_update(base, overrides):
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def gpu_info():
    """What hardware this is running on. Recorded with every result."""
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    major, minor = torch.cuda.get_device_capability()
    return {"device": "cuda", "name": torch.cuda.get_device_name(),
            "capability": f"{major}.{minor}", "native_bfloat16": major >= 8}


def pick_dtype(requested, info=None, for_training=False):
    """Use the requested dtype, unless the GPU cannot do it quickly.

    bfloat16 needs compute capability 8.0 (Ampere) or newer. On a T4 or other older card
    PyTorch will still run bfloat16, but without tensor cores, which is far slower than
    float16 for the same work.

    FOR SCORING the fallback is safe, and that is measured rather than assumed: the same
    model scored in bfloat16 on an Ampere card and in float16 on a T4 disagreed on 7 of 1273
    WMDP-bio questions (net +3) and 15 of 2094 biomedical MMLU questions (net -3). Individual
    questions flip at the noise level, with no systematic shift either way.

    FOR TRAINING it is not safe, and an earlier version of this docstring claimed otherwise
    -- that the exponent range "matters for training stability but not at these learning
    rates". That was an assumption, and on 30 December 2026 a T4 run falsified it: the
    control arm's fine-tuning loss reached nan by step 24 at learning rate 5e-5. float16's
    smallest normal value is 6.1e-5 and gradients of a 1.5B model routinely fall below it,
    so they flush to zero or overflow AdamW's second moment. bfloat16 carries float32's
    exponent range and does not. July's runs were bfloat16 throughout, so a float16 fine-tune
    would not be reproducing them even if it did converge.

    So with for_training=True this refuses to downgrade silently. The caller must either
    accept bfloat16 at whatever speed the card gives, or say in the config that it really
    wants float16 training and own the consequence.
    """
    info = info or gpu_info()
    if for_training and requested == "bfloat16" and info.get("device") == "cuda" \
            and not info.get("native_bfloat16"):
        raise RuntimeError(
            f"{info.get('name')} (capability {info.get('capability')}) has no native "
            f"bfloat16, and float16 training diverges on a model this size -- a T4 run "
            f"reached loss=nan by step 24. Refusing to swap the dtype under a fine-tune. "
            f"Either run on a card with native bfloat16, or set "
            f"model.allow_fp16_training: true to proceed in float16 with that on record."
        )
    name = requested
    if requested == "bfloat16" and info.get("device") == "cuda" and not info.get("native_bfloat16"):
        name = "float16"
        print(f"[dtype] {info.get('name')} (capability {info.get('capability')}) has no native bfloat16; "
              f"using float16 instead, which is much faster on this card.", flush=True)
    return name, resolve_dtype(name)


def library_versions():
    import accelerate
    import datasets
    import transformers

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
    }
    try:
        import lm_eval

        versions["lm_eval"] = lm_eval.__version__
    except ImportError:
        pass
    commit = git_commit()
    if commit:
        versions["code_commit"] = commit
    return versions


def git_commit():
    """The commit this code is running from, or None outside a checkout.

    Notebooks clone the repository rather than carry their own copy of the source,
    so without this a result file says which libraries produced it but not which
    version of the experiment did.
    """
    import pathlib
    import subprocess

    repo = pathlib.Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    return sha + ("-dirty" if dirty.stdout.strip() else "") if sha else None


def load_model_and_tokenizer(model_id, dtype="bfloat16", device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=resolve_dtype(dtype),
        device_map=device if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model, tokenizer


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def append_experiment_index(row, index_path=None):
    """Append a row (timestamp, phase, config hash, key metric) to the experiments index."""
    index_path = Path(index_path) if index_path else REPO_ROOT / "results" / "experiments_index.jsonl"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "a") as f:
        f.write(json.dumps(row) + "\n")
