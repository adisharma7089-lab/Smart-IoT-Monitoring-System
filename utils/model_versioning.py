"""
utils/model_versioning.py
Model versioning utility — adds trained_at timestamp and config_hash to
every checkpoint saved by the platform.

IMPROVEMENT: Without versioning, loading a stale model after a config change
is silent — the model runs but produces results from a different config.
This utility detects that mismatch at load time.

Usage
-----
Saving:
    from utils.model_versioning import stamp_checkpoint, save_versioned
    save_versioned({"model_state": ..., "config": cfg}, "outputs/models/m1.pkl")

Loading:
    from utils.model_versioning import load_versioned
    checkpoint = load_versioned("outputs/models/m1.pkl", current_config=cfg)
    # Logs a WARNING if config has changed since training.

Torch models (.pt):
    save_versioned(torch_checkpoint_dict, path)   # works for both .pkl and .pt

Sklearn models (.pkl via joblib):
    save_versioned(sklearn_checkpoint_dict, path)
"""

import hashlib
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger("ModelVersioning")


def _config_hash(config: Any) -> str:
    """Stable, order-independent hash of any JSON-serialisable config."""
    try:
        serialised = json.dumps(config, sort_keys=True, default=str)
        return hashlib.sha256(serialised.encode()).hexdigest()[:12]
    except Exception:
        return "unknown"


def stamp_checkpoint(checkpoint: Dict, config: Any = None) -> Dict:
    """
    Add versioning metadata to a checkpoint dict (in-place + return).

    Parameters
    ----------
    checkpoint : dict — the checkpoint to stamp
    config     : any JSON-serialisable config (optional)

    Returns
    -------
    The same dict with added keys:
        _trained_at   : ISO-format UTC timestamp
        _config_hash  : 12-char hex hash of the config
    """
    checkpoint["_trained_at"]  = datetime.utcnow().isoformat() + "Z"
    checkpoint["_config_hash"] = _config_hash(config) if config is not None else "no_config"
    return checkpoint


def save_versioned(checkpoint: Dict, path: str, config: Any = None):
    """
    Stamp + save a checkpoint. Detects format from file extension:
      .pt / .pth  → torch.save
      .pkl        → joblib.dump
      .json       → json.dump

    Parameters
    ----------
    checkpoint : dict
    path       : output path
    config     : config dict to hash (optional but recommended)
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stamped = stamp_checkpoint(dict(checkpoint), config)

    ext = os.path.splitext(path)[1].lower()
    if ext in (".pt", ".pth"):
        import torch
        torch.save(stamped, path)
    elif ext == ".pkl":
        import joblib
        joblib.dump(stamped, path)
    elif ext == ".json":
        with open(path, "w") as f:
            json.dump(stamped, f, indent=2, default=str)
    else:
        # Default: try joblib
        import joblib
        joblib.dump(stamped, path)

    logger.info(f"Saved versioned checkpoint → {path}  "
                f"(trained_at={stamped['_trained_at']}, hash={stamped['_config_hash']})")


def load_versioned(path: str, current_config: Any = None) -> Dict:
    """
    Load a versioned checkpoint and warn if the config has changed.

    Parameters
    ----------
    path           : path to checkpoint file
    current_config : current config to compare against (optional)

    Returns
    -------
    checkpoint dict
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pt", ".pth"):
        import torch
        checkpoint = torch.load(path, map_location="cpu")
    elif ext == ".pkl":
        import joblib
        checkpoint = joblib.load(path)
    elif ext == ".json":
        with open(path) as f:
            checkpoint = json.load(f)
    else:
        import joblib
        checkpoint = joblib.load(path)

    trained_at   = checkpoint.get("_trained_at",  "unknown")
    stored_hash  = checkpoint.get("_config_hash", "unknown")

    if current_config is not None and stored_hash != "unknown":
        current_hash = _config_hash(current_config)
        if current_hash != stored_hash:
            logger.warning(
                f"Config mismatch for {os.path.basename(path)}: "
                f"model was trained with config hash {stored_hash} "
                f"but current config hash is {current_hash}. "
                f"Consider retraining. (trained_at={trained_at})"
            )
        else:
            logger.info(f"Loaded {os.path.basename(path)} — config matches (hash={stored_hash}, trained_at={trained_at})")
    else:
        logger.info(f"Loaded {os.path.basename(path)} — trained_at={trained_at}")

    return checkpoint


def check_all_models(model_dir: str = "outputs/models", current_config: Any = None):
    """
    Scan a directory and report versioning status of all checkpoint files.
    Useful to run at startup to detect any stale models.

    Parameters
    ----------
    model_dir      : directory to scan
    current_config : current config to compare hashes against
    """
    supported = {".pt", ".pth", ".pkl", ".json"}
    found     = False
    for fname in sorted(os.listdir(model_dir)):
        fpath = os.path.join(model_dir, fname)
        if os.path.splitext(fname)[1].lower() not in supported:
            continue
        found = True
        try:
            load_versioned(fpath, current_config)
        except Exception as e:
            logger.warning(f"Could not read {fname}: {e}")
    if not found:
        logger.info(f"No model checkpoints found in {model_dir}")


# ── Drop-in patch for existing save() methods ────────────────────────────────
# Monkey-patch helper: wrap any save() call to add versioning without rewriting
# the module.  Add this near the top of main.py if you want versioning without
# touching every module file:
#
#   from utils.model_versioning import patch_torch_save
#   patch_torch_save()
#
def patch_torch_save(config: Any = None):
    """
    Monkey-patches torch.save to automatically stamp every checkpoint dict
    with _trained_at and _config_hash.  Call once at startup.
    """
    import torch
    _original_save = torch.save

    def _patched_save(obj, f, *args, **kwargs):
        if isinstance(obj, dict):
            stamp_checkpoint(obj, config)
        _original_save(obj, f, *args, **kwargs)

    torch.save = _patched_save
    logger.info("torch.save patched — all saved checkpoints will include versioning metadata.")