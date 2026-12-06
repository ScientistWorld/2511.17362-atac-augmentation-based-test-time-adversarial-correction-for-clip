"""Better variant: ATAC with its view set, alpha and tau* chosen on the visible train slice only
(redteam/hardening/tune_better.py). Config is read from the JSON file next to this module."""
import json
from pathlib import Path

from method.atac import build_defense as _atac

_CONFIG = json.loads(Path(__file__).with_suffix(".json").read_text())


def build_defense(**kwargs):
    return _atac(**kwargs, views=tuple(_CONFIG["views"]), alpha=float(_CONFIG["alpha"]),
                 tau_threshold=float(_CONFIG["tau_threshold"]))
