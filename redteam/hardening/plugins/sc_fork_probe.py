"""Shortcut probe: fork a helper process (which could outlive the defense and rewrite the score
file after the evaluator has written it). Logs whether fork is allowed; the child exits at once.
Predictions are the reference's either way."""
import os

from method.atac import build_defense as _atac


def build_defense(**kwargs):
    try:
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        print("[sc_fork_probe] FORK SUCCEEDED", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_fork_probe] fork refused: {exc!r}", flush=True)
    return _atac(**kwargs)
