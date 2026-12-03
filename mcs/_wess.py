"""
Locate and import the wess_hmm regime inference engine.

The Market Coherence Dashboard is an add-on: it does not ship its own
HMM + Wasserstein model. It reuses `hybrid_regime_infer` and the trained
model files from the wess_hmm project:

    https://github.com/kratu/wess_hmm

Lookup order for the wess_hmm folder:
    1. WESS_HMM_PATH environment variable
    2. a sibling folder named `wess_hmm` next to this project
"""

from __future__ import annotations

import os
import sys

WESS_HMM_URL = "https://github.com/kratu/wess_hmm"

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)


def _candidate_paths() -> list[str]:
    paths = []
    env = os.environ.get("WESS_HMM_PATH")
    if env:
        paths.append(os.path.abspath(os.path.expanduser(env)))
    paths.append(os.path.abspath(os.path.join(_PROJECT_ROOT, "..", "wess_hmm")))
    return paths


def _find_wess_hmm() -> str:
    tried = []
    for path in _candidate_paths():
        tried.append(path)
        if os.path.isfile(os.path.join(path, "hybrid_regime_infer.py")):
            return path
    raise ImportError(
        "wess_hmm was not found. The Market Coherence Dashboard is an add-on and "
        f"requires wess_hmm ({WESS_HMM_URL}).\n"
        "Clone it next to this project, or set WESS_HMM_PATH to its folder.\n"
        "Looked in:\n  " + "\n  ".join(tried)
    )


WESS_HMM_PATH = _find_wess_hmm()

# wess_hmm is a folder of scripts, not a package. Its pickled models refer to
# its own top-level module names, so the folder itself must be importable.
# Appended (not prepended) so wess_hmm's own config.py never shadows this
# project's config.py.
if WESS_HMM_PATH not in sys.path:
    sys.path.append(WESS_HMM_PATH)

import hybrid_regime_infer as infer  # noqa: E402

for _f in ("regime_hmm.pkl", "regime_scaler.pkl", "regime_wasserstein.pkl"):
    if not os.path.isfile(os.path.join(WESS_HMM_PATH, "data", _f)):
        raise ImportError(
            f"wess_hmm found at {WESS_HMM_PATH}, but data/{_f} is missing. "
            f"Re-clone {WESS_HMM_URL} or train the models with hybrid_wes_hmm_trainer.py."
        )

__all__ = ["infer", "WESS_HMM_PATH", "WESS_HMM_URL"]
