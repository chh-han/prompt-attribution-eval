"""The single place where a stored key, a code identifier and a paper label meet.

Stored result files are evidence and keep the keys they were written with; the
translation happens on the way in. Unknown keys raise rather than default,
because a silent miss here changes a published number.
"""

from __future__ import annotations

METHOD_FROM_STORED = {
    "phi": "phi",
    "eq2_occl": "loo_post_softmax",
    "atman_nc": "atman_target_only",
    "atman": "atman_neighbours",
    "agx": "audiogenx",
    "chefer": "chefer",
    "gradcam_a": "gradcam_a",
    "gradcam_e": "gradcam_e",
    "content": "content",
    "ntok": "ntok",
    "random": "random",
}

METRIC_FROM_STORED = {"tgt_drop": "cpd", "d": "ed", "fid": "fid", "kl": "kl"}

LABEL = {
    "phi": "phi (exact LOO)",
    "loo_post_softmax": "LOO, post-softmax mask",
    "atman_target_only": "AtMan, target word only",
    "atman_neighbours": "AtMan, target word and its neighbours",
    "audiogenx": "AudioGenX",
    "chefer": "Chefer",
    "gradcam_a": "Grad-CAM-a",
    "gradcam_e": "Grad-CAM-e",
    "content": "content",
    "ntok": "ntok",
    "random": "random",
    "cpd": "CPD",
    "ed": "ED",
    "fid": "Fid",
    "kl": "KL",
}

# phi and the two operators that answer phi's question under a different removal.
REFERENCE_POINTS = ("phi", "loo_post_softmax", "atman_target_only")
# predictors that read the prompt and nothing else.
PROMPT_ONLY = ("content", "ntok", "random")

AGREEMENT_ORDER = ("phi", "atman_target_only", "loo_post_softmax", "atman_neighbours",
                   "audiogenx", "chefer", "content", "ntok", "gradcam_a", "gradcam_e",
                   "random")
REGENERATION_ORDER = ("phi", "atman_neighbours", "chefer", "audiogenx",
                      "gradcam_a", "gradcam_e")
METRICS = ("cpd", "ed", "fid", "kl")

_STORED_FROM_METHOD = {v: k for k, v in METHOD_FROM_STORED.items()}
_STORED_FROM_METRIC = {v: k for k, v in METRIC_FROM_STORED.items()}


def method(stored_key: str) -> str:
    try:
        return METHOD_FROM_STORED[stored_key]
    except KeyError:
        raise KeyError(f"unknown method key {stored_key!r}; "
                       f"known: {sorted(METHOD_FROM_STORED)}") from None


def metric(stored_key: str) -> str:
    try:
        return METRIC_FROM_STORED[stored_key]
    except KeyError:
        raise KeyError(f"unknown metric key {stored_key!r}; "
                       f"known: {sorted(METRIC_FROM_STORED)}") from None


def stored_method(name: str) -> str:
    try:
        return _STORED_FROM_METHOD[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}") from None


def stored_metric(name: str) -> str:
    try:
        return _STORED_FROM_METRIC[name]
    except KeyError:
        raise KeyError(f"unknown metric {name!r}") from None


def label(name: str) -> str:
    try:
        return LABEL[name]
    except KeyError:
        raise KeyError(f"no paper label for {name!r}") from None
