# Vendored reference implementations — DO NOT EDIT

These are the **original authors' own** files. `tests/test_baseline_equivalence.py`
checks our ports against them numerically, and a method appears in a table under
its published name only if that check passes. Two earlier ports failed it: a
post-softmax zeroing labelled "AtMan", and a rollout-free layer sum labelled
"Chefer".

Nothing here is covered by this repository's MIT licence. Each file stays under
its upstream terms.

| directory | upstream | licence | shipped here? |
|---|---|---|---|
| `chefer/ExplanationGenerator_DETR.py` | [Transformer-MM-Explainability](https://github.com/hila-chefer/Transformer-MM-Explainability) — Chefer et al., ICCV 2021 | MIT, © 2021 Hila Chefer | yes |
| `gradcam/ViT_explanation_generator.py` | [Transformer-Explainability](https://github.com/hila-chefer/Transformer-Explainability) — Chefer et al., ICCV 2021 | MIT, © 2020 Hila Chefer | yes |
| `atman/` | [AtMan](https://github.com/Aleph-Alpha-Research/AtMan) — Deiseroth et al., NeurIPS 2023 | **CC BY-NC-SA 4.0** | **no — fetch it** |

Full notices: `../THIRD_PARTY_NOTICES.md`.

## AtMan is not redistributed

CC BY-NC-SA 4.0 is NonCommercial and ShareAlike, so those files cannot travel
inside an MIT repository. Fetch them from upstream instead:

```bash
bash reference/fetch_atman.sh
```

The directory it writes is git-ignored, which keeps the two licences from mixing.
Until you run it, the four AtMan checks report `SKIP` and the rest of the gate
still runs. **A skip is not a pass**: `bash/atman_run_gh200.sh` refuses to
produce the AtMan row while those checks are skipped.

`ViT_explanation_generator.py` credits
https://github.com/samiraabnar/attention_flow for `compute_rollout_attention`.

## Our ports are ours

`src/pa_tta/methods/{atman,chefer,gradcam}.py` are independent
reimplementations, written against the papers and checked against these files.
They share no line with the upstream sources — including AtMan's — and are MIT
like the rest of the library. The defaults our AtMan port takes from the
reference `Explainer.__init__` are facts about the method, recorded in that
module's docstring: `suppression_factor=0.1`,
`conceptual_suppression_threshold=0.6`,
`modify_suppression_factor_based_on_cossim=True`, `multiplicative=True`.
