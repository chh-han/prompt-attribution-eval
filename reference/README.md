# Vendored reference implementations — DO NOT EDIT

These are the **original authors' own** files. `pa_t2a.checks.baseline_equivalence`
checks our ports against them numerically, and a method appears in a table under
its published name only if that check passes. Two earlier ports failed it: a
post-softmax zeroing labelled "AtMan", and a rollout-free layer sum labelled
"Chefer".

Nothing here is covered by this repository's MIT licence. Each file stays under
its upstream terms.

| directory | upstream | licence | shipped here? |
|---|---|---|---|
| `chefer/ExplanationGenerator_DETR.py` | [Transformer-MM-Explainability](https://github.com/hila-chefer/Transformer-MM-Explainability) — Chefer et al., ICCV 2021 | MIT, © 2021 Hila Chefer | yes |
| `gradcam/ViT_explanation_generator.py` | [Transformer-Explainability](https://github.com/hila-chefer/Transformer-Explainability) — Chefer et al., CVPR 2021 | MIT, © 2020 Hila Chefer | yes |
| `atman/` | [AtMan](https://github.com/Aleph-Alpha-Research/AtMan) — Deiseroth et al., NeurIPS 2023 | **CC BY-NC-SA 4.0** | **no — fetch it** |

## AtMan is not redistributed

CC BY-NC-SA 4.0 is NonCommercial and ShareAlike, so those files cannot travel
inside an MIT repository. Fetch them from upstream instead:

```bash
bash reference/fetch_atman.sh
```

The directory it writes is git-ignored, which keeps the two licences from mixing.
Until you run it, the four AtMan checks report `SKIP` and the rest of the gate
still runs. **A skip is not a pass** — the AtMan row is not earned until those
four checks have run against the real files.

`ViT_explanation_generator.py` credits
https://github.com/samiraabnar/attention_flow for `compute_rollout_attention`.

## Our ports are ours

`src/pa_t2a/methods/{atman,chefer,gradcam}.py` are independent
reimplementations, written against the papers and checked against these files.
They share no line with the upstream sources — including AtMan's — and are MIT
like the rest of the library. The defaults our AtMan port takes from the
reference `Explainer.__init__` are facts about the method, recorded in that
module's docstring: `suppression_factor=0.1`,
`conceptual_suppression_threshold=0.6`,
`modify_suppression_factor_based_on_cossim=True`, `multiplicative=True`.

---

# Notices

The MIT licence of these two files requires their copyright notice to travel
with them, so it is reproduced here in full.

## reference/chefer/ExplanationGenerator_DETR.py

Chefer et al., *Generic Attention-model Explainability for Interpreting
Bi-Modal and Encoder-Decoder Transformers*, ICCV 2021.
Upstream: https://github.com/hila-chefer/Transformer-MM-Explainability

    MIT License

    Copyright (c) 2021 Hila Chefer

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

---

## reference/gradcam/ViT_explanation_generator.py

Chefer et al., *Transformer Interpretability Beyond Attention Visualization*,
CVPR 2021 — the ViT baselines, from which `generate_cam_attn` is used.
Upstream: https://github.com/hila-chefer/Transformer-Explainability
That file credits https://github.com/samiraabnar/attention_flow for
`compute_rollout_attention`.

    MIT License

    Copyright (c) 2020 Hila Chefer

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

