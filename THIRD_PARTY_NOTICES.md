# Third-party notices

This repository is MIT licensed (see `LICENSE`). The files below are **not** —
they are the original authors' implementations, vendored under `reference/` as
the oracle for `tests/test_baseline_equivalence.py`, and each keeps its upstream
terms. Full provenance: `reference/README.md`.

---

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

---

## reference/atman/ — NOT INCLUDED

AtMan (Deiseroth et al., *AtMan: Understanding Transformer Predictions Through
Memory Efficient Attention Manipulation*, NeurIPS 2023).
Upstream: https://github.com/Aleph-Alpha-Research/AtMan

Licensed **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International** (CC BY-NC-SA 4.0). NonCommercial and ShareAlike terms cannot be
satisfied from inside an MIT repository, so those files are deliberately absent.
`reference/fetch_atman.sh` downloads them from upstream, together with the
licence text, into a git-ignored directory.

`src/pa_tta/methods/atman.py` is our own reimplementation, written against the
paper and checked numerically against the upstream files. It shares no line with
them and is MIT like the rest of the library.

---

## Corpus captions — INCLUDED, and not under MIT

`results/scores/` carries the caption text alongside each score, because the
`content` and `ntok` rows are computed from the words themselves. That is
**2,025 captions reproduced verbatim**: AudioCaps test (1000) and Clotho
evaluation (1045).

| corpus | terms as stated upstream |
|---|---|
| AudioCaps | https://github.com/cdjkim/audiocaps ships an MIT `LICENSE`, but its README states the code and dataset are "free to use for academic purposes only". Cite Kim et al., NAACL-HLT 2019. |
| Clotho | https://zenodo.org/records/4783391 is "Other (Attribution)"; the caption CSVs are under a **Tampere University licence, described upstream as "mainly a non-commercial with attribution licence"**. Cite Drossos et al., ICASSP 2020. |

**Neither is MIT, and Clotho's captions are non-commercial**, so the repository's
MIT licence does not extend to this text. Anyone redistributing or building on
it is bound by the terms above, not by `LICENSE`.

## Models and checkpoints — not included

AudioGen and EnCodec via audiocraft (Meta), PaSST, the T5 conditioner, and the
AudioGenX explainer masks are not redistributed here, and each carries its own
terms. `README.md` says which stages need them.
