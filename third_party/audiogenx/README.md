# AudioGenX — patches, not a copy

Every GPU stage runs AudioGen through [AudioGenX](https://github.com/hjkng/audiogenX)
(Kang et al., AAAI 2025): its fork of audiocraft adds the post-softmax `text_mask`
that the regeneration axis uses, and its explainer produces the AudioGenX masks.
The repository states no licence, so it is not redistributed here.
`scripts/setup_audiogenx.sh` clones it at the commit the paper used and applies
the two patches in this directory.

| patch | what it changes | why |
|---|---|---|
| `transformer.patch` | `audiocraft/modules/transformer.py`: the xformers imports become optional, and two `torch.Optional` annotations become `typing.Optional` | xformers has no aarch64 wheel and audiocraft's default attention backend is torch anyway; newer torch no longer exposes `torch.Optional`. No attention computation changes. |
| `explain_fast.patch` | applied to a copy of upstream `explain.py`, giving `explain_fast.py`: a caption range (`--start/--end`), the `clotho` corpus, and the output directory `results/<ds>_fast/` | so the explainer can be split across GPUs. The method, the hyperparameters and the code path are upstream's. |

The AudioGenX repository also omits several audiocraft modules its own imports need
(`audiocraft/data`, `losses`, `metrics`, `grids`, ...). The setup script restores
them from [audiocraft](https://github.com/facebookresearch/audiocraft) at commit
`ab95eeb`, the 1.2.0a1 revision the fork matches, without overwriting any file the
fork changed. audiocraft's code is MIT-licensed.

The tree this produces was checked file by file against the one the scores were
measured with: identical apart from comments and one unreachable statement.
