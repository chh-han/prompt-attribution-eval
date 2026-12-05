"""AudioGen adapter — runs the validated JoPA core on a text-to-AUDIO model.

WHY THIS EXISTS
---------------
AudioGenX's Table 1 confounds the objective with the perturbation strategy:

                      likelihood objective        latent objective
    single token      AtMan (≈ random)            —
    joint mask        **empty**                   AudioGenX
    combinatorial     JoPA (text models only)     **empty**

AudioGenX attributes AtMan's weakness to "single-token perturbation ... may
overlook interactions between multiple tokens", but never tests a likelihood
objective with a JOINT search. This adapter fills that cell on AudioGen: JoPA's
published objective and search, unchanged, on an audio-token generator.

FAITHFUL TO THE PAPER
---------------------
JoPA's objective is the teacher-forced likelihood of the FIXED output y:
    L(m) = p(y|x) - p(y|m (*) x),  |m|_1 = T-k
so this uses the FULL audio prefix, not a one-token context. The core contract
wants that as a geometric-mean probability (JOPA_AUDIT §3: never length-sum the
log-probs, or thousands of audio tokens swallow the signal).

Masking uses the model's own `text_mask` hook — the post-softmax cross-attention
multiply that AudioGenX itself uses (attention.py), so the intervention is
identical to the one the comparison method applies.

COST
----
A full-sequence forward needs a causal mask. audiocraft signals causality to its
own scaled_dot_product_attention via a non-None `attn_mask`; upstream obtains it
from xformers' LowerTriangularMask, which is absent here, and a previous session's
ImportError fallback set it to None — silently breaking every S>1 call and forcing
a 253-step loop (74 min/caption for a 200-swap search). `install_causal_shim()`
restores the signal. Verified (probe_fullseq_equiv): identical search decisions on
every mask pair whose likelihood gap exceeds path noise (35/35; the one flip was a
0.043-nat near-tie against 0.30 noise), signal/noise 373x, 137x faster
-> 32 s/caption.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import AttributionModel, Instance

_SHIM_DONE = False


def install_causal_shim():
    """Let S>1 forwards run without xformers. audiocraft's own SDPA builds the
    causal mask itself from `is_causal`; `_get_mask` only has to return a
    non-None sentinel. No attention math is changed by this."""
    global _SHIM_DONE
    if _SHIM_DONE:
        return
    import audiocraft.modules.transformer as tmod

    orig = tmod.StreamingMultiheadAttention._get_mask

    def patched(self, current_steps, device, dtype):
        if self.memory_efficient and current_steps > 1 and not self._streaming_state:
            return True
        return orig(self, current_steps, device, dtype)

    tmod.StreamingMultiheadAttention._get_mask = patched
    _SHIM_DONE = True


def _detach_conditions(cond):
    """Detach every tensor in audiocraft's condition structure (dict of
    (embedding, mask) tuples), so no graph is retained across backward calls."""
    if torch.is_tensor(cond):
        return cond.detach()
    if isinstance(cond, dict):
        return {k: _detach_conditions(v) for k, v in cond.items()}
    if isinstance(cond, (list, tuple)):
        out = [_detach_conditions(v) for v in cond]
        return type(cond)(out) if isinstance(cond, tuple) else out
    return cond


class AudioGenInstance(Instance):
    def __init__(self, caption, seq, tg, valid, cond_tensors, text_ids, n_text):
        self.caption = caption
        self.seq = seq                  # [1, K, S] teacher-forcing input
        self.tg = tg                    # [K, S] next-token targets, clamped to vocab
        self.valid = valid              # [K, S] bool: real tokens (drops delay pads)
        self.cond_tensors = cond_tensors
        self.text_ids = text_ids        # for decode_maskable
        self.n_text = n_text


class AudioGenAdapter(AttributionModel):
    """JoPA on AudioGen. `loss` = geometric-mean reproduction probability of the
    fixed audio-token sequence; lower means the masked text mattered more."""

    def __init__(self, explainer=None, model_name="facebook/audiogen-medium",
                 duration=5, cfg_coef=None, device=None):
        install_causal_shim()
        if explainer is None:
            from audiocraft.models import AudioGen, Explainer, MusicGen
            # MusicGen-medium is architecturally identical to AudioGen-medium
            # (48 layers, dim 1536, 24 heads, norm_first, no layer_scale, no
            # attention bias, delay pattern -- verified by
            # measured separately on MusicGen, which this repository does not carry), and `Explainer` only touches
            # `frame_rate`, `compression_model` and `_prepare_tokens_and_attributes`,
            # which both expose. Sharing ONE adapter matters for the comparison:
            # any R_t difference between the models must not be a code difference.
            cls = MusicGen if "musicgen" in model_name else AudioGen
            model = cls.get_pretrained(model_name)
            explainer = Explainer(model, model.lm)
            explainer.duration = duration
        self.explainer = explainer
        self.lm = explainer.lm if hasattr(explainer, "lm") else explainer.audiogen.lm
        self.card = self.lm.card
        self.cfg = (cfg_coef if cfg_coef is not None
                    else explainer.generation_params.get("cfg_coef", 3.0))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------------------------------------------------------- prepare
    def prepare(self, caption, sequence=None) -> AudioGenInstance:
        """`sequence` [1,K,S+1] or [K,S+1]: the fixed target y. If omitted it is
        generated here (so JoPA can be run on any caption, not only on the
        AudioGenX corpus)."""
        from audiocraft.modules.conditioners import ClassifierFreeGuidanceDropout

        if sequence is None:
            with torch.no_grad():
                sequence, _, _ = self.explainer.generate_with_mask([caption])
        seq = sequence if sequence.dim() == 3 else sequence.unsqueeze(0)
        seq = seq.to(self.device)
        if seq.shape[0] != 1:
            seq = seq[:1]

        # The text conditioning is FIXED; only the mask carries grad. Building it
        # under no_grad and detaching is required, not cosmetic: the core calls
        # backward() once per k and per swap, and a retained T5/condition-provider
        # graph is freed by the first backward -> "backward through the graph a
        # second time" on the next call. (adapters/musicgen.py hit this too.)
        with torch.no_grad():
            attributes, _ = self.explainer.prepare_tokens_and_attributes([caption])
            null_attr = ClassifierFreeGuidanceDropout(p=1.0)(attributes)
            tokenized = self.lm.condition_provider.tokenize(attributes + null_attr)
            cond_tensors = _detach_conditions(self.lm.condition_provider(tokenized))

        emb = self.explainer.get_token_emb(caption).squeeze()
        n_text = emb.shape[0]
        text_ids = self.explainer.split_token(caption)

        targets = seq[0, :, 1:]                       # predict token t+1 from t
        return AudioGenInstance(
            caption=caption,
            seq=seq[:, :, :-1],
            tg=targets.clamp(max=self.card - 1),
            valid=targets < self.card,                # delay-pattern pads excluded
            cond_tensors=cond_tensors,
            text_ids=text_ids,
            n_text=n_text,
        )

    @torch.no_grad()
    def conditions(self, caption):
        """Condition tensors for a caption encoded from its string, with the null
        half classifier-free guidance needs. Re-encoding a caption with words
        deleted from the string is the removal that moves the surviving words."""
        from audiocraft.modules.conditioners import ClassifierFreeGuidanceDropout
        attributes, _ = self.explainer.prepare_tokens_and_attributes([caption])
        null_attr = ClassifierFreeGuidanceDropout(p=1.0)(attributes)
        tokenized = self.lm.condition_provider.tokenize(attributes + null_attr)
        return _detach_conditions(self.lm.condition_provider(tokenized))

    def n_maskable(self, inst: AudioGenInstance) -> int:
        return int(inst.n_text)

    # ------------------------------------------------- the one model-specific bit
    def reproduction_logprobs(self, inst: AudioGenInstance,
                              mask: torch.Tensor) -> torch.Tensor:
        """Per-target-token log p(y_t | y_<t, masked text). Differentiable wrt mask.

        The mask multiplies the post-softmax cross-attention weights of the
        CONDITIONAL branch only (attention.py applies it to attn_weight[:B]),
        which is exactly AudioGenX's Eq.2 intervention.
        """
        m = mask.to(self.device).reshape(1, -1)            # (1, n_text) conditional half
        seq2 = torch.cat([inst.seq, inst.seq], dim=0)      # CFG: cond + null
        with self.explainer.autocast:
            all_lg, _ = self.lm(seq2, conditions=[],
                                condition_tensors=inst.cond_tensors, text_mask=m)
        cond, uncond = all_lg.split(1, dim=0)
        logits = (uncond + (cond - uncond) * self.cfg)[0].float()   # (K,S,card)
        lp = F.log_softmax(logits, dim=-1)
        S = lp.shape[1]
        tgt = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)   # (K,S)
        return tgt[inst.valid[:, :S]]                                   # [T_valid]

    def loss(self, inst: AudioGenInstance, mask: torch.Tensor) -> torch.Tensor:
        """Geometric-mean reproduction probability (JOPA_AUDIT §3 — never sum the
        log-probs: thousands of audio tokens would swallow the text signal)."""
        return torch.exp(self.reproduction_logprobs(inst, mask).mean())

    def decode_maskable(self, inst: AudioGenInstance, idx) -> list[str]:
        # `conditioners` is an nn.ModuleDict -> index with [], not attribute access
        tokenizer = self.lm.condition_provider.conditioners["description"].t5_tokenizer
        ids = inst.text_ids["input_ids"][0]
        return [tokenizer.decode([int(ids[i])]) for i in idx]
