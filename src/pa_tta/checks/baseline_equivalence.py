"""Our baseline ports vs the ORIGINAL authors' code, on synthetic tensors.

THE RULE THIS ENFORCES
----------------------
A method only appears in a comparison table under its published name if our
implementation is checked against the authors' own code. Two earlier attempts
would have failed this: a post-softmax zeroing labelled "AtMan" (the reference
scales PRE-softmax by 0.1 with a row shift, plus conceptual suppression) and a
layer-sum labelled "Chefer" (the reference rolls out, R += cam @ R).

The reference files are vendored under `reference/` with their source URL so the
check runs offline and the provenance is explicit. Both are pure tensor code, so
equivalence is testable without either model.

    bash scripts/check.sh            # or: python -m pa_tta.checks.baseline_equivalence
    uv run --group dev pytest --pyargs pa_tta.checks.baseline_equivalence

The four AtMan checks need `reference/atman/`, which is CC BY-NC-SA 4.0 and is
not redistributed here; `bash reference/fetch_atman.sh` brings it in. Without it
they report SKIP under either runner, and a skip is not a pass: the AtMan row is
not earned until these four have run against the real files.
"""

import os
import sys

import torch

from pa_tta import paths

from pa_tta.methods.atman import (  # noqa: E402
    atman_scores,
    neighbour_factor,
    similarity_matrix,
    suppression_factors,
)

from unittest import SkipTest  # noqa: E402

# The AtMan oracle is a pair of loose modules, not a package, so its directory
# has to be importable. Nothing else in this repository needs sys.path touched.
sys.path.insert(0, os.path.join(paths.REFERENCE, "atman"))

REF = None
try:
    from manipulate_attention import manipulate_attention_scores as REF_manip  # noqa: E402
    from conceptual_suppression import ConceptualSuppression as REF_CS  # noqa: E402
    REF = True
except ImportError as e:                                     # pragma: no cover
    REF = str(e)
    REF_manip = REF_CS = None


def _need_atman_reference():
    """The AtMan oracle is CC BY-NC-SA 4.0 and is not redistributed here.

    Raising SkipTest rather than letting the missing name surface as a NameError
    is what makes the four checks read as SKIP under pytest as well as under the
    runner at the bottom of this file. A skip is not a pass: the job script that
    produces the AtMan row refuses to run while they are skipped.
    """
    if REF is not True:
        raise SkipTest(f"reference/atman not importable ({REF}); "
                       "run: bash reference/fetch_atman.sh")


# --------------------------------------------------------------- Chefer
import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location(
    "ref_detr", os.path.join(paths.REFERENCE, "chefer",
                             "ExplanationGenerator_DETR.py"))
try:
    REF_DETR = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(REF_DETR)
except Exception as e:                                       # pragma: no cover
    REF_DETR = None
    print(f"(chefer reference unavailable: {e})")

from pa_tta.methods import chefer as CH  # noqa: E402


def _rand_cam(T, J=None, seed=0):
    torch.manual_seed(seed)
    H = 4
    return torch.rand(H, T, J or T)


def test_chefer_avg_heads_matches_reference():
    cam, grad = _rand_cam(6, 5, 1), _rand_cam(6, 5, 2) - 0.5
    assert torch.allclose(CH.avg_heads(cam.clone(), grad.clone()),
                          REF_DETR.avg_heads(cam.clone(), grad.clone()), atol=1e-6)


def test_chefer_handle_residual_matches_reference():
    torch.manual_seed(3)
    R = torch.eye(7) + torch.rand(7, 7) * 0.3
    assert torch.allclose(CH.handle_residual(R.clone()),
                          REF_DETR.handle_residual(R.clone()), atol=1e-6)


def test_chefer_self_rules_match_reference():
    torch.manual_seed(4)
    R_ss, R_sq, cam = torch.eye(5) + torch.rand(5, 5) * .2, torch.rand(5, 3), torch.rand(5, 5)
    a1, b1 = CH.apply_self_attention_rules(R_ss.clone(), R_sq.clone(), cam.clone())
    a2, b2 = REF_DETR.apply_self_attention_rules(R_ss.clone(), R_sq.clone(), cam.clone())
    assert torch.allclose(a1, a2, atol=1e-6) and torch.allclose(b1, b2, atol=1e-6)


def test_chefer_rule10_matches_reference():
    torch.manual_seed(5)
    R_ss = torch.eye(5) + torch.rand(5, 5) * .2
    R_qq = torch.eye(3) + torch.rand(3, 3) * .2
    cam = torch.rand(5, 3)
    for norm in (True, False):
        for self10 in (True, False):
            a = CH.apply_mm_attention_rules(R_ss.clone(), R_qq.clone(), cam.clone(),
                                            apply_normalization=norm,
                                            apply_self_in_rule_10=self10)
            b = REF_DETR.apply_mm_attention_rules(R_ss.clone(), R_qq.clone(), cam.clone(),
                                                  apply_normalization=norm,
                                                  apply_self_in_rule_10=self10)
            assert torch.allclose(a, b, atol=1e-6), (norm, self10)


def test_chefer_identity_encoder_rule10_matches_reference():
    """Our identity-encoder form must equal the reference rule 10 whenever the
    encoder relevance is non-degenerate; the special case exists only because
    handle_residual(I) is 0/0 in the reference."""
    torch.manual_seed(6)
    R_ss = torch.eye(5) + torch.rand(5, 5) * .2
    cam = torch.rand(5, 3)
    for eps in (1e-3, 1e-2, 1e-1):
        R_qq = torch.eye(3) + eps * torch.rand(3, 3)
        ref = REF_DETR.apply_mm_attention_rules(R_ss.clone(), R_qq.clone(), cam.clone())
        ours = torch.matmul(CH.handle_residual(R_ss.clone()).t(),
                            torch.matmul(cam.clone(), CH.handle_residual(R_qq.clone())))
        assert torch.allclose(ours, ref, atol=1e-6), eps
    # and at exactly I our special case must NOT be zero (the bug it fixes)
    out = CH.rule10_with_identity_encoder(R_ss.clone(), cam.clone())
    assert out.abs().max() > 0
    bad = REF_DETR.apply_mm_attention_rules(R_ss.clone(), torch.eye(3), cam.clone())
    assert bad.abs().max() == 0, "reference no longer degenerates at I -- re-check"


def test_chefer_rollout_is_not_a_layer_sum():
    """Guards the exact mistake the first attempt made: without `R += cam @ R`
    the result would be order-independent. The rollout must NOT be."""
    T, J, L = 5, 3, 3
    ss = [torch.rand(T, T) * 0.1 + torch.eye(T) for _ in range(L)]
    sq = [torch.rand(T, J) * (i + 1) for i in range(L)]
    a = CH.relevance(ss, sq)
    b = CH.relevance(ss, sq[::-1])
    assert not torch.allclose(a, b, atol=1e-6), "rollout is order-independent -- it is a sum"


# --------------------------------------------------------------- Grad-CAM
from pa_tta.methods import gradcam as GC  # noqa: E402


def _ref_cam_attn(cam, grad):
    """`generate_cam_attn`'s tensor lines, verbatim, on a ViT-shaped input.

    reference/gradcam/ViT_explanation_generator.py:63-69
    """
    cam = cam[0, :, 0, 1:].reshape(-1, 14, 14)
    grad = grad[0, :, 0, 1:].reshape(-1, 14, 14)
    grad = grad.mean(dim=[1, 2], keepdim=True)
    cam = (cam * grad).mean(0).clamp(min=0)
    cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam


def test_gradcam_attention_matches_reference_on_one_query():
    """ViT reads a single (CLS) query row. Ours must reduce to that exactly."""
    torch.manual_seed(7)
    H, N = 6, 196
    A = torch.rand(1, H, 2, N + 1)
    dA = torch.randn(1, H, 2, N + 1) * 0.01
    ref = _ref_cam_attn(A.clone(), dA.clone()).reshape(-1)          # (196,)
    ours = GC.cam_from_attention(A[0, :, 0:1, 1:].clone(), dA[0, :, 0:1, 1:].clone())
    assert torch.allclose(ours, ref, atol=1e-6), (ours - ref).abs().max()


def test_gradcam_alpha_is_pooled_not_elementwise():
    """Guards the exact confusion this row exists to avoid: Grad-CAM pools the
    gradient into one scalar per head; `dL/dm` multiplies elementwise."""
    torch.manual_seed(8)
    A = torch.rand(4, 3, 9)
    dA = torch.randn(4, 3, 9)
    pooled = GC.cam_from_attention(A, dA, normalize=False)
    elementwise = (A * dA).clamp(min=0).mean(0).mean(0)
    assert not torch.allclose(pooled, elementwise, atol=1e-6)


def test_gradcam_embedding_shapes_and_relu():
    torch.manual_seed(9)
    E, dE = torch.randn(11, 32), torch.randn(11, 32)
    c = GC.cam_from_embedding(E, dE)
    assert c.shape == (11,) and float(c.min()) >= 0 and float(c.max()) <= 1


def test_operator_matches_reference():
    """S -> (S - rowmin) * F, against `manipulate_attention_scores`."""
    _need_atman_reference()
    torch.manual_seed(0)
    B, H, T, J = 2, 3, 5, 7
    scores = torch.randn(B, H, T, J) * 3          # deliberately includes negatives
    fac = torch.ones(B, 1, T, J)
    fac[:, :, :, 2] = 0.1                          # suppress key 2
    ours = atman_scores(scores, fac[:, :, :1, :])  # our factors are (B,1,1,J)
    ref = REF_manip(attention_scores=scores.clone(),
                    attention_mask=torch.ones(B, 1, T, J, dtype=torch.bool),
                    modified_causal_attention_mask=fac,
                    multiplicative=True, apply_softmax=False)
    assert torch.allclose(ours, ref, atol=1e-6), (ours - ref).abs().max()


def test_order_of_the_global_scale_does_not_matter():
    """Reference manipulates before 1/sqrt(d); audiocraft hands us scaled scores.
    The operator commutes with a positive global constant, which is why applying
    it downstream is the same method and not an approximation."""
    torch.manual_seed(1)
    s = torch.randn(1, 2, 4, 6) * 2
    f = torch.ones(1, 1, 1, 6)
    f[..., 3] = 0.1
    c = 1 / 8 ** 0.5
    assert torch.allclose(atman_scores(s * c, f), c * atman_scores(s, f), atol=1e-6)


def test_similarity_matrix_matches_reference():
    _need_atman_reference()
    torch.manual_seed(2)
    emb = torch.randn(1, 9, 16)
    cs = REF_CS(embeddings=emb, similarity_threshold=0.6,
                modify_suppression_factor_based_on_cossim=True)
    assert torch.allclose(similarity_matrix(emb[0]), cs.similarity_matrix, atol=1e-6)


def test_neighbour_factor_matches_reference():
    _need_atman_reference()
    cs = REF_CS(embeddings=torch.randn(1, 4, 8), similarity_threshold=0.6,
                modify_suppression_factor_based_on_cossim=True)
    for cos in (-0.5, 0.0, 0.25, 0.6, 0.99, 1.0):
        ref = cs.get_suppression_factor_from_cosine_similarity(
            suppression_factor=0.1, cosine_similarity=torch.tensor(cos))
        ours = neighbour_factor(0.1, cos, modify_by_cossim=True)
        assert abs(float(ref) - ours) < 1e-6, (cos, float(ref), ours)


def test_conceptual_suppression_matches_reference():
    """Our (J,) factor vector vs the reference's config expansion."""
    _need_atman_reference()
    torch.manual_seed(3)
    J = 8
    emb = torch.randn(1, J, 12)
    emb[0, 5] = emb[0, 2] + 0.01 * torch.randn(12)      # force a near-duplicate
    cs = REF_CS(embeddings=emb, similarity_threshold=0.6,
                modify_suppression_factor_based_on_cossim=True)
    for target in range(J):
        cfg = [{"suppression_token_index": [-1], "suppression_factor": [1.0]},
               {"suppression_token_index": [target], "suppression_factor": [0.1]}]
        new = cs.modify_configs(cfg)[1]
        ref = torch.ones(J)
        for idx, fa in zip(new["suppression_token_index"], new["suppression_factor"]):
            ref[idx] = fa
        ours = suppression_factors(J, target, embeddings=emb[0], factor=0.1,
                                   threshold=0.6, modify_by_cossim=True)
        assert torch.allclose(ours, ref, atol=1e-6), (target, ours, ref)


def test_conceptual_off_is_single_token():
    f = suppression_factors(6, 3, embeddings=torch.randn(6, 4), conceptual=False)
    assert f[3] == 0.1 and (f[[0, 1, 2, 4, 5]] == 1).all()


def main() -> int:                                          # pragma: no cover
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    bad, skipped = 0, 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except SkipTest as e:
            skipped += 1
            print(f"  SKIP  {name}: {e}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - bad - skipped}/{len(tests)} passed"
          + (f", {skipped} skipped" if skipped else ""))
    if skipped:
        print(f"  the AtMan reference is not importable ({REF}).\n"
              "  bash reference/fetch_atman.sh  fetches it; the files are "
              "CC BY-NC-SA 4.0 and are\n  deliberately not redistributed here.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
