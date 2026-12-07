"""Independent paged SDPA reference and the explicit BF16 acceptance policy.

BF16 budgets are dimensionless: max error scaled by the largest reference
logit, relative L2 error <= 4*eps, and KL(reference || candidate) <= eps nats.
Argmax must agree when the reference top-two gap exceeds 4*eps times its
magnitude. Near ties are counted, not silently treated as exact matches.
These are acceptance budgets, not a bound on arbitrary deep-network rounding.
"""

import torch
import torch.nn.functional as F

from infercraft.attention.naive import sdpa_attention


BF16_EPS = torch.finfo(torch.bfloat16).eps
BF16_RELATIVE_BUDGET = 4 * BF16_EPS
BF16_KL_BUDGET = BF16_EPS
BF16_RANK_GAP = 4 * BF16_EPS


class PagedSDPAReference:
    def forward(self, q, k, v, meta, *, layer_idx, kv_cache):
        kc = kv_cache.k_cache(layer_idx).flatten(0, 1)
        vc = kv_cache.v_cache(layer_idx).flatten(0, 1)
        kc.index_copy_(0, meta.slot_mapping, k)
        vc.index_copy_(0, meta.slot_mapping, v)
        starts = meta.query_start_loc.tolist()
        outputs = []
        for i, length in enumerate(meta.seq_len.tolist()):
            positions = torch.arange(length, device=q.device)
            slots = meta.block_table[i, positions // kv_cache.block_size].long()*kv_cache.block_size
            slots += positions % kv_cache.block_size
            query, key, value = q[starts[i]:starts[i+1]], kc[slots], vc[slots]
            query_len = len(query)
            if query_len == 1 or query_len == length:
                result = sdpa_attention(query, key, value, is_causal=query_len > 1)
            else:
                repeat = q.shape[1] // k.shape[1]
                key, value = [x.repeat_interleave(repeat, dim=1).transpose(0, 1).unsqueeze(0)
                              for x in (key, value)]
                mask = positions[None, :] <= (length-query_len+torch.arange(query_len, device=q.device))[:, None]
                result = F.scaled_dot_product_attention(
                    query.transpose(0, 1).unsqueeze(0), key, value, attn_mask=mask
                ).squeeze(0).transpose(0, 1)
            outputs.append(result.flatten(1))
        return torch.cat(outputs)


def assert_bf16_stability(testcase, candidate, reference, context=""):
    testcase.assertEqual(candidate.shape, reference.shape, context)
    testcase.assertEqual(candidate.ndim, 2, context)
    testcase.assertGreater(candidate.shape[0], 0, context)
    testcase.assertGreaterEqual(candidate.shape[1], 2, context)
    testcase.assertTrue(bool(torch.isfinite(candidate).all()), f"{context}: nonfinite candidate")
    testcase.assertTrue(bool(torch.isfinite(reference).all()), f"{context}: nonfinite reference")
    got, ref = candidate.float(), reference.float()
    delta = got-ref
    scale = ref.abs().amax(-1).clamp_min(1.)
    scaled_max = delta.abs().amax(-1)/scale
    relative_l2 = torch.linalg.vector_norm(delta, dim=-1)/torch.linalg.vector_norm(ref, dim=-1).clamp_min(1.)
    log_ref, log_got = ref.log_softmax(-1), got.log_softmax(-1)
    kl = F.kl_div(log_got, log_ref, log_target=True, reduction="none").sum(-1).clamp_min(0.)
    testcase.assertLessEqual(scaled_max.max().item(), BF16_RELATIVE_BUDGET, f"{context}: scaled max error")
    testcase.assertLessEqual(relative_l2.max().item(), BF16_RELATIVE_BUDGET, f"{context}: relative L2 error")
    testcase.assertLessEqual(kl.max().item(), BF16_KL_BUDGET, f"{context}: KL divergence")

    top = ref.topk(2).values
    margin = top[:, 0]-top[:, 1]
    stable = margin > BF16_RANK_GAP*top.abs().amax(-1).clamp_min(1.)
    changed = got.argmax(-1) != ref.argmax(-1)
    testcase.assertFalse(bool((stable & changed).any()), f"{context}: well-separated argmax changed")
    return {
        "scaled_max_error": scaled_max.max().item(),
        "relative_l2_error": relative_l2.max().item(), "kl": kl.max().item(),
        "stable_rows": stable.sum().item(), "near_tie_rows": (~stable).sum().item(),
        "near_tie_changes": ((~stable) & changed).sum().item(),
    }
