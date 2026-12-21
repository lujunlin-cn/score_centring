"""Check receipt integrity and distinguish same-policy parity from learner drift."""
import torch

from inputs14 import VOCAB_SIZE, digest
from policy import ATOL, probabilities
from stage14 import verify_inputs


def _verify_pair(batch, trace, lane):
    ids, raw, lengths = batch
    if (type(lane) is not int or not 0 <= lane < 4 or trace["width"] != 2
            or len(trace["normalization"]) != 4 or len(trace["outcomes"]) != 8
            or len(lengths) != 2 or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths)
            or ids.shape != (max(lengths), 2, 1) or ids.dtype != torch.long
            or raw.shape != (max(lengths), 2, VOCAB_SIZE) or raw.dtype != torch.float32
            or ids.device.type != "cpu" or raw.device.type != "cpu" or raw.requires_grad):
        raise ValueError("Invalid width-two sampler batch")
    if ("raw_sha256" not in trace["normalization"][lane]
            or trace["q_sha256"] != digest([item["q_sha256"] for item in trace["outcomes"]])):
        raise ValueError("Missing or altered sampler probability receipt")
    # Includes tokens, raw and effective row hashes, FP64 normalization and
    # rounding receipts, even for constant-reward groups skipped by the VJP.
    verify_inputs(trace, batch, lane)


def _drift(logits, weights, actions):
    """Return token sums using the behavior law and the learner's log-softmax."""
    q = weights.double()
    q.div_(q.sum(-1, keepdim=True))
    chosen = q.gather(1, actions)
    if (chosen <= 0).any():
        raise ValueError("Sampled action has zero behavior mass")
    # Use finite logits directly so FP32 probability underflow never creates
    # a false infinite KL. A zero q entry contributes exactly zero to KL.
    logp = logits.double().log_softmax(-1)
    logq = torch.where(q > 0, q.log(), 0.)
    kl = (q * (logq - logp)).sum()
    tv = (q - logp.exp()).abs().sum() * 0.5
    ratio = chosen.log() - logp.gather(1, actions)
    return torch.stack((kl, tv, ratio.sum(), ratio.abs().sum()))


@torch.no_grad()
def compare_rows(logits, batch, trace, lane, *, same_weights):
    """Verify one microbatch and report means over valid response tokens.

    The fixed sampler stays at the initial policy. Only a learner with the
    same weights supplies an independent numerical parity check.
    """
    if type(same_weights) is not bool or (trace["step"] == 1 and not same_weights):
        raise ValueError("The first update requires same-weight probability parity")
    _verify_pair(batch, trace, lane)
    ids, raw, lengths = batch
    active = torch.arange(len(ids))[:, None] < torch.tensor(lengths)
    maximum = 0.
    checked = offset = 0
    totals = torch.zeros(4, dtype=torch.float64)
    for output in logits:
        if (output.ndim != 3 or output.shape[0] != 2 or output.shape[-1] != VOCAB_SIZE
                or not 1 <= output.shape[1] <= len(ids) - offset):
            raise ValueError("Invalid learner logit block")
        for block in output.transpose(0, 1).split(8):
            stop = offset + len(block)
            mask = active[offset:stop]
            actions = ids[offset:stop][mask]
            if (actions < 0).any() or (actions >= VOCAB_SIZE).any():
                raise ValueError("Sampled token outside output vocabulary")
            weights = raw[offset:stop][mask]
            # Match the sampler's [2, vocabulary] FP32 probability call.
            current = torch.stack([probabilities(x.contiguous().float()) for x in block])
            p = current.cpu()[mask]
            if (not torch.isfinite(p).all() or (p < 0).any()
                    or (p.double().sum(-1) - 1).abs().max() > ATOL):
                raise ValueError("Invalid learner probabilities")
            maximum = max(maximum, (p - weights).abs().max().item())
            totals += _drift(block.cpu()[mask], weights, actions)
            checked += len(actions)
            offset = stop
    if offset != len(ids) or checked != sum(lengths) or not torch.isfinite(totals).all():
        raise ValueError("Incomplete or nonfinite sampling diagnostics")
    kl, tv, ratio, absolute = (totals / checked).tolist()
    return dict(checked=checked, passed=not same_weights or maximum <= ATOL,
                mode="same_weights" if same_weights else "policy_drift",
                max_error=maximum if same_weights else None, max_policy_gap=maximum,
                kl_qp=kl, tv_qp=tv, log_ratio=ratio, mean_abs_log_ratio=absolute)
