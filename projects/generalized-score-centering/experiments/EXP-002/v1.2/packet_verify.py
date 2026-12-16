"""Mathematical reference for the one-row clock packet, with no model calls.

A check uses binary64 arithmetic on synthetic distributions. The continuous
moment formulas are evaluated separately by deterministic quadrature. Finite
grid enumeration tests the bit layout, decoder permissions and signs.
"""

import argparse
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Packet:
    vocab: int
    bits: int
    ratio: float = 4096.

    def __post_init__(self):
        if self.vocab < 2 or self.bits <= 0 or self.bits % 8 or self.k < 1 or self.ratio <= 1:
            raise ValueError("Invalid packet specification")

    @property
    def k(self):
        return (1 << self.bits) // self.vocab - 2

    @property
    def lower(self):
        return math.log(self.ratio) / (self.ratio - 1)

    @property
    def upper(self):
        return self.lower * self.ratio

    @property
    def h(self):
        return math.log(self.ratio) / self.k

    @property
    def active(self):
        return math.exp(-self.lower) - math.exp(-self.upper)

    def multiplier_moment(self, degree):
        return -math.expm1(-degree * self.h) / (degree * self.h)

    def pack(self, token, bin_id):
        if not 0 <= token < self.vocab or not 0 <= bin_id <= self.k + 1:
            raise ValueError("Invalid token or clock bin")
        return int(token + self.vocab * bin_id).to_bytes(self.bits // 8, "little")

    def unpack(self, payload):
        if len(payload) != self.bits // 8:
            raise ValueError("Invalid packet length")
        index, token = divmod(int.from_bytes(payload, "little"), self.vocab)
        if index > self.k + 1:
            raise ValueError("Unused code point")
        return token, index

    def encode(self, winner, q_winner, clocks, dither):
        """Only the winning probability, winner and public randomness are needed."""
        if not (0 < q_winner <= 1 and 0 <= dither < 1):
            raise ValueError("Invalid public dither or probability")
        time = clocks[winner] / q_winner
        bin_id = self.k + 1
        if self.lower <= time <= self.upper:
            bin_id = math.floor(math.log(time / self.lower) / self.h + dither)
            if not 0 <= bin_id <= self.k:
                raise ArithmeticError("Clock at a numerically ambiguous boundary")
        return self.pack(winner, bin_id)

    def decode(self, payload, p, clocks, dither, gamma):
        """Returns signed coefficients of score vectors. No sampler probabilities."""
        winner, index = self.unpack(payload)
        if len(p) != self.vocab or len(clocks) != self.vocab or not 0 <= dither < 1:
            raise ValueError("Invalid decoder input")
        if not 0 <= gamma <= 1 or not np.all(clocks > 0):
            raise ValueError("Invalid control or nonpositive clock")
        if index == self.k + 1:
            values = np.zeros(self.vocab)
            values[winner] = 1.
            return values
        clock = self.lower * math.exp(self.h * (index - dither))
        deficit = clock * p - clocks
        corrections = np.where(deficit > 0, 1. + deficit, 0.)
        corrections[winner] = max(0., deficit[winner])
        values = gamma * (self.multiplier_moment(1) * p - corrections)
        values[winner] += 1 - gamma * min(1., clock * p[winner] / clocks[winner])
        return values


def check_codes(packet):
    checked = 0
    for code in sorted({0, 1, packet.k // 2, packet.k, packet.k + 1}):
        for token in range(packet.vocab):
            raw = packet.pack(token, code)
            assert packet.unpack(raw) == (token, code)
            checked += 1
    for index in range(packet.k + 2):
        assert packet.unpack(packet.pack(0, index)) == (0, index)
        assert packet.unpack(packet.pack(packet.vocab - 1, index)) == (packet.vocab - 1, index)
    unused = (1 << packet.bits) - packet.vocab * (packet.k + 2)
    for offset in range(unused):
        invalid = ((1 << packet.bits) - 1 - offset).to_bytes(packet.bits // 8, "little")
        try:
            packet.unpack(invalid)
        except ValueError:
            continue
        raise AssertionError("Unused code accepted")
    return {"valid_checks": checked + 2 * (packet.k + 2), "rejected": unused, "k": packet.k}


def dense_check():
    """All clock and dither combinations, with an independent dense evaluation."""
    cases = 0
    regrets = []
    signed = 0
    outside = 0
    for dim in (2, 3, 4):
        packet = Packet(dim, 8, ratio=4.)
        jac = np.column_stack([np.arange(dim), np.arange(dim)**2, np.cos(np.arange(dim))])
        p = np.arange(1., dim + 1)
        p /= p.sum()
        q = p[::-1]
        scores = jac - p @ jac
        for row in itertools.product(range(4), repeat=dim + 1):
            grid = (np.array(row, dtype=float) + .5) / 4.
            clocks = -np.log1p(-grid[:dim])
            u = grid[-1]
            winner = int(np.argmin(clocks / q))
            time = float(np.min(clocks / q))
            active = packet.lower <= time <= packet.upper
            raw = packet.encode(winner, q[winner], clocks, u)
            assert packet.unpack(raw)[0] == winner
            outside += int(not active)
            observed = int(row[-1]) % dim
            for gamma in (0., .375, 1.):
                coefficients = packet.decode(raw, p, clocks, u, gamma)
                signed += int(coefficients.min() < 0)
                target = scores[winner].copy()
                if active:
                    phase = (math.log(time / packet.lower) / packet.h + u) % 1.
                    shrink = math.exp(-packet.h * phase)
                    target *= 1. - gamma * min(1., shrink * p[winner] / q[winner])
                    # The realized scores are p-centered. The dense representation
                    # may include the known multiple of p without changing the VJP.
                    for i in range(dim):
                        margin = time * shrink * p[i] - clocks[i]
                        if margin > 0:
                            target -= gamma * (margin + int(i != winner)) * scores[i]
                error = np.linalg.norm(coefficients @ scores - target)
                assert error < 1e-12
                # Compare the log-softmax and logit backpropagation conventions.
                cotangent = -coefficients + (coefficients.sum() - 1.) * p
                cotangent[observed] += 1.
                assert abs(cotangent.sum()) < 1e-13
                assert np.linalg.norm(cotangent @ jac - (scores[observed] - target)) < 1e-12
                if gamma > 0:
                    naive = -coefficients.copy()
                    naive[observed] += 1.
                    regrets.append(np.linalg.norm(naive @ jac - cotangent @ jac))
                cases += 1
    assert signed > 0 and outside > 0 and max(regrets) > .1
    return {"vjp_checks": cases, "signed": signed, "outside": outside,
            "max_naive_logit_error": round(float(max(regrets)), 8)}


def nodes(low, high, quadrature):
    x, weights = quadrature
    return (low + high + (high - low) * x) / 2, weights * ((high - low) / 2)


def fixed_risk(packet, p, q, scores, gamma, degree):
    """Exact per-score risk decomposition with 1-D quadrature over the dither."""
    weights = np.array(q)
    p = np.array(p)
    # Each group has equal entries, replicated on an integer number of tokens.
    count, rem = divmod(packet.vocab, len(q))
    assert rem == 0
    scores = np.array(scores)
    mu = float(weights @ scores)
    mp = float(p @ scores)
    vq = float(weights @ ((scores - mu)**2))
    active = packet.active
    rho, rho2 = [packet.multiplier_moment(j) for j in (1, 2)]
    v = 1 - packet.lower * packet.upper
    edges = sorted({0., 1.} | {math.log(a / b) / packet.h
                               for a, b in zip(p, weights, strict=True)
                               if 1. < a / b < math.exp(packet.h)})
    integral = gamma**2 * (rho2 - rho**2) * mp**2
    bias = 0.
    quadrature = np.polynomial.legendre.leggauss(degree)
    for a, b in zip(edges, edges[1:]):
        phases, mass = nodes(a, b, quadrature)
        for phase, fraction in zip(phases, mass, strict=True):
            r = math.exp(-packet.h * phase)
            deficit = np.maximum(r * p - weights, 0.)
            f = 1 - gamma * np.minimum(1., r * p / weights)
            mean = float(weights @ (f * scores))
            first = weights @ ((f * scores - mean)**2)
            noise = deficit / count
            # Stable form of 1 - E[exp(-T*noise) | active].
            a_term = -np.expm1(-packet.lower * noise) * math.exp(-packet.lower)
            b_term = -np.expm1(-packet.upper * noise) * math.exp(-packet.upper)
            component = (noise + (a_term - b_term) / active) / (1. + noise)
            second = (count - weights) @ (component * scores**2)
            third = v * (deficit @ scores)**2
            integral += fraction * (first + gamma**2 * (second + third))
            bias += fraction * (mean + gamma * (rho * mp - deficit @ scores) - mu)
    assert abs(bias) < 1e-12
    mse = (1 - active) * vq + active * integral
    t = .5 * abs(p - weights).sum()
    bound = 1 - 2*gamma*rho*(1-t) + gamma**2 * (rho + v*rho2*t*t + (rho2-rho**2)*mp**2)
    assert mse <= (1 - active) + active * bound + 1e-12
    return np.array([mu, vq, mse, mse / vq])


def equal_moment_tables(packet, gamma):
    p = [.0795, .0795, .4205, .4205]
    q = [.001, .001, .499, .499]
    results = []
    for u in ([1, -1, 0, 0], [0, 0, 1 / math.sqrt(499), -1 / math.sqrt(499)]):
        scores = [x/2 + .01 * (int(i < 2) - .159) for i, x in enumerate(u)]
        a, b = [fixed_risk(packet, p, q, scores, gamma, n) for n in (16, 48)]
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
        results.append(b)
    np.testing.assert_allclose(results[0][:2], results[1][:2], rtol=1e-12)
    assert results[0][-1] > 39 and results[1][-1] < .22
    return [{key: round(float(x), 12) for key, x in zip(
        ("target", "mc_variance", "packet_mse", "relative_to_mc"), case, strict=True
    )} for case in results]


def check():
    raw = HERE.joinpath("weighted_tv.json").read_bytes().replace(b"\r\n", b"\n")
    study = json.loads(raw)
    gamma = study["calibration_gamma"]
    hold = study["summaries"]["hold"]["pooled"]
    t = hold["tv_weighted"]
    u = hold["tv2_max"]
    output = {"source_sha256": hashlib.sha256(raw).hexdigest(), "finite_grid": dense_check()}
    for bits in (24, 32):
        packet = Packet(151936, bits)
        checks = check_codes(packet)
        rho, rho2 = [packet.multiplier_moment(j) for j in (1, 2)]
        v = 1 - packet.lower * packet.upper
        worst = 1 - 2*gamma*rho*(1-t) + gamma**2 * (rho + v*rho2*u + (rho2-rho**2))
        checks["unit_table_bound"] = round(1 - packet.active + packet.active * worst, 12)
        checks["equal_moment_tables"] = equal_moment_tables(packet, gamma)
        checks["bytes_on_hold"] = hold["tokens"] * bits // 8
        output[str(bits)] = checks
    return output


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = check()
    if args.check:
        assert output == json.loads(Path(__file__).with_suffix(".json").read_bytes())
    print(json.dumps(output, indent=2, allow_nan=False))
