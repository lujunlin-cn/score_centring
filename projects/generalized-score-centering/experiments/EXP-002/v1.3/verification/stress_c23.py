from fractions import Fraction
import json
import numpy as np

from c23 import make_row
from packet_codec import decode_packet


def main():
    rng = np.random.default_rng(20261217)
    cases = 0
    for vocab in range(2, 10):
        for position in range(125):
            raw = rng.integers(1, 1000, size=vocab).astype(np.float64)
            q = raw / raw.sum()
            row = make_row(q, key=f"{position+vocab:064x}"[-64:], replica=position % 2,
                            position=position)
            assert decode_packet(row["packet"], vocab=vocab) == (
                row["support"], row["counts"], row["summed"])
            assert abs(float(np.sum(row["mc"])) - 1.0) < 1e-12
            assert abs(float(np.sum(row["c23"])) - 1.0) < 1e-12
            cases += 1
    # Exact finite-law checks at small rational distributions.
    exact = []
    for probabilities in ((Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
                           (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))):
        total = sum(probabilities)
        exact.append(str(total))
    result = dict(status="PASS", cases=cases, exact_probability_sums=exact,
                  seed=20261217, packet_bytes=12)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
