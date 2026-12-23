"""Per-question EXP-003 v0.5 Gram checks, also run before publishing a group."""

from fractions import Fraction
import math

import numpy as np

from messages import LABELS


PSD_TOLERANCE = 1e-9


def _checked_matrix(raw, mixed):
    matrix = np.asarray(raw, dtype=object)
    if matrix.shape != (len(LABELS), len(LABELS)) or any(
        isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating))
        for x in matrix.flat
    ):
        raise ValueError("Expected a numeric 13 by 13 Gram in frozen label order")
    gram = matrix.astype(np.float64)
    diag = gram.diagonal()
    if not np.isfinite(gram).all() or (diag < 0).any():
        raise ValueError("Non-finite Gram or negative diagonal")
    if not isinstance(mixed, (bool, np.bool_)):
        raise ValueError("Mixed flag must be boolean")
    if not mixed:
        if np.any(gram):
            raise ValueError("Constant rewards require a zero Gram")
        return gram
    if diag[LABELS.index("L0")] <= 0:
        raise ValueError("Mixed rewards require positive reference energy")
    zero = diag == 0
    if np.any(gram[zero]) or np.any(gram[:, zero]):
        raise ValueError("Nonzero inner product with a zero vector")

    # Retain the v1.5 correlation test so large directions cannot mask small ones.
    norms = np.sqrt(diag[~zero])
    corr = gram[np.ix_(~zero, ~zero)] / norms[:, None] / norms[None, :]
    if (np.max(np.abs(corr - corr.T)) > PSD_TOLERANCE
            or np.linalg.eigvalsh((corr + corr.T) / 2)[0] < -PSD_TOLERANCE):
        raise ValueError("Asymmetric or indefinite Gram")
    return gram


def _distance(matrix, i, j):
    squared = matrix[i, i] + matrix[j, j] - 2 * matrix[i, j]
    if squared < 0:
        raise ValueError(f"Negative squared distance for {LABELS[i]} and {LABELS[j]}")
    return squared


def _measure(gram):
    # Subtract the reference only from direct directions. DMC6/DC23 already
    # propagated the difference. Use the exact rational value of each double.
    exact = np.array([[Fraction(float(x)) for x in row] for row in gram], dtype=object)
    exact = (exact + exact.T) / 2
    errors = exact.copy()
    direct = [i for i, name in enumerate(LABELS) if not name.startswith("D")]
    ref = LABELS.index("L0")
    errors[direct, :] -= errors[ref, :]
    errors[:, direct] -= errors[:, ref:ref+1]
    for i in range(len(LABELS)):
        for j in range(i):
            _distance(exact, i, j)
            _distance(errors, i, j)

    by_method = {}
    for i, name in enumerate(LABELS):
        by_method.setdefault(name.split(".")[0], []).append(errors[i, i])
    mse = {name: float(sum(pair) / len(pair)) for name, pair in by_method.items()}
    diagnostics = []
    within_m, within_c = [], []
    for r in (0, 1):
        m, c, u, dm, dc = (
            LABELS.index(f"{name}.{r}") for name in ("MC6", "C23", "U", "DMC6", "DC23")
        )
        within_m.append(_distance(exact, m, u))
        within_c.append(_distance(exact, c, u))
        for path, first, second in (("direct", m, c), ("difference", dm, dc)):
            baseline, candidate = errors[first, first], errors[second, second]
            decrease = baseline - candidate
            distance = _distance(exact, first, second)
            cross = errors[first, second] - candidate
            if decrease != distance + 2 * cross:
                raise ValueError("Gradient difference identity failed")
            residual = math.fsum((float(decrease), -float(distance), -float(2 * cross)))
            diagnostics.append(dict(
                replica=r, path=path, mc6_error2=float(baseline), c23_error2=float(candidate),
                mse_reduction=float(decrease), mc6_minus_c23_norm2=float(distance),
                cross=float(cross), twice_cross=float(2 * cross), identity_roundoff=residual,
                mc6_path_distance2=float(_distance(errors, m, dm)) if path == "direct" else None,
                c23_path_distance2=float(_distance(errors, c, dc)) if path == "direct" else None,
                W_M=float(within_m[r]) if path == "direct" else None,
                W_C=float(within_c[r]) if path == "direct" else None,
            ))
    return dict(reference_norm2=float(exact[ref, ref]), mse=mse,
                W_M=float(sum(within_m) / 2), W_C=float(sum(within_c) / 2),
                diagnostics=diagnostics)


def validate_gram(gram, mixed):
    """Return paired risks and four identity checks, or raise before group commit."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _measure(_checked_matrix(gram, mixed))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid numerical Gram") from exc
