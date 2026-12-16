"""Scale-sensitive comparisons for the archived A32 score contrast.

No model, optimization or sampling is performed. Reuses only the detailed groups
and the resampling indices of group_evidence.py. Positive MSE differences favor SC.
"""

import json
from pathlib import Path

import numpy as np
from group_evidence import SEEDS, draw, pool, resampled

ROOT = Path(__file__).resolve().parent


def ratios(x, y):
    return np.divide(x, y, out=np.full_like(y, np.nan), where=y > 0)


def excess(cal, test):
    """Compare scales for the target E[G_SC] using disjoint-pair cross terms."""

    def difference(raw_scale, sc_scale):
        raw_signal = test["sc_mean_sq"] + test["target_by_shift"]
        return (
            raw_scale**2 * test["raw"]
            - sc_scale**2 * test["sc"]
            - 2 * raw_scale * raw_signal
            + 2 * sc_scale * test["sc_mean_sq"]
        )

    raw_best = ratios(np.maximum(cal["sc_mean_sq"] + cal["target_by_shift"], 0.0), cal["raw"])
    sc_best = ratios(np.maximum(cal["sc_mean_sq"], 0.0), cal["sc"])
    rms = np.sqrt(ratios(cal["sc"], cal["raw"]))
    regression = np.maximum(0.0, ratios(cal["empirical_inner"], cal["raw"]))
    ex_post = np.sqrt(ratios(test["sc"], test["raw"]))
    np.testing.assert_allclose(difference(1.0, 1.0), test["mse_diff"], rtol=1e-11, atol=1e-7)
    np.testing.assert_allclose(difference(0.0, 1.0), 2 * test["sc_mean_sq"] - test["sc"])
    return {
        "normalizer": test["sc"],
        "raw_alpha": raw_best,
        "sc_alpha": sc_best,
        "rms_alpha": rms,
        "regression_alpha": regression,
        "original": difference(1.0, 1.0),
        "zero_minus_sc": difference(0.0, 1.0),
        "rms": difference(rms, 1.0),
        "regression": difference(regression, 1.0),
        "both_scaled": difference(raw_best, sc_best),
        "scaled_raw_minus_zero": difference(raw_best, 0.0),
        "scaled_sc_minus_zero": -difference(0.0, sc_best),
        "matched_on_test": difference(ex_post, 1.0),
        "approximation_error": regression**2 * test["raw"]
        - 2 * regression * test["empirical_inner"]
        + test["sc"],
        "direction_residual": test["sc"] - ratios(np.maximum(test["empirical_inner"], 0.0) ** 2, test["raw"]),
        "same_rms_error": 2 * test["sc"] - 2 * ex_post * test["empirical_inner"],
    }


def summarize(table):
    summary = {}
    for key, v in table.items():
        if not key.endswith("_alpha") and key != "normalizer":
            v = ratios(v, table["normalizer"])
        values = v[1:]
        valid = values[np.isfinite(values)]
        assert np.isfinite(v[0]) and len(valid) > 1
        summary[key] = {
            "value": float(v[0]),
            "valid": len(valid),
            "ci95": np.quantile(valid, [0.025, 0.975]).tolist(),
        }
    return summary


def calculate():
    data = json.loads((ROOT / "group_evidence.json").read_bytes())
    by_seed, calibration, test = {}, [], []
    for seed in SEEDS:
        for key, bucket in (("cal", calibration), ("hold", test)):
            records = data["detail_rows"][str(seed)][key]
            hashes = {}
            matrix = draw(seed, "detail_" + key, 8, hashes)
            assert hashes["detail_" + key] == data["resampling"][str(seed)]["detail_" + key]
            assert len(records) == 8
            bucket.append(resampled(records, matrix, records[0].keys()))
        by_seed[str(seed)] = excess(calibration[-1], test[-1])
    per_seed = pool(by_seed.values())
    shared = excess(pool(calibration), pool(test))
    cosine = data["score"]["hold"]["pooled"]["stacked_cosine"]["value"]
    np.testing.assert_allclose(shared["direction_residual"][0] / shared["normalizer"][0], 1 - cosine**2)
    np.testing.assert_allclose(shared["same_rms_error"][0] / shared["normalizer"][0], 2 * (1 - cosine))
    return {
        "scope": "Post-hoc T2-proxy MSE and scale sensitivity. Original metrics unchanged.",
        "seed_specific": {k: summarize(v) for k, v in by_seed.items()},
        "separate": summarize(per_seed),
        "shared": summarize(shared),
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use Python without -O")
    print(json.dumps(calculate(), indent=2, allow_nan=False))
