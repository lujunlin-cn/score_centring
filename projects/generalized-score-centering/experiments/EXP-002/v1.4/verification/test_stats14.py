"""Synthetic binary64 Gram receipts with independently known error vectors."""

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import stats14 as stats


SEEDS = (2026121401, 2026121402, 2026121403)
NAMES = ("C23_vs_MC6", "MC6_vs_Ptail", "DC23_vs_DMC6")
LABELS = [
    "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
    "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
]


def receipt(seed=SEEDS[0], index=0, *, mc=2, c=1, p=4, dm=3, dc=1, constant=None):
    split = 544 + 8 * SEEDS.index(seed) + index
    truth = 17
    directions = [truth, truth + mc, truth - mc, truth + p, truth - p,
                  truth + c, truth - c, truth + 3, dm, -dm, dc, -dc]
    rewards = [1, 0] * 4
    if constant is not None:
        directions = [0] * len(directions)
        rewards = [constant] * 8
    lengths = [1, 1024, 4, 5, 6, 7, 8, 9 + index]
    n = sum(lengths)
    return {
        "phase": "development", "seed": seed, "index": index, "split_index": split,
        "semantic_id": f"test-{split}", "labels": LABELS.copy(),
        "gram": np.outer(directions, directions).astype(float).tolist(),
        "rewards": rewards, "lengths": lengths, "valid_tokens": n,
        "elapsed_s": 12.5, "sample_s": 1.25, "gram_s": 0.25,
        "payload_bytes": {"L0": 607744 * n, "MC6": 12 * n, "C23": 12 * n,
                          "TOP32": 256 * n, "Ptail": 12 * n},
    }


def smoke(seed=SEEDS[0]):
    return dict(receipt(seed), phase="smoke", split_index=0, semantic_id="smoke",
                rewards=[0] * 8, smoke_coefficients=True,
                coefficients=[1 / 8] + [-1 / 56] * 7)


def read_csv(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def study(**kwargs):
    return [receipt(seed, i, **kwargs) for seed in SEEDS for i in range(8)]


def varied():
    rows, energies = [], []
    for k, seed in enumerate(SEEDS):
        for i in range(8):
            mc, c, p, dm, dc = k + 2 + i, 9 - i, 12 + k, k + 4 + i, 10 - i
            rows.append(receipt(seed, i, mc=mc, c=c, p=p, dm=dm, dc=dc))
            energies.append([mc ** 2, c ** 2, p ** 2, dm ** 2, dc ** 2])
    return rows, np.array(energies).reshape(3, 8, 5)


def expected_gains(means):
    m, c, p, dm, dc = np.moveaxis(means, -1, 0)
    return np.stack((1 - c / m, 1 - m / p, 1 - dc / dm), axis=-1)


def test_direct_errors_signed_bias_deterministic_top_and_two_paths(tmp_path):
    out = tmp_path / "analysis"
    summary = stats.summarize(study(dm=1, dc=2), out)
    assert summary["status"] == "COMPLETE"
    assert summary["primary"]["decision"] == "UNRESOLVED"
    assert summary["primary"]["path_flip"] is True
    comparisons = summary["comparisons"]["development"]
    assert [comparisons[name]["gain"] for name in NAMES] == [.75, .75, -3]
    metrics = {r["method"]: r for r in read_csv(out, "metrics") if r["seed"] == "all"}
    expected = {
        "L0": (0, 0, 0), "MC6": (4, -4, 8), "Ptail": (16, -16, 32),
        "C23": (1, -1, 2), "TOP32": (9, 9, 0), "DMC6": (1, -1, 2), "DC23": (4, -4, 8),
    }
    for name, triple in expected.items():
        result = metrics[name]
        assert tuple(float(result[k]) for k in ("mse", "bias2", "variance")) == triple
        assert float(result["mse_over_l0_energy"]) == triple[0] / 289
    checks = read_csv(out, "diagnostics")
    assert summary["identity_checks"] == len(checks) == 24 * 2 * 2
    for check in checks:
        direct = check["path"] == "direct"
        assert float(check["mse_reduction"]) == (3 if direct else -3)
        assert float(check["mc6_minus_c23_norm2"]) == 1
        assert float(check["cross"]) == (1 if direct else -2)
        assert float(check["identity_roundoff"]) == 0
        if direct:
            assert float(check["mc6_path_distance2"]) == float(check["c23_path_distance2"]) == 1


def test_replica_diagnostics_against_multidimensional_gradients(tmp_path):
    rng = np.random.default_rng(555)
    raw = rng.normal(size=(12, 9))
    out = tmp_path / "partial"
    stats.summarize([dict(receipt(), gram=(raw @ raw.T).tolist())], out)
    expected = raw.copy()
    expected[1:8] -= raw[0]
    groups = {r["method"]: r for r in read_csv(out, "groups")}
    for method in ("MC6", "C23", "Ptail", "DMC6", "DC23"):
        e0, e1 = [expected[LABELS.index(f"{method}.{i}")] for i in (0, 1)]
        actual = groups[method]
        for key, value in {
            "error0_norm2": e0 @ e0, "error1_norm2": e1 @ e1,
            "mse": (e0 @ e0 + e1 @ e1) / 2, "bias2": e0 @ e1,
            "variance": (e0 - e1) @ (e0 - e1) / 2,
        }.items():
            assert float(actual[key]) == pytest.approx(value)
    assert groups["TOP32"]["error1_norm2"] == ""
    for check in read_csv(out, "diagnostics"):
        i = int(check["replica"])
        m, c = (1, 5) if check["path"] == "direct" else (8, 10)
        first, second = expected[m + i], expected[c + i]
        delta = first - second
        assert float(check["cross"]) == pytest.approx(delta @ second)
        assert float(check["mc6_minus_c23_norm2"]) == pytest.approx(delta @ delta)
        assert float(check["mse_reduction"]) == pytest.approx(first @ first - second @ second)


def test_paired_bootstrap_and_canonical_order(tmp_path):
    rows, mse = varied()
    out = tmp_path / "reverse"
    summary = stats.summarize(reversed(rows), out)
    assert summary == json.loads((out / "summary.json").read_bytes())
    assert summary["bootstrap"] == {
        "generator": "PCG64", "seed": 20261217, "draws": 5000,
        "indices_sha256": "0611849a0622fe2fdfbbeda66a1b3155db7eb8e1ba54db12bb9939ce9f33c1c4",
    }
    rng = np.random.Generator(np.random.PCG64(20261217))
    indices = rng.integers(8, size=(5000, 3, 8), dtype=np.int64)
    per_seed = [mse[i, indices[:, i, :]].mean(axis=1) for i in range(3)]
    expected = expected_gains(np.mean(per_seed, axis=0))
    draws = read_csv(out, "bootstrap")
    assert [int(r["draw"]) for r in draws] == list(range(5000))
    for j, name in enumerate(NAMES):
        endpoint = summary["comparisons"]["development"][name]
        assert endpoint["gain"] == pytest.approx(expected_gains(mse.mean(axis=(0, 1)))[j])
        assert endpoint["seed_gains"] == pytest.approx(expected_gains(mse.mean(axis=1))[:, j])
        np.testing.assert_allclose([float(r[name]) for r in draws], expected[:, j])
        assert endpoint["ci95"] == pytest.approx(np.percentile(expected[:, j], [2.5, 97.5]))
        assert endpoint["valid_resamples"] == 5000
        assert endpoint["invalid_resamples"] == 0
    forward = tmp_path / "forward"
    assert stats.summarize(rows, forward) == summary
    for file in out.iterdir():
        assert file.read_bytes() == (forward / file.name).read_bytes()
    with pytest.raises(FileExistsError):
        stats.summarize([], out)


def test_delete_one_weights_and_worst_five(tmp_path):
    rows, mse = varied()
    out = tmp_path / "analysis"
    stats.summarize(rows, out)
    sensitive = read_csv(out, "sensitivity")
    assert len(sensitive) == (24 + 3) * 3
    for item in sensitive:
        omitted = SEEDS.index(int(item["seed"]))
        if item["delete"] == "seed":
            assert item["index"] == item["semantic_id"] == ""
            means = [mse[i].mean(axis=0) for i in range(3) if i != omitted]
        else:
            j = int(item["index"])
            row = rows[omitted * 8 + j]
            assert item["semantic_id"] == row["semantic_id"]
            assert int(item["split_index"]) == row["split_index"]
            means = [mse[i].mean(axis=0) for i in range(3)]
            means[omitted] = np.delete(mse[omitted], j, axis=0).mean(axis=0)
        gains = expected_gains(np.mean(means, axis=0))
        assert float(item["gain"]) == pytest.approx(gains[NAMES.index(item["comparison"])])
    worst = read_csv(out, "worst")
    for name, (baseline, candidate) in zip(NAMES, ((0, 1), (2, 0), (3, 4))):
        subset = [r for r in worst if r["comparison"] == name]
        reduction = (mse[:, :, baseline] - mse[:, :, candidate]).ravel()
        indices = sorted(range(24), key=lambda i: reduction[i])[:5]
        assert [int(r["rank"]) for r in subset] == [1, 2, 3, 4, 5]
        assert [r["semantic_id"] for r in subset] == [rows[i]["semantic_id"] for i in indices]
        assert [float(r["mse_reduction"]) for r in subset] == [reduction[i] for i in indices]


def test_zeros_in_resampled_denominators_and_full_costs(tmp_path):
    rows = [receipt(seed, i, constant=0 if i else None) for seed in SEEDS for i in range(8)]
    out = tmp_path / "analysis"
    data = stats.summarize(iter(rows), out)
    assert data["primary"]["decision"] == "DESCRIPTIVE"
    assert data["primary"]["path_flip"] is False
    endpoint = data["comparisons"]["development"]["C23_vs_MC6"]
    # Exactly 190 draws omit question zero in all three seeds.
    assert endpoint["invalid_resamples"] == 190
    assert endpoint["valid_resamples"] == 4810
    assert endpoint["ci95"] == [.75, .75]
    assert sum(r["C23_vs_MC6"] == "" for r in read_csv(out, "bootstrap")) == 190
    total = sum(sum(r["lengths"]) for r in rows)
    assert data["total_valid_tokens"] == total
    assert data["payload_totals"] == {
        "L0": 607744 * total, "MC6": 12 * total, "Ptail": 12 * total,
        "C23": 12 * total, "TOP32": 256 * total,
    }
    assert data["full_row_equivalent_bytes"] == total * 151936 * 4
    assert [item["mixed"] for item in data["coverage"]] == [1, 1, 1]
    assert [item["elapsed_s"] for item in data["coverage"]] == [100, 100, 100]
    costs = read_csv(out, "costs")
    for sample, row in zip(costs, rows, strict=True):
        assert int(sample["split_index"]) == row["split_index"]
        for name, count in row["payload_bytes"].items():
            assert int(sample[f"{name}_bytes"]) == count
    for item in read_csv(out, "groups"):
        if item["index"] != "0":
            assert item["mse_over_l0_energy"] == ""
            assert float(item["mse"]) == float(item["bias2"]) == float(item["variance"]) == 0
    mc = next(r for r in read_csv(out, "metrics") if r["method"] == "MC6" and r["seed"] == "all")
    assert float(mc["mse"]) == 4 / 8


@pytest.mark.parametrize("options,invalid_name", [
    ({"mc": 0}, "C23_vs_MC6"), ({"dm": 0}, "DC23_vs_DMC6"),
    ({"constant": 1}, "C23_vs_MC6"),
])
def test_zero_development_denominator(tmp_path, options, invalid_name):
    data = stats.summarize(study(**options), tmp_path / "undefined")
    assert data["status"] == "COMPLETE"
    assert data["primary"]["decision"] == "UNRESOLVED"
    assert "invalid_denominator" in data["primary"]["reasons"]
    endpoint = data["comparisons"]["development"][invalid_name]
    assert endpoint["gain"] is endpoint["ci95"] is None
    assert endpoint["leave_one_seed"] == [None] * 3
    assert endpoint["invalid_group_deletions"] == 24
    assert endpoint["valid_resamples"] == 0
    assert endpoint["invalid_resamples"] == 5000
    json.dumps(data, allow_nan=False)


def test_partial_missing_interior_and_empty(tmp_path):
    rows = study()
    for k, selected in enumerate(([], [rows[7]], rows[:11] + rows[12:])):
        out = tmp_path / f"partial-{k}"
        data = stats.summarize(selected, out)
        assert data["status"] == "PARTIAL"
        assert data["groups"] == len(selected)
        assert data["planned_groups"] == 24
        assert data["bootstrap"]["draws"] == 0
        assert data["bootstrap"]["indices_sha256"] is None
        assert data["primary"]["decision"] == "UNRESOLVED"
        assert "incomplete_coverage" in data["primary"]["reasons"]
        assert data["comparisons"]["development"]["C23_vs_MC6"]["gain"] is None
        assert len(read_csv(out, "groups")) == 7 * len(selected)
        assert all(r["seed"] != "all" for r in read_csv(out, "metrics"))
        for name in ("bootstrap", "sensitivity", "worst"):
            assert read_csv(out, name) == []
    assert data["coverage"][1]["missing"] == [3]


def test_engineering_uses_marked_surrogate_only_and_keeps_real_rewards(tmp_path):
    rows = [smoke(seed) for seed in SEEDS]
    data = stats.summarize(rows, tmp_path / "smoke")
    assert data["status"] == "COMPLETE"
    assert data["phase"] == "smoke"
    assert data["groups"] == data["planned_groups"] == 3
    assert data["bootstrap"]["draws"] == 0
    assert data["comparisons"] == {"smoke": {}}
    assert all(item["correct"] == 0 for item in data["coverage"])
    stats.validate_row(dict(receipt(), phase="smoke", split_index=0, smoke_coefficients=False))
    for invalid in (
        dict(smoke(), smoke_coefficients=False), dict(smoke(), coefficients=[0] * 8),
        dict(smoke(), rewards=[0, 1] * 4), dict(smoke(), split_index=544),
        dict(receipt(), smoke_coefficients=True), dict(receipt(), coefficients=[0] * 8),
    ):
        with pytest.raises(ValueError):
            stats.validate_row(invalid)


def test_identity_mismatches_and_zero_seed_stop_before_publication(tmp_path):
    out = tmp_path / "failed"
    invalid_sets = [
        [receipt(), receipt()],
        [receipt(), dict(receipt(index=1), semantic_id="test-544")],
        [receipt(), smoke()],
        [smoke(), dict(smoke(SEEDS[1]), semantic_id="another")],
        [receipt(index=i, constant=0) for i in range(8)],
    ]
    for rows in invalid_sets:
        with pytest.raises(ValueError):
            stats.summarize(rows, out)
        assert not out.exists()


@pytest.mark.parametrize("change", [
    {"phase": "confirm"}, {"seed": SEEDS[0] + 0.0}, {"seed": 123}, {"index": False},
    {"index": 8}, {"split_index": 552}, {"split_index": 544.0}, {"semantic_id": " "},
    {"rewards": [True] * 8}, {"rewards": [0] * 7}, {"rewards": [2] * 8},
    {"rewards": [1] * 8}, {"lengths": [1025] * 8}, {"lengths": [0] * 8},
    {"valid_tokens": 0}, {"elapsed_s": -1}, {"sample_s": True}, {"gram_s": math.inf},
    {"labels": LABELS[::-1]}, {"labels": LABELS[:-1] + ["MC6.0"]},
    {"gram": [[1.0]]}, {"gram": np.zeros((12, 12)).tolist()},
    {"gram": np.eye(12).astype(str).tolist()}, {"payload_bytes": {}},
])
def test_corrupt_metadata_or_gram(change, tmp_path):
    out = tmp_path / "corrupt"
    bad = dict(receipt(), **change)
    with pytest.raises(ValueError):
        stats.validate_row(bad)
    with pytest.raises(ValueError):
        stats.summarize([bad], out)
    assert not out.exists()


def test_gram_integrity_and_single_replica_bytes():
    row = receipt()
    for key in row["payload_bytes"]:
        for fake in (row["payload_bytes"][key] * 2, float(row["payload_bytes"][key])):
            with pytest.raises(ValueError, match="payload_bytes"):
                stats.validate_row(dict(row, payload_bytes={**row["payload_bytes"], key: fake}))
    with pytest.raises(ValueError, match="payload_bytes"):
        stats.validate_row(dict(row, payload_bytes={**row["payload_bytes"], "DMC6": 12}))
    for i, j, value in ((1, 0, np.nan), (1, 1, -1), (6, 8, .1), (0, 0, False)):
        gram = np.eye(12).tolist()
        gram[i][j] = value
        with pytest.raises(ValueError):
            stats.validate_row(dict(row, gram=gram))
    for new_diagonal in (0, 1):
        gram = np.eye(12)
        gram[0, 0] = 1e20
        gram[9, 9] = new_diagonal
        gram[9, 10] = gram[10, 9] = 2
        with pytest.raises(ValueError):
            stats.validate_row(dict(row, gram=gram.tolist()))


def test_measured_charges_are_checked_and_preserved(tmp_path):
    row = receipt()
    n = row["valid_tokens"]
    calls = {"MC6": 6 * n, "C23": 6 * n, "Ptail": n, "TOP32": 0, "L0": 0}
    costs = dict(conditional_resamples=23 * n, wire_bytes=328 * n, audit_replica_bytes=36 * n,
                 audit_json_bytes=16000, serialization_s=0.5)
    row.update(auxiliary_calls=calls, **costs)
    out = tmp_path / "analysis"
    stats.summarize([row], out)
    actual, = read_csv(out, "costs")
    assert all(int(actual[f"{m}_calls"]) == count for m, count in calls.items())
    assert all(float(actual[k]) == value for k, value in costs.items())
    for key in costs:
        with pytest.raises(ValueError, match=key):
            stats.validate_row({**row, key: -1})
    with pytest.raises(ValueError, match="auxiliary_calls"):
        stats.validate_row(dict(row, auxiliary_calls=dict(calls, Ptail=n * 6)))


def test_overflow_in_derived_statistics_cannot_publish(tmp_path):
    rows = [dict(receipt(index=i), gram=(np.eye(12) * 5e307).tolist()) for i in range(8)]
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        stats.summarize(rows, out)
    assert not out.exists()
