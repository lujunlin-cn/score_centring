"""Offline review of EXP-002 v1.5. Synthetic cases never enter an experiment tree."""

import ast
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "EXP-002"
VERSION = EXPERIMENT / "v1.5"
sys.path[:0] = [str(VERSION / name) for name in ("analysis", "analysis/tests", "diagnostics")]

import analyze
import build_confirmation_inputs
import controller17
import stats17
from test_stats17 import receipt


def verify_inputs():
    manifest = controller17.load_confirmation_manifest(
        VERSION / "diagnostics" / "confirmation_inputs.json"
    )
    source = build_confirmation_inputs.build(EXPERIMENT / "v0.5/logs/dataset.tar.gz")
    assert manifest == source
    questions = manifest["questions"]
    ids = [controller17.digest([sorted(q["numbers"]), q["target"]]) for q in questions]
    assert ids == [q["semantic_id"] for q in questions]
    assert controller17.digest(ids) == manifest["semantic_ids_sha256"]
    print("Manifest rebuilt from author_test", len(ids), controller17.digest(ids))
    return ids


def check_controller():
    """Inspect live function signatures without loading any models or invoking a launcher."""
    tree = ast.parse(inspect.getsource(controller17.run_seed))
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        name = call.func.id
        if name not in {"load_a32_learner", "packet_receipt_matches"}:
            continue
        signature = inspect.signature(getattr(controller17, name))
        args = [ast.unparse(arg) for arg in call.args]
        kwargs = {arg.arg: ast.unparse(arg.value) for arg in call.keywords}
        try:
            print(name, signature.bind(*args, **kwargs).arguments)
        except TypeError as exc:
            print(name, "invalid call", str(exc))

    expected = {"phase", "seed", "index", "split_index", "semantic_id", "rewards", "lengths",
                "valid_tokens", "elapsed_s", "sample_s", "gram_s", "payload_bytes", "labels", "gram"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if any(isinstance(item, ast.Name) and item.id == "row" for item in node.targets):
                fields = {key.value: ast.unparse(value)
                          for key, value in zip(node.value.keys, node.value.values)
                          if isinstance(key, ast.Constant)}
                print("Literal row index", fields.get("index"), "missing fields", sorted(expected - fields.keys()))


def development_control():
    """Compare real 0.6B numerical receipts to the archived result in their original phase."""
    root = EXPERIMENT / "v1.4/engineering/run003_evidence.tar.gz"
    assert hashlib.sha256(root.read_bytes()).hexdigest() == (
        "f006ead582318d19994f619d811aec24c52be03bae2eea81da5c292f95e49d90"
    )
    rows = []
    with tarfile.open(root, "r|gz") as bundle:
        for member in bundle:
            if member.name.startswith("RUN-003/seeds/") and "/development/row_" in member.name:
                rows.append(json.load(bundle.extractfile(member)))
            if member.name == "verify003/summary.json":
                archived = json.load(bundle.extractfile(member))["comparisons"]["development"]
    assert len(rows) == 24
    energies = {name: [] for name in ("MC6", "C23", "DMC6", "DC23")}
    for sealed in rows:
        row = sealed["data"]
        assert controller17.digest(row) == sealed["sha256"]
        assert row["phase"] == "development" and tuple(row["labels"]) == stats17.LABELS
        gram = stats17._check_gram(row)
        risks, _, _ = stats17._measure(gram)
        for name, values in energies.items():
            # Compute the quadratic form independently using exact archived numbers.
            energy = Fraction()
            for replica in range(2):
                i = row["labels"].index(f"{name}.{replica}")
                energy += Fraction(gram[i, i])
                if not name.startswith("D"):
                    energy += Fraction(gram[0, 0]) - Fraction(gram[i, 0]) - Fraction(gram[0, i])
            values.append(energy / 2)
            assert float(values[-1]) == risks[stats17.METHODS.index(name), 0]
    for name in ("", "D"):
        reduction = 1 - sum(energies[name + "C23"]) / sum(energies[name + "MC6"])
        comparison = f"{name}C23_vs_{name}MC6"
        assert abs(float(reduction) - archived[comparison]["gain"]) < 1e-14
        print("0.6B development only", comparison, float(reduction))


def gram_matrix(baseline, candidate, scale=1):
    """Orthogonal errors. Each differenced column equals scale times its direct error."""
    matrix = np.zeros((12, 12))
    matrix[:8, :8] = 1  # shared L0, orthogonal to every error
    for column in (3, 4, 7):
        matrix[column, column] += 25
    for direct, difference, energy, difference_scale in (
            (1, 8, baseline, 1), (2, 9, baseline, 1),
            (5, 10, candidate, scale), (6, 11, candidate, scale)):
        direction = np.zeros(12)
        direction[direct] = 1
        direction[difference] = difference_scale
        matrix += float(energy) * np.outer(direction, direction)
    return matrix.tolist()


def synthetic_case(name, ids, gram, *, drop_fields=(), limit=144):
    rows = []
    for i, sid in enumerate(ids[:limit]):
        slot, group = divmod(i, 48)
        row = receipt(stats17.SEEDS[slot], group)
        row.update(semantic_id=sid, gram=gram)
        for field in drop_fields:
            row.pop(field)
        rows.append(row)
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        source = folder / "synthetic.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        try:
            result = stats17.summarize(analyze.read_rows(source), folder / "analysis")
        except ValueError as exc:
            print("Synthetic", name, "rejected", str(exc))
            return
        comparison = result["comparisons"]["confirmation"]["C23_vs_MC6"]
        print("Synthetic", name, result["status"], result["primary"]["decision"],
              "CI", comparison["ci95"], "draws", result["bootstrap"]["draws"])
        if name == "strict boundary":
            generator = np.random.Generator(np.random.PCG64(20261217))
            indices = generator.integers(48, size=(5000, 3, 48), dtype=np.int64)
            digest = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
            assert result["bootstrap"]["indices_sha256"] == digest
            print("Bootstrap index digest", digest)


def main():
    ids = verify_inputs()
    check_controller()
    development_control()
    unit = 1 + Fraction(3, 2**44)
    baseline, candidate = 20 * unit, 19 * unit
    assert 1 - candidate / baseline == Fraction(1, 20)
    synthetic_case("strict boundary", ids, gram_matrix(baseline, candidate))
    amplitude = Fraction(499, 512)
    scale = 1 + Fraction(1, 4096)
    print("Synthetic same-path gain", float(1 - amplitude**2),
          "mixed-path gain", float(1 - (scale * amplitude)**2))
    synthetic_case("path perturbation", ids, gram_matrix(1, amplitude**2, float(scale)))
    strong = gram_matrix(20, 15)
    synthetic_case("first two IDs swapped", [ids[1], ids[0], *ids[2:]], strong)
    synthetic_case("missing evidence", ids, strong,
                   drop_fields=("coefficients", "auxiliary_calls", *stats17.EXTRA_COSTS))
    synthetic_case("missing last question", ids, strong, limit=143)


if __name__ == "__main__":
    main()
