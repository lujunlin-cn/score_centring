"""Read-only audit from tracked archives. Run with Python 3.11+ and NumPy."""

import ast
import bisect
from collections import Counter
import csv
from fractions import Fraction
from functools import cache
import hashlib
from itertools import combinations, pairwise
import json
import math
import operator
from pathlib import Path
import random
import re
import struct
import tarfile

import numpy as np


EXP = Path(__file__).resolve().parents[2] / "experiments/EXP-002"
DEV = EXP / "v1.4"
OLD = EXP / "v1.1/runs/RUN-002"
SEEDS = (2026121401, 2026121402, 2026121403)
VOCAB = 151936
WIDTH = {"L0": 4 * VOCAB, "MC6": 12, "C23": 12, "Ptail": 12, "TOP32": 256}
CALLS = {"L0": 0, "MC6": 6, "C23": 6, "Ptail": 1, "TOP32": 0}
METHODS = ("MC6", "C23", "Ptail", "TOP32", "DMC6", "DC23")
CONTRASTS = (("C23", "MC6"), ("MC6", "Ptail"), ("DC23", "DMC6"))
DOMAIN = "EXP-002/v1.3"
ARCHIVE_SHA = "f006ead582318d19994f619d811aec24c52be03bae2eea81da5c292f95e49d90"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def sealed(raw):
    record = json.loads(raw)
    assert digest(record["data"]) == record["sha256"]
    return record["data"]


def questions(inputs):
    bank = EXP / "v0.5/logs/dataset.tar.gz"
    assert sha(bank.read_bytes()) == inputs["bank"]
    splits = json.loads((EXP / "v0.5/data_manifest.json").read_bytes())["splits"]
    other = set()
    with tarfile.open(bank) as archive:
        for name, pin in splits.items():
            data = archive.extractfile(name + ".jsonl").read()
            assert sha(data) == pin["sha256"]
            records = list(map(json.loads, data.splitlines()))
            if name == "author_test":
                selected = records[544:568]
                records = records[:544] + records[568:]
            other.update(tuple(sorted(r["numbers"])) for r in records)
    for index, question in enumerate(selected, 544):
        assert question == inputs["development"][str(index)]
        numbers = tuple(sorted(question["numbers"]))
        assert numbers not in other
        other.add(numbers)
        assert digest([numbers, question["target"]]) == question["semantic_id"]
    assert digest([q["semantic_id"] for q in selected]) == inputs["development_ids"]
    return selected


def correct(outcome, question):
    # Evaluate the last tagged expression with exact rationals, using the saved response text.
    answers = re.findall(r"<answer>(.*?)</answer>", outcome["text"], flags=re.S)
    if not answers or outcome["invalid_token"]:
        return 0
    answer = answers[-1].strip()
    if not re.fullmatch(r"[0-9+*/() \t\r\n-]+", answer):
        return 0
    used = []
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv}

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            return binary[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp):
            return {ast.UAdd: operator.pos, ast.USub: operator.neg}[type(node.op)](value(node.operand))
        raise ValueError("Unsupported expression")

    try:
        result = value(ast.parse(answer, mode="eval").body)
    except (SyntaxError, ValueError, KeyError, ZeroDivisionError, RecursionError):
        return 0
    return int(result == question["target"] and sorted(used) == sorted(question["numbers"]))


def trace_check(row, trace, question):
    sid = question["semantic_id"]
    assert trace["semantic_id"] == row["semantic_id"] == sid and trace["width"] == 2
    assert digest(trace) == row["trace_sha256"] and 0 <= trace["row_error"] <= 2e-6
    assert len(trace["outcomes"]) == len(row["lengths"]) == 8
    rewards = []
    for item, length in zip(trace["outcomes"], row["lengths"], strict=True):
        ids = item["tokens"]
        assert digest(ids) == item["token_sha256"] and 1 <= len(ids) == length <= 1024
        assert 151645 not in ids[:-1] and (ids[-1] == 151645 or length == 1024)
        assert item["truncated"] == (ids[-1] != 151645)
        rewards.append(correct(item, question))
        assert rewards[-1] == item["reward"]
    assert row["rewards"] == trace["rewards"] == rewards and not row["smoke_coefficients"]
    assert row["coefficients"] == [(8 * r - sum(rewards)) / 56 for r in rewards]
    assert sum(row["lengths"]) == row["valid_tokens"] == trace["valid_tokens"]
    assert len(trace["normalization"]) == len(trace["rng"]["streams"]) == 4
    for pair, norm in enumerate(trace["normalization"]):
        for field in ("normalization_error", "rounding_error"):
            assert np.max(np.abs(norm[field])) <= 2e-6
        key = int(digest(["v1.0", row["seed"], "probe", sid, 2 * pair])[:16], 16) % (1 << 63)
        stream = trace["rng"]["streams"][pair]
        assert stream["seed"] == trace["seeds"][pair] == key
        assert stream["draws"] == 16 * math.ceil(max(row["lengths"][2*pair:2*pair+2]) / 16)
        assert bytes.fromhex(stream["end"]) == struct.pack("<QQ", key, 12 * stream["draws"])
    tag = f"{DOMAIN}/key/development/{row['seed']}/{row['split_index']}/{sid}"
    assert row["aux_key"] == digest([sha(tag.encode()), digest(trace)])


def unpack_set(rank, size, bound):
    # Recover the largest admissible element at each combinatorial digit.
    result = [0] * size
    for k in range(size, 0, -1):
        bound = bisect.bisect_right(range(bound), rank, key=lambda i: math.comb(i, k)) - 1
        result[k - 1] = bound
        rank -= math.comb(bound, k)
    assert rank == 0
    return result


@cache
def partitions(size):
    return np.array([[b-a for a, b in pairwise((0, *cuts, 6))]
                     for cuts in combinations(range(1, 6), size-1)])


@cache
def count_table(size):
    # Six original draws have at most ten compositions. Sort by the bar indices' rank.
    def rank(counts):
        return sum(math.comb(x - 1, k) for k, x in enumerate(np.cumsum(counts[:-1]), 1))
    return sorted(map(tuple, partitions(size)), key=rank)


def decode(data, position, copies):
    index = int.from_bytes(data[12*position:12*position+12], "little")
    for size in range(1, 7):
        slots = (6 - size) * copies + size - 1
        states = math.comb(slots, size - 1)
        span = math.comb(VOCAB, size) * math.comb(5, size-1) * states
        if index < span:
            rank, extra = divmod(index, states)
            support, hist = divmod(rank, math.comb(5, size-1))
            cuts = [-1, *unpack_set(extra, size-1, slots), slots]
            total = [copies + b-a-1 for a, b in pairwise(cuts)]
            return unpack_set(support, size, VOCAB), count_table(size)[hist], total
        index -= span
    raise ValueError("Out-of-range codeword")


def resample_check(ids, total, private, head, known):
    size = len(ids)
    assert sum(total) == 138 and min(total) >= 23
    if size in (1, 6):
        return "deterministic_support"
    if any(token not in head and token not in known for token in ids):
        return "undisclosed_mass"
    logs = [math.log(known[x]) if x in known else head[x] for x in ids]
    counts = partitions(size)
    weights = [math.prod(math.exp((int(k)-1) * logq) / math.factorial(k)
                         for k, logq in zip(hist, logs)) for hist in counts]
    cdf = np.cumsum(weights) / math.fsum(weights)
    # Preserve the archived checker's conservative one-ULP uncertainty rule.
    ulp = max((abs(float(np.spacing(np.float32(head[x])))) for x in ids if x not in known),
              default=0.)
    ambiguity = math.expm1(2 * (6-size) * ulp) + 1e-12
    if np.min(abs(private[:, None] - cdf[:-1])) <= ambiguity:
        return "ambiguous_rounding"
    cdf[-1] = 1.
    observed = counts[np.searchsorted(cdf, private, side="right")].sum(axis=0)
    assert observed.tolist() == total
    return "verified_resampling"


def packets(archive, row, trace, checks, counts):
    folder = "RUN-003/" + row["payload_path"] + "/"
    files = {name: archive[folder + name] for name in row["payload_files"]}
    assert {name: sha(data) for name, data in files.items()} == row["payload_files"]
    aux = json.loads(files.pop("auxiliary.json"))
    cost = json.loads(files.pop("cost.json"))
    assert digest(aux) == row["aux_sha256"] and aux["key"] == row["aux_key"]
    assert cost["timing"] == row["timing"] and len(aux["blocks"]) == 4
    n = row["valid_tokens"]
    assert row["payload_bytes"] == {method: n*w for method, w in WIDTH.items()}
    assert row["auxiliary_calls"] == {method: n*k for method, k in CALLS.items()}
    assert row["conditional_resamples"] == 23*n
    assert sum(map(len, files.values())) == row["wire_bytes"] == 328*n
    assert row["audit_replica_bytes"] == 36*n
    actions = [token for item in trace["outcomes"] for token in item["tokens"]]
    target = "mixed" if any(row["rewards"]) else "zero"
    for i, block in enumerate(aux["blocks"]):
        assert 0 <= block["q_row_error"] <= 2e-6 and block["vocab"] == VOCAB
        start = sum(row["lengths"][:2*i])
        a, b = row["lengths"][2*i:2*i+2]
        indices = [start + lane*a + t for t in range(max(a,b))
                   for lane, length in enumerate((a,b)) if t < length]
        assert indices == block["positions"]
        stream = hashlib.sha256()
        sizes = np.zeros((2, 6), dtype=int)
        for pos, mass in zip(indices, block["main_q"], strict=True):
            head = dict(struct.iter_unpack("<if", files["TOP32_0.bin"][256*pos:256*pos+256]))
            assert len(head) == 32 and list(head.values()) == sorted(head.values(), reverse=True)
            hits = [struct.unpack_from("<id", files[f"Ptail_{r}.bin"], 12*pos) for r in range(2)]
            known = dict([(actions[pos], mass), *hits])
            for token, q in [(actions[pos], mass), *hits]:
                assert q == known[token] and 0 < q <= 1
                logq = float(np.float32(math.log(q)))
                assert (logq == head[token] if token in head else logq <= min(head.values()))
            counts["mass_" + target] += sum(map(math.exp, head.values()))
            counts["positions_" + target] += 1
            counts["main_outside_head"] += int(actions[pos] not in head)
            for replica, (first, _) in enumerate(hits):
                ids, hits6, total = decode(files[f"C23_{replica}.bin"], pos, 23)
                assert (ids, hits6, [0]*len(ids)) == decode(files[f"MC6_{replica}.bin"], pos, 0)
                assert first in ids
                sizes[replica, len(ids)-1] += 1
                checks["histogram_pairs"] += 1
                checks["ptail_hits_in_top32"] += int(first in head)
                for purpose, number in (("winners", 6), ("conditional", 23)):
                    label = f"{DOMAIN}/{row['aux_key']}/{replica}/{pos}/{purpose}"
                    seed = int.from_bytes(hashlib.sha256(label.encode()).digest(), "little")
                    draws = np.random.Generator(np.random.PCG64(seed)).random(number)
                    stream.update(draws.astype("<f8", copy=False))
                classification = resample_check(ids, total, draws, head, known)
                checks[classification] += 1
                counts[target + "_" + classification] += 1
        assert block["aux_sha256"] == stream.hexdigest() and sizes.tolist() == block["support_sizes"]
        for size, number in enumerate(sizes.sum(axis=0), 1):
            counts[f"{target}_size_{size}"] += int(number)


def archived_rows():
    path = DEV / "engineering/run003_evidence.tar.gz"
    assert sha(path.read_bytes()) == ARCHIVE_SHA
    with tarfile.open(path) as bundle:
        files = {m.name: bundle.extractfile(m).read() for m in bundle if m.isfile()}
        assert len(files) == sum(m.isfile() for m in bundle) == 302
    freeze = json.loads(files["RUN-003/execution_freeze.json"])
    identity = digest(freeze)
    assert digest({k: v for k, v in freeze.items() if k != "freeze_sha256"}) == freeze["freeze_sha256"]
    assert freeze["updates"] == 0 and freeze["mode"] == "development" and freeze["run"] == "RUN-003"
    assert freeze["seed_slots"] == list(SEEDS) and freeze["vocabulary"] == VOCAB
    for name, expected in freeze["files"].items():
        assert sha((DEV / name).read_bytes().replace(b"\r\n", b"\n")) == expected, name
    review = DEV / "verification/implementation_release_audit.md"
    assert sha(review.read_bytes().replace(b"\r\n", b"\n")) == freeze["review_sha256"]
    inputs = json.loads((DEV / "inputs.json").read_bytes())
    bank = questions(inputs)
    done = json.loads(files["RUN-003/complete.json"])
    logs = "RUN-003/logs/" + done["attempt"] + "/"
    assert done == json.loads(files[logs + "success.json"]) and done["execution"] == identity
    assert done["at"] < freeze["deadline_epoch"]
    assert json.loads(files[logs + "development_exits.json"])["exits"] == [0, 0, 0]
    assert done["summary_sha256"] == sha(files[logs + "analysis/summary.json"])
    for name in files:
        if name.startswith("verify003/") and name.endswith(".csv"):
            assert files[name] == files[logs + "analysis/" + name.split("/")[-1]]
    checks = Counter()
    counts = Counter()
    rows = []
    for slot, seed in enumerate(SEEDS):
        stem = f"RUN-003/seeds/{seed}/"
        policy = sealed(files[stem + "policies.json"])
        assert policy["execution"] == identity
        assert policy["snapshot_sha256"] == freeze["snapshots"][str(seed)]
        pin = inputs["snapshots"][str(seed)]
        assert policy["learner"] == pin["state"]["bf16_sha256"] and pin["parameters"] == 596049920
        assert pin["sha256"] == policy["snapshot_sha256"]
        journal = files[logs + f"slot_{slot}_development.log"].decode().splitlines()
        worker = json.loads(files[logs + f"slot_{slot}_development.json"])
        assert worker["seed"] == seed and worker["execution"] == identity
        expected = []
        previous = digest(policy)
        ids = []
        for index, question in enumerate(bank[8*slot:8*slot+8]):
            row = sealed(files[stem + f"development/row_{index:03}.json"])
            assert row["previous"] == previous and row["execution"] == identity
            assert row["index"] == index and row["phase"] == "development"
            assert row["seed"] == seed and row["pid"] == worker["pid"]
            assert row["split_index"] == 544 + len(rows) == freeze["schedule"][str(seed)][index]
            trace = sealed(files["RUN-003/" + row["trace_path"]])
            assert trace["prompt"] == policy["prompts"][index]
            trace_check(row, trace, question)
            packets(files, row, trace, checks, counts)
            counts["truncated"] += sum(item["truncated"] for item in trace["outcomes"])
            counts["max_row_error"] = max(counts["max_row_error"], trace["row_error"])
            expected.append(f"GROUP_COMMITTED {seed} development {index} {row['valid_tokens']}")
            previous = digest(row)
            ids.append(previous)
            rows.append(row)
        assert [" ".join(s.split()[:5]) for s in journal if s.startswith("GROUP_COMMITTED")] == expected
        mixed = sum(bool(sum(r["rewards"])) for r in rows[-8:])
        vjp = Counter(s.split()[2] for s in journal if s.startswith("VJP "))
        assert vjp == Counter({label: 4*mixed for label in row["labels"]})
        checks["vjp_calls"] += vjp.total()
        assert sealed(files[stem + "finished.json"]) == dict(seed=seed, execution=identity, rows=ids)
        checks["sealed_seeds"] += 1
    official = json.loads(files["verify003/verification.json"])
    assert checks == Counter(official["checks"]) and official["execution"] == identity
    print("Verified receipts", dict(checks))
    print("Supplementary diagnostics", dict(counts))
    print("Trace and row bytes", [sum(len(v) for k, v in files.items() if key in k)
                                  for key in ("/trace.json", "/row_")])
    timings = [t for row in rows for t in row["timing"]]
    print("Largest score row-sum residual", max(t["sum_error"] for t in timings))
    print("Encoding seconds", {k: sum(t["encode_s"][k] for t in timings)
                               for k in timings[0]["encode_s"]})
    print("Totals", {k: sum(r[k] for r in rows) for k in
                     ("valid_tokens", "conditional_resamples", "wire_bytes", "audit_json_bytes")})
    return rows, files


def risk(row):
    # Transform each recorded Gram by sparse signed contrasts, keeping binary64 entries exact.
    matrix = np.asarray(row["gram"])
    assert matrix.shape == (12, 12) and np.isfinite(matrix).all()
    assert np.array_equal(matrix, matrix.T)
    if len(set(row["rewards"])) == 1:
        assert not matrix.any()
    else:
        assert matrix[0, 0] > 0 and np.linalg.eigvalsh(matrix)[0] >= -1e-9 * matrix.trace()
    gram = np.vectorize(Fraction, otypes=[object])(matrix)
    labels = row["labels"]
    transform = np.eye(12, dtype=int)
    for i, label in enumerate(labels):
        if label != "L0" and not label.startswith("D"):
            transform[i, labels.index("L0")] = -1
    errors = transform @ gram @ transform.T
    results = {}
    for method in METHODS:
        first = labels.index(method + ".0")
        second = first if method == "TOP32" else labels.index(method + ".1")
        a, b = errors[first, first], errors[second, second]
        cross = errors[first, second]
        assert min(a, b) >= 0
        results[method] = list(map(float, ((a+b)/2, cross, (a+b)/2-cross, a, b)))
    diagnostics = []
    for prefix in ("", "D"):
        for r in (0, 1):
            m = labels.index(f"{prefix}MC6.{r}")
            c = labels.index(f"{prefix}C23.{r}")
            gap = errors[m,m] - errors[c,c]
            distance = gram[m,m] + gram[c,c] - 2*gram[m,c]
            interaction = 2*(errors[m,c] - errors[c,c])
            assert gap == distance + interaction
            diagnostics.append([float(gap), float(distance), float(interaction)])
    return results, diagnostics


def statistics(rows, files):
    def table(name):
        return list(csv.DictReader(files[f"verify003/{name}.csv"].decode().splitlines()))

    measured, diagnostics = zip(*(risk(row) for row in rows))
    sample = {method: np.array([item[method] for item in measured]) for method in METHODS}
    summary = json.loads(files["verify003/summary.json"])
    energy = np.mean([row["gram"][0][0] for row in rows])
    for record in table("groups"):
        if record["method"] != "L0":
            vector = sample[record["method"]][int(record["split_index"])-544]
            for field, value in zip(("mse", "bias2", "variance", "error0_norm2", "error1_norm2"), vector):
                if record[field]:
                    assert math.isclose(value, float(record[field]), rel_tol=1e-11, abs_tol=1e-8)
    print("L0 energy", energy)
    for name, values in sample.items():
        print(name, "MSE, signed cross, variance, two errors", values.mean(axis=0).tolist(),
              "normalized", values[:, 0].mean()/energy)
    diag = np.array(diagnostics).reshape(24,2,2,3)
    print("Direct and differenced gap, distance, twice cross", diag.mean(axis=(0,2)))
    print("Cross signs", (diag[:,:,:,2] > 0).sum(axis=(0,2)), (diag[:,:,:,2] < 0).sum(axis=(0,2)))

    rng = np.random.Generator(np.random.PCG64(20261217))
    indices = rng.integers(8, size=(5000,3,8), dtype=np.int64)
    assert sha(indices.astype("<i8").tobytes()) == summary["bootstrap"]["indices_sha256"]
    # Weight the original complete blocks by multiplicity in each draw.
    picks = indices + 8*np.arange(3)[None,:,None]
    weights = np.stack([np.bincount(draw.ravel(), minlength=24) for draw in picks])
    bootstrap = table("bootstrap")
    for candidate, baseline in CONTRASTS:
        key = candidate + "_vs_" + baseline
        a, b = (sample[method][:,0] for method in (candidate, baseline))
        denominator = weights @ b
        assert np.all(denominator > 0)
        draws = 1 - (weights @ a) / denominator
        np.testing.assert_allclose(draws, [float(draw[key]) for draw in bootstrap], atol=1e-12, rtol=0)
        interval = np.quantile(draws, [.025, .975])
        pooled = 1 - a.mean()/b.mean()
        seed_gain = 1 - a.reshape(3,8).mean(axis=1)/b.reshape(3,8).mean(axis=1)
        drops = []
        for entry in table("sensitivity"):
            if entry["comparison"] != key:
                continue
            weight = np.ones(24)
            s = SEEDS.index(int(entry["seed"]))
            weight[8*s:8*s+8] = 0 if entry["delete"] == "seed" else 8/7
            if entry["delete"] == "group":
                weight[int(entry["split_index"])-544] = 0
            gain = 1 - (weight @ a)/(weight @ b)
            assert abs(gain - float(entry["gain"])) < 1e-12
            drops.append((entry["delete"], gain))
        worst = [int(r["split_index"]) for r in table("worst") if r["comparison"] == key]
        assert worst == (544 + np.argsort(b-a, kind="stable")[:5]).tolist()
        assert len(drops) == 27
        print(key, "gain, seed, CI", pooled, seed_gain, interval, "worst", worst)
        for kind in ("group", "seed"):
            subset = [gain for label, gain in drops if label == kind]
            print("delete", kind, min(subset), max(subset))
        for i in np.flatnonzero(b):
            print(544+i, "gain, relative contribution", 1-a[i]/b[i], (b[i]-a[i])/(b-a).sum())
    concentration = np.sort(sample["MC6"][:,0])[-3:].sum()/sample["MC6"][:,0].sum()
    print("Three largest MC6 terms", concentration)
    for c, b in (("C23", "MC6"), ("DC23", "DMC6")):
        errors = 1 - sample[c][:,3:].sum(axis=0)/sample[b][:,3:].sum(axis=0)
        print(c, "wins by replica, gains", (sample[c][:,3:] < sample[b][:,3:]).sum(axis=0), errors)
    print("TOP32 beats C23", np.count_nonzero(sample["TOP32"][:,0] < sample["C23"][:,0]))


def old_indices(seed, name, n):
    key = int(digest(["v1.0", seed, "bootstrap", name, 0])[:16], 16) % (1 << 63)
    rng = random.Random(key)
    indices = np.array([rng.randrange(n) for _ in range(5000*n)]).reshape(5000,n)
    return np.vstack((np.arange(n), indices))


def legacy_terms(row):
    gram = np.array(row["gram"])
    r = np.array(row["rewards"], dtype=float)
    u = (r-r.mean()) / 7
    peers = 1 - np.eye(8)

    def weighted(w):
        mass = peers @ w
        assert np.all(mass > 0)
        return (r - (peers @ (w*r)) / mass) / 8

    f = weighted(gram.diagonal())
    v = weighted(np.array(row["proxy"])) - u
    return [u @ gram @ u, (f*f-u*u) @ gram.diagonal(), f @ gram @ f - u @ gram @ u,
            u @ gram @ v, v @ gram @ v]


def legacy():
    # Scope is the old reversal, H4 versus U, and shared self-evaluation, not the other endpoints.
    inputs = json.loads((DEV / "inputs.json").read_bytes())
    estimates = []
    evaluations = []
    shared = old_indices(SEEDS[0], "eval_shared", 32)
    eval_ids = []
    for seed in SEEDS:
        data = {}
        stem = f"RUN-002/seeds/{seed}/"
        path = OLD / f"verification/archive/evidence_{seed}.tar.gz"
        with tarfile.open(path, "r|gz") as source:
            for member in source:
                name = member.name.removeprefix(stem)
                if (name == "policies.json" or name.startswith("eval/") or
                        re.match(r"diagnostics/(cal|hold)/row_\d+.json$", name)):
                    data[name] = sealed(source.extractfile(member).read())
        policy = data["policies.json"]
        assert policy["A32"] == inputs["snapshots"][str(seed)]["state"]["bf16_sha256"]
        averages = {}
        for split, n in (("cal", 32), ("hold", 64)):
            records = [data[f"diagnostics/{split}/row_{i:03}.json"] for i in range(n)]
            assert all(row["binding"]["policy_sha256"] == policy["A32"] for row in records)
            terms = np.array([legacy_terms(row) for row in records])
            averages[split] = terms[old_indices(seed, split, n)].mean(axis=1).T
        uv, vv = averages["cal"][3:]
        assert (vv > 0).all()
        alpha = np.clip(-uv/vv, 0, 1)
        ref, diagonal, group, hold_uv, hold_vv = averages["hold"]
        improvement = -alpha*(2*hold_uv + alpha*hold_vv)
        estimates.append([ref, diagonal, group, improvement])
        scores = []
        for arm in ("initial", "A32", "B32"):
            records = [data[f"eval/{arm}/{i:02}.json"] for i in range(32)]
            assert all(row["binding"]["policy_sha256"] == policy[arm] for row in records)
            eval_ids.append(tuple(row["trace"]["semantic_id"] for row in records))
            scores.append([sum(row["trace"]["rewards"])/8 for row in records])
        print("v1.1", seed, "d, g, alpha, counts", diagonal[0]/ref[0], group[0]/ref[0],
              alpha[0], np.sum(scores, axis=1)*8)
        evaluations.append(np.array(scores)[:,shared].mean(axis=2))
    assert len(set(eval_ids)) == 1 and len(set(eval_ids[0])) == 32
    ref, diagonal, group, improvement = np.mean(estimates, axis=0)
    initial, a, b = np.mean(evaluations, axis=0)
    print("Old self-evaluation", initial[0], a[0], b[0])
    for name, values, tail in (("d", diagonal/ref, .0125), ("g", group/ref, .0125),
                               ("H4 vs U", improvement/ref, .025), ("B32 - A32", b-a, .025)):
        print("Old", name, values[0], np.quantile(values[1:], [tail, 1-tail]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to retain audit checks")
    statistics(*archived_rows())
    legacy()
    print("PASS at the archived Gram and disclosed-packet level")
