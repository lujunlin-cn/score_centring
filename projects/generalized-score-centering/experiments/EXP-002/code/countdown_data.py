"""Generate and render the frozen EXP-002 Countdown prompt groups."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import platform
import re


GENERATOR_REVISION = "1ac2f636792062624fcaa3a65dcf03772f79ca33"
DATA_SEED = 2026121101
SPLITS = {"train": (0, 20000), "validation": (20000, 21000), "test": (21000, 22000)}
CONFIG = dict(min_numbers=4, max_numbers=6, min_value=1, max_value=100,
              min_target=100, max_target=999, operators=("+", "-", "*", "/"),
              shuffle=True, size=100000, seed=DATA_SEED)
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv}
PROMPT = ("Use each number in {numbers} exactly once to make {target}. "
          "Use only +, -, *, / and parentheses. Return only <answer>expression</answer> with no equals sign.")
ANSWER = re.compile(r"\s*<answer>([^<>]+)</answer>\s*\Z")


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stable_seed(seed, *purpose):
    return int(digest(encode([seed, *purpose]))[:16], 16) & ((1 << 63) - 1)


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_rows(path, rows):
    with path.open("xb") as handle:
        for row in rows:
            handle.write(encode(row) + b"\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def evaluate_expression(text, numbers, target):
    text = text.strip()
    if not re.fullmatch(r"[0-9+*/()\s-]+", text):
        return "syntax"
    used = Counter()

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used[node.value] += 1
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Unsupported operator or operand")

    try:
        value = evaluate(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return "syntax"
    if used != Counter(numbers):
        return "number_multiset"
    return "correct" if value == target else "value"


def score(text, numbers, target, *, invalid_token=False):
    if invalid_token:
        return 0, "invalid_token"
    match = ANSWER.fullmatch(text)
    if not match:
        return 0, "answer_format"
    result = evaluate_expression(match[1], numbers, target)
    return int(result == "correct"), result


def generate(output):
    import sympy
    from reasoning_gym.games.countdown import CountdownConfig, CountdownDataset

    if sympy.__version__ != "1.14.0":
        raise RuntimeError("Countdown requires the frozen SymPy 1.14.0")
    output.mkdir(parents=True, exist_ok=False)
    data = CountdownDataset(CountdownConfig(**CONFIG))
    unique = {}
    failures = []
    reference_results = Counter()
    for idx in range(CONFIG["size"]):
        try:
            item = data[idx]
        except ValueError as error:
            if "Failed to generate valid expression" not in str(error):
                raise
            failures.append(idx)
            continue
        numbers, target = item["metadata"]["numbers"], item["metadata"]["target"]
        if not (4 <= len(numbers) <= 6 and all(1 <= i <= 100 for i in numbers) and 100 <= target <= 999):
            raise ValueError(f"Upstream row {idx} lies outside the approved domain")
        semantic_id = digest(encode([sorted(numbers), target]))
        if semantic_id in unique:
            continue
        status = evaluate_expression(item["answer"], numbers, target)
        reference_results[status] += 1
        unique[semantic_id] = dict(semantic_id=semantic_id, source_index=idx, numbers=numbers,
                                   target=target, reference=item["answer"], reference_status=status)
        if len(unique) % 1000 == 0:
            print(f"Generated {len(unique)} distinct groups at source index {idx}", flush=True)
        if len(unique) == 22000:
            break
    if len(unique) != 22000:
        raise ValueError("Approved candidate stream did not yield 22,000 distinct prompts")
    rows = sorted(unique.values(), key=lambda row: digest(f"{DATA_SEED}:split:{row['semantic_id']}".encode()))
    files = {}
    for split, (start, end) in SPLITS.items():
        path = output / f"{split}.jsonl"
        write_rows(path, rows[start:end])
        files[split] = {"count": end - start, "sha256": hash_file(path)}
    write_rows(output / "vcpo_size_matched.jsonl", rows[:9000])
    write_json(output / "dataset_manifest.json", {
        "generator_revision": GENERATOR_REVISION, "config": CONFIG, "python": platform.python_version(),
        "sympy": sympy.__version__, "splits": files, "source_errors": failures,
        "last_source_index": idx, "reference_checks": reference_results,
        "vcpo_size_matched_sha256": hash_file(output / "vcpo_size_matched.jsonl"),
    })


def render(dataset, model, model_path):
    from transformers import AutoTokenizer

    manifest = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    max_tokens = 0
    rendered_hashes = {}
    seen = set()
    for split, (start, end) in SPLITS.items():
        source = dataset / f"{split}.jsonl"
        if hash_file(source) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Frozen dataset SHA mismatch for {split}")
        rows = read_rows(source)
        ids = {row["semantic_id"] for row in rows}
        if len(rows) != end - start or len(ids) != len(rows) or seen & ids:
            raise ValueError(f"Duplicate or missing semantic IDs in {split}")
        seen.update(ids)
        messages = [[{"role": "user", "content": PROMPT.format(
            numbers=", ".join(map(str, row["numbers"])), target=row["target"],
        )}] for row in rows]
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False, return_dict=False)
        if len(tokens) != len(rows):
            raise ValueError(f"Unexpected template batch size for {split}")
        max_tokens = max(max_tokens, max(map(len, tokens)))
        if max_tokens > 512:
            raise ValueError(f"Prompt length {max_tokens} exceeds frozen limit in {split}")
        target = dataset / f"{split}_{model}.jsonl"
        write_rows(target, ({**row, "input_ids": ids} for row, ids in zip(rows, tokens, strict=True)))
        rendered_hashes[split] = hash_file(target)
    result = dict(max_prompt_tokens=max_tokens, prompt_hashes=rendered_hashes,
                  template_sha256=digest(tokenizer.chat_template.encode()))
    write_json(dataset / f"prompt_manifest_{model}.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("dataset", type=Path)
    rendering = commands.add_parser("render")
    rendering.add_argument("dataset", type=Path)
    rendering.add_argument("model", choices=("0.8B", "2B"))
    rendering.add_argument("model_path", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.dataset)
    else:
        render(args.dataset, args.model, args.model_path)
