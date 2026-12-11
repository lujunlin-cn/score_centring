"""Verify exact witnesses for the frozen Countdown corpus without changing its splits."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from countdown_data import SPLITS, evaluate_expression, hash_file, read_rows, write_json, write_rows


def binary_reference(text):
    """Move unary signs into binary sums or differences of existing operands."""
    def render(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value), 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            expression, sign = render(node.operand)
            return expression, -sign
        if not isinstance(node, ast.BinOp):
            raise ValueError("Unexpected syntax in pinned Countdown reference")
        left, sign_left = render(node.left)
        right, sign_right = render(node.right)
        if isinstance(node.op, ast.Sub):
            sign_right *= -1
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if sign_left == sign_right:
                return f"({left}+{right})", sign_left
            if sign_left == -1:
                left, right = right, left
            return f"({left}-{right})", 1
        if isinstance(node.op, ast.Mult):
            return f"({left}*{right})", sign_left * sign_right
        if isinstance(node.op, ast.Div):
            return f"({left}/{right})", sign_left * sign_right
        raise ValueError("Unexpected operator in pinned Countdown reference")

    result, sign = render(ast.parse(text, mode="eval").body)
    return result if sign == 1 else None


def verify(dataset, output):
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    counts = Counter()
    ids = set()
    witnesses = []
    output.mkdir(parents=True, exist_ok=False)
    for split, (start, end) in SPLITS.items():
        file = dataset / f"{split}.jsonl"
        assert hash_file(file) == manifest["splits"][split]["sha256"]
        rows = read_rows(file)
        assert len(rows) == end - start
        for row in rows:
            semantic_id = row["semantic_id"]
            assert semantic_id not in ids
            ids.add(semantic_id)
            inputs = (row["numbers"], row["target"])
            answer = row["reference"]
            if evaluate_expression(answer, *inputs) == "correct":
                counts["upstream_valid"] += 1
                continue
            alternative = binary_reference(answer)
            valid = alternative is not None and evaluate_expression(alternative, *inputs) == "correct"
            counts["rewritten_binary_valid" if valid else "unresolved"] += 1
            witnesses.append({"split": split, "semantic_id": semantic_id, "source_index": row["source_index"],
                              "original_reference": answer, "binary_witness": alternative, "verified": valid})
    write_rows(output / "reference_witnesses.jsonl", witnesses)
    write_json(output / "dataset_verification.json", {"counts": counts, "unique_questions": len(ids),
                                                      "status": "PASS" if not counts["unresolved"] else "UNRESOLVED"})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.dataset, args.output)
