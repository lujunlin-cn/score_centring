"""Verify Qwen3-14B files and reconstruct all EXP-003/v0.3 training inputs offline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PIN_PATH = ROOT / "qwen3_14b_pins.json"
TABLE_PATH = ROOT / "question_table.json"
MODEL_PATH = Path("/root/work/filestorage/models/Qwen3-14B")
TRAIN_PATH = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6/data/train.jsonl")
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
PIN_SHA256 = "0d00e114c99d50324ebb6fa616dc8c8d27cfe608d2e594b6997c981f34aa9813"
TABLE_SHA256 = "6ab1675400f8cfc7a4c24fc7d22d06c5d62da26e1b8af8220f34aa1d7ff436be"
# The v0.6 rendering of author_train includes interface="tags" on every row.
TRAIN_SHA256 = "0c4991a0f3ec3ca889eaa05588b947567726355ec9b932982111dcd8b5f5a718"
TEMPLATE_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
TOKENIZER_FILES = ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
METADATA_FILES = {"LICENSE", "README.md", ".gitattributes"}
EOS_TOKEN_ID = 151645
VOCAB_SIZE = 151936

# v1.5 data17 prompt and RNG pins. The 14B tokenizer independently reproduced
# all three prompt digests using the same D messages and chat-template options.
SCHEDULE_PINS = {
    2026121401: (
        "721f35bb0bc6cd7a19f0e10e55d20c744bddb636aacb6480df9f52204af304bb",
        "58f7508908ec939291cc2237958d8b5143b02681bb536c91fd7e52312d0d57ed",
    ),
    2026121402: (
        "5ff2dd44419c079b626e69d94d6c4ebe67761d4c8d22cdbecad8c214c988e4c6",
        "0c0c2440f2d503f006e45a239690e0b8529d79893da3a8c64b23ae80ac57ee58",
    ),
    2026121403: (
        "e30b8390a0d6508f9ad448c7ddefc79a8544d12d6c94db8826a5c654a31432bf",
        "1e4332dc0135bf85f42820a3c3a1c5a35c4a40bb790a1a36ba7b8a7f243c402f",
    ),
}
SEEDS = tuple(SCHEDULE_PINS)

SYSTEM = (
    "You are a helpful assistant. You first thinks about the reasoning process "
    "in the mind and then provides the user with the answer."
)


def prompt_messages(question: dict) -> list[dict[str, str]]:
    """Return the author D prompt without depending on the upstream runtime."""
    numbers = str(question["numbers"])
    target = question["target"]
    user = (
        f"Using the numbers {numbers}, create an equation that equals {target}. "
        "You can use basic arithmetic operations (+, -, *, /) and each number can "
        "only be used once. Show your work in <think> </think> tags. And return the "
        "final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def digest(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _pinned_bytes(path: Path, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or redirected input {path}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Input hash changed for {path.name}")
    return raw


def _hash_model() -> dict[str, str]:
    pins = json.loads(_pinned_bytes(PIN_PATH, PIN_SHA256))
    if pins["revision"] != MODEL_REVISION or MODEL_PATH.is_symlink():
        raise ValueError("Unexpected Qwen3-14B model")
    entries = list(MODEL_PATH.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise ValueError("Unexpected directory or link in Qwen3-14B files")
    files = {path.name for path in entries} - METADATA_FILES
    if files != set(pins["files"]):
        raise ValueError(f"Unexpected Qwen3-14B file set: {sorted(files ^ set(pins['files']))}")
    hashes = {}
    for name, entry in pins["files"].items():
        path = MODEL_PATH / name
        size = path.stat().st_size
        if size != entry["size"]:
            raise ValueError(f"Qwen3-14B size changed for {name}")
        with path.open("rb") as stream:
            if entry["sha256"] is None:
                # The upstream API pins small files by Git object ID.
                data = stream.read()
                blob = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
                if blob != entry["git_blob"]:
                    raise ValueError(f"Qwen3-14B Git blob changed for {name}")
                hashes[name] = hashlib.sha256(data).hexdigest()
            else:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                if hashes[name] != entry["sha256"]:
                    raise ValueError(f"Qwen3-14B hash changed for {name}")
    config = json.loads((MODEL_PATH / "config.json").read_bytes())
    if config["model_type"] != "qwen3" or config["vocab_size"] != VOCAB_SIZE:
        raise ValueError("Unexpected Qwen3-14B output vocabulary")
    return hashes


def _load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)


def _verify_tokenizer(tokenizer) -> set[int]:
    if (tokenizer.eos_token_id != EOS_TOKEN_ID or
            tokenizer.convert_tokens_to_ids("<|im_end|>") != EOS_TOKEN_ID):
        raise ValueError("Qwen3-14B EOS token changed")
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Qwen3-14B chat template changed")
    # The output head has padded rows beyond the tokenizer's actual vocabulary.
    valid = set(tokenizer.get_vocab().values())
    if EOS_TOKEN_ID not in valid or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in valid):
        raise ValueError("Invalid Qwen3-14B tokenizer IDs")
    return valid


def train_keys(seed: int, sid: str) -> list[int]:
    return [int(digest(["v1.0", seed, "train", sid, offset])[:16], 16) & ((1 << 63) - 1)
            for offset in range(0, 8, 2)]


def _schedules() -> dict[int, list[dict]]:
    table = json.loads(_pinned_bytes(TABLE_PATH, TABLE_SHA256))
    if (table["schema"] != 1 or table["source"] != "author_train"
            or set(table["seeds"]) != set(map(str, SEEDS))):
        raise ValueError("Unexpected training table")
    expected_rule = "sort SHA256([v1.0, seed, schedule, semantic_id]) and take first 256"
    if table.get("rule") != expected_rule:
        raise ValueError("table rule changed")
    rows = {}
    for raw in _pinned_bytes(TRAIN_PATH, TRAIN_SHA256).splitlines():
        question = json.loads(raw)
        sid = question["semantic_id"]
        if sid in rows or question["interface"] != "tags":
            raise ValueError("Duplicate or invalid author_train question")
        if digest([sorted(question["numbers"]), question["target"]]) != sid:
            raise ValueError("Changed author_train semantic ID")
        rows[sid] = question
    schedules = {}
    for seed in SEEDS:
        ordered = sorted(rows, key=lambda sid: digest(["v1.0", seed, "schedule", sid]))[:256]
        entry = table["seeds"][str(seed)]
        if (entry["count"] != 256 or len(ordered) != 256 or entry["ids"] != ordered
                or entry["ids_sha256"] != digest(ordered)):
            raise ValueError(f"Changed training order for seed {seed}")
        schedules[seed] = [rows[sid] for sid in ordered]
    return schedules


def _render(tokenizer, valid: set[int], question: dict) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        prompt_messages(question), tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False,
    )
    if not isinstance(prompt, list) or not 1 <= len(prompt) <= 512:
        raise ValueError("Invalid Qwen3-14B prompt length")
    if any(type(token) is not int or token not in valid for token in prompt):
        raise ValueError("Invalid Qwen3-14B prompt token")
    return prompt


def prepare_all() -> tuple[object, dict[int, tuple[list, dict]]]:
    """Read the model once and verify every scheduled prompt and RNG domain."""
    schedules = _schedules()
    hashes = _hash_model()
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    common = {
        "protocol": "EXP-003/v0.3",
        "model_revision": MODEL_REVISION,
        "model_sha256": digest(hashes),
        "tokenizer_sha256": digest({name: hashes[name] for name in TOKENIZER_FILES}),
        "model_files_sha256": hashes,
        "template_sha256": TEMPLATE_SHA256,
        "data_sha256": TRAIN_SHA256,
        "question_table_sha256": TABLE_SHA256,
    }
    prepared = {}
    for seed, rows in schedules.items():
        ids = [question["semantic_id"] for question in rows]
        keys_hash = digest([train_keys(seed, sid) for sid in ids])
        schedule = [(row, _render(tokenizer, valid, row)) for row in rows]
        prompts_hash = digest([prompt for _, prompt in schedule])
        if (prompts_hash, keys_hash) != SCHEDULE_PINS[seed]:
            raise ValueError(f"Prompt or RNG mismatch for seed {seed}")
        binding = dict(common, seed=seed, schedule_sha256=digest(ids),
                       prompt_sha256=prompts_hash, train_keys_sha256=keys_hash)
        prepared[seed] = schedule, binding
    return tokenizer, prepared


def prepare(seed: int, tokenizer=None):
    """Return tokenizer, 256 (question, token IDs) pairs, and immutable input hashes."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    if tokenizer is None:
        tokenizer, prepared = prepare_all()
    else:
        schedules = _schedules()
        hashes = _hash_model()
        valid = _verify_tokenizer(tokenizer)
        common = {
            "protocol": "EXP-003/v0.3", "model_revision": MODEL_REVISION,
            "model_sha256": digest(hashes),
            "tokenizer_sha256": digest({name: hashes[name] for name in TOKENIZER_FILES}),
            "model_files_sha256": hashes, "template_sha256": TEMPLATE_SHA256,
            "data_sha256": TRAIN_SHA256, "question_table_sha256": TABLE_SHA256,
        }
        prepared = {}
        for sid_seed, rows in schedules.items():
            ids = [question["semantic_id"] for question in rows]
            schedule = [(row, _render(tokenizer, valid, row)) for row in rows]
            prompts_hash = digest([prompt for _, prompt in schedule])
            keys_hash = digest([train_keys(sid_seed, sid) for sid in ids])
            if (prompts_hash, keys_hash) != SCHEDULE_PINS[sid_seed]:
                raise ValueError(f"Prompt or RNG mismatch for seed {sid_seed}")
            prepared[sid_seed] = schedule, dict(common, seed=sid_seed,
                schedule_sha256=digest(ids), prompt_sha256=prompts_hash,
                train_keys_sha256=keys_hash)
    schedule, binding = prepared[seed]
    return tokenizer, schedule, binding
