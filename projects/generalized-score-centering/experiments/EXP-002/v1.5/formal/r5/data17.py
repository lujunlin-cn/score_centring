"""Frozen Qwen3-1.7B training inputs. Call load_schedule after probe.initialize."""
import hashlib
import json
from pathlib import Path


TABLE = Path(__file__).with_name("question_table.json")
# Hashes of the selected prompt lists and the corresponding 256 x 4 RNG keys.
# The source order is independently reconstructed by check_schedule.py.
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


def train_keys(seed, sid):
    from runtime11 import digest
    return [int(digest(["v1.0", seed, "train", sid, offset])[:16], 16) & ((1 << 63) - 1)
            for offset in range(0, 8, 2)]


def _schedules(table, questions, prompts, source):
    from runtime11 import digest

    if (table["source"] != "author_train" or table["schema"] != 1
            or set(table["seeds"]) != {str(seed) for seed in SCHEDULE_PINS}):
        raise ValueError("Unexpected training table")
    ids = [row["semantic_id"] for row in questions]
    if (source["source"] != "author_train" or source["count"] != len(ids)
            or len(set(ids)) != len(ids) or digest(ids) != source["pin"]["ids_sha256"]):
        raise ValueError("Unexpected author_train rows or duplicate IDs")
    lookup = {sid: (row, prompt)
              for sid, row, prompt in zip(ids, questions, prompts, strict=True)}
    schedules = {}
    for seed, (prompt_pin, key_pin) in SCHEDULE_PINS.items():
        expected = sorted(ids, key=lambda sid: digest(["v1.0", seed, "schedule", sid]))[:256]
        entry = table["seeds"][str(seed)]
        if (entry["count"] != 256 or entry["ids"] != expected
                or entry["ids_sha256"] != digest(expected)):
            raise ValueError(f"Changed training order for seed {seed}")
        selected = [lookup[sid] for sid in expected]
        if digest([prompt for _, prompt in selected]) != prompt_pin:
            raise ValueError(f"Prompt digest mismatch for seed {seed}")
        if digest([train_keys(seed, sid) for sid in expected]) != key_pin:
            raise ValueError(f"Training RNG domain mismatch for seed {seed}")
        schedules[seed] = selected
    return schedules


def load_schedule(seed, tokenizer):
    """Return 256 (question, token IDs) pairs in frozen training order."""
    from build_data import rows, sha
    from interfaces import messages, templates
    from probe import DATASET, NAME, RELEASE
    from runtime11 import read

    if type(seed) is not int or seed not in SCHEDULE_PINS or NAME != "Qwen3-1.7B":
        raise ValueError("Unexpected seed or model")
    data = DATASET / "data"
    pins = read(RELEASE / "code/input_pins.json")["manifests"]
    for name in ("weights.json", "data_manifest.json", NAME + ".json"):
        if sha(data / name) != pins[name]:
            raise ValueError(f"Changed input manifest {name}")
    manifest = read(data / "data_manifest.json")
    encoded = read(data / (NAME + ".json"))
    source = manifest["splits"]["train"]
    tokens = encoded["splits"]["train"]
    if manifest["cell"] != "D" or manifest["templates"] != templates("D"):
        raise ValueError("Changed D prompt")
    if (encoded["eos"] != 151645 or tokenizer.eos_token_id != encoded["eos"]
            or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != encoded["template_sha256"]):
        raise ValueError("Changed Qwen3-1.7B tokenizer")
    questions = data / "train.jsonl"
    prompts = data / (NAME + "_train.jsonl")
    if (tokens["count"] != source["count"] or sha(questions) != source["sha256"]
            or sha(prompts) != tokens["sha256"]):
        raise ValueError("Changed training inputs")
    schedule = _schedules(read(TABLE), rows(questions), rows(prompts), source)[seed]
    for question, prompt in schedule:
        rendered = tokenizer.apply_chat_template(
            messages("D", question), tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        if question["interface"] != "tags" or rendered != prompt or not 1 <= len(prompt) <= 512:
            raise ValueError(f"Prompt replay failed for {question['semantic_id']}")
    return schedule
