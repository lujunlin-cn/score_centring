# EXP-003 14B candidate question handoff

Status: DRAFT_FOR_REVIEW. This file is a read-only planning artifact for Human and GPT approval. It does not approve dispatch, create a freeze, or replace 14b_execution_protocol.md.

## Candidate allocation

The only existing 14B partition contains 72 held-out rows from author_test in zero-based half-open interval [905, 977). The allocation keeps source order and assigns 24 rows to each proposed seed.

| Proposed seed | Interval | Count | Semantic-ID digest |
|---:|---:|---:|---|
| 2026121401 | [905, 929) | 24 | 097e34520dd03e3ce3f0b582bef470e702f013dd9964a8cd7a92166a104d0511 |
| 2026121402 | [929, 953) | 24 | ac24c0e7db2c58cda122559fb80fd0aaaa7e5a17e60660fb81589d2cc9d5d0f3 |
| 2026121403 | [953, 977) | 24 | 2d91e64728e8cd94c2d57b3d58fe4b1140da5b6b4ecf7a2a5fc0b4d3cf44d99e |

The combined candidate digest is 58cf0f0c363add3ff025724c6d5cadfcebd8d7dbb0ce44d2a776a0b2940fb18a.

candidate_questions.csv records the seed, local index, source index, and semantic ID. The order is deterministic and must remain unchanged if this allocation is approved.

## Offline checks

- The 72 candidate semantic IDs are unique.
- Candidate operand multisets have no overlap with any other v0.5 split, the full Reasoning Gym train/validation/test archive, the v1.2 historical partition, or the v1.4 development and v1.5 confirmation slices.
- Each candidate has two independently checked arithmetic witnesses, proof and reference.
- The three proposed training schedules retain the v1.5 rule of sorting author_train by SHA256([v1.0, seed, schedule, semantic_id]) and taking 256 rows.
- The three training schedules contain 758 unique semantic IDs across 768 schedule entries. No schedule entry is in the 72-row candidate slice.
- Local text receipts and readable members of local archives were scanned for the 72 candidate semantic IDs. No literal match was found. This cannot certify hidden, deleted, or external logs.

Run the self-test from the project root with python -B writing/pre_submission/scale14/verify_preflight.py. It reconstructs the CSV and compares it with preflight.json.

## Scope

The candidate set supports a possible fixed-trajectory 14B replication. It does not provide evidence about 14B until a new protocol is approved, executed, and independently audited. The 23-row [977,1000) reserve remains untouched.

