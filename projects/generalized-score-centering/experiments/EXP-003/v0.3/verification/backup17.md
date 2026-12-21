# Qwen3-1.7B R16b backup verification

Checked on 2026-12-21. The local D: backup is
`D:/Score_centring/exp002-v16-r16b`.

## Local manifest

- `backup_manifest_local.json` lists 919 files.
- Manifest total is 275,821,195 bytes.
- Recomputing every listed file size and SHA-256 produced zero mismatches.
- The directory has two extra files that are not in the manifest. One is the
  manifest itself and the other is an incomplete `.hx-*.part` transfer.

## Training metadata coverage

The raw metadata contains all three R16b seeds.

| Seed | Groups | Updates | Checkpoint receipts | Raw byte size |
|---|---:|---:|---:|---:|
| 2026121401 | 256 | 32 | 4 | 45,883,435 |
| 2026121402 | 256 | 32 | 4 | 44,735,940 |
| 2026121403 | 256 | 32 | 4 | 46,611,510 |

Each seed has `complete.json`, `identity.json`, `schedule.json`, recovery and
replay receipts, all 256 group logs, and all 32 update logs. The local audit
summary reports all three seeds as `COMPLETE`, with recovery, restart and first
step replay true.

The local backup contains no `.pt` files. The 15 required parameter checkpoint
files remain on the remote volume. They are four checkpoints at steps 08, 16,
24 and 32 plus the step-01 recovery file for each of the three seeds. Each is
about 6.882 GB, for roughly 103.2 GB total. The remote strict audit records the
expected SHA-256 for every file.

## Confirmation artifacts

`D:/Score_centring/exp002-v16-r16b-confirm-r4/confirmation.tar` is present and
has the expected 125,030,400 bytes. The final confirmation archive was not
successfully transferred to D: during this check. Its destination remains an
unfinished `.hx-*.part` at 130,023,424 bytes. The local final analysis CSV and
JSON files are already present in the R16b backup.

## Remote transfer status

The remote full training archive is
`/root/work/filestorage/backups/exp002-v16-r16b-20261219.tar`, size
103,373,998,080 bytes. The older local raw `.part` is only 167,772,160 bytes
and is not a verified archive. No remote files were deleted or changed.

The attempted large `hx get` was interrupted by a Browser MCP connection loss
before publication. The current `hx doctor --profile test14b` remains connected
through `chrome_profile`. A retry must use the same destination `.part` with
`--resume`, and must finish with the expected remote SHA-256 before treating
the archive as present.

## Required follow-up

1. Transfer and verify the 15 `.pt` checkpoint files, or transfer the complete
   remote archive and extract only those files locally.
2. Resume the final confirmation archive to a verified destination.
3. Do not delete the remote `.part` files or any R16b evidence before these
   two transfers have passed SHA-256 verification.
