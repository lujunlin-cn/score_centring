# R1 execution freeze

Code and protocol commit `6e0bcb1dfc1c512e92d941028ea5014a150cfc6a`. Independent implementation review
passed for R1, including all four regression tests. Windows AMD64, Python 3.11.9,
NumPy 2.3.1. The verified D-drive archive is pinned to SHA-256
`f66e16af1af8527292a0837788249ce61b887b97587e747060df8304615556dc`.
Use 2026121401, 2026121402, 2026121403 and PCG64(20261217), 5,000 draws.
The three sealed branches, coefficient conversion, clipping and all exclusions
are fixed in protocol_freeze.md. No accelerator work is needed for R1.

```powershell
py -3.11 -X utf8 -B projects/generalized-score-centering/experiments/EXP-002/v1.7/code/r1.py --archive D:/Score_centring/exp002-v16-r16b/verified_payloads/exp002-v16-r16b-confirm-final.tar.gz --output projects/generalized-score-centering/experiments/EXP-002/v1.7/runs/RUN-001/r1
```
