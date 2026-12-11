# EXP-002 Protocol Freeze

Human approved EXP-002 v0.2 on December 11, 2026 (Asia/Shanghai). The approved bytes of [spec_v0_2.md](spec_v0_2.md) have SHA-256 `e1d9a855a74ed288f0d4d249bd984c8650eb2d8aa253cbb8ecff857492191df9`. Sections revised in v0.2 supersede the corresponding sections of [v0.1](spec.md). The v0.1 document supplies the remaining fixed settings and deliverables. The [independent protocol review](protocol_review.md) records the motivation for the revision.

| Item | Frozen value |
|---|---|
| Model revisions | `Qwen/Qwen3.5-0.8B-Base@dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, `Qwen/Qwen3.5-2B-Base@b1485b2fa6dfa1287294f269f5fb618e03d52d7c` |
| Data generator | `open-thought/reasoning-gym@1ac2f636792062624fcaa3a65dcf03772f79ca33`, SymPy 1.14.0 |
| Data, objective and statistics | Approved v0.2, including 4–6 inputs, exact binary reward, fixed sampler, both 0.8B arms, 2B baseline arm, shared rollout groups, and exploratory prompt-group intervals |
| Seeds | Data `2026121101`, runs `2026121102`–`2026121104` |
| Starting Git revision | `664d9c6f330a7b007672264687d20426eba82fb4` |

The implementation SHA-256, dataset manifests, NPU runtime, checkpoint layout and executable commands will be recorded in Execution Freeze after implementation review and the integrated smoke tests.
