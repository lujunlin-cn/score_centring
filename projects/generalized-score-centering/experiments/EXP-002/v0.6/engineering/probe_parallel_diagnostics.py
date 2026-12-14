"""Two-host author_smoke exercise for paired diagnostic commits and full VJPs.

Start in two containers with the same fresh shared --root and the same length.
Both run the frozen 0.6B stress trace. Each host computes one paired measurement
and publishes a separate engineering receipt, isolated from any training case.
"""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

from probe_block_reference import GATE, bind, checksum, smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', type=int, required=True, choices=(2, 3))
    parser.add_argument('--length', type=int, default=32, choices=(8, 32, 128, 512, 1024))
    args = parser.parse_args()
    root = args.root.resolve()
    node = bind(args.device, 'A')
    import torch
    import diagnostics
    import parallel_diagnostics as parallel
    from build_data import rows, digest, encode
    from paired_training import Pair
    from parallel_sampling import hashes, replay
    from policy import DATA, load, seed_for
    from training import publish

    pair = Pair(root/'paired', ('A', 'B')[node], timeout=900.)
    with pair.guard():
        directory = root/'verification'
        directory.mkdir(exist_ok=True)
        agreement = dict(length=args.length, model='Qwen3-0.6B', layout=parallel.parallel_plan(),
                         module=checksum(Path(parallel.__file__)), probe=checksum(Path(__file__)))
        pair.agree('setup', agreement)
        identity, learner, prompt, expected, _ = smoke(0, 'A')
        initial = load(identity['model'], 0, learner=False)
        with torch.no_grad():
            ids, q = replay(initial, prompt, identity['seed'], args.length)
        trace = GATE/'parity/merged'
        if args.length == 8:
            expected_q = json.loads((trace/'Qwen3-0.6B_2.json').read_bytes())['short_q']['8']
        else:
            expected_q, = [r['q_sha256'] for r in json.loads((trace/'summary.json').read_bytes())
                           if (r['model'], r['batch'], r['length']) == (identity['model'], 2, args.length)]
        if not torch.equal(ids, expected[:args.length, :, 0].cpu()) or hashes(ids, q)[args.length] != expected_q:
            raise ValueError('Changes in frozen g02 author_smoke trace')
        inputs = dict(tokens=ids.tolist(), q_sha256=expected_q, seed=identity['seed'])
        # Race the same name exactly as concurrent arms in diagnostics.condition.
        parallel.commit_behavior(pair, directory/'behavior_000.json', inputs)
        pair.agree('inputs', dict(identity=identity, trace=digest(encode(inputs))))
        print('PAIRED_INPUT', pair.arm, expected_q, flush=True)
        question_file = DATA/'smoke.jsonl'
        if checksum(question_file) != json.loads((DATA/'data_manifest.json').read_bytes())['splits']['smoke']['sha256']:
            raise ValueError('Changed smoke record')
        question, = rows(question_file)
        site = diagnostics.positions(args.length, seed_for(2026121102, 'positions', question['semantic_id'], 0))[-1]
        moment = time.monotonic()
        torch.npu.reset_peak_memory_stats(0)
        totals = [torch.zeros_like(param, dtype=torch.float32) for param in learner.parameters()]
        with parallel.kernels(pair):
            result, vectors = diagnostics.measure_part(learner, initial,
                dict(prompt=prompt[0].cpu().tolist(), rewards=[None, None]),
                (ids.unsqueeze(-1), q, [args.length]*2), 0, [[site], []], totals, None, True)
        torch.npu.synchronize()
        elapsed = time.monotonic()-moment
        hashes_by_site = {k: digest(array.tobytes()) for k, array in vectors.items()}
        receipt = dict(engineering_only=True, host=socket.gethostname(), arm=pair.arm, seconds=elapsed,
                       device=args.device, command=sys.argv, peak_bytes=torch.npu.max_memory_allocated(0),
                       trajectories=result, vectors=hashes_by_site)
        publish(pair.folder/'measured.json', receipt)
        peer = pair.wait(pair.peer/'measured.json')
        if peer['vectors'] != hashes_by_site or peer['trajectories'] != result:
            raise RuntimeError('Two-host site hashes or shared-weight diagnostic metrics differ')
        summary = dict(host=receipt['host'], partner=peer['host'], q=expected_q, length=args.length,
                       own_s=elapsed, peer_s=peer['seconds'], peak_bytes=receipt['peak_bytes'])
        publish(pair.folder/'verified.json', summary)
        print('COMPARED', summary, flush=True)


if __name__ == '__main__':
    main()
