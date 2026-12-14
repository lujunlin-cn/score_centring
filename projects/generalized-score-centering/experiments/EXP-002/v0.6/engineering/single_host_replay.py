"""Read-only recovery and fused replay of one isolated 0.6B author_smoke step.

Use a fresh process and output per seed. Assign ASCEND_RT_VISIBLE_DEVICES to a
single device (0, 1, or 2) and leave EXP002_PAIR unset. For example:
    python -Bu single_host_replay.py /path/rerun01/tr01 NEW_DIR --seed 2026121102

The current and historical journals stay untouched. Exit 2 records a completed
replay with a strict historical mismatch. Exit 1 indicates incomplete evidence.
"""
import argparse
import os
from pathlib import Path
import socket
import sys
from time import monotonic

from probe_paired_step import MODEL, SEEDS, now, schedule, smoke_inputs
from single_training import DEFAULT_CODE, archived_match, resolve_reference


HISTORY = Path('/root/work/filestorage/ckpt/exp002-v06/engineering-paired-step/paired06-tri-01')


def run(args):
    from build_data import CORPUS, digest, encode, record, sha
    import compare_single_checkpoint as check
    import paired_training
    from policy import DATA, load, torch
    from transformers import AutoTokenizer

    started = monotonic()
    out, seed = args.output, args.seed
    case = args.stage/str(seed)
    reference = resolve_reference(args.reference, MODEL, seed)
    os.chdir(CORPUS)
    question, prompt, inputs = smoke_inputs(DATA)
    plan = schedule(seed, [question])
    current, historical = check.journal(case, seed), check.journal(reference, seed)
    check.require(not current['paired'] and historical['paired'] and current['schedule'] == plan
                  and check.read(case/'input.json')['inputs'] == inputs, 'Wrong seed, inputs or case format')
    check.check_inputs(historical, current)
    source_files = [Path(__file__), Path(check.__file__), Path(paired_training.__file__),
                    Path(sys.modules['single_training'].__file__), Path(sys.modules['recovery_gate'].__file__),
                    Path(sys.modules['probe_paired_step'].__file__), Path(sys.modules['fused_rollout'].__file__)]
    record(out/'input.json', dict(engineering_only=True, model=MODEL, seed=seed, inputs=inputs, schedule=plan,
            stage=str(case), reference=str(reference), command=sys.argv, started=now(), host=socket.gethostname(),
            visible=os.environ['ASCEND_RT_VISIBLE_DEVICES'], sources={f.name: sha(f) for f in source_files},
            source_files={s: sha(case/s) for s in ('input.json', 'schedule.json', 'checkpoints/step_01.json',
                          'logs/update_01.json', 'restored.json', 'summary.json', 'failure.json') if (case/s).is_file()},
            reference_summary_sha256=sha(reference/'engineering_summary.json')))

    comparisons = {}
    for arm in check.ARMS:
        begin = monotonic()
        model = load(MODEL, 0, learner=True)
        check.require(torch.npu.device_count() == 1, 'Expected exactly one NPU')
        restored, master = check.restore(current, arm, model)
        del master, model
        # The shared restore helper loads a CPU master and projects onto the model's device.
        restored['cpu_master_verified'] = restored.pop('cpu_restore_verified')
        restored['projection_device'] = 'npu:0'
        prior = check.read(reference/'engineering_summary.json')['arms'][arm]['recovery']
        comparison = dict(fp32_equal=prior['master_sha256'] == restored['master_sha256'],
                          bf16_equal=prior['bf16_sha256'] == restored['bf16_sha256'],
                          sgd_equal=historical['update']['arms'][arm] == restored['step'])
        comparisons[arm] = comparison
        record(out/f'restored_{arm}.json', dict(arm=arm, current=restored, reference=prior,
               history=comparison, elapsed_s=monotonic()-begin, finished=now()))
        print('RESTORED', seed, arm, comparison, flush=True)

    torch.npu.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(check.read(DATA/'weights.json')[MODEL]['path'], local_files_only=True)
    check.require(tokenizer.eos_token_id == 151645, 'Wrong EOS')
    valid = set(tokenizer.get_vocab().values())
    sampler = load(MODEL, 0, learner=False)
    replay_begin = monotonic()
    q, tokens = [], 0
    for position, item in enumerate(plan):
        begin = monotonic()
        config = dict(model=MODEL, width=2, seed=item['engineering_seed'])
        trace, parts, hashes = paired_training.draw(sampler, tokenizer, valid, question, prompt, config, position)
        del parts
        raw = dict(position=position, engineering_seed=config['seed'], trace=trace, hashes=hashes,
                   elapsed_s=monotonic()-begin, finished=now())
        record(out/f'group_{position:03d}.json', raw)
        archived_match(case, position, trace, hashes)
        archived_match(reference, position, trace, hashes)
        q.append(trace['q_sha256'])
        tokens += trace['valid_tokens']
        print('REPLAY_MATCH', seed, position, raw['elapsed_s'], flush=True)
    q_sha256 = digest(encode(q))
    check.require(tokens == current['update']['valid_tokens'] and q_sha256 == current['update']['q_sha256'],
                  'Changed replay denominator or q journal')
    strict = all(all(values.values()) for values in comparisons.values())
    record(out/'summary.json', dict(engineering_only=True, model=MODEL, seed=seed, replayed=len(q),
           responses=8*len(q), valid_tokens=tokens, q_sha256=q_sha256, own_restore_verified=True,
           replay_matches_both=True, history=comparisons, historical_exact=strict, replay_s=monotonic()-replay_begin,
           elapsed_s=monotonic()-started, finished=now(), files={f.name: sha(f) for f in sorted(out.glob('*.json'))}))
    print('REPLAY_COMPLETE', seed, len(q), 'HISTORICAL_EXACT', strict, flush=True)
    return 0 if strict else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, help='Single-host tr01 directory containing the seed subdirectories')
    parser.add_argument('output', type=Path, help='New, separate directory for one seed')
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--reference', type=Path, default=HISTORY)
    parser.add_argument('--code', type=Path, default=DEFAULT_CODE)
    args = parser.parse_args()
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') not in ('0', '1', '2') or os.environ.get('EXP002_PAIR'):
        parser.error('Set one visible NPU from 0,1,2 and unset EXP002_PAIR')
    args.stage, args.reference, args.output = args.stage.resolve(), args.reference.resolve(), args.output.resolve()
    if any(args.output.is_relative_to(source) for source in (args.stage, args.reference)):
        parser.error('Choose a separate output outside both evidence directories')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(1, str(args.code.resolve()))
    from build_data import record
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        return run(args)
    except BaseException as error:
        record(args.output/'failure.json', dict(seed=args.seed, error=repr(error), finished=now()))
        raise


if __name__ == '__main__':
    sys.exit(main())
