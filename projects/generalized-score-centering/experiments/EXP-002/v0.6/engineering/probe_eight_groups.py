"""Isolated, timed eight-group SGD with the frozen engineering question and paired recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from fused_behavior import GATE, G03, CANDIDATE, checksum
from probe_fused_rollout import evidence


def run(output, node):
    from transformers import AutoTokenizer
    import accelerated_learner
    from build_data import record, rows
    from fused_rollout import generate
    from interfaces import advantages
    from policy import DATA, MODELS, load, probabilities, torch
    from recovery_gate import TrialLearner, tensor_digest
    from reward_gate import arms
    from verify_inputs import MANIFESTS
    name = MODELS[node]
    for filename in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA / filename) != MANIFESTS[filename]:
            raise ValueError(filename)
    data = json.loads((DATA/'data_manifest.json').read_bytes())['splits']['smoke']
    rendered = json.loads((DATA/f'{name}.json').read_bytes())['splits']['smoke']
    if (data['source'] != 'author_smoke' or data['sha256'] != checksum(DATA/'smoke.jsonl')
            or rendered['sha256'] != checksum(DATA/f'{name}_smoke.jsonl')):
        raise ValueError('Wrong pressure split')
    row, = rows(DATA/'smoke.jsonl')
    prompt, = rows(DATA/f'{name}_smoke.jsonl')
    seeds = list(range(2026121102, 2026121110))
    info = json.loads((DATA/'weights.json').read_bytes())[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    if tokenizer.eos_token_id != 151645:
        raise ValueError('Changed EOS')
    files = {p.name: checksum(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    metadata = dict(engineering_only=True, model=name, question=row['semantic_id'], purpose='training',
                    seeds=seeds, batch=2, group_size=8, groups=8, prompt=prompt, command=sys.argv,
                    sources=files, g03=CANDIDATE, host=socket.gethostname(), time=datetime.now(timezone.utc).isoformat())
    record(output/'input.json', metadata)
    sampler = load(name, 0)
    learners = {arm: TrialLearner(load(name, 1)) for arm in arms(name)}
    if torch.npu.device_count() != 2:
        raise ValueError('Expected two NPUs')
    counts, traces = [], []
    grads = {a: {} for a in learners}
    clocks = []

    def draw(index):
        torch.npu.set_device(0)
        begin = time.monotonic()
        result = generate(sampler, tokenizer, valid, prompt, row, 2, seed=seeds[index], purpose='training')
        measured = evidence(result)
        if index < 3:
            previous = G03.parents[1]/f'gsc14-shared-{node}-01'/f'reference_{seeds[index]}.json'
            if measured != json.loads(previous.read_bytes())['trace']:
                raise RuntimeError(f'Different archived trace at {index}')
        print('SAMPLE', index, time.monotonic()-begin, [item['reward'] for item in result[0]], flush=True)
        return result[1], measured, time.monotonic()-begin

    original = accelerated_learner.teacher_logits
    currents = []
    errors = []

    def verify_forward(*args, **kwargs):
        chunks = original(*args, **kwargs)
        weights = currents.pop(0)
        with torch.no_grad():
            peak = 0.
            for start, values in chunks:
                current = torch.stack([probabilities(t) for t in values.unbind()]).cpu()
                expected = weights[start:start+len(values)]
                if not torch.equal(current, expected):
                    peak = max(peak, float((current-expected).abs().max()))
                    record(output/'probability_failure.json', dict(offset=start, max_abs=peak,
                           index=len(counts)-1, completed_checks=len(errors)))
                    raise RuntimeError(f'Initial policy q differs at block {start}, maximum {peak}')
            errors.append(peak)
        return chunks

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(accelerated_learner, 'teacher_logits', verify_forward):
        pending = pool.submit(draw, 0)
        for index in range(8):
            parts, trace, sampling = pending.result()
            record(output/f'group_{index}.json', trace)
            rewards = [x['reward'] for x in trace['outcomes']]
            if trace['advantages'] != advantages(rewards):
                raise RuntimeError('Different advantages')
            counts.append(sum(len(item['tokens']) for item in trace['outcomes']))
            traces.append(checksum(output/f'group_{index}.json'))
            pending = pool.submit(draw, index+1) if index < 7 else None
            timing = dict(group=index, sampling_s=sampling, tokens=counts[-1], backward_s={})
            if len(set(rewards)) > 1:
                for arm, learner in learners.items():
                    begin = time.monotonic()
                    currents.extend(q for _, q, _ in parts)
                    accelerated_learner.accumulate_group(learner.model, prompt, parts, rewards, arm, grads[arm])
                    torch.npu.synchronize(1)
                    if currents or len(grads[arm]) != len(list(learner.model.parameters())):
                        raise RuntimeError('Incomplete gradient or verification')
                    timing['backward_s'][arm] = time.monotonic()-begin
                    print('LEARNER', index, arm, timing['backward_s'][arm], len(errors), flush=True)
            del parts
            record(output/f'timing_{index}.json', timing)
            clocks.append(timing)
    train_s = time.monotonic()-started
    results = {}
    for arm, learner in learners.items():
        before = time.monotonic()
        step = learner.step(grads.pop(arm), counts)
        sgd_s = time.monotonic()-before
        fp32 = tensor_digest(learner.master)
        bf16 = tensor_digest(dict(learner.model.named_parameters()))
        meta = dict(arm=arm, traces=traces, source=checksum(output/'input.json'), step=1)
        path = output/f'{arm}.pt'
        begin = time.monotonic()
        pin = learner.save(path, meta)
        save_s = time.monotonic()-begin
        begin = time.monotonic()
        restored = TrialLearner(load(name, 1))
        restored.restore(path, pin, meta)
        if (tensor_digest(restored.master) != fp32 or tensor_digest(dict(restored.model.named_parameters())) != bf16
                or restored.optimizer.state_dict() != learner.optimizer.state_dict()):
            raise RuntimeError('Restored state changed')
        results[arm] = dict(step=step, master=fp32, projected=bf16, checkpoint_sha256=pin, sgd_s=sgd_s,
                            save_s=save_s, restore_check_s=time.monotonic()-begin)
        record(output/f'update_{arm}.json', results[arm])
        del restored
        print('UPDATE', arm, step, flush=True)
    for index in range(8):
        parts, test, _ = draw(index)
        del parts
        if test != json.loads((output/f'group_{index}.json').read_bytes()):
            raise RuntimeError('Token, q or grading changed after recovery')
    summary = dict(inputs=metadata, counts=counts, timings=clocks, hashes=traces, arms=results,
                   training_s=train_s, elapsed_s=time.monotonic()-started, verified_q=len(errors),
                   max_q_error=max(errors), replayed=8, peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)])
    record(output/'summary.json', summary)
    print('PAIRED_EIGHT', name, train_s, summary['elapsed_s'], sum(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    if checksum(G03/'candidate.json') != CANDIDATE:
        raise ValueError('Unexpected g03 archive')
    for filename, pin in json.loads((G03/'candidate.json').read_bytes())['files'].items():
        if checksum(G03/filename) != pin:
            raise ValueError(filename)
    node = int('worker' in socket.gethostname())
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2,3', EXP002_PAIR='2,3', OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE/f'node_{node}')
    sys.path.insert(0, str(G03/'code'))
    try:
        run(output, node)
    except BaseException as exc:
        with (output/'failure.json').open('x') as stream:
            json.dump(dict(error=repr(exc), time=datetime.now(timezone.utc).isoformat()), stream)
        raise
