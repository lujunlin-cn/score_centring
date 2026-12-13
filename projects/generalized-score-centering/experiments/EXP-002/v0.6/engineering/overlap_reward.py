"""One reward shard per visible NPU pair. Merge both via preflight_8card.verify_rewards.

The positional arguments match reward_gate.py. Optional --source points to a
stopped shard from the same frozen run. Existing evidence is always read first.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import uuid
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from build_data import rows, sha
from interfaces import advantages, decode, draw_seed
from reward_gate import arms, generate
from training import publish, read
from verify_inputs import BATCHES, MODELS, verify_inputs


def check_gradients(learner, prompt, parts, rewards, name, accumulate):
    from policy import torch
    torch.npu.set_device(1)
    parameters = dict(learner.named_parameters())
    norms = {}
    for arm in arms(name):
        gradients = {}
        accumulate(learner, prompt, parts, rewards, arm, gradients)
        if gradients.keys() != parameters.keys() or any(
                g.shape != parameters[key].shape or g.dtype != torch.float32 for key, g in gradients.items()):
            raise ValueError(f'Incomplete FP32 gradients for {arm}')
        norm = torch.stack([g.norm() for g in gradients.values()]).norm().item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f'Invalid accumulated gradient for {arm}')
        norms[arm] = norm
        del gradients
    learner.zero_grad(set_to_none=True)
    return norms


def validate(group, name, index, width, row, prompt, tokenizer, valid):
    expected = [draw_seed('reward', row['semantic_id'], i) for i in range(0, 8, width)]
    if (group['index'] != index or group['model'] != name or group['batch'] != width
            or group['semantic_id'] != row['semantic_id'] or group['prompt'] != prompt
            or group['seeds'] != expected or not 0 <= group['row_error'] <= 2e-6):
        raise ValueError(f'Changed group identity or probability at {index}')
    rewards = []
    for item in group['outcomes']:
        original = decode(tokenizer, valid, item['tokens'], row)
        if (any(item[key] != value for key, value in original.items())
                or not re.fullmatch('[a-f0-9]{64}', item['q_sha256'])):
            raise ValueError(f'Invalid outcome at {index}')
        rewards.append(item['reward'])
    if group['advantages'] != advantages(rewards):
        raise ValueError(f'Invalid advantages at {index}')
    return len(set(rewards)) > 1


def check_norms(name, norms):
    if set(norms) != set(arms(name)) or any(not math.isfinite(n) or n <= 0 for n in norms.values()):
        raise ValueError('Missing or invalid witness gradients')


def recover(output, source, name, start, width, questions, prompts, tokenizer, valid):
    """Check the entire prefix, including a possible pending witness, before any draw."""
    if source is not None and not source.is_dir():
        raise FileNotFoundError(source)
    saved = {}
    started = set()
    for folder in (output, source) if source is not None else (output,):
        for claim in folder.glob('draw_??.json'):
            started.add(int(claim.stem[-2:]))
        # training.publish fsyncs the complete JSON before renaming its temporary file.
        for path in [*folder.glob('group_*.json'), *folder.glob('group_*.pending')]:
            filename = re.sub(r'\.[a-f0-9]{32}\.pending$', '.json', path.name)
            match = re.fullmatch(r'group_(\d{2})(?:_before_backward)?\.json', filename)
            if not match or int(match[1]) not in range(start, start + 16):
                raise ValueError(f'Unexpected shard file {path}')
            group = read(path)
            if saved.setdefault(filename, group) != group:
                raise ValueError(f'Conflicting evidence for {path.name}')
    witness = None
    complete = set()
    pending = None
    for index in range(start, start + 16):
        final = saved.get(f'group_{index:02d}.json')
        before = saved.get(f'group_{index:02d}_before_backward.json')
        if final is None and before is None:
            continue
        if index != start + len(complete) + int(pending is not None):
            raise ValueError('Gap in archived sampling order')
        sample = before if before is not None else final
        mixed = validate(sample, name, index, width, questions[index], prompts[index], tokenizer, valid)
        if mixed and witness is None:
            witness = index
        if (before is not None) != (index == witness):
            raise ValueError('Missing or misplaced first mixed-group evidence')
        if before is not None:
            if before['gradients'] != {}:
                raise ValueError('Invalid pre-backward evidence')
            if final is None:
                pending = before
                continue
            if any(final[key] != value for key, value in before.items() if key != 'gradients'):
                raise ValueError('Completed group differs from pre-backward evidence')
            check_norms(name, final['gradients'])
        elif final['gradients'] != {}:
            raise ValueError('Unexpected gradients outside witness')
        complete.add(index)
    missing = started - complete
    if pending is not None:
        missing.discard(witness)
    if missing:
        raise RuntimeError(f'Missing evidence for an interrupted draw {sorted(missing)}')
    # Import pre-backward evidence before its final record, in sampling order.
    for filename in sorted(saved, key=lambda key: (key[6:8], 'before_backward' not in key)):
        if not (output / filename).exists():
            publish(output / filename, saved[filename])
    return complete, witness, pending


def collect(name, start, width, output, questions, prompts, sampler, tokenizer, check, peaks, *,
            source=None, process=None):
    if name not in MODELS or start not in (0, 16) or width not in BATCHES:
        raise ValueError('Invalid frozen shard')
    valid = set(tokenizer.get_vocab().values())
    complete, witness, pending = recover(output, source, name, start, width, questions, prompts, tokenizer, valid)

    def commit(group, started):
        result = dict(group, elapsed_s=time.monotonic()-started, peak_bytes=peaks())
        publish(output / f"group_{group['index']:02d}.json", result)
        correct = sum(item['reward'] for item in group['outcomes'])
        print(name, group['index'], 'correct', correct, 'seconds', result['elapsed_s'], flush=True)

    def finish(group, norms, started):
        check_norms(name, norms)
        commit(dict(group, gradients=norms), started)

    def backward(group, parts, rewards, started):
        finish(group, check(group['prompt'], parts, rewards, name), started)

    future = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='learner') as pool:
        for index in range(start, start + 16):
            if future is not None and future.done():
                future.result()
            if index in complete:
                continue
            row, prompt = questions[index], prompts[index]
            started = time.monotonic()
            if index == witness:
                print('REPLAY_PENDING', name, index, flush=True)
            else:
                # A hard kill during generation must not look like a fresh sampling slot.
                publish(output / f'draw_{index:02d}.json', dict(model=name, index=index, batch=width,
                                                              semantic_id=row['semantic_id']))
            draw = process.generate if process is not None else generate
            outcomes, parts, seeds, error = draw(sampler, tokenizer, valid, prompt, row, width)
            if future is not None and future.done():
                future.result()
            rewards = [item['reward'] for item in outcomes]
            group = dict(index=index, model=name, semantic_id=row['semantic_id'], prompt=prompt, seeds=seeds,
                         outcomes=outcomes, row_error=error, gradients={}, batch=width, advantages=advantages(rewards))
            mixed = validate(group, name, index, width, row, prompt, tokenizer, valid)
            if index == witness and group != pending:
                raise RuntimeError(f'Pending witness replay changed at {index}')
            if mixed and witness is None:
                witness = index
                publish(output / f'group_{index:02d}_before_backward.json', group)
            if index == witness:
                if process is None:
                    future = pool.submit(backward, group, parts, rewards, started)
                else:
                    from functools import partial
                    future = process.start(group, parts, partial(finish, group, started=started))
            else:
                commit(group, started)
            del parts
        if future is not None:
            future.result()


def tensor_sha(tensor):
    data = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def validate_parts(group, parts, eos):
    """Bind CPU tensors to the per-response evidence, including valid token truncation."""
    from policy import VOCAB, torch
    width = group['batch']
    if width != 2 or len(parts) != 4 or len(group['outcomes']) != 8:
        raise ValueError('Expected four width-two microbatches')
    maximum = 0.
    for offset, (ids, q, lengths) in enumerate(parts):
        if (len(lengths) != width or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths)
                or ids.device.type != 'cpu' or q.device.type != 'cpu' or ids.dtype != torch.long
                or q.dtype != torch.float32 or q.requires_grad or ids.shape != (max(lengths), width, 1)
                or q.shape != (max(lengths), width, VOCAB)):
            raise ValueError('Invalid CPU tensor shapes, dtypes or response lengths')
        for lane, length in enumerate(lengths):
            item = group['outcomes'][offset * width + lane]
            response = ids[:, lane, 0].tolist()
            valid_length = response.index(eos) + 1 if eos in response else 1024
            if valid_length != length or response[:length] != item['tokens']:
                raise ValueError('Changed tokens or EOS')
            weights = q[:length, lane].contiguous()
            error = (weights.sum(-1, dtype=torch.float64) - 1).abs().max().item()
            if (not 0 <= error <= 2e-6 or weights.min().item() < 0
                    or (weights.gather(1, ids[:length, lane]) <= 0).any() or tensor_sha(weights) != item['q_sha256']):
                raise ValueError('Changed q or invalid multinomial distribution')
            maximum = max(maximum, error)
    if maximum != group['row_error']:
        raise ValueError('Inconsistent probability summary')


def watch_parent(pid):
    while os.getppid() == pid:
        time.sleep(0.5)
    os._exit(3)


def receive(path, expected):
    from policy import torch
    # Ownership of this one-use file transfers to the reader. Hash and load the same open descriptor.
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError('Transfer checksum mismatch')
        stream.seek(0)
        payload = torch.load(stream, weights_only=True, map_location='cpu')
    if set(payload) != {'group', 'parts', 'transfer_id'} or path.stem != payload['transfer_id']:
        raise ValueError('Unexpected or stale witness')
    return payload['group'], payload['parts']


def tokenizer_for(name):
    from policy import DATA
    from transformers import AutoTokenizer
    info = read(DATA / 'weights.json')[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    if tokenizer.eos_token_id != read(DATA / f'{name}.json')['eos']:
        raise ValueError('Changed EOS token')
    return tokenizer


def check_witness(group, parts, output):
    from kv_replay import accumulate_prefix
    from policy import DATA, load, torch
    verify_inputs(DATA)
    index, name = group['index'], group['model']
    if name not in MODELS or type(index) is not int or index not in range(32):
        raise ValueError('Bad witness index or model')
    if group != read(output / f'group_{index:02d}_before_backward.json') or group['gradients']:
        raise ValueError('Witness differs from its original journal entry')
    row = rows(DATA / 'validation.jsonl')[index]
    prompt = rows(DATA / f'{name}_validation.jsonl')[index]
    tokenizer = tokenizer_for(name)
    if not validate(group, name, index, 2, row, prompt, tokenizer, set(tokenizer.get_vocab().values())):
        raise ValueError('The gradient witness has constant reward')
    validate_parts(group, parts, tokenizer.eos_token_id)
    rewards = [item['reward'] for item in group['outcomes']]
    learner = load(name, 1)
    norms = check_gradients(learner, prompt, parts, rewards, name, accumulate_prefix)
    torch.npu.synchronize(1)
    return dict(norms=norms, peak_bytes=torch.npu.max_memory_allocated(1))


def learner_main(argv, evaluate=check_witness):
    path, checksum, pid, descriptor = argv
    threading.Thread(target=watch_parent, args=(int(pid),), daemon=True).start()
    path = Path(path)
    # The exclusive receipt prevents two child invocations from consuming the same transfer.
    with path.with_suffix('.receipt').open('x') as file:
        file.write(checksum + '\n')
    group, parts = receive(path, checksum)
    result = evaluate(group, parts, path.parent)
    check_norms(group['model'], result['norms'])
    result.update(index=group['index'], model=group['model'], transfer_sha256=checksum)
    target = path.with_suffix('.json')
    publish(target, result)
    with os.fdopen(int(descriptor), 'wb') as pipe:
        pipe.write(sha(target).encode('ascii'))


class ProcessWitness:
    """One sampler on NPU 0, one fresh interpreter for the witness on NPU 1."""
    def __init__(self, output, script=Path(__file__)):
        self.output = output.resolve()
        self.script = script.resolve()
        self.process = None
        self.reader = None
        self.completed = None
        self.peak = 0

    def start(self, group, parts, finish):
        from policy import torch
        if self.process is not None:
            raise RuntimeError('Duplicate witness submission')
        self.group = group
        self.finish = finish
        self.path = self.output / f'witness_{uuid.uuid4().hex}.pt'
        with self.path.open('xb') as file:
            torch.save(dict(transfer_id=self.path.stem, group=group, parts=parts), file)
            file.flush()
            os.fsync(file.fileno())
        self.path.chmod(0o400)
        self.checksum = sha(self.path)
        reader, writer = os.pipe()
        self.reader = os.fdopen(reader, 'rb')
        try:
            command = [sys.executable, '-Bu', str(self.script), '--learner', str(self.path), self.checksum,
                       str(os.getpid()), str(writer)]
            self.process = subprocess.Popen(command, pass_fds=(writer,))
        finally:
            os.close(writer)
        print('WITNESS', self.process.pid, group['model'], group['index'], self.checksum, flush=True)
        return self

    def done(self):
        return self.process is not None and self.process.poll() is not None

    def check_failure(self):
        if self.done() and self.process.returncode != 0:
            raise RuntimeError(f'Learner failed with exit code {self.process.returncode}')

    def result(self):
        if self.completed is None:
            self.process.wait()
            self.check_failure()
            target = self.path.with_suffix('.json')
            if self.reader.read(65) != sha(target).encode('ascii'):
                raise ValueError('Unverified learner result')
            result = read(target)
            if (result['transfer_sha256'] != self.checksum or result['index'] != self.group['index']
                    or result['model'] != self.group['model'] or not result['peak_bytes'] > 0):
                raise ValueError('Learner receipt differs from the submitted transfer')
            check_norms(self.group['model'], result['norms'])
            self.peak = result['peak_bytes']
            self.finish(result['norms'])
            self.completed = result
            self.path.unlink()
        return self.completed

    def generate(self, sampler, tokenizer, valid, prompt, row, width):
        import graph_sampling
        if self.process is None or self.completed is not None:
            return graph_sampling.generate(sampler, tokenizer, valid, prompt, row, width)
        with graph_sampling._bind(sampler, width).activate() as model:
            return generate(GuardedSampler(model, self), tokenizer, valid, prompt, row, width)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.reader is not None:
            self.reader.close()


class GuardedSampler:
    """Propagate a failed learner before launching the next token in a pending group."""
    def __init__(self, model, witness):
        self.model = model
        self.witness = witness

    def parameters(self):
        return self.model.parameters()

    def __call__(self, **kwargs):
        self.witness.check_failure()
        return self.model(**kwargs)


def run(name, start, width, output, *, source=None):
    import fcntl
    from contextlib import closing
    from policy import DATA, load, torch
    if width != 2:
        raise ValueError('Expected the verified production width of two')
    verify_inputs(DATA)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.overlap.lock').open('a') as lock, closing(ProcessWitness(output)) as witness:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tokenizer = tokenizer_for(name)
        questions = rows(DATA / 'validation.jsonl')
        prompts = rows(DATA / f'{name}_validation.jsonl')
        sampler = load(name, 0, learner=False)
        collect(name, start, width, output, questions, prompts, sampler, tokenizer, None,
                lambda: [torch.npu.max_memory_allocated(0), witness.peak], source=source, process=witness)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--learner']:
        learner_main(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('model', choices=MODELS)
        parser.add_argument('start', type=int, choices=(0, 16))
        parser.add_argument('width', type=int, choices=(2,))
        parser.add_argument('output', type=Path)
        parser.add_argument('--source', type=Path, help='Prior stopped shard directory for this same pair')
        args = parser.parse_args()
        run(args.model, args.start, args.width, args.output, source=args.source)
