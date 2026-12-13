"""Read-only failure diagnostics. Whole-equation checks never enter reward computation."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random
import re
from statistics import median
import sys
import tarfile

from rebuild_gates import MODELS, ROOT, V04, read, sha
from countdown import score


def author_questions():
    """Reproduce the seeded integer targets in envs/countdown.py at fdca22b."""
    rng = random.Random(0)
    for _ in range(20000):
        for _ in range(200):
            numbers = [rng.randint(1, 100) for _ in range(4)]
            work = list(map(Fraction, numbers))
            while len(work) > 1:
                i, j = rng.sample(range(len(work)), 2)
                x, y = work[i], work[j]
                op = rng.choice('+-*/')
                if op == '/' and y:
                    value = x / y
                elif op == '*':
                    value = x * y
                elif op == '-':
                    value = x - y
                else:
                    value = x + y
                work = [v for k, v in enumerate(work) if k not in (i, j)] + [value]
            if value.denominator == 1 and 1 <= value <= 1000:
                yield dict(numbers=numbers, target=int(value))
                break
        else:
            raise RuntimeError('Generator exhausted')


def additive(row):
    sums = {0}
    for x in row['numbers']:
        sums = {s + sign*x for s in sums for sign in (-1, 1)}
    return row['target'] in sums


def describe(questions):
    return dict(total=len(questions), operands=Counter(len(q['numbers']) for q in questions),
                target_below_100=sum(q['target'] < 100 for q in questions),
                median_target=median(q['target'] for q in questions), additive=sum(map(additive, questions)))


def equation(item, question):
    # A complete, two-sided numerical assertion, with the given target alone on one side.
    # Never search inside text for an answer, and never use this label for a gate.
    if item['reason'] != 'answer_format':
        return 'outside_format_errors'
    text = item['text'].strip()
    if item['truncated'] or not re.fullmatch(r'[0-9+*/() \t-]+=[0-9+*/() \t-]+', text):
        return 'other_format'
    left, right = [s.strip() for s in text.split('=')]
    target = str(question['target'])
    if target not in (left, right):
        return 'other_format'
    expression = left if right == target else right
    # Reuse the exact AST and multiset rules, keeping the original outcome immutable.
    reason = score(expression, question['numbers'], question['target'])[1]
    return 'equation_true' if reason == 'correct' else 'equation_'+reason


def diagnostics():
    with tarfile.open(V04/'verified_posttrained.tar.gz') as data:
        train = [json.loads(line) for line in data.extractfile('data/train.jsonl')]
        validation = [json.loads(line) for line in data.extractfile('data/validation.jsonl')]
    questions = validation[:32]
    paper = list(author_questions())
    distributions = {key:describe(subset) for key, subset in [
        ('author_seed0', paper), ('author_target_ge100', [r for r in paper if r['target'] >= 100]),
        ('v04_train', train), ('v04_validation', validation), ('v04_gate', questions),
        ('v04_train_four', [r for r in train if len(r['numbers']) == 4])]}
    sampler_log = next(ROOT.glob('logs/replay/*/stdout.log'))
    replay = {}
    with sampler_log.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            key = record['phase'], record['model'], record['group']
            if key in replay:
                raise ValueError('Duplicate NPU replay row')
            replay[key] = record
    all_stats = []
    for phase in ('first', 'format'):
        archive = ROOT/f'run001-g02-{phase}.tar.gz'
        if sha(archive) != read(ROOT/'run_manifest.json')['archives_sha256'][archive.name]:
            raise ValueError('Archive hash mismatch')
        with tarfile.open(archive) as source:
            verified = json.load(source.extractfile('verification.json'))
            for model in MODELS:
                counts, forms, by_size = Counter(), Counter(), Counter()
                samples, distinct, events, true_groups = [], [], [], []
                for row in verified:
                    if row['model'] != model or 'group' not in row:
                        continue
                    idx = row['group']
                    question = questions[idx]
                    group = json.load(source.extractfile(row['path']))
                    outcomes = group['outcomes']
                    check = replay.pop((phase,model,idx))
                    if (check['source_sha256'] != row['sha256'] or check['first'] != [o['tokens'][0] for o in outcomes]
                            or check['length'] != min(len(outcomes[0]['tokens']),48)
                            or check['complete'] != (len(outcomes[0]['tokens']) <= 48)
                            or (check['complete'] and check['q_sha256'] != outcomes[0]['q_sha256'])):
                        raise ValueError('Replay does not match source')
                    samples.append(check)
                    if check['stop'] is not None:
                        events.append(check['stop'])
                    unique = {o['text'] for o in outcomes}
                    distinct.append(len(unique))
                    for lane, item in enumerate(outcomes):
                        counts[item['reason']] += 1
                        label = equation(item, question)
                        forms[label] += 1
                        if label == 'equation_true':
                            true_groups.append([idx, lane])
                        if item['reward'] == 1:
                            by_size[len(question['numbers'])] += 1
                if len(samples) != 32 or sum(counts.values()) != 256:
                    raise ValueError('Incomplete model')
                all_stats.append(dict(model=model, phase=phase, reasons=counts, correct_by_size=by_size,
                    format_audit=forms, true_equation_locations=true_groups, distinct_texts=sum(distinct),
                    all_identical=distinct.count(1), complete_q_hashes=sum(s['complete'] for s in samples),
                    lane0_tokens=sum(s['length'] for s in samples), median_first_mode=median(s['first_mode_mass'] for s in samples),
                    first_event=Counter(e['choice'] for e in events),
                    median_equals_mass=median(e['equals'] for e in events), median_eos_mass=median(e['eos'] for e in events),
                    equals_more_likely=sum(e['equals'] > e['eos'] for e in events)))
    if replay:
        raise ValueError('Unused replay evidence')
    return dict(distributions=distributions, audit=all_stats)


if __name__ == '__main__':
    report = diagnostics()
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(json.dumps(report))
