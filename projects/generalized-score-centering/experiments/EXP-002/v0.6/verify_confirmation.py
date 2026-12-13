"""Verify frozen engineering and one-shot confirmation records and rebuild the decision tables."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code'))
from build_data import MODELS, digest, encode, sha
from countdown import score
from interfaces import advantages, draw_seed, grade

GATE = 'exp002-v06-2x4-run001-g03'
G02 = '269e7c3296fc713f91a8283c22e42671dd86a5e376e8abb1fe217d5479af0477'
FIRST = 'a3b959fbf391d104467cf16046a6afdaa6c4e09de65acccbe7324dc3998010b5'
G03 = '623cc39f4d9604c734567af82529c0eb758481d851561dbb1fab1cc3752809b2'


def require(value, message):
    if not value:
        raise ValueError(message)


def unpack(name, pin):
    path = ROOT / 'logs' / name
    require(sha(path) == pin, f'Archive hash mismatch {name}')
    with tarfile.open(path) as archive:
        return {file.name: archive.extractfile(file).read() for file in archive if file.isfile()}


def dataset(data, model=None):
    pins = json.loads((ROOT/'code/input_pins.json').read_bytes())['manifests']
    name = f'{model}.json' if model else 'data_manifest.json'
    raw = data[f'data/{name}']
    require(digest(raw) == pins[name], 'Input metadata mismatch')
    manifest = json.loads(raw)['splits']['validation']
    records = data['data/' + (model+'_' if model else '') + 'validation.jsonl']
    require(digest(records) == manifest['sha256'] and manifest['count']==32,'Validation split changed')
    return [json.loads(line) for line in records.splitlines()]


def verify_trajectory(item, row):
    tokens = item['tokens']
    require(1 <= len(tokens) <= 1024 and all(type(t) is int and 0 <= t < 151936 for t in tokens), 'Bad tokens')
    require(151645 not in tokens[:-1] and (tokens[-1]==151645 or len(tokens)==1024), 'EOS mismatch')
    require(item['truncated'] == (tokens[-1]!=151645) and item['token_sha256'] == digest(encode(tokens)),
            'Truncation or token digest changed')
    require(re.fullmatch('[0-9a-f]{64}',item['q_sha256']), 'Missing q digest')
    require(grade(item['text'],row,item['invalid_token']) == (item['reward'],item['reason'],item['detail']),
            'Changed archived text, reward or failure class')


def check_group(initial, snapshot, model, node, index, row, prompt):
    shard = 'pair_0_1' if index < 16 else 'pair_2_3'
    folder = f'{GATE}/node_{node}/reward/{shard}'
    draw = f'{folder}/draw_{index:02d}.json'
    before = f'{folder}/group_{index:02d}_before_backward.json'
    final = f'{folder}/group_{index:02d}.json'
    require(snapshot[draw] == initial[draw] and json.loads(initial[draw]) == dict(
        index=index,model=model,batch=2,semantic_id=row['semantic_id']), 'Draw receipt changed')
    source = before if before in initial else final
    require(snapshot[source] == initial[source], 'Trajectory changed between snapshots')
    group = json.loads(snapshot.get(final, snapshot[source]))
    original = json.loads(initial[source])
    require(all(group[k] == v for k,v in original.items() if k != 'gradients'), 'Changed witness')
    if final in initial:
        require(initial[final] == snapshot[final], 'Prior record changed')
    sid = digest(encode([sorted(row['numbers']),row['target']]))
    require(group['model'] == model and group['semantic_id'] == row['semantic_id'] == sid
            and group['prompt'] == prompt and group['batch'] == 2 and group['index']==index,
            'Changed model, question or prompt')
    require(group['seeds'] == [draw_seed('reward',sid,i) for i in range(0,8,2)],'Seed mismatch')
    require(0 <= group['row_error'] <= 2e-6,'Distribution normalization failure')
    for answer in ('proof','reference'):
        require(score(row[answer],row['numbers'],row['target'])[0]==1,'Invalid reference answer')
    for outcome in group['outcomes']:
        verify_trajectory(outcome,row)
    rewards = [outcome['reward'] for outcome in group['outcomes']]
    require(advantages(rewards)==group['advantages'], 'Changed group centering')
    gradients = group['gradients']
    if before in initial and final in snapshot:
        required = {'A','B'} if node == 0 else {'A'}
        require(set(gradients)==required and all(0 < n < math.inf for n in gradients.values()),'Invalid witness')
        receipt, = [p for p in snapshot if p.startswith(folder+'/witness_') and p.endswith('.receipt')]
        result = json.loads(snapshot[receipt.removesuffix('.receipt')+'.json'])
        require(result['norms']==gradients and result['transfer_sha256']==snapshot[receipt].decode().strip()
                and result['index']==index and result['model']==model,'Learner receipt changed')
    else:
        require(not gradients,'Unexpected gradient on a different group')
    lengths = [len(o['tokens']) for o in group['outcomes']]
    record = dict(model=model,index=index,semantic_id=sid,correct=sum(rewards),mixed=int(0<sum(rewards)<8),
                  valid_tokens=sum(lengths),truncated=sum(o['truncated'] for o in group['outcomes']),
                  microbatch_positions=sum(max(lengths[i:i+2]) for i in range(0,8,2)),
                  constant_response=int(len({o['token_sha256'] for o in group['outcomes']})==1),
                  row_error=group['row_error'],witness=int(before in initial),committed=int(final in snapshot),
                  grad_A=gradients.get('A'),grad_B=gradients.get('B'))
    return record,Counter(o['reason'] for o in group['outcomes'])


def confirmation_intervals(rows):
    # Descriptive intervals for this one-shot confirmation. Preserve the pairing of both models by question.
    rng = random.Random(2026121102)
    samples = [rng.choices(range(32),k=32) for _ in range(1000)]
    output = {}
    for key,denominator in [('correct',256),('mixed',32)]:
        values = sorted(sum(rows[i][key] for i in indexes)/denominator for indexes in samples)
        output[key+'_ci95'] = [values[24]*.025 + values[25]*.975, values[974]*.975 + values[975]*.025]
    return output


def verify_node(node, model, initial, snapshot, old, freeze):
    prefix = f'{GATE}/node_{node}'
    state = json.loads(snapshot[prefix+'/run_manifest.json'])
    require(state['execution_freeze']==G03 and state['commit']==freeze['commit'] and state['model']==model
            and state['host']==freeze['hosts'][node] and state['verified_microbatch']=={model:2},'Wrong execution')
    require(all(freeze['files'][k]==v for k,v in state['code'].items()),'Release mismatch')
    inherited = snapshot[prefix+'/inheritance.json']
    require(digest(inherited) == state['inherited_sha256'] and inherited == initial[prefix+'/inheritance.json'],
            'Different inherited gates')
    links = json.loads(inherited)[node]
    require(all(digest(old['g02/'+p])==h for p,h in links['files'].items()),'Old evidence changed')
    require(all(digest(snapshot['handoff-g02-g03/'+p])==h for p,h in links['transfer'].items()),'Transition changed')
    source = 'g02/node_'+str(node)+'/gradient/pair_0_1/'
    summary = json.loads(old[source+'summary.json'])
    results = summary['models'][model]
    require(summary['scalar_grad_error'] <= 1e-12 and results['batch']==2,'Wrong width or scalar error')
    require([e['batch'] for e in results['oom']]==[8,4], 'Unexpected fallback')
    matrix = json.loads(old['g02/parity/merged/summary.json'])
    parity, = [x for x in matrix if (x['model'],x['batch'],x['length'])==(model,2,1024)]
    for arm,value in results['long'].items():
        detail = json.loads(old[source+f'{model}_2_{arm}_long.json'])
        norm = math.hypot(*(row[0] for row in detail['data'].values()))
        require(len(detail['data'])==310 and 0<norm<math.inf and math.isclose(norm,value['norm'],rel_tol=1e-12)
                and value['q_sha256']==parity['q_sha256'], 'Bad long gradient')
    questions, prompts = dataset(initial), dataset(initial, model)
    require(len(set(q['semantic_id'] for q in questions))==32, 'Duplicate question')
    groups, errors = [],Counter()
    for i, (row, prompt) in enumerate(zip(questions, prompts,strict=True)):
        group, counts = check_group(initial,snapshot,model,node,i,row,prompt)
        groups.append(group)
        errors.update(counts)
    for start in (0,16):
        shard = groups[start:start+16]
        witness, = [r for r in shard if r['witness']]
        require(next(g for g in shard if g['mixed']) == witness,'Different gradient witness')
    actual = {key:sum(group[key] for group in groups) for key in
              ('correct','mixed','truncated','constant_response','valid_tokens','committed')}
    checks = Counter(key for g in groups for key in ('A','B') if g['grad_'+key] is not None)
    passed = 'reward' in state['passed']
    if passed:
        official = json.loads(snapshot[prefix+'/reward/summary.json'])[model]
        require(official['passed'] and actual['committed']==32 and actual['correct']==official['correct']>=13
                and actual['mixed']==official['mixed']>=7 and official['gradient_checks']==checks
                and official['reasons']==errors,'Inconsistent official gate')
    first = next(g['index'] for g in groups if g['witness'])//8*8
    selected = groups[first:first+8]
    positions = sum(g['microbatch_positions'] for g in selected if g['mixed'])
    return groups,dict(model=model,**actual,**confirmation_intervals(groups),categories=dict(errors),
                       max_row_error=max(g['row_error'] for g in groups),gradients=dict(checks),
                       long_norms={k:v['norm'] for k,v in results['long'].items()},passed=passed,
                       phase=state['stage'],status=state['status'],recovery_groups=[g['index'] for g in selected],
                       recovery_mixed=sum(g['mixed'] for g in selected),positions_per_arm=positions,
                       recovery_valid_tokens=sum(g['valid_tokens'] for g in selected))


def write_csv(path, rows):
    import io
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    target = ROOT/path
    raw = stream.getvalue().encode()
    if target.exists() and target.read_bytes()!=raw:
        raise ValueError(f'Existing result differs {target}')
    if not target.exists():
        target.write_bytes(raw)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot',default='g03_confirmation_a.tar.gz')
    parser.add_argument('--pin',default=FIRST)
    parser.add_argument('--output',type=Path,help='Fresh directory for the two CSV exports')
    args = parser.parse_args()
    old = unpack('g02.tar.gz',G02)
    initial = unpack('g03_confirmation_a.tar.gz',FIRST)
    snapshot = unpack(args.snapshot,args.pin)
    require(digest(snapshot['release/gate_freeze_g03.json'])==G03,'Wrong freeze')
    freeze = json.loads(snapshot['release/gate_freeze_g03.json'])
    models, groups = [],[]
    for i,model in enumerate(MODELS):
        rows, result = verify_node(i,model,initial,snapshot,old,freeze)
        groups.extend(rows)
        models.append(result)
    if args.output:
        destination = args.output.resolve()
        destination.mkdir(parents=True,exist_ok=True)
        write_csv(destination/'confirmation_results.csv',groups)
        with (ROOT/'logs/g02_parity_short.csv').open(encoding='utf8') as f:
            metrics = [dict(model=r['model'],arm=r['arm'],batch=r['batch'],length=r['length'],metric=r['metric'],
                            value=r['value'],criterion='<='+r['upper_limit'] if r['upper_limit'] else '',status=r['status'])
                       for r in csv.DictReader(f)]
        for data in models:
            def emit(key,value,criterion='',status='observed',arm='',length=''):
                metrics.append(dict(model=data['model'],arm=arm,batch=2,length=length,metric=key,
                                    value=value,criterion=criterion,status=status))
            for arm, norm in data['long_norms'].items():
                emit('full_parameter_gradient_norm',norm,'finite and >0','PASS',arm,1024)
            for key,threshold in [('correct',13),('mixed',7)]:
                emit(key,data[key],f'>={threshold}','PASS' if data[key]>=threshold else 'FAIL')
                for end,value in zip(('low','high'),data[key+'_ci95']):
                    emit(f'{key}_rate_bootstrap_ci95_{end}',value)
            for key in ('valid_tokens','truncated','constant_response','committed','max_row_error'):
                emit(key,data[key])
            for reason in ('format','expression','numbers','math','correct'):
                emit('outcome_'+reason,data['categories'].get(reason,0))
            for row in groups:
                if row['model']==data['model'] and row['witness']:
                    for arm in data['long_norms']:
                        value = row['grad_'+arm]
                        emit(f"reward_group_{row['index']:02d}_gradient_norm",value,'finite and >0',
                             'PASS' if value else 'PENDING',arm)
            emit('reward_gate',int(data['passed']) if data['passed'] else '', 'official summary',
                 'PASS' if data['passed'] else 'PENDING')
        write_csv(destination/'metrics.csv',metrics)
    print(json.dumps(models,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
