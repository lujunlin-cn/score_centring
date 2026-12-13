"""Post-screen failure counts only. The original rewards remain immutable."""
from collections import Counter
import json
import sys
import tarfile
from interfaces import ROOT, MODELS

sys.path.append(str(ROOT.parent / 'v0.4' / 'runs' / 'RUN-001'))
from diagnose_reward import equation


def describe():
    result = []
    with tarfile.open(ROOT/'logs/screen.tar.gz') as tar:
        for node, model in enumerate(MODELS):
            for cell in 'ABCD':
                counts, details = Counter(), Counter()
                errors, tokens, peak = [], 0, 0
                for i in range(32):
                    group = json.load(tar.extractfile(f'screen/node_{node}/{cell}/group_{i:02}.json'))
                    errors.append(group['row_error'])
                    peak = max(peak, group['peak_bytes'])
                    for item in group['outcomes']:
                        details[item['detail']] += 1
                        tokens += len(item['tokens'])
                        if item['reason'] != 'format':
                            continue
                        counts['format'] += 1
                        counts['contains_equals'] += int('=' in item['text'])
                        if cell in 'AC':
                            label = equation(dict(item, reason=item['detail']), group['question'])
                            counts[label] += 1
                result.append(dict(model=model, cell=cell, details=details, format_inspection=counts,
                                   tokens=tokens, max_row_error=max(errors), peak_allocated_bytes=peak))
    return result


if __name__ == '__main__':
    print(json.dumps(describe(), indent=2))
