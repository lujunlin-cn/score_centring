"""Offline verification from the archived dataset and optional hardware logs."""
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from build_data import SPLITS, digest, encode, rows, sha
from countdown import score
from verify_inputs import verify_inputs, verify_matrix


def restore_data(root, destination):
    archive = root / 'verified_data_37e44e1.tar.gz'
    if sha(archive) != 'ad9da90b384746212ce8d86b3309e1b7a4d0253fa33174dc9d079d49ffc47c9c':
        raise ValueError('Dataset archive changed')
    if (destination / 'data').exists():
        raise FileExistsError(destination / 'data')
    with tarfile.open(archive) as source:
        source.extractall(destination, filter='data')
    verify_inputs(destination / 'data')


def verify(root):
    with TemporaryDirectory() as temp:
        restore_data(root, Path(temp))
        data = Path(temp) / 'data'
        unique = set()
        indices = set()
        ordering = []
        for split, (start, end) in SPLITS.items():
            items = rows(data / f'{split}.jsonl')
            if len(items) != end - start:
                raise ValueError(split)
            if split == 'train':
                vcpo = items[:9000]
            if split == 'vcpo_size_matched':
                if items != vcpo:
                    raise ValueError('Invalid training subset')
                continue
            for item in items:
                numbers, target = item['numbers'], item['target']
                sid = digest(encode([sorted(numbers), target]))
                if sid != item['semantic_id'] or sid in unique or item['source_index'] in indices:
                    raise ValueError('Invalid semantic or source ID')
                unique.add(sid)
                indices.add(item['source_index'])
                ordering.append(digest(f'2026121101:split:{sid}'.encode()))
                for field in ('proof', 'reference'):
                    if score(item[field], numbers, target) != (1, 'correct'):
                        raise ValueError((sid, field))
        if ordering != sorted(ordering) or len(unique) != 22000:
            raise ValueError('Invalid ordering')
        print('Verified', len(unique), 'distinct questions, both witnesses, split order, VCPO and token hashes')
        parity = root / 'parity_evidence.tar.gz'
        if parity.is_file():
            with tarfile.open(parity) as logs:
                logs.extractall(temp, filter='data')
            matrix = verify_matrix(Path(temp) / 'parity02', data)
            print('Verified', len(matrix), 'prefix comparisons from raw records')


if __name__ == '__main__':
    verify(Path(__file__).resolve().parents[1])
