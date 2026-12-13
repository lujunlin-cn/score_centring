"""Verify the post-trained snapshot on Windows or from the shared dataset folder."""
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from build_data import CORPUS, check_questions, sha
from verify_inputs import PINS, verify_inputs


def restore_data(root, destination):
    archive = root / 'verified_posttrained.tar.gz'
    if not archive.is_file():
        archive = CORPUS / archive.name
    if sha(archive) != PINS['archive']:
        raise ValueError('Dataset archive changed')
    if (destination / 'data').exists():
        raise FileExistsError(destination / 'data')
    with tarfile.open(archive) as source:
        source.extractall(destination, filter='data')
    verify_inputs(destination / 'data')


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        restore_data(Path(__file__).resolve().parents[1], Path(temp))
        check_questions(Path(temp) / 'data')
