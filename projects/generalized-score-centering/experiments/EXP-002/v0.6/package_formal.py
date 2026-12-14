"""Package the reviewed formal git objects with a separate, hashed source manifest."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


PARALLEL_MODULES = (
    'parallel_entry', 'parallel_cases', 'paired_training_entry', 'paired_training', 'large_training',
    'parallel_diagnostics', 'fast_diagnostics', 'paired_distributions', 'initial_cache', 'accelerated_learner',
    'fused_rollout', 'fused_behavior', 'block_replay', 'exact_forward', 'input_shapes', 'ordered_attention',
    'graph_norms', 'graph_dx', 'triton_kv', 'triton_kv_kernel', 'triton_projection', 'triton_weight',
    'triton_weight_kernel', 'wide_replay', 'wide_exact_layout',
)
PARALLEL_TESTS = (
    'parallel_cases', 'paired_training', 'large_training', 'parallel_diagnostics', 'fast_diagnostics', 'paired_distributions',
    'adapted_diagnostics', 'initial_cache', 'accelerated_learner', 'fused_rollout', 'fused_behavior',
    'block_replay', 'input_shapes', 'ordered_attention', 'graph_norms', 'graph_dx', 'triton_kv',
    'triton_projection', 'triton_weight', 'wide_replay', 'wide_exact_layout', 'parallel_sampling',
    'graph_sampling', 'kv_replay', 'shared_sampler', 'probe_paired_step',
)
# CPU tests exercise the same probe helpers as the measured operator comparisons.
TEST_HELPERS = (
    'gradient_variants', 'probe_adapted_diagnostics', 'probe_backward_trace', 'probe_block_grad',
    'probe_block_reference', 'probe_exact_forward', 'probe_fused_rollout', 'probe_graph_dx',
    'probe_graph_norms', 'probe_initial_cache', 'probe_input_shapes', 'probe_paired_step',
    'probe_shared_sampler', 'probe_triton_kv', 'probe_triton_projection', 'probe_triton_weight',
    'probe_wide_first_difference', 'probe_wide_replay', 'probe_paired_distributions', 'probe_linked_sampling', 'probe_dx_difference', 'probe_folded_projections', 'probe_tied_segments',
)


def blobs(tree, names):
    """Read the committed bytes together, including on a Windows checkout with CRLF conversion."""
    request = ''.join(f'{tree}/{name}\n' for name in names)
    raw = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=REPO, input=request.encode())
    stream = io.BytesIO(raw)
    files = {}
    for name in names:
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError(f'Missing Git source {name}')
        size = int(header[2])
        files[name] = stream.read(size)
        if len(files[name]) != size or stream.read(1) != b'\n':
            raise ValueError(f'Invalid Git blob {name}')
    return files


def release_files(tree):
    names = ['spec_v0_6.md', 'protocol_freeze.md', 'device_plan_2x4.json',
             'launch_2x4_preflight.sh', 'launch_experiment.sh']
    paths = git('ls-tree', '-r', '--name-only', tree, 'code').decode().splitlines()
    names.extend(p for p in paths if p.endswith(('.py', '.json')))
    files = blobs(tree, sorted(names))
    modules = []
    if b'verify_completed_g03' in files['code/run_experiment.py']:
        modules.extend(('kv_replay', 'graph_sampling', 'parallel_sampling', 'verified_g03', 'test_verified_g03'))
        if b'continue_recovery' in files['code/run_experiment.py']:
            modules.extend(('continue_recovery', 'inspect_recovery', 'overlap_recovery', 'test_continue_recovery'))
    if b'code/parallel_entry.py' in files['launch_experiment.sh']:
        modules.extend(PARALLEL_MODULES)
        modules.extend('test_' + name for name in PARALLEL_TESTS)
        modules.extend(TEST_HELPERS)
    if modules:
        extras = blobs(tree, [f'engineering/{name}.py' for name in modules])
        for path, raw in extras.items():
            target = 'code/' + Path(path).name
            if target in files:
                raise ValueError(f'Conflicting deployment module {target}')
            files[target] = raw
    return dict(sorted(files.items()))


def package(revision, output):
    commit = git('rev-parse', '--verify', revision + '^{commit}').decode().strip()
    tree = commit + ':' + ROOT.relative_to(REPO).as_posix()
    files = release_files(tree)
    hashes = {name: digest(raw) for name, raw in files.items()}
    release = json.dumps(dict(commit=commit, files=hashes), indent=2).encode() + b'\n'
    files['release.json'] = release
    if 'code/continue_recovery.py' in files:
        # Input archive is independently pinned by inspect_recovery and kept outside the source manifest.
        files['g03_confirmation_b.tar.gz'] = git('cat-file', 'blob', tree+'/logs/g03_confirmation_b.tar.gz')
    with tarfile.open(output, 'x:gz') as tar:
        for name, raw in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = 0o755 if name.endswith('.sh') else 0o644
            tar.addfile(entry, io.BytesIO(raw))
    print(json.dumps(dict(commit=commit, files=len(hashes), release_sha256=digest(release),
                          archive_sha256=digest(output.read_bytes()))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('revision')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    package(args.revision, args.output)

