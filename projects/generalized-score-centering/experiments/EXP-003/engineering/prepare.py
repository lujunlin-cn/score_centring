"""Local checks and Windows offload entry point for the proposed Qwen3 runs."""
import argparse
import json
import math
from pathlib import Path, PurePosixPath
import shutil

from archive import archive_step
from checkpoints import Checkpoints, file_hash, publish, read
from policy_storage import GB, PARAMETERS, RANKS_PER_ARM, Policy


def preflight(model, folder, trusted=None):
    """Validate the pinned post-trained model and account for unique BF16 weights."""
    from safetensors import safe_open
    repo = Path(__file__).resolve().parents[3]
    folder = Path(folder)
    if model == '1.7B':
        pins = read(repo / 'experiments/EXP-002/v0.6/code/model_pins.json')
        expected = next(item['hashes'] for item in pins if item['path'].endswith('/Qwen3-1.7B'))
    else:
        pins = read(repo / 'references/qwen3_14b_source.json')
        expected = {name: pins[name]['sha256'] for name in ('config.json', 'model.safetensors.index.json')}
    hashes = {name: file_hash(folder / name) for name in expected}
    if hashes != expected:
        raise ValueError('Model files differ from pinned sources')
    index = read(folder / 'model.safetensors.index.json')
    weight_map = index['weight_map']
    files = sorted(folder.glob('*.safetensors'))
    if {p.name for p in files} != set(weight_map.values()):
        raise ValueError('Missing or extra model shard')
    names = set()
    count = 0
    for file in files:
        if file.name not in hashes:
            hashes[file.name] = file_hash(file)
        with safe_open(file, framework='pt', device='cpu') as tensors:
            for key in tensors.keys():
                if key in names or weight_map.get(key) != file.name:
                    raise ValueError('Unexpected or duplicate tensor')
                names.add(key)
                tensor = tensors.get_slice(key)
                if tensor.get_dtype() != 'BF16':
                    raise ValueError(f'Unexpected weight dtype for {key}')
                count += math.prod(tensor.get_shape())
    if count != PARAMETERS[model] or names != set(weight_map) or index['metadata']['total_size'] != count * 2:
        raise ValueError('Model size or tensor inventory mismatch')
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        if name not in hashes:
            hashes[name] = file_hash(folder / name)
    result = dict(model=model, parameters=count, tensors=len(names), sha256=hashes, pinned_files=sorted(expected))
    if trusted and result != read(trusted):
        raise ValueError('Changed model or tokenizer since initial inventory')
    return result


def archive_seed(source, dest, policy, *, profile=None, project=None):
    """Copy pinned pairs, resuming hx transfers on a repeated invocation."""
    base = PurePosixPath(source) if profile else Path(source)
    case = base / policy.model / policy.run_id / 'seeds' / str(policy.seed)
    from archive import archive_metadata
    target = Checkpoints(dest, policy)
    if not profile and (target.case.is_relative_to(case.resolve()) or case.resolve().is_relative_to(target.case)):
        raise ValueError('Source and archive overlap')
    if target.case.resolve() != target.case or (target.root / 'writer.lock').exists():
        raise ValueError('Redirected destination')

    def meta(relative):
        local = target.case / relative
        if local.resolve() != local:
            raise ValueError('Redirected archive path')
        archive_metadata(case / relative, local, profile=profile, project=project)

    target.root.mkdir(parents=True, exist_ok=True)
    publish(target.root / 'archive_root.json', dict(role='windows_archive', schema=1))
    meta('policy.json')
    if read(target.case / 'policy.json') != policy.identity():
        raise ValueError('Mismatched model, run, seed or policy')
    # Start with the terminal head so partial seeds fail before any large downloads.
    meta(f'head_{policy.milestones[-1]:06d}.json')
    for step in range(1, policy.milestones[-1] + 1):
        head = f'head_{step:06d}.json'
        if step != policy.milestones[-1]:
            meta(head)
        if step not in policy.milestones:
            for name in ('manifest.json', 'trace.json', 'binding.json', 'seal.json'):
                meta(f'steps/{step:06d}/{name}')
            continue
        archive_step(case / 'steps' / f'{step:06d}', dest, profile=profile, project=project,
                     expected_identity=dict(policy.identity(), step=step),
                     manifest_sha256=read(target.case / head))
    return target.attest_archive()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=PARAMETERS)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Project peak bytes or check a real mount')
    space = plan.add_mutually_exclusive_group()
    space.add_argument('--free-gb', type=float, default=1000)
    space.add_argument('--volume', type=Path)
    plan.add_argument('--no-offload', action='store_true')
    layout = commands.add_parser('layout', help='Inspect the full Qwen3 parameter layout on meta')
    layout.add_argument('--ranks', type=int)
    inputs = commands.add_parser('inputs', help='Read local safetensors metadata and hash files')
    inputs.add_argument('folder', type=Path)
    inputs.add_argument('--trusted', type=Path, help='Independently pinned input inventory')
    commands.add_parser('smoke', help='Offline small Qwen3 checkpoint and recovery rehearsal')
    archive = commands.add_parser('archive', help='Pull the milestones for one seed into a new Windows archive')
    archive.add_argument('--source', required=True, help='Storage root, relative to --project when using hx')
    archive.add_argument('--dest', required=True, type=Path)
    archive.add_argument('--profile')
    archive.add_argument('--project')
    close = commands.add_parser('close', help='Close a completed seed using returned Windows receipts')
    close.add_argument('--root', type=Path, required=True)
    close.add_argument('--receipt', type=Path, required=True)
    close.add_argument('--receipt-sha256', required=True, help='Digest supplied separately by Windows')
    verify = commands.add_parser('verify', help='Verify all archived steps and retained weights offline')
    verify.add_argument('--dest', type=Path, required=True)
    for item in (archive, verify, close):
        item.add_argument('--run-id', required=True)
        item.add_argument('--seed', type=int, required=True)
        item.add_argument('--execution-sha256', required=True)
    for item in (plan, archive, verify, close):
        item.add_argument('--milestones', type=int, nargs='+')
        item.add_argument('--ranks', type=int)
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == 'plan':
        from policy_storage import disk_plan
        free = shutil.disk_usage(args.volume).free / GB if args.volume else args.free_gb
        if not math.isfinite(free) or free < 0:
            raise ValueError('Free GB must be finite and nonnegative')
        result = disk_plan(args.model, free, archive_between_seeds=not args.no_offload,
                           ranks=args.ranks, milestones=args.milestones)
        print(json.dumps(result, indent=2))
        return 0 if result['fits'] else 2
    if args.command == 'inputs':
        result = preflight(args.model, args.folder, args.trusted)
    elif args.command == 'layout':
        from model_layout import inspect_layout
        result = inspect_layout(args.model, RANKS_PER_ARM[args.model] if args.ranks is None else args.ranks)
    elif args.command == 'smoke':
        from rehearsal import rehearse
        result = rehearse(args.model)
    else:
        policy = Policy.for_model(args.model, args.run_id, args.seed, args.execution_sha256,
                                  milestones=args.milestones, ranks=args.ranks)
        if args.command == 'archive':
            marker = archive_seed(args.source, args.dest, policy, profile=args.profile, project=args.project)
            result = dict(receipt=str(marker), receipt_sha256=file_hash(marker))
        elif args.command == 'verify':
            marker = Checkpoints(args.dest, policy).attest_archive()
            result = dict(receipt=str(marker), receipt_sha256=file_hash(marker))
        else:
            store = Checkpoints(args.root, policy)
            store.close_after_archive(args.receipt, args.receipt_sha256)
            result = dict(final_pair=str(store.folder(policy.milestones[-1])))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
