"""Build a separate, content-addressed confirmation release directly from reviewed Git objects."""
import argparse
import io
import json
from pathlib import Path
import tarfile

from package_formal import ROOT, REPO, git, digest

EXTRA = ('switch_gates','resume_gates','kv_replay','parallel_sampling','graph_sampling','overlap_reward',
         'overlap_recovery','test_graph_sampling','test_kv_replay','test_parallel_sampling',
         'test_overlap_reward','test_transition')


def package(revision, destination):
    commit = git('rev-parse','--verify',revision+'^{commit}').decode().strip()
    tree = commit+':'+ROOT.relative_to(REPO).as_posix()
    files = ['spec_v0_6.md','protocol_freeze.md','device_plan_2x4.json','launch_2x4_preflight.sh',
             'launch_experiment.sh','gate_freeze_g02.json','launch_g03.sh']
    files.extend(p for p in git('ls-tree','-r','--name-only',tree,'code').decode().splitlines()
                 if p.endswith(('.py','.json')))
    sources = {name:name for name in files}
    for name in EXTRA:
        target = f'code/{name}.py'
        if target in sources:
            raise ValueError(f'Duplicate source {target}')
        sources[target] = f'engineering/{name}.py'
    contents = {file:git('cat-file','blob',tree+'/'+source) for file,source in sorted(sources.items())}
    hashes = {file:digest(raw) for file,raw in contents.items()}
    manifest = dict(commit=commit,files=hashes,sources=sources)
    contents['candidate.json'] = json.dumps(manifest,indent=2).encode()+b'\n'
    with tarfile.open(destination,'x:gz') as archive:
        for file, raw in contents.items():
            header=tarfile.TarInfo(file)
            header.size=len(raw)
            header.mode=0o755 if file.endswith('.sh') else 0o644
            archive.addfile(header,io.BytesIO(raw))
    print(json.dumps(dict(commit=commit,files=len(hashes),archive_sha256=digest(destination.read_bytes()),
                          manifest_sha256=digest(contents['candidate.json']))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('revision')
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    package(args.revision,args.destination)
