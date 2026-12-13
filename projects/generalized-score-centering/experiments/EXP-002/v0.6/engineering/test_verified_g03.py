"""CPU provenance checks. All positive completion states stay inside temporary fixtures."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import verified_g03 as gate


class RefusalTests(unittest.TestCase):
    def test_missing_and_partial_completion(self):
        with TemporaryDirectory() as tmp, patch.object(gate, '_verify_gates') as formal:
            folder = Path(tmp)
            with self.assertRaises(RuntimeError):
                gate.verify_gates(folder, {})
            for count in range(4):
                record = dict(status='GATES_PASSED', training_updates=0, stage='summary',
                              passed=list(gate.STAGES[:count]))
                (folder/'run_manifest.json').write_text(json.dumps(record))
                with self.assertRaises(RuntimeError):
                    gate.verify_gates(folder, {})
            formal.assert_not_called()

    def test_new_package_cannot_supply_the_original_release(self):
        with TemporaryDirectory() as tmp, patch.object(gate, 'G03', Path(tmp)):
            (Path(tmp)/'gate_freeze_g03.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'freeze'):
                gate.release()


def git_source(commit, sources):
    # Read Git objects to avoid line-ending differences in the Windows checkout.
    tree = commit + ':' + ROOT.relative_to(ROOT.parents[4]).as_posix()
    request = ''.join(f'{tree}/{name}\n' for name in sources)
    raw = subprocess.check_output(['git', 'cat-file', '--batch'], input=request.encode(), cwd=ROOT.parents[4])
    stream = io.BytesIO(raw)
    files = {}
    for name in sources:
        _, kind, size = stream.readline().split()
        if kind != b'blob':
            raise ValueError(f'Missing Git blob {name}')
        files[name] = stream.read(int(size))
        if stream.read(1) != b'\n':
            raise ValueError(f'Invalid Git response for {name}')
    return files


@unittest.skipUnless((ROOT/'logs/g03_confirmation_a.tar.gz').exists(), 'Requires the archived research workspace')
class ArchivedHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freeze = gate.read(ROOT/'gate_freeze_g03.json')
        cls.sources = git_source(cls.freeze['commit'], cls.freeze['sources'].values())
        cls.old = gate.read(ROOT/'gate_freeze_g02.json')['release']['commit']
        cls.old_aggregate = subprocess.check_output(['git','show',cls.old+':'+
                (ROOT/'code/aggregate.py').relative_to(ROOT.parents[4]).as_posix()], cwd=ROOT)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.previous = self.base / 'workspaces' / Path(self.freeze['previous']).name
        self.root = self.previous.with_name(Path(self.freeze['destination']).name)
        self.transfer = self.base / 'handoff-g02-g03'
        self.old = self.base / 'old'
        self.release = self.base / 'release'
        self.enterContext(patch.object(gate, 'G03', self.release))
        self.enterContext(patch.object(gate, 'G02', self.old))
        self.unpack('g02.tar.gz', '269e7c3296fc713f91a8283c22e42671dd86a5e376e8abb1fe217d5479af0477',
                    {'g02': self.previous})
        self.unpack('g03_confirmation_a.tar.gz', 'a3b959fbf391d104467cf16046a6afdaa6c4e09de65acccbe7324dc3998010b5',
                    {self.root.name: self.root, 'release': self.release, 'handoff-g02-g03':self.transfer})
        for dst, src in self.freeze['sources'].items():
            self.write(self.release/dst, self.sources[src])
        for key in gate.read(self.previous/'node_0/run_manifest.json')['code']:
            self.write(self.old/key, self.old_aggregate if key == 'code/aggregate.py' else self.sources[key])
        self.plan = gate.validate_2x4(self.release/'device_plan_2x4.json')
        self.mock_freeze = dict(self.freeze, previous=str(self.previous), destination=str(self.root))
        # Windows may require elevated rights for symlinks. Model only the five
        # inherited paths as aliases, including exact endpoint checks.
        self.links = {self.root/'parity':self.previous/'parity'}
        for node in (0,1):
            for stage in ('parity', 'gradient'):
                relative = f'node_{node}/{stage}'
                self.links[self.root/relative] = self.previous/relative
        original = gate.read
        def resolve(path):
            for src, dst in self.links.items():
                if path.is_relative_to(src):
                    return dst/path.relative_to(src)
            return path
        self.enterContext(patch.object(Path, 'samefile', lambda path, other: resolve(path) == other))
        self.enterContext(patch.object(gate, 'read', lambda path: original(resolve(path))))

    def write(self, path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)

    def unpack(self, file, expected, roots):
        path = ROOT/'logs'/file
        self.assertEqual(gate.sha(path), expected)
        with tarfile.open(path) as tar:
            for member in tar:
                top, _, rest = member.name.partition('/')
                if member.isfile() and top in roots:
                    target = (roots[top]/rest).resolve()
                    self.assertTrue(target.is_relative_to(roots[top]))
                    self.write(target, tar.extractfile(member).read())

    def test_frozen_deployment_and_old_evidence(self):
        self.assertEqual(gate.release(), self.freeze)
        previous = gate.handoff(self.root, self.mock_freeze, self.plan)
        self.assertEqual([row['node'] for row in previous], [0,1])
        with self.assertRaises(RuntimeError):
            gate.verify_gates(self.root, {})
        (self.release/'code/graph_sampling.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Changed evidence'):
            gate.release()

    def test_changed_sources_and_handoff(self):
        for path in (self.transfer/'1_verified.json', self.previous/'node_0/gradient/pair_0_1/summary.json',
                     self.root/'node_1/inheritance.json', self.old/'code/reward_gate.py'):
            original = path.read_bytes()
            path.write_bytes(original+b' ')
            with self.assertRaises(ValueError):
                gate.handoff(self.root, self.mock_freeze, self.plan)
            path.write_bytes(original)
        self.links.pop(self.root/'node_1/gradient')
        with self.assertRaisesRegex(ValueError, 'inherited gradient'):
            gate.handoff(self.root, self.mock_freeze, self.plan)

    def finish_fixture(self):
        for node, model in enumerate(gate.MODELS):
            folder = self.root / f'node_{node}'
            state = gate.read(folder/'run_manifest.json')
            state.update(status='NODE_PASSED', stage='recovery', finished='2026-12-14T00:00:00+00:00',
                         validation_updates_per_arm=1, passed=['prepare','parity_files',*gate.STAGES])
            jobs = list(gate.jobs_for('recovery',gate.local_pairs(self.plan, node), {model:2}))
            jobs[0]['args'][0] = 'overlap_recovery.py'
            state['jobs']['recovery'] = jobs
            self.write(folder/'run_manifest.json', gate.encode(state))
            # Only synthesize missing post-backward receipts. Every sample stays byte-for-byte original.
            for receipt in folder.glob('reward/pair_*/witness_*.receipt'):
                if receipt.with_suffix('.json').exists():
                    continue
                before, = receipt.parent.glob('group_??_before_backward.json')
                raw = gate.read(before)
                gradients = {'A':1., 'B':2.} if node == 0 else {'A':1.}
                result = dict(index=raw['index'], model=model, transfer_sha256=receipt.read_text().strip(),
                              norms=gradients, peak_bytes=17)
                self.write(receipt.with_suffix('.json'), gate.encode(result))
                self.write(receipt.parent/f"group_{raw['index']:02d}.json",
                           gate.encode(dict(raw, gradients=gradients, peak_bytes=[11,17])))
        summary = dict(status='GATES_PASSED', stage='summary', training_updates=0, topology='2x4',
                       run_id=self.root.name, passed=list(gate.STAGES), instances=gate.INSTANCES,
                       identity=state['identity'], execution_freeze=gate.PIN, inherited_sha256=gate.INHERITANCE,
                       nodes=['node_0/run_manifest.json','node_1/run_manifest.json'])
        self.write(self.root/'run_manifest.json', gate.encode(summary))
        self.enterContext(patch.object(gate, 'release', return_value=self.mock_freeze))
        self.formal = self.enterContext(patch.object(gate, '_verify_gates', return_value=dict(
            identity=state['identity'], hosts=self.freeze['hosts'], widths={n:2 for n in gate.MODELS})))

    def test_original_verifier_is_required(self):
        self.finish_fixture()
        evidence = gate.verify_gates(self.root, {})
        self.formal.assert_called_once_with(self.root, {})
        self.assertEqual(evidence['provenance']['gate_freeze_sha256'], gate.PIN)
        self.formal.side_effect = RuntimeError('checkpoint changed')
        with self.assertRaisesRegex(RuntimeError, 'checkpoint changed'):
            gate.verify_gates(self.root, {})

    def test_tampered_completion(self):
        self.finish_fixture()
        path = self.root/'node_1/run_manifest.json'
        original = gate.read(path)
        for key, value in [('status','RUNNING'),('execution_freeze','changed'),('peer_id','changed'),
                           ('command',[]),('verified_microbatch',{}),('jobs',{}),('code',{}),('python','new')]:
            self.write(path, gate.encode(dict(original, **{key:value})))
            with self.assertRaisesRegex(ValueError, 'mismatch|command'):
                gate.verify_gates(self.root, {})
        self.write(path, gate.encode(original))
        (self.root/'node_0/reward/pair_0_1/group_00.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'sampling records'):
            gate.verify_gates(self.root, {})
        self.formal.assert_not_called()


if __name__ == '__main__':
    unittest.main()
