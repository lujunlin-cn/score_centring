"""Check reuse of a real synthetic BLOCKED tree and the new durable clock."""
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest.mock import patch

import test_six11 as fixture
from runtime11 import read

if os.name == 'nt':
    # Use the same controller objects as the Windows synthetic release fixture.
    lock = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda fd, mode: None)
    with patch.dict(sys.modules, fcntl=lock, job11=fixture.six.job, six11=fixture.six):
        import expanded11 as expanded
else:
    import expanded11 as expanded


class ExpandedTests(fixture.unittest.TestCase):
    setUp = fixture.DispatchTests.setUp
    phase = fixture.DispatchTests.phase

    def test_budget_only_reuse_and_durable_clock(self):
        self.clock.return_value = fixture.six.END - 15
        with self.assertRaisesRegex(ValueError, 'Neither frozen tier'):
            fixture.six.preflight(self.dispatch)
        previous = read(self.folder/'decision.json')
        self.assertEqual(previous['tier'], 'BLOCKED')
        prior = read(self.folder/'qualification.json')
        root = self.formal.with_name('RUN-002')
        release = self.folder.parent/'release2'
        release.mkdir()
        for name in ('execution_amendment.md','implementation_audit.md'):
            (release/name).write_text('test')
        fixture.write(release/'release.json', dict(commit='b'*40, files={}, protocol='EXP-002/v1.1'))
        job = expanded.job
        spec = dict(protocol=self.dispatch['protocol'], commit='b'*40, review='PASS',
                    release_sha256=job.sha(release/'release.json'), audit_sha256=job.sha(release/'implementation_audit.md'),
                    amendment_sha256=job.sha(release/'execution_amendment.md'), parent_sha256=self.checksum,
                    path=str(release), run=str(root), runtime_seconds=100800, tier='large', priority='high',
                    retry_limit=20, resume=True, resource_hours=168)
        for key in ('model','layout','pairs','seeds','image','dataset','training','optimizer','qualification',
                    'protocol_freeze_sha256','inputs_sha256'):
            spec[key] = self.dispatch.get(key, 'test')
        fixture.write(release/'dispatch.json',spec)
        checksum = job.sha(release/'dispatch.json')
        self.enterContext(patch.multiple(job, RELEASE=release, EXPANDED=root))
        self.enterContext(patch.multiple(expanded, SOURCE=self.release, SOURCE_HASH=self.checksum,
                                        MEASURED=self.clock.return_value, publish=fixture.portable_publish))
        self.enterContext(patch.object(signal,'signal'))
        self.enterContext(patch.object(signal,'SIGALRM',14,create=True))
        self.enterContext(patch.object(signal,'SIGHUP',1,create=True))
        self.enterContext(patch.object(signal,'ITIMER_REAL',0,create=True))
        self.enterContext(patch.object(signal,'setitimer',create=True))
        launch = self.enterContext(patch.object(job,'launch'))
        # The synthetic projection cannot equal the signed production measurement.
        with self.assertRaisesRegex(ValueError, 'recorded timing'):
            expanded.verify_parent()
        parent = {**self.dispatch, **{key:spec[key] for key in ('dataset','training','optimizer','qualification',
                                                               'protocol_freeze_sha256','inputs_sha256')}}
        self.enterContext(patch.object(expanded,'verify_parent',return_value=(parent,prior)))
        self.clock.return_value += 3000
        # The chain starts with the original, shorter synthetic test dispatch.
        expanded.check_stages(self.dispatch,prior,self.clock.return_value+600)
        with patch.object(expanded,'check_stages') as check:
            expanded.launch(checksum)
            freeze = expanded.validate_expanded(release,checksum)
            self.assertEqual(freeze['tier'],'large')
            self.assertEqual(freeze['end'], self.clock.return_value+100800)
            self.clock.return_value += 400
            expanded.launch(checksum)
            self.assertEqual(launch.call_count,2)
            self.assertEqual(launch.call_args.args,(root,freeze))
            self.assertEqual(check.call_count,1)
            self.assertEqual(read(self.folder/'decision.json'),previous)
            with self.assertRaises(ValueError):
                expanded.validate_expanded(release,'0'*64)
            self.clock.return_value = freeze['end']
            with self.assertRaises(TimeoutError):
                expanded.launch(checksum)
        proof = Path(prior['stages']['compare']['work'])/'parity.json'
        proof.write_text(json.dumps({'exact':False}))
        with self.assertRaisesRegex(ValueError,'inventory at compare'):
            expanded.check_stages(self.dispatch, prior, self.clock.return_value+600)
