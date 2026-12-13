"""Exercise the coordinator-only handoff on Linux without touching any real jobs."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import switch_gates as switch


class Handoff(unittest.TestCase):
    def test_reject_wrong_barrier(self):
        state = dict(status='RUNNING',passed=['prepare','parity_files','parity','gradient'])
        with patch.object(switch,'node_state',return_value=state):
            with self.assertRaises(RuntimeError):
                switch.check_barrier(0,{},None)

    def test_reject_prior_confirmation(self):
        with tempfile.TemporaryDirectory() as sandbox, patch.object(switch,'SOURCE',Path(sandbox)):
            folder = Path(sandbox)/'node_0'
            folder.mkdir()
            state = dict(run_id=Path(sandbox).name,identity=switch.IDENTITY,instance=switch.INSTANCES[0],
                         peer_id=switch.INSTANCES[1],stage='gradient',jobs={})
            (folder/'run_manifest.json').write_text(json.dumps(state))
            self.assertEqual(switch.node_state(0),state)
            (folder/'reward').mkdir()
            with self.assertRaises(RuntimeError):
                switch.node_state(0)

    def test_reject_wrong_child(self):
        state = dict(status='RUNNING',passed=['prepare','parity_files','parity'])
        with patch.object(switch,'node_state',return_value=state), patch.object(switch,'process',return_value={'parent':2,'start':88}):
            with self.assertRaises(RuntimeError):
                switch.check_barrier(0,{'pid':2},{'pid':3,'start':87})

    @unittest.skipUnless(sys.platform=='linux','Linux process lifecycle')
    def test_child_exit_during_pause(self):
        with tempfile.TemporaryDirectory() as sandbox, patch.object(switch,'OLD',Path(sandbox)):
            folder = Path(sandbox)
            script = folder/'preflight_2x4.py'
            script.write_text('''import signal,subprocess,sys,time
from pathlib import Path
def interrupt(signum,frame):
    raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupt)
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(1.5)'],start_new_session=True)
Path('child').write_text(str(child.pid))
while True: time.sleep(.05)
''')
            argv = [str(script),'--node','0','--run-id','test']
            child_file = folder/'child'
            with subprocess.Popen([sys.executable,'-Bu',*argv],cwd=folder) as controller:
                try:
                    switch.wait_until(child_file.exists,5)
                    current = switch.locate(argv)
                    self.assertEqual(current['pid'],controller.pid)
                    child = int(child_file.read_text())
                    self.assertEqual(switch.process(child)['parent'],controller.pid)
                    with self.assertRaises(ValueError):
                        switch.send(dict(current,start=-1),signal.SIGSTOP)
                    switch.send(current,signal.SIGSTOP)
                    switch.wait_until(lambda: switch.process(controller.pid)['state']=='T',5)
                    switch.wait_until(lambda: switch.process(child)['state']=='Z',10)
                    self.assertEqual(switch.process(child)['exit'],0)
                    switch.send(current,signal.SIGTERM)
                    switch.send(current,signal.SIGCONT)
                    switch.wait_until(lambda: switch.stopped(current),5)
                    self.assertEqual(controller.wait(timeout=3),143)
                finally:
                    if controller.poll() is None:
                        controller.kill()


if __name__ == '__main__':
    unittest.main()
