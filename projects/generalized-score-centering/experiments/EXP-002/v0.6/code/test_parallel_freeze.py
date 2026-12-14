"""CPU tests of the coordinator freeze and both hosts' model and runtime checks."""
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
if (ROOT / 'engineering').is_dir():
    sys.path.insert(0, str(ROOT / 'engineering'))
import accelerated_learner
import continue_recovery
import parallel_cases
import run_experiment as formal
from training import publish, read


class FreezeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        (self.root / 'code').mkdir()
        self.enterContext(patch.object(formal, 'ROOT', self.root))
        self.enterContext(patch.object(formal, 'CORPUS', self.root))
        self.enterContext(patch.object(formal.os, 'chdir'))
        self.enterContext(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES='0,1,2,3', EXP002_PAIR=''))
        self.versions = {k: 'simulated' for k in ('torch', 'torch-npu', 'numpy', 'transformers')}
        self.enterContext(patch.object(formal.importlib.metadata, 'version', side_effect=self.versions.__getitem__))
        self.enterContext(patch.dict(sys.modules, triton=SimpleNamespace(__version__='3.2.0')))
        self.weights = {model: dict(path='/models/' + model) for model in formal.MODELS}
        publish(self.root / 'code/model_pins.json', list(self.weights.values()))
        publish(self.data / 'weights.json', self.weights)
        publish(self.data / 'smoke.jsonl', dict(numbers=[1, 2, 3, 4], target=10))
        self.tokenizers = {}
        for name in formal.MODELS:
            tok = Mock(chat_template='template', eos_token_id=151645)
            tok.convert_tokens_to_ids.return_value = tok.eos_token_id
            tok.apply_chat_template.return_value = [[1, 2, 3]]
            self.tokenizers[name] = tok
            publish(self.data / f'{name}.json', dict(eos=151645, template_sha256=formal.digest(b'template')))
            publish(self.data / f'{name}_smoke.jsonl', [1, 2, 3])
        self.validated = self.enterContext(patch.object(formal, 'validate_model', side_effect=lambda pin: pin))
        self.enterContext(patch('transformers.AutoTokenizer.from_pretrained',
                                side_effect=lambda path, **kw: self.tokenizers[Path(path).name]))
        self.enterContext(patch.object(formal, 'source_files', return_value={'code/main.py': 'f'*64}))
        release = self.root / 'release.json'
        publish(release, dict(commit='1'*40, files=formal.source_files()))
        self.args = SimpleNamespace(gates='exp002-v06-2x4-test', run_id='test', commit='1'*40,
                                    release_sha256=formal.sha(release), recovery_freeze_sha256='3'*64, node=0)
        environment = dict(versions=self.versions, python=sys.version, os=platform.platform())
        self.evidence = dict(hosts=['host0', 'host1'], widths={model: 2 for model in formal.MODELS},
                             environments=[environment, environment], provenance=dict(recovery_freeze='3'*64))
        self.gates = self.enterContext(patch.object(continue_recovery, 'validate_result', return_value=self.evidence))

    def peer(self, node, parallel=True):
        self.args.node = node
        other = 1 - node
        freeze = formal.settings(self.args, self.evidence, parallel=parallel)
        self.enterContext(patch.object(formal.socket, 'gethostname', return_value=self.evidence['hosts'][node]))
        self.enterContext(patch.object(sys, 'argv', ['parallel_entry.py', *freeze['commands'][node][1:]]))
        self.env = self.root / f'environment_{other}.json'
        publish(self.env, dict(host=self.evidence['hosts'][other], freeze=formal.digest(formal.encode(freeze)),
                               command=freeze['commands'][other], packages=formal.runtime_packages(parallel),
                               devices=freeze['devices']))
        return freeze

    def test_parallel_roles_and_immutable_plan(self):
        frozen = self.peer(0)
        actual, _ = formal.prepare(self.args, self.root, parallel=True)
        self.assertEqual(actual, frozen)
        self.assertEqual(actual['parallel_cases'], parallel_cases.plan())
        self.assertEqual(actual['accelerated_learner'], accelerated_learner.plan())
        self.assertEqual(actual['devices'], '0,1,2,3')
        self.assertEqual(list(actual['device_roles']['learners_by_seed'].values()), [1, 2, 3])
        self.assertEqual(actual['packages']['triton'], '3.2.0')
        self.assertEqual(actual['microbatch_width'], 2)
        self.assertEqual(actual, json.loads(formal.encode(actual)))
        self.assertEqual(self.validated.call_count, 2)
        for tokenizer in self.tokenizers.values():
            self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'])
        self.assertEqual(self.gates.call_args.args[2], self.args.recovery_freeze_sha256)

    def test_worker_checks_both_models(self):
        self.peer(1)
        formal.prepare(self.args, self.root, parallel=True)
        self.assertEqual([c.args[0] for c in self.validated.call_args_list], list(self.weights.values()))
        for tok in self.tokenizers.values():
            tok.apply_chat_template.assert_called_once()

    def test_foreign_model_and_tokenizer_drift_stop_before_gates(self):
        self.peer(0)
        self.validated.side_effect = [self.weights[formal.MODELS[0]], {}]
        with self.assertRaisesRegex(RuntimeError, 'Model changed'):
            formal.prepare(self.args, self.root, parallel=True)
        self.validated.side_effect = lambda pin: pin
        self.tokenizers[formal.MODELS[1]].apply_chat_template.return_value = [[9]]
        with self.assertRaisesRegex(RuntimeError, 'tokenization'):
            formal.prepare(self.args, self.root, parallel=True)
        self.gates.assert_not_called()

    def test_rejects_width_and_device_changes(self):
        self.peer(1)
        with patch.dict(self.evidence['widths'], {formal.MODELS[0]: 4}):
            with self.assertRaisesRegex(RuntimeError, 'width-two'):
                formal.settings(self.args, self.evidence, parallel=True)
        with patch('fused_rollout.WIDTH', 4):
            with self.assertRaisesRegex(RuntimeError, 'width-two'):
                formal.settings(self.args, self.evidence, parallel=True)
        with patch.object(accelerated_learner, 'WIDTH', 4):
            with self.assertRaisesRegex(RuntimeError, 'width-two'):
                formal.settings(self.args, self.evidence, parallel=True)
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES='0,1'):
            with self.assertRaisesRegex(RuntimeError, 'runtime'):
                formal.prepare(self.args, self.root, parallel=True)
        with patch.dict(os.environ, EXP002_PAIR='0,1'):
            with self.assertRaisesRegex(RuntimeError, 'coordinator'):
                formal.prepare(self.args, self.root, parallel=True)

    def test_peer_triton_mismatch(self):
        self.peer(0)
        environment = read(self.env)
        environment['packages']['triton'] = 'changed'
        self.env.write_bytes(formal.encode(environment))
        with self.assertRaisesRegex(RuntimeError, 'Peer runtime'):
            formal.prepare(self.args, self.root, parallel=True)

    def test_legacy_single_pair_calls(self):
        self.peer(1, parallel=False)
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES='0,1', EXP002_PAIR='0,1'):
            actual, tokenizer = formal.prepare(self.args, self.root)
        self.assertEqual(actual, formal.settings(self.args, self.evidence))
        self.assertNotIn('parallel_cases', actual)
        self.assertEqual(actual['devices'], '0,1')
        self.assertIs(tokenizer, self.tokenizers[formal.MODELS[1]])
        self.validated.assert_called_once_with(self.weights[formal.MODELS[1]])


if __name__ == '__main__':
    unittest.main()
