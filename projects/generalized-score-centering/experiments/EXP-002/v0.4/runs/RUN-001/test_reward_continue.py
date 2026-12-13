import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'code'))
import reward_continue as replay
from policy import seed_for


class RewardContinuation(unittest.TestCase):
    def test_retry_scope(self):
        original = dict(passed=False, total=256, reasons={'answer_format': 37}, correct=10, mixed=5)
        replay.allow_retry(original)
        for change in [dict(passed=True), dict(total=248), dict(reasons={}), dict(correct=13, mixed=7)]:
            with self.assertRaises(ValueError):
                replay.allow_retry({**original, **change})

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root/'old/pair_0_1', root/'new/pair_0_1'
            for folder in (old, new):
                folder.mkdir(parents=True)
            replay.save(old/'group_00.json', {'gradients': {}})
            first = replay.group_paths(old.parent)
            prompts = [[1], [2]]
            questions = [dict(semantic_id=str(i)) for i in range(2)]
            seeds = [seed_for(2026121102, 'reward', '1', i) for i in range(8)]
            outcomes = [dict(reward=1 if i==0 else -1) for i in range(8)]
            name = replay.MODELS[0]
            tokenizer = Mock()
            tokenizer.get_vocab.return_value = {'x': 1}
            with patch('policy.load'), patch('policy.torch.npu', create=True) as npu, \
                 patch.object(replay,'generate',return_value=(outcomes, [], seeds, 0.)) as generate, \
                 patch.object(replay,'check_gradients',return_value={'A': 1., 'B': 1.}) as grad:
                npu.max_memory_allocated.return_value = 42
                for _ in range(2):
                    replay.run_pair(name, range(2), new, prompts, questions, tokenizer, 1, first, old)
                generate.assert_called_once()
                grad.assert_called_once()
            extra = replay.group_paths(new.parent)
            self.assertEqual(list(extra), [1])
            replay.verify_rows(extra, name, prompts, questions, 1)
            with self.assertRaises(ValueError):
                replay.verify_rows(extra, name, prompts, [dict(semantic_id='bad')]*2, 1)
            duplicate = new.parent/'pair_2_3'
            duplicate.mkdir()
            replay.save(duplicate/'group_01.json', {})
            with self.assertRaises(ValueError):
                replay.group_paths(new.parent)


if __name__ == '__main__':
    unittest.main()
