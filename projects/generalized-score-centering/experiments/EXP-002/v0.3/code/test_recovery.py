"""Exercise the validation SGD and disk checkpoint on CPU without accessing model files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from recovery_gate import TrialLearner, tensor_digest


@unittest.skipIf(torch is None, 'CPU PyTorch required')
class TestRecovery(unittest.TestCase):
    def learner(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.zero_()
        return TrialLearner(model)

    def test_global_step_and_fresh_restore(self):
        trial = self.learner()
        counts = [8, 16, 24, 32, 40, 48, 56, 64]
        gradients = {'weight': torch.tensor([[36., -72.]])}
        result = trial.step(gradients, counts)
        self.assertEqual(result['valid_tokens'], 288)
        expected = torch.tensor([[-0.00125, 0.0025]])
        torch.testing.assert_close(trial.master['weight'], expected, atol=1e-9, rtol=0)
        metadata = dict(arm='A', update=1, seeds=[1, 2])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'one.pt'
            checksum = trial.save(path, metadata)
            other = self.learner()
            other.restore(path, checksum, metadata)
            self.assertEqual(tensor_digest(trial.master), tensor_digest(other.master))
            self.assertTrue(torch.equal(other.model.weight, trial.model.weight))
            self.assertEqual(other.optimizer.state_dict(), trial.optimizer.state_dict())
            with self.assertRaises(ValueError):
                other.restore(path, checksum, dict(metadata, arm='B'))
            with self.assertRaises(FileExistsError):
                trial.save(path, metadata)
            with path.open('ab') as stream:
                stream.write(b'corrupt')
            with self.assertRaises(ValueError):
                other.restore(path, checksum, metadata)

    def test_incomplete_or_nonfinite_gradient(self):
        trial = self.learner()
        with self.assertRaises(ValueError):
            trial.step({}, [8] * 8)
        with self.assertRaises(ValueError):
            trial.step({'weight': torch.ones(1, 2)}, [8] * 7)
        with self.assertRaises(RuntimeError):
            trial.step({'weight': torch.tensor([[float('nan'), 1.]])}, [8] * 8)
        self.assertTrue(torch.equal(trial.master['weight'], torch.zeros(1, 2)))


if __name__ == '__main__':
    unittest.main()
