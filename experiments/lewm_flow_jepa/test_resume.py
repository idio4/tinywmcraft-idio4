import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_model import restore_resume_checkpoint, resume_location, save_resume_checkpoint


class ResumeCheckpointTests(unittest.TestCase):
    def test_remote_resume_uri_is_not_changed_by_path_normalization(self):
        uri = "s3://10.90.120.109:9443/lab-temp/run/resume.pt"
        self.assertEqual(resume_location(uri), uri)

    def test_restores_optimizer_model_and_rng_at_next_epoch(self):
        torch.manual_seed(77)
        random.seed(77)
        np.random.seed(77)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(4, 3)
        model(x).sum().backward()
        optimizer.step()
        expected_params = [p.detach().clone() for p in model.parameters()]
        metadata = {"model": "test", "upstream_commit": "abc", "split_fingerprint": "123", "config": {"seed": 7}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            save_resume_checkpoint(path, model=model, optimizer=optimizer, next_epoch=3, metadata=metadata)
            expected_random = (random.random(), float(np.random.rand()), torch.rand(1))
            random.random(); np.random.rand(); torch.rand(1)
            restored = torch.nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            next_epoch = restore_resume_checkpoint(path, model=restored, optimizer=restored_optimizer,
                                                   expected_metadata=metadata)
        self.assertEqual(next_epoch, 3)
        for expected, actual in zip(expected_params, restored.parameters()):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(expected_random[0], random.random())
        self.assertEqual(expected_random[1], float(np.random.rand()))
        self.assertTrue(torch.equal(expected_random[2], torch.rand(1)))
        self.assertEqual(len(restored_optimizer.state), len(optimizer.state))

    def test_rejects_checkpoint_for_different_split(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        metadata = {"model": "x", "upstream_commit": "a", "split_fingerprint": "trainA", "config": {}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            save_resume_checkpoint(path, model=model, optimizer=optimizer, next_epoch=1, metadata=metadata)
            other = dict(metadata, split_fingerprint="trainB")
            with self.assertRaisesRegex(ValueError, "split_fingerprint"):
                restore_resume_checkpoint(path, model=model, optimizer=optimizer, expected_metadata=other)


if __name__ == "__main__":
    unittest.main()
