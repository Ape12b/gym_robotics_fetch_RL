"""Run with python -m unittest discover -s tests."""
import unittest

import numpy as np

from src.checkpoint_io import checkpoint_stats, normalize_observation


class CheckpointStatsTest(unittest.TestCase):
    def test_metadata_matches_training_normalization(self):
        actor = {"dummy": "placeholder"}
        payload = dict(format_version=1, actor_state_dict=actor,
                       obs_mean=[3, 5], obs_std=[2, 4])
        actual_actor, mean, std = checkpoint_stats(payload, 2)
        self.assertEqual(actual_actor, actor)
        np.testing.assert_allclose(normalize_observation([7, 1], mean, std), [2, -1])

    def test_legacy_refused_by_default(self):
        with self.assertRaisesRegex(ValueError, "Legacy state-only"):
            checkpoint_stats({"fc1.weight": 0}, 2)
        _, mean, std = checkpoint_stats({"fc1.weight": 0}, 2, legacy_unnormalized=True)
        np.testing.assert_allclose(normalize_observation([1, 2], mean, std), [1, 2])

    def test_invalid_statistics_are_refused(self):
        payload = dict(format_version=1, actor_state_dict={},
                       obs_mean=[3, 5], obs_std=[2, 0])
        with self.assertRaises(ValueError):
            checkpoint_stats(payload, 2)
        payload["obs_std"] = [1, 1]
        with self.assertRaises(ValueError):
            checkpoint_stats(payload, 3)
        payload["obs_mean"] = [float("nan"), 1]
        with self.assertRaises(ValueError):
            checkpoint_stats(payload, 2)


if __name__ == "__main__":
    unittest.main()
