"""Checkpoint metadata helpers (independent of the simulator and PyTorch)."""
from collections.abc import Mapping

import numpy as np


def checkpoint_stats(payload, obs_dim, *, legacy_unnormalized=False):
    """Return (actor state, mean, std) without guessing training statistics.

    Legacy state-only files may correspond to older unnormalized runs. They are
    rejected by default because current training applies observation normalization.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a checkpoint mapping.")
    if "actor_state_dict" not in payload:
        if not legacy_unnormalized:
            raise ValueError(
                "Legacy state-only checkpoint has no normalization statistics. "
                "Restore matching statistics or use --legacy-unnormalized only "
                "for a run explicitly known to have used raw observations."
            )
        return payload, np.zeros(obs_dim, dtype=np.float32), np.ones(obs_dim, dtype=np.float32)
    if payload.get("format_version") != 1:
        raise ValueError("Unknown checkpoint format version.")
    if "obs_mean" not in payload or "obs_std" not in payload:
        raise ValueError("Checkpoint must include obs_mean and obs_std.")
    mean = np.asarray(payload["obs_mean"], dtype=np.float32)
    std = np.asarray(payload["obs_std"], dtype=np.float32)
    if mean.shape != (obs_dim,) or std.shape != (obs_dim,):
        raise ValueError("Checkpoint observation shape does not match the environment.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid checkpoint normalization parameters.")
    if not isinstance(payload["actor_state_dict"], Mapping):
        raise ValueError("Invalid actor state dictionary.")
    return payload["actor_state_dict"], mean, std


def normalize_observation(observation, mean, std):
    return (np.asarray(observation, dtype=np.float32) - mean) / std
