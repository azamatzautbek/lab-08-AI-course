"""Saving and loading a TrainingState as JSON (format version 1)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .trainer import TrainingState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged or of an unknown version."""


def _encode(a: np.ndarray) -> list:
    # float.hex keeps every bit (and -inf); a table saved and read back is identical
    return [[float(x).hex() for x in row] for row in a]


def _decode(rows: list, shape: tuple[int, int]) -> np.ndarray:
    a = np.array([[float.fromhex(x) for x in row] for row in rows], dtype=float)
    if a.shape != shape:
        raise ValueError(f"table has shape {a.shape}, expected {shape}")
    return a


def save(ts: TrainingState, path: str | Path) -> None:
    """Write atomically: a temporary file in the same folder, then rename over the target."""
    data = {
        "format": FORMAT, "version": VERSION,
        "settings": {"fee": ts.fee, "seed": ts.seed, "alpha": ts.alpha,
                     "half_life": "inf" if math.isinf(ts.half_life) else ts.half_life,
                     "epsilon": ts.epsilon},
        "days": ts.days, "state": ts.state,
        "q": _encode(ts.q), "visits": _encode(ts.visits),
        "env_state": ts.env_state, "agent_rng": ts.agent_rng,
    }
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent or ".", prefix=".ckpt-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(path: str | Path) -> TrainingState:
    """Read a checkpoint; any problem becomes a CheckpointError with a short message."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON)") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {data.get('version')!r}; this program reads {VERSION}")
    try:
        s = data["settings"]
        half_life = math.inf if s["half_life"] == "inf" else float(s["half_life"])
        ts = TrainingState(
            fee=int(s["fee"]), seed=int(s["seed"]), alpha=float(s["alpha"]),
            half_life=half_life, epsilon=float(s["epsilon"]), days=int(data["days"]),
            q=_decode(data["q"], (11, 11)), visits=_decode(data["visits"], (11, 11)),
            state=int(data["state"]), env_state=data["env_state"], agent_rng=data["agent_rng"])
        # check the env and rng states can actually be restored
        from lab08_core import InventoryEnv
        InventoryEnv(ts.params).set_state(ts.env_state)
        rng = np.random.default_rng(0)
        rng.bit_generator.state = ts.agent_rng
        if not 0 <= ts.state <= 10 or ts.days < 0:
            raise ValueError("state or day count out of range")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from exc
    return ts
