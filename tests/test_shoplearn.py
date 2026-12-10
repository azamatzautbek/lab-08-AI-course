"""Tests for the part that remembers, the learners and the error paths."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.cli import main, q_sha256
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import new_state, train

ROOT = Path(__file__).resolve().parents[1]


def test_learners_pass_supplied_checks():
    core.check_bellman_backup(bellman_backup)
    core.check_q_learning(epsilon_greedy, q_update)


def reference_q(fee, days, seed):
    """The table run_q_learning itself produces (captured from inside its loop)."""
    seen = {}

    def update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(core.ShopParams(order_fixed_cost=fee), 0.95, days, seed,
                        epsilon_greedy, update)
    return seen["q"]


@pytest.mark.parametrize("fee,days,seed", [(0, 250, 0), (200, 777, 3)])
def test_one_session_matches_run_q_learning(fee, days, seed):
    ts = train(new_state(fee, seed, 0.5, 50.0, 0.2), days)
    assert q_sha256(ts.q) == q_sha256(reference_q(fee, days, seed))


@pytest.mark.parametrize("split", [1, 99, 100, 101, 250, 499])
def test_resume_is_bit_identical(tmp_path, split):
    whole = train(new_state(200, 7, 0.5, 50.0, 0.2), 500)
    part = train(new_state(200, 7, 0.5, 50.0, 0.2), split)
    checkpoint.save(part, tmp_path / "c.json")
    resumed = train(checkpoint.load(tmp_path / "c.json"), 500 - split)
    assert resumed.days == 500
    assert np.array_equal(resumed.q, whole.q)


def test_three_sessions_through_cli(tmp_path, capsys):
    ck = str(tmp_path / "c.json")
    assert main(["train", "--fee", "100", "--days", "300", "--seed", "2", "--out", ck]) == 0
    for _ in range(2):
        assert main(["train", "--fee", "100", "--days", "100", "--seed", "2",
                     "--resume", ck, "--out", ck]) == 0
    capsys.readouterr()
    assert main(["evaluate", ck]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["days_trained"] == 500
    assert out["q_sha256"] == q_sha256(train(new_state(100, 2, 0.5, 50.0, 0.2), 500).q)
    assert len(out["policy"]) == 11
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])


def test_resume_mismatch_is_error_and_out_not_written(tmp_path, capsys):
    ck, out = tmp_path / "c.json", tmp_path / "new.json"
    main(["train", "--fee", "100", "--days", "10", "--seed", "2", "--out", str(ck)])
    for extra in (["--fee", "99", "--seed", "2"], ["--fee", "100", "--seed", "3"],
                  ["--fee", "100", "--seed", "2", "--epsilon", "0.5"]):
        rc = main(["train", *extra, "--days", "5", "--resume", str(ck), "--out", str(out)])
        assert rc != 0
        assert not out.exists()
        assert "does not match" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["", "{", '{"format": "shoplearn-checkpoint", "version": 99}',
                                     '{"format": "shoplearn-checkpoint", "version": 1}'])
def test_bad_checkpoint_is_short_error(tmp_path, capsys, content):
    bad = tmp_path / "bad.json"
    bad.write_text(content)
    assert main(["evaluate", str(bad)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("shoplearn: error:") and "Traceback" not in err


def test_truncated_checkpoint(tmp_path):
    ck = tmp_path / "c.json"
    main(["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", str(ck)])
    ck.write_text(ck.read_text()[:200])
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load(ck)


@pytest.mark.parametrize("args", [
    ["train", "--days", "5", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "5", "--seed", "-1", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--epsilon", "1.5"],
    ["compare", "--fee", "0", "--days", "10", "--n-seeds", "1"],
])
def test_bad_arguments_from_command_line(tmp_path, args):
    proc = subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=tmp_path,
                          capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT), "PATH": ""})
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr and proc.stderr.strip()
    assert not (tmp_path / "x.json").exists()


def test_inf_half_life_round_trip(tmp_path):
    ts = train(new_state(0, 1, 0.3, float("inf"), 0.1), 50)
    checkpoint.save(ts, tmp_path / "c.json")
    back = checkpoint.load(tmp_path / "c.json")
    assert back.half_life == float("inf") and np.array_equal(back.q, ts.q)


def test_compare_outputs_three_routes(capsys):
    assert main(["compare", "--fee", "200", "--days", "300", "--n-seeds", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration", "Q-learning"]
