"""Command line: python -m shoplearn train | evaluate | compare."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)

from . import checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update
from .trainer import GAMMA, new_state, train


class UsageError(Exception):
    """A wrong argument or a resume that does not match its checkpoint."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # short message, exit code 2, no traceback
        self.exit(2, f"shoplearn: error: {message}\n")


def _int_min(lo: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < lo:
            raise argparse.ArgumentTypeError(f"must be >= {lo}, got {value}")
        return value
    return parse


def _float_in(name: str, ok, rule: str):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
        if math.isnan(value) or not ok(value):
            raise argparse.ArgumentTypeError(f"{name} must be {rule}, got {text}")
        return value
    return parse


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="python -m shoplearn", description="Q-learning shop that remembers.")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)
    t = sub.add_parser("train", help="train (or resume) and save a checkpoint")
    t.add_argument("--fee", type=_int_min(0), required=True)
    t.add_argument("--days", type=_int_min(1), required=True)
    t.add_argument("--seed", type=_int_min(0), required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha", type=_float_in("alpha", lambda x: 0 < x <= 1, "in (0, 1]"))
    t.add_argument("--half-life", type=_float_in("half-life", lambda x: x > 0, "> 0 (or inf)"))
    t.add_argument("--epsilon", type=_float_in("epsilon", lambda x: 0 <= x <= 1, "in [0, 1]"))
    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    e.add_argument("file")
    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=_int_min(0), required=True)
    c.add_argument("--days", type=_int_min(1), required=True)
    c.add_argument("--n-seeds", type=_int_min(2), required=True)
    return p


def cmd_train(args: argparse.Namespace) -> dict:
    if args.resume:
        ts = checkpoint.load(args.resume)
        for name, given, saved in (("fee", args.fee, ts.fee), ("seed", args.seed, ts.seed),
                                   ("alpha", args.alpha, ts.alpha),
                                   ("half-life", args.half_life, ts.half_life),
                                   ("epsilon", args.epsilon, ts.epsilon)):
            if given is not None and given != saved:
                raise UsageError(f"--{name} {given} does not match the checkpoint ({saved})")
    else:
        ts = new_state(args.fee, args.seed,
                       0.5 if args.alpha is None else args.alpha,
                       50.0 if args.half_life is None else args.half_life,
                       0.2 if args.epsilon is None else args.epsilon)
    train(ts, args.days)
    checkpoint.save(ts, args.out)
    return {"out": args.out, "days_trained": ts.days}


def q_sha256(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> dict:
    ts = checkpoint.load(args.file)
    params, mask = ts.params, legal_mask(ts.params)
    q = np.where(mask, ts.q, -np.inf)
    policy = greedy_policy(q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {"days_trained": ts.days, "fee": ts.fee, "seed": ts.seed,
            "alpha": ts.alpha, "half_life": "inf" if math.isinf(ts.half_life) else ts.half_life,
            "epsilon": ts.epsilon, "score": score, "optimum": optimum,
            "regret": optimum - score,
            "policy": [int(a) for a in policy.probs.argmax(axis=1)],
            "q_sha256": q_sha256(q)}


def cmd_compare(args: argparse.Namespace) -> dict:
    cmp = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": cmp.optimum, "routes": cmp.rows()}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}[args.command](args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"shoplearn: error: {exc.strerror or exc}: {exc.filename or ''}", file=sys.stderr)
        return 1
    if args.command == "train":
        print(f"trained {result['days_trained']} days in total, saved to {result['out']}", file=sys.stderr)
    else:
        print(json.dumps(result))
    return 0
