# shoplearn — Lab 08

The Lab 07 Q-learning shop as a program that **remembers**: it trains, saves a checkpoint, and continues
later exactly where it stopped (training in several sessions gives the same table, bit for bit, as one session).

Python 3.12. No GPU, no API key.

## Install (from a fresh clone)

```bash
git clone https://github.com/azamatzautbek/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
# train 2000 days, then continue for 1000 more in a second session
python -m shoplearn train --fee 200 --days 2000 --seed 0 --out ck.json
python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume ck.json --out ck.json

# how good is the saved policy? (one JSON object)
python -m shoplearn evaluate ck.json

# the three routes of Lab 07
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

`train` options: `--alpha` (default 0.5), `--half-life` (default 50, `inf` allowed), `--epsilon` (default 0.2).
With `--resume`, `--fee` and `--seed` must match the checkpoint; the other options are taken from it.

Example: after the two commands above, `evaluate` printed `days_trained 3000`, `score 5432.08`,
`optimum 6065.48`, `regret 633.39`.

## Tests

```bash
python -m pytest -q
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`).

## Layout

| Path | What |
|---|---|
| `lab08_core.py` | supplied shop and routes (unchanged) |
| `shoplearn/learners.py` | my three Lab 07 functions |
| `shoplearn/trainer.py` | the `run_q_learning` loop, split into sessions |
| `shoplearn/checkpoint.py` | JSON checkpoint, format version 1, atomic write |
| `shoplearn/cli.py` | `train`, `evaluate`, `compare` and error handling |
| `tests/` | pytest suite |
| `DESIGN.md` | design notes |
