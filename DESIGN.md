# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11×11, `-inf` for illegal orders) | saved (each float as `float.hex`) | it is what was learned; hex keeps every bit |
| visit counts per (state, action) | saved | the step size `alpha / (1 + n / half_life)` depends on them |
| current stock (state) | saved | the next day starts from it |
| shop state: stock, day in the 100-day episode, demand RNG state | saved (`InventoryEnv.get_state`) | needed for the same demands and the same episode cut |
| agent RNG state (exploration) | saved | the next ε-greedy draws must be the same |
| fee, seed, alpha, half-life, epsilon | saved | to check a resume and to rebuild the shop |
| days trained in total | saved | reported by `evaluate` |
| format name and version | saved | to reject foreign or future files |
| legality mask, transition model | recomputed | follow from the fee and the fixed shop |
| greedy policy, score, optimum | recomputed in `evaluate` | cheap and derived from the table and the shop |

Replaying (saving only fee, seed and days) would make every resume cost all earlier days again, so the cost
grows with total training time and the program does not really remember. It would also break as soon as the
code of the learners, numpy's random generator or the schedule changed: the old days would replay differently
and the "same" checkpoint would give another table. Saving the state makes a resume cost only the new days.

## 2. Tools and storage

- **Checkpoint format** — JSON with floats as hex strings. Alternative: `np.savez`/pickle. JSON is readable,
  safe to load (pickle can run code) and the RNG states from numpy are already plain dicts.
- **Command line library** — `argparse` (standard library). Alternative: `click`/`typer`. No extra dependency,
  and subcommands with typed, range-checked arguments are enough.
- **Test tool** — `pytest`. Alternative: `unittest`. Parametrised tests and `tmp_path` make the resume-split
  and error-case tests short.
- **Dependency pinning** — `requirements.txt` with `==` versions. Alternative: `uv` + `uv.lock`. pip is on
  every machine and there are only two dependencies.
- **CI** — GitHub Actions on Python 3.12. Alternative: GitLab CI. The repository is on GitHub, so it needs no
  extra account; it runs pytest and a train → resume → evaluate smoke test on every push.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint missing | `shoplearn: error: checkpoint not found`, exit 1 | `test_bad_checkpoint_is_short_error` (via `evaluate`), manual |
| empty / invalid / truncated JSON | "is damaged", exit 1 | `test_bad_checkpoint_is_short_error`, `test_truncated_checkpoint` |
| unknown format version | says which version it reads, exit 1 | `test_bad_checkpoint_is_short_error` |
| missing or out-of-range argument | argparse message, exit 2 | `test_bad_arguments_from_command_line` |
| resume with other fee/seed/settings | "does not match the checkpoint", exit 1, `--out` not written | `test_resume_mismatch_is_error_and_out_not_written` |
| crash while writing | temp file + `os.replace`, the old checkpoint stays intact | — |

Not handled: a checkpoint that is valid JSON but was edited by hand to a consistent but wrong table (e.g.
changed Q values). Catching it would need a checksum (e.g. SHA-256 of the content) stored and checked on load.

## 4. AI-use declaration

I used Claude (Anthropic) as a coding assistant. It wrote the first version of `shoplearn/trainer.py`,
`shoplearn/checkpoint.py`, `shoplearn/cli.py`, the tests in `tests/`, the CI workflow, `README.md` and this
file, from the assignment text and `lab08_core.py`. The three functions in `shoplearn/learners.py` follow my
Lab 07 solution. I ran the program and the tests myself; the numbers in README come from my own run.
