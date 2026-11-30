# futsalAnalytics (GitHub repo `isaacboque/futsalAnalytics`)

Public GitHub counterpart of the local `IAFS` folder (whose remote is named
`futsalAnalytics`). Python 3.10+, YOLO (ultralytics) + OpenCV, `src/futsal_analytics/`.
Branch: `main`. This is the **closed thesis baseline** (TFG): no behaviour changes to the
pipeline — it must keep reproducing the thesis results. Unlike IAFS/pivotiq, this repo has
no `src/pivotiq/` package.

## Commands

- `pip install -e ".[dev,viewer]"`
- `pytest` (config in `pyproject.toml`: imports this checkout's `src/`, not another editable install)
- `ruff check src tests web` / `ruff format .` (line-length 110)

## Notes

- See IAFS/CLAUDE.md for torch/CUDA, `supervision<0.30` pin and model-weights gotchas.
- Don't push to `main` without asking Isaac (root CLAUDE.md rule).
- Public repo: keep unrelated or private details out of code, docs and commits.

## Coding principles
1. **Think before coding.** State assumptions up front. If the request is ambiguous, ask or lay out the options before writing code; don't pick one silently.
2. **Simplicity first.** Write the least code that solves the task. No speculative features, abstractions or config nobody asked for.
3. **Surgical changes.** Touch only what the task requires. Don't refactor, reformat or "improve" adjacent code; match the existing style. Mention unrelated problems instead of fixing them. Clean up only the mess your own change creates.
4. **Goal-driven execution.** Turn the task into a checkable success criterion (a test, a command, an expected output). Loop until it passes, then report the result.
