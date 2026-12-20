# CLAUDE.md

Guidance for Claude (and any human) writing code in this repository.

## Project in one paragraph

An ML learning journey on one dataset (Amsterdam rental listings, `data/raw/rent_apartments.csv`):
import → data quality → EDA → cleaning → preprocessing pipeline → classical regression →
classical classification → neural net regression → neural net classification.
Regression target: `rent`. Classification target: `is_premium` (rent above the training-set median).

There are two versions side by side:

- **v1** — `notebooks/` and the `journey/` package, on branches `main`, `02-data-quality` … `09-neural-net-classification`. **Read-only: never modify v1 files or v1 branches.**
- **v2** — `opus_notebooks/`, on branches `v2/01-data-import` … `v2/09-…`. All new work happens here.

## Clean Code (Robert C. Martin) — applies to all code

Every line of code written here follows Uncle Bob's *Clean Code*:

**Names**
- Intention-revealing names: `remove_duplicate_rows`, not `process` or `df2`.
- Classes are nouns (`DataCleaner`), methods are verbs (`clean`, `load_raw`).
- No abbreviations or encodings (`rentals`, not `df`; `test_share`, not `ts`). Single letters only for tiny loop indices.
- One word per concept across the whole project: if it is `load_` in one class, it is not `read_` or `fetch_` in another.

**Functions and methods**
- Small, and they do one thing. If a method needs a comment to separate its "sections", split it.
- One level of abstraction per function: a high-level method reads like a list of steps calling lower-level methods.
- Few arguments: zero to two is ideal, three is the limit. Group related values into a dataclass instead.
- No flag (boolean) arguments: write two methods instead of `plot(..., show_log=True)`.
- No hidden side effects: a method named `describe_columns` must not also save a file.
- Command–query separation: a method either changes state or returns an answer, not both.

**Classes**
- Single Responsibility: one reason to change per class. `FileManager` touches disk; nothing else does.
- Small, cohesive classes; methods use the class's own fields.
- Open/Closed: a later phase adds behaviour through a new class or composition rather than rewriting an earlier class's contract.
- Depend on abstractions handed in through the constructor (dependency injection), not on globals.
- Configuration lives in one place (`ProjectConfig`); no magic numbers or repeated path strings.

**Comments**
- Code explains *what*; comments explain *why* (a decision, a data quirk, a trade-off).
- No commented-out code, no comments that repeat the code, no journal comments.
- Docstrings: one line saying what a class or public method is responsible for.

**General**
- DRY *within* a notebook: never write the same logic twice in one file.
- Fail loudly: raise a clear error on bad input rather than silently continuing.
- Prefer returning new DataFrames over mutating arguments in place.
- Type hints on public methods.

## Architecture: domain classes, Spring-Boot style

Work is done by small classes with clear roles, not by loose functions:

| Role | Spring analogy | Examples |
|---|---|---|
| Configuration | `@Configuration` | `ProjectConfig` (paths, seed, target names, shares) |
| Domain / value objects | entities, DTOs | `FeatureCatalog`, `DataSplits`, `EvaluationResult` (frozen dataclasses) |
| Persistence | `@Repository` | `FileManager` — the only class that reads or writes files |
| Services | `@Service` | `DataLoader`, `QualityInspector`, `DataCleaner`, `ModelTrainer`, `Evaluator` |
| Factories | `@Bean` factories | `PreprocessorFactory`, `ModelFactory` |
| Presentation | views | `*Plotter` classes — only draw, never compute business logic |

Wire objects together explicitly near the top of the "phase work" section of the notebook
(construct config → file manager → services), so dependencies are visible.

## v2 notebook workflow (copy-forward)

v2 is **one notebook that grows the way a developer builds one file**; each stage is frozen on its own branch.

1. Phase N's notebook starts as an exact copy of phase N-1's notebook, renamed: `opus_notebooks/0N_<topic>.ipynb`.
2. Add the new phase's work to it: new classes, new methods where truly needed, new narrative and analysis cells. Everything from earlier phases stays and still runs.
3. The previous notebook file stays in place unchanged. Branch N therefore holds `01_…` through `0N_…`.
4. Run the notebook top to bottom (`jupyter nbconvert --to notebook --execute --inplace`) so committed outputs are real.
5. Commit, then cut the next branch from it: `v2/0N-<topic>` → `v2/0(N+1)-<topic>`.

Rules that follow from this:
- Never edit an older phase's notebook file once its branch is cut. Fixes go forward into the current notebook, with a short note in the markdown saying what changed and why.
- Each notebook is self-contained: it imports only third-party libraries, never another notebook or a local package.
- New work is clearly marked with a markdown heading per phase (`# Phase 0N: …`) so it is easy to see where each stage begins.
- Markdown cells tell the learning story in first person, as in v1: what I'm doing, why, and what I learned from the output.

## Paths and data

- Notebooks live in `opus_notebooks/`; they read `../data/raw/rent_apartments.csv`.
- v2 writes its outputs under `data_v2/` (never into v1's `data/interim`, `data/splits`, `data/results`).
- All paths come from `ProjectConfig`; no path strings elsewhere.

## Environment

- Python dependencies: `requirements.txt` (numpy<2, pandas, matplotlib, seaborn, scikit-learn, torch, joblib, jupyter).
- Fixed random seed from `ProjectConfig` everywhere randomness appears (splits, models, PyTorch).
- Don't commit `.idea/`, `.ipynb_checkpoints/`, or `__pycache__/`.
