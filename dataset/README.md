# dataset

Builds the dataset for the thesis: which LEGO Star Wars sets exist as digital models, where those models can
be fetched from, and what they look like once they are all centered and scaled the same way.

The work is split into stages. Each stage reads the previous one's output from disk, so a stage can be rerun
on its own without repeating the ones before it.

```mermaid
flowchart TD
    sites["source sites<br/>stonewars, eurobricks, mecabricks, seymouria"]
    catalogs["data/lists/*.json<br/>one catalog of sets per source"]
    reports["data/comparison/*.json<br/>how much of the reference a source covers"]
    raw["data/raw_models/*<br/>.ldr .mpd .l3b .lxf .zmbx"]
    scenes["data/models/*.blend<br/>centered, scaled, one submodel"]

    sites -->|lists| catalogs
    catalogs -->|compare| reports
    catalogs -->|download| raw
    raw -->|standardize| scenes

    reports -.->|what is worth downloading| raw
```

`lists` and `compare` and `download` live in `scraper/`, `standardize` in `renderer/`. Each package's README
documents its commands and arguments.

One source is the reference the others are measured against, and the sets it lists are the ones worth
downloading. The rest are candidates: sources that publish models for some part of that index.

## Setup

```bash
uv sync
cp .env.example .env
```

`.env` holds the Mecabricks accounts the downloader logs in with, and the paths to the two external tools the
renderer needs: an LDraw parts library (`LDRAW_LIBARY`) and the `lxf2ldr` converter (`LXF2LDR`).

## The stage contract

Every stage is a package built the same way, so all four behave alike on the command line.

* `__main__.py` owns the command line. It parses arguments, validates the combinations argparse cannot express
  with `parser.error`, resolves the items to work on, and resolves the action to apply to each of them, bound
  to its configuration with `functools.partial`. It ends with an `if __name__ == "__main__"` guard, so a stage
  runs both as its console script (`uv run compare`) and as a module (`python -m scraper.comparison`).
* `action.py` owns the work done to one item. It returns a bool saying whether the item came out flagged
  (`UNFLAGGED` from `common/runner.py` when there is nothing to flag), and raises the stage's own error type
  when the item fails.
* `common/runner.py` drives the loop. `run_stage`, or `run_stage_async` for the stages that await, take the
  items, the action, the tuple of errors that are survivable, a label and a way to name an item in the logs.

What that means when running a command:

* One item failing does not stop the rest. Its error is logged and the run moves on.
* The exit code is `1` if anything failed, `0` otherwise.
* Every run ends with a summary line, for example
  `Comparison results: successes=5 failures=0 flagged=0 in=0.1s`.
* A flagged item succeeded but is worth checking: a scrape that skipped a suspicious share of rows, or a model
  whose parts split into two comparable submodels.
* Every command takes `--log-level` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, default `INFO`).
* Stages that can preview their work take `--dry-run`, which reports what would happen and writes nothing.

Shared pieces live in `common/`: the runner, the logging setup and its scopes, argparse helpers such as
`--log-level` and the directory and file validators, and a timer.
