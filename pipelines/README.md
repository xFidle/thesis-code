# pipelines

Builds the dataset for the thesis: which LEGO Star Wars sets exist as digital models, where those models can
be fetched from, what they look like once they are all centered and scaled the same way, and the images
rendered from them.

The work is split into stages. Each stage reads the previous one's output from disk, so a stage can be rerun
on its own without repeating the ones before it.

```mermaid
flowchart TD
    sites["Source sites:<br/>STONE_WARS<br/>EUROBRICKS<br/>MECABRICKS<br/>SEYMOURIA"]
    catalogs["One catalog of sets per source"]
    reports["Coverage of the reference by each source"]
    raw["Raw models:<br/>.ldr .mpd .l3b<br/>.lxf<br/>.zmbx"]
    scenes["Standardized .blend scenes:<br/>main submodel, centered, scaled,<br/>standing on a floor plane"]
    images["Dataset images:<br/>randomized camera, background<br/>and lighting, with bounding boxes"]

    sites -->|lists| catalogs
    catalogs -->|compare| reports
    catalogs -->|download| raw
    raw -->|standardize| scenes
    scenes -->|render| images

    reports -.->|what is worth downloading| raw
```

The stages live in three packages. `scraping` holds `lists`, `compare` and `download`, `preprocessing` holds
`standardize`, and `rendering` holds `render`. Each package's README documents its commands and options.

Everything runs on Python 3.11, because Blender 4.2 is only published as a `bpy` wheel for that version, and
BlenderProc, which `render` is built on, targets Blender 4.2. Each package has a uv dependency group of the same
name, so only what a stage needs gets installed:

```bash
git submodule update --init      # BlenderProc, used by the rendering group
uv sync --group scraping         # lists, compare, download
uv sync --group preprocessing    # standardize
uv sync --group rendering        # render
uv sync --all-groups             # everything, plus the dev tools
```

Type checking is strict, except in modules that import `bpy` or `blenderproc`: those have no usable stubs and
opt out with a file-level comment.

## The stage contract

Every stage is a package built the same way, so all five behave alike on the command line.

* `main.py` owns the command line. It builds a `typer.Typer` app whose options are declared with
  `Annotated[..., typer.Option(...)]`, turns names given on the command line into items with option callbacks,
  and binds the per-item action to its configuration with `functools.partial`. The command ends with
  `raise typer.Exit(<exit code>)`. Each stage is a console script declared in `pyproject.toml`, run as
  `uv run <stage>`.
* `action.py` owns the work done to one item. It returns a bool saying whether the item came out flagged
  (`UNFLAGGED` from `common/runner.py` when there is nothing to flag), and raises the stage's own error type
  when the item fails.
* `common/runner.py` drives the loop. `run_stage` handles plain actions, `run_stage_async` the stages that
  await, and `run_stage_parallel` spreads the items over spawned worker processes. All three take the items,
  the action, the list of errors that are survivable, a label and a way to name an item in the logs.

What that means when running a command:

* One item failing does not stop the rest. Its error is logged and the run moves on.
* The exit code is `1` if anything failed, `0` otherwise.
* Every run ends with a summary line, for example
  `COMPARING results: successes=5 failures=0 flagged=0 in=0.1s`.
* A flagged item succeeded but is worth checking, for example a scrape that skipped a suspicious share of rows.
* Stages that can preview their work take `--dry-run`, which reports what would happen and writes
  nothing.
* When stderr is a terminal, a `rich` progress bar tracks the stage, with extra bars for work inside one item
  Log lines are printed above the bars.

Shared code lives in `common/`: the runners, the logging setup and its scopes (`common/logger/`), the progress
bar, a timer and helpers that silence or capture output written straight to stdout.
