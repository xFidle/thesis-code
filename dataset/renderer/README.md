# renderer

Turns the raw model files the scraper downloaded into scenes that can be rendered. Every model is reduced to
its main submodel, placed at the same spot in space and scaled to the same size, so renders of different sets
are comparable.

One stage so far, `standardize`, a console script declared in `pyproject.toml`. It implements the stage
contract described in the root `README.md`: a `__main__.py` that resolves the items and the action, an
`action.py` holding the per-item work, and `common/runner.py` driving the loop. The behaviour that comes with
it, per-item failure isolation, exit codes, the summary line, `--log-level` and `--dry-run`, is documented
there.

Blender is used through the `bpy` module, so no Blender window is ever opened.

## Inputs

The file extension picks the loader, which is registered in `renderer/standardization/loaders/`.

| Extension | Loader | Needs |
| --- | --- | --- |
| `.ldr` `.mpd` `.l3b` | ImportLDraw addon | `LDRAW_LIBARY` in `.env`, pointing at an LDraw parts library |
| `.lxf` | `lxf2ldr`, then the ImportLDraw addon | `LXF2LDR` in `.env`, plus the library above |
| `.zmbx` | Mecabricks Lite addon | the addon installed in Blender |

Both Blender addons have to be installed in the Blender the `bpy` module was built from; the loaders only
enable them.

## `standardize`

Loads a model, groups its parts into submodels by overlapping bounding boxes, keeps the one with the most
parts, then centers that submodel and scales its longest dimension to the target size. The result is saved as
`<output>/<set_id>.blend`.

```bash
uv run standardize --mode SINGLE --filename data/raw_models/7142.zmbx --output data/models
uv run standardize --mode ALL --models data/raw_models --output data/models
uv run standardize --mode ALL --models data/raw_models --dry-run
```

| Argument | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--mode` | yes | - | `SINGLE` standardizes one file, `ALL` every file in a directory. |
| `--filename` | in `SINGLE` | - | Path to the model to standardize. |
| `--models` | in `ALL` | - | Existing directory holding the raw models. |
| `--output` | unless `--dry-run` | - | Directory for the `.blend` files, created if missing. |
| `--config` | no | built-in defaults | TOML file with the target size and location. |
| `--dry-run` | no | off | Report the plan for every model and write nothing. |

A config file looks like `renderer/standardization/config.toml`:

```toml
[standardization]
target_size = 5
target_location = [0, 0, 0]
```

`target_size` is the length the longest dimension of the model is scaled to, and `target_location` is where
the model is anchored, taken at the center of its footprint and the bottom of its lowest part, so models rest
on the same plane.

Dropping the smaller submodels is what removes minifigures, stands and stray parts, and it is also where the
stage can go wrong. A model is flagged when the runner-up submodel has at least half as many parts as the one
that was kept, or when more than half of the parts were dropped: both mean the wrong submodel may have won.
Flagged models are still written, and the count appears in the summary line, so a run over a whole directory
says how many results deserve a look.

`--dry-run` reports the same plan at `INFO`, including the bounding box, the anchor, the scaling factor and
what each removed submodel holds, without touching the scene or writing a file. Use it before a long run to
see which models come out flagged.
