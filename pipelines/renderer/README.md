# renderer

Turns the raw model files the scraper downloaded into scenes that can be rendered. Every model is reduced to
its main submodel, placed at the same spot in space and scaled to the same size, so renders of different sets
are comparable.

There are two stages, `standardize` and `downgrade`, each a console script declared in `pyproject.toml`. Both
follow the stage contract described in the root `README.md`, which also covers `--log-level`, `--jobs`, exit
codes and the summary line.

`standardize` drives Blender through the `bpy` module, so no Blender window is opened. `downgrade` runs a
separately installed Blender executable in the background.

## Inputs

The file extension picks the loader. Loaders are registered in `renderer/standardization/loaders/`.

| Extension | Loader | Needs |
| --- | --- | --- |
| `.ldr` `.mpd` `.l3b` | ImportLDraw addon | `ldraw-library` in the config, pointing at an LDraw parts library |
| `.lxf` | `lxf2ldr`, then the ImportLDraw addon | `lxf2ldr` in the config, plus the library above |
| `.zmbx` | Mecabricks Lite addon | the addon installed in Blender |

Both Blender addons have to be installed in the Blender the `bpy` module was built from. The loaders only
enable them.

## `standardize`

Loads a model and groups its parts into submodels: two parts belong together when their meshes overlap. The
submodel with the most parts is kept and the rest are deleted. The kept submodel is centered on its footprint,
lifted so its lowest part sits at the target location, and scaled so its longest dimension equals the target
size. A floor plane is added under it, and the scene is saved as
`<output-dir>/<blender version>/<set_id>.blend`, where the version is the one `bpy` embeds.

The command has two subcommands:

* `standardize single <model_file>` standardizes one file.
* `standardize all <models_dir>` standardizes every file in a directory, over `--jobs` worker processes.

```bash
uv run standardize single data/raw_models/7142.zmbx -c renderer/standardization/config.toml -o data/models
uv run standardize all data/raw_models -c renderer/standardization/config.toml -o data/models -j 4
uv run standardize all data/raw_models -c renderer/standardization/config.toml -o data/models --dry-run
```

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--config`, `-c` | yes | - | TOML file with the target size, the target location and the tool paths. |
| `--output-dir`, `-o` | yes | - | Directory for the `.blend` files, created if missing. |
| `--dry-run`, `-dr` | no | off | Report the plan for every model and write nothing. |
| `--skip-suspicious`, `-ss` | no | off | Do not write models whose split looks suspicious (see below). |
| `--overwrite`, `-ow` | no | off | Standardize a model even if its `.blend` already exists. Without it, existing outputs are skipped, so an interrupted run can be resumed. |
| `--jobs`, `-j` | no | half of the CPUs | Worker processes, each running its own Blender. `all` only. |

The config file looks like `renderer/standardization/config.toml`:

```toml
[standardization]
target-size = 5
target-location = [0, 0, 0]

[tools]
ldraw-library = "/path/to/ldraw/"
lxf2ldr = "/path/to/lxf2ldr/"
```

`target-size` is the length the longest dimension of the model is scaled to. `target-location` is where the
model is anchored, taken at the center of its footprint and the bottom of its lowest part, so all models rest
on the same plane. `lxf2ldr` is the root of the converter checkout, holding `cli/lxf2ldr` and `common/`.

Dropping the smaller submodels is what removes minifigures, stands and stray parts, and it is also where the
stage can go wrong. A split is suspicious when the runner-up submodel has at least half as many parts as the
one that was kept, or when more than half of the parts were dropped: both mean the wrong submodel may have
won. A suspicious split always logs a warning. With `--skip-suspicious` the model is not written and counts as
flagged in the summary line, so a run over a whole directory says how many models need a look.

`--dry-run` loads every model and reports the plan at `INFO`, including the bounding box, the anchor, the
scaling factor and the suspicious-split warnings, without changing the scene or writing a file. Use it before a
long run to see which models would be skipped.

## `downgrade`

Resaves standardized `.blend` files with another Blender install, so they open in a Blender older than the one
`bpy` embeds. The given Blender opens each file in the background and saves it compressed as
`<output-dir>/<its version>/<set_id>.blend`. The version is read from `<blender> --version`.

* `downgrade single <model_file>` resaves one file.
* `downgrade all <models_dir>` resaves every `*.blend` file in a directory, over `--jobs` worker processes.

```bash
uv run downgrade single data/models/5.1.2/7142.blend -b ~/blender-4.5/blender -o data/models
uv run downgrade all data/models/5.1.2 -b ~/blender-4.5/blender -o data/models -j 4
```

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--blender`, `-b` | yes | - | Blender executable to resave with. |
| `--output-dir`, `-o` | yes | - | Directory for the resaved files, created if missing. |
| `--overwrite`, `-ow` | no | off | Resave a model even if its output already exists. |
| `--jobs`, `-j` | no | half of the CPUs | Worker processes. `all` only. |

A file whose output path resolves to the file itself fails instead of being overwritten. A Blender that exits
with an error, or reports success without writing the file, fails that model only.
