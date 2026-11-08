# Preprocessing
Preprocessing turns raw LEGO models into standardized Blender scenes. It splits each model into builds of
touching parts, keeps the large builds and drops loose parts. Every kept build is turned to a stable upright
pose, scaled to the same size, moved to the same location and saved to its own `.blend` file.

## Requirements
Each format is loaded by a different tool:

| File extension | Loaded with | Notes |
|---|---|---|
| `.ldr`, `.mpd`, `.l3b` | [ImportLDraw](https://github.com/TobyLobster/ImportLDraw) | - |
| `.zmbx` | [Mecabricks Lite](https://www.mecabricks.com) | - |
| `.lxf` | [ImportLDraw](https://gitlab.com/sylvainls/lxf2ldr) | File is converted to `.ldr` by `lxf2ldr` program |

1. Put both addons in the addon directory of Blender 4.2, the version of the `bpy` package:
   ```bash
   "$HOME/.config/blender/4.2/scripts/addons/io_scene_importldraw"
   "$HOME/.config/blender/4.2/scripts/addons/mecabricks lite"
   ```
2. Download the [LDraw library](https://library.ldraw.org/) and
   [lxf2ldr](https://gitlab.com/sylvainls/lxf2ldr), then set their paths in the
   `[tools]` section of `config.toml`.

## Config file
```toml
[standardization]
target_size = 5
target_location = [0, 0, 0]
touch_margin = 0.1
keep_ratio = 0.1
min_up_agreement = 0.5
keep_orientation = ["7115", "7748"]

[tools]
ldraw_library = "/path/to/ldraw/"
lxf2ldr = "/path/to/lxf2ldr/"
```

| Field | Meaning |
|---|---|
| `target_size` | Longest side of the build's bounding box after scaling, in Blender units. |
| `target_location` | Where the build is placed. The build is centered on X and Y, and its lowest point sits at Z. |
| `touch_margin` | Two parts count as touching when they are closer than this fraction of a typical part's size. |
| `keep_ratio` | A build is kept when it has at least this fraction of the largest build's parts. Builds under 15 parts are always dropped to prevent minifigures pollution. |
| `min_up_agreement` | How much the parts' up directions (based on studs) must agree, from 0 to 1. Below this value the build uses `(0, 0, 1)` as up. |
| `keep_orientation` | Sets that keep the orientation from the model file and are not rotated. |
| `ldraw_library` | Path to the LDraw library. |
| `lxf2ldr` | Path to the lxf2ldr repository. |

## CLI interface
Two subprograms are exposed - `single` standardizes one model file, `all` standardizes every file in a directory:
```bash
uv run standardize single data/raw_models/4504.ldr -c apps/preprocessing/config.toml -o data/standardized_models
uv run standardize all data/raw_models -c apps/preprocessing/config.toml -o data/standardized_models -j 4
```

| Option | Meaning |
|---|---|
| `-c`, `--config` | Path to the `.toml` config. |
| `-o`, `--output-dir` | Directory for the `.blend` files, created if missing. |
| `-dr`, `--dry-run` | Logs how each model would be split, rotated and scaled, and writes nothing. |
| `-ss`, `--skip-suspicious` | Skips a model when its kept builds hold less than half of its parts. Skipped models are flagged. |
| `-ow`, `--overwrite` | Standardizes a model again even if its `.blend` files already exist. |
| `-j`, `--jobs` | Number of worker processes, each with its own Blender. Only for `all`. |
| `-ll`, `--log-level` | Logging level. |
