# Rendering
Rendering turns standardized `.blend` models into dataset images with
[BlenderProc](https://github.com/DLR-RM/BlenderProc). Every image places the
model on a textured floor in front of a painted backdrop, lit by an HDRI and
point lights, and seen from a random camera. The seed in the config makes every
image reproducible. Rendered dataset has the same structure as PyTorch's
`ImageFolder`. Beside of images there is also `samples.json` file generated for
each model. It holds list of sampled parameters of each image. The config used
for the dataset is saved to `manifest.json` in the output directory.


## Requirements
1. BlenderProc is a git submodule. Clone the repository with submodules:
   ```bash
   git clone --recursive <repository-url>
   ```
   or fetch it in an existing clone:
   ```bash
   git submodule update --init
   ```
2. Download HDRIs and textures from [Poly Haven](https://polyhaven.com) into the assets directory:
   ```bash
   uv run blenderproc download haven apps/rendering/assets --types hdris textures
   ```
   The renderer uses only the assets listed in `assets/hdris.toml` and `assets/textures.toml`. The textures in
   `textures.toml` are split into groups, such as `wood` and `stone`. For each image the renderer picks a group
   first and then a texture from it, so every group appears equally often.

## Config file
Config file sets the render quality, the image count per model, the seed and
the paths to the assets. The rest of the file holds ranges given as `[low,
high]`, and the renderer samples each value uniformly from its range for every
image. Ranges can be set for:
- the camera, such as elevation, roll, field of view and f-stop;
- the backdrop paint color and roughness;
- the floor texture rotation and color shift;
- the dust on the model;
- the point lights, such as position, intensity, size and color temperature;
- the HDRI strength and rotation.

The meaning of each field is in its `description` in `src/rendering/config.py`.

## CLI interface
Two subprograms are exposed - `single` renders one model file, `all` renders every `.blend` file in a directory:
```bash
uv run render single data/standardized_models/4.2.0/4504.blend -c apps/rendering/config.toml -o dataset/train
uv run render all data/standardized_models/4.2.0 -c apps/rendering/config.toml -o dataset/train
```

| Option | Meaning |
|---|---|
| `-c`, `--config` | Path to the `.toml` config. |
| `-o`, `--output-dir` | Directory for the dataset, created if missing. |
| `-ow`, `--overwrite` | Renders all images of a model again, even those already rendered. Also needed when the output directory holds images rendered with a different config. |
| `-ll`, `--log-level` | Logging level. |

Without `--overwrite`, the renderer skips images already listed in `samples.jsonl`, so a stopped run continues
where it ended.
