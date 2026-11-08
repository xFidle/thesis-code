# Pipelines
Pipelines build the synthetic part of the dataset: rendered images of LEGO Star
Wars sets. They scrape LEGO fan sites or forums for sets that exist as digital
3D models, download those models, convert them to one standardized Blender
format and render training samples from them.

## Workflow
```mermaid
flowchart LR
    sites["Source sites"]
    catalogs["One catalog of sets per source"]
    reports["Coverage of the reference by each source"]
    raw["Raw models (.ldr, .mpd, .l3b, .lxf, .zmbx)"]
    scenes["Standardized .blend scenes"]
    images["Dataset images"]

    sites -->|lists| catalogs
    catalogs -->|compare| reports
    catalogs -->|download| raw
    raw -->|standardize| scenes
    scenes -->|render| images
    reports -.->|what is worth downloading| raw
```

1. `lists` - scrapes the set catalogs of **Eurobricks**, **Seymouria** and
   **Mecabricks**, plus the **Stone Wars** catalog of all Star Wars sets, into
   one JSON file per source.
2. `compare` - checks which **Stone Wars** sets each source covers.
   `individual` compares each source on its own, `combined` compares the merged
   list of all sources.
3. `download` - downloads a model for every **Stone Wars** set into provided
   output directory. Sources are tried in given order, and a set already
   downloaded is not fetched again.
4. `standardize` - loads `.ldr`, `.mpd`, `.l3b`, `.lxf` and `.zmbx` models,
   drops loose parts, centers each build, scales it to the same bounding box
   and saves it as a `.blend`.
5. `render` - renders the `.blend` files with BlenderProc using multiple
   randomized parameters (such as camera position, backgrounds, lightning,
   etc.) defined by config file. 

## The stage contract
Every stage uses the shared interface from the `common` package. It has three
runners, `run_stage`, `run_stage_async` and `run_stage_parallel`, which process
items of any type. A runner counts successes, failures and flagged items. It
logs each failure, moves on to the next item, and exits with code 1 if any item
failed.

A stage provides two files, `main.py` and `action.py`. `main.py` is the Typer
CLI. It parses the arguments, builds the list of items to process and binds the
config to the action. `action.py` holds the work done on one item. The action
returns `True` when the item succeeded but needs a second look, such as a human
review. When processing fails, the action raises an error. The runner catches
it if its type is in the list of exceptions the stage passes in.

## UV workspace management
The repository is a [uv](https://github.com/astral-sh/uv) workspace. `apps/` holds the stages and `packages/`
holds the shared code. Sync the environment for the stage you run:
```bash
uv sync --package render
uv run render --help 
```

Run the tests of one package:
```bash
uv run --package render pytest apps/rendering/tests
```
## Example output
The image below shows a sample of the output of all stages. The rendered images
are cleaner than real photos, so training needs strong augmentation, such as
noise, blur and JPEG compression, for the model to work on real data. The
pipeline does not augment the images because finding the augmentations that work best
takes many training runs, and augmenting here would mean rendering the whole
dataset again for each one.
<img width="1499" height="1320" alt="Figure_1" src="https://github.com/user-attachments/assets/c98c52e8-1b8d-4581-b7f8-8aa23eed0657" />
