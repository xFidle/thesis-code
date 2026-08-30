# scraper

Builds the raw half of the dataset. It finds which LEGO Star Wars sets exist as digital models,
measures how much of a reference set index each source covers, and downloads the model files.

There are three stages, each a console script declared in `pyproject.toml`. Each one reads the
previous stage's JSON from disk, so any stage can be rerun on its own.

## Pipeline

```
lists     ->  <output>/<source>.json               catalog of sets per source
compare   ->  <output>/<candidate>_vs_<ref>.json   coverage of a source against the reference
download  ->  <output>/<set_id>.<ext>              one model file per set
```

## Sources

| Source | Site | Lists | Downloads | Formats | Additional info |
| --- | --- | --- | --- | --- | --- |
| `STONE_WARS` | stonewars.com | yes | no | - | Lists every released set and carries no model URLs. It is the reference the others are measured against (`--reference` default of `compare` and `download`). |
| `EUROBRICKS_LDR` | eurobricks.com key topic | yes | yes | `.ldr` `.mpd` `.l3b` | Plain async HTTP, no auth. |
| `EUROBRICKS_LDD` | eurobricks.com key topic | yes | yes | `.lxf` `.lxfml` | Plain async HTTP, no auth. |
| `MECABRICKS` | mecabricks.com library | yes | yes | `.zmbx` | Exports run through a logged-in headless browser, so it needs one or more numbered `.env` mecabricks accounts (see `.env.example`). One worker per account; an account whose daily export allowance runs out retires, and the sets left in its queue are reported as `not_attempted`. |
| `SEYMOURIA_LDR` | seymouria.pl | yes | no | - | Listing only: adds no meaningful coverage over `STONE_WARS`, so no downloader was written. |
| `SEYMOURIA_LDD` | seymouria.pl | yes | no | - | Listing only: adds no meaningful coverage over `STONE_WARS`, so no downloader was written. |

## Usage

Every command takes `--log-level` (`DEBUG`, `INFO`, `WARNING` or `ERROR`, default `INFO`) and exits
`1` when any source failed, `0` otherwise. Source names are case-insensitive on the command line.

### `lists`

Scrapes the listings and writes one catalog per source.

```bash
uv run lists --sources ALL --output data/lists
uv run lists --sources STONE_WARS MECABRICKS --output data/lists
```

| Argument | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--sources` | no | `ALL` | Sources to scrape, one or more names, or `ALL` for every source. |
| `--output` | yes | - | Directory for the `<source>.json` catalogs, created if missing. |

Sources are scraped one after another over a shared HTTP session with a spoofed user agent. A
source that fails does not stop the others. A catalog holds `total_count`, `unique_count` and the
sets themselves, each with an `id`, a `name`, a `source`, and a `url` where the source publishes a
model link.

Scraping runs on HTML selectors, which break when a site is redesigned. A source that yields no
sets at all is an error, and one that skips more than 25% of the rows it saw logs a warning about
stale selectors. Markup that no longer matches raises an `HTMLError`, and the source is reported
as failed instead of saving an empty catalog.

### `compare`

Measures how much of the reference index a candidate source covers. Sets are matched by id alone,
so a differing title or URL never splits a match.

```bash
uv run compare --mode INDIVIDUAL --candidates ALL --lists data/lists --output data/comparison
uv run compare --mode COMBINED --candidates EUROBRICKS_LDR MECABRICKS \
  --lists data/lists --output data/comparison
```

| Argument | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--mode` | yes | - | `INDIVIDUAL` compares one candidate at a time, `COMBINED` merges all candidates into a single list first. |
| `--reference` | no | `STONE_WARS` | Source the candidates are measured against. |
| `--candidates` | no | `ALL` | Sources to check, one or more names, or `ALL`. |
| `--lists` | yes | - | Existing directory holding the `<source>.json` catalogs from `lists`. |
| `--output` | yes | - | Directory for the `<candidate>_vs_<reference>.json` reports, created if missing. |

Each report holds three buckets: `common`, `missing` (in the reference only) and `extra` (in the
candidate only). Every bucket has a `count`, a `percent` and the sorted set ids. A percent is
relative to the catalog that defines its bucket, so percents are not comparable across buckets.
When an input catalog is absent, the error names the `lists` command that would produce it.

### `download`

Fetches, for every downloader in turn, the sets it shares with the reference.

```bash
uv run download --downloaders EUROBRICKS_LDR MECABRICKS --lists data/lists --dry-run
uv run download --downloaders EUROBRICKS_LDR MECABRICKS --lists data/lists --output data/models
```

| Argument | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--downloaders` | no | `EUROBRICKS_LDR` | Sources to download from, most preferred first. |
| `--reference` | no | `STONE_WARS` | Source whose sets decide what is worth downloading. |
| `--lists` | yes | - | Existing directory holding the `<source>.json` catalogs from `lists`. |
| `--dry-run` | one of the two | - | Resolve what would be fetched and log it, write nothing. |
| `--output` | one of the two | - | Directory for the downloaded models, one file per set, created if missing. |

Downloaders run in the order they are given. Each one is asked only for the sets that are in the
reference, listed by that source, and missing from the output directory. Later sources fill what
earlier ones missed, and rerunning the command resumes instead of refetching. A dry run walks the
same cascade in memory and never touches the output directory.

Per-set failures are counted by kind and logged while the batch runs, together with a rate and an
ETA. A `DownloadError` means the whole source is unusable, so that downloader is aborted and the
run moves on to the next one. Each batch ends with a summary of `total`, `successes`, `failures`,
`not_attempted` and the success rate.
