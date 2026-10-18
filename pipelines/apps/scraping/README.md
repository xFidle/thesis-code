# scraping

Builds the raw half of the dataset. It finds which LEGO Star Wars sets exist as digital models, measures how
much of a reference set index each source covers, and downloads the model files.

There are three stages, `lists`, `compare` and `download`, each a console script declared in
`pyproject.toml`. Each one reads the previous stage's JSON from disk, so any stage can be rerun on its own.
All three follow the stage contract described in the root `README.md`, which also covers `--log-level`, exit
codes and the summary line.

## Sources

| Source | Site | Lists | Downloads | Formats | Notes |
| --- | --- | --- | --- | --- | --- |
| `STONE_WARS` | stonewars.com | yes | no | - | Lists every released set and carries no model URLs. It is the reference the others are measured against (default `--reference` of `compare` and `download`). |
| `EUROBRICKS_LDR` | eurobricks.com key topic | yes | yes | `.ldr` `.mpd` `.l3b` | Plain async HTTP, no login. |
| `EUROBRICKS_LDD` | eurobricks.com key topic | yes | yes | `.lxf` `.lxfml` | Plain async HTTP, no login. |
| `MECABRICKS` | mecabricks.com library | yes | yes | `.zmbx` | Exports go through a logged-in Firefox window driven by Playwright, so it needs one or more numbered Mecabricks accounts in `.env` (see `.env.example`). One worker per account. An account whose daily export allowance runs out is retired, and the sets left in its queue are reported as `not_attempted`. |
| `SEYMOURIA_LDR` | seymouria.pl | yes | no | - | Listing only. It adds no meaningful coverage over `STONE_WARS`, so no downloader was written. |
| `SEYMOURIA_LDD` | seymouria.pl | yes | no | - | Listing only, same as `SEYMOURIA_LDR`. |

## Usage

Sources are named as in the table above. `all` (lowercase) selects every source. `lists` and `compare` also
accept lowercase source names, `download` needs them in uppercase.

### `lists`

Scrapes the listings and writes one catalog per source.

```bash
uv run lists --sources all --output-dir data/lists
uv run lists -s STONE_WARS -s MECABRICKS -o data/lists
```

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--sources`, `-s` | yes | - | Source to scrape, or `all`. Repeat the option for more than one source. |
| `--output-dir`, `-o` | yes | - | Directory for the `<source>.json` catalogs, created if missing. |

Sources are scraped one after another over a shared HTTP session with a spoofed Chrome user agent. A source
that fails does not stop the others. A catalog holds `total_count`, `unique_count` and the sets themselves,
each with an `id`, a `name`, a `source`, and a `url` where the source publishes a model link.

Scraping runs on HTML selectors, which break when a site is redesigned. A row that does not match is skipped
and counted. A source that skips more than 25% of the rows it saw is flagged, with a warning about stale
selectors. When the page itself no longer matches (the table or topic is missing), the source raises an
`HTMLError` and is reported as failed.

### `compare`

Measures how much of the reference index a candidate source covers. Sets are matched by id alone, so a
differing title or URL never splits a match. The command has two subcommands:

* `compare individual` compares each candidate on its own.
* `compare combined` merges all candidates into a single catalog first.

```bash
uv run compare individual --candidates all --lists-dir data/lists --output-dir data/comparison
uv run compare combined -c EUROBRICKS_LDR -c MECABRICKS -l data/lists -o data/comparison
```

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--candidates`, `-c` | yes | - | Source to check, or `all`. Repeat the option for more than one. The reference is always left out. |
| `--lists-dir`, `-l` | yes | - | Existing directory holding the `<source>.json` catalogs from `lists`. |
| `--output-dir`, `-o` | yes | - | Directory for the `<candidate>_vs_<reference>.json` reports, created if missing. |
| `--reference`, `-r` | no | `STONE_WARS` | Source the candidates are measured against. |

Each report holds three buckets: `common`, `missing` (in the reference only) and `extra` (in the candidate
only). Every bucket has a `count`, a `percent` and the sorted set ids. A percent is relative to the catalog
that defines its bucket, so percents are not comparable across buckets. Report file names are lowercase, and a
combined report is named after all of its sources joined with `_`. When an input catalog is absent, the error
names the `lists` command that would produce it.

### `download`

Fetches, for every downloader in turn, the sets it shares with the reference.

```bash
uv run download -d EUROBRICKS_LDR -d MECABRICKS -l data/lists -o data/models --dry-run
uv run download -d EUROBRICKS_LDR -d MECABRICKS -l data/lists -o data/models
```

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--downloaders`, `-d` | yes | - | Source to download from, most preferred first. Repeat the option for more than one, or pass `all` for every source that has a downloader. |
| `--lists-dir`, `-l` | yes | - | Existing directory holding the `<source>.json` catalogs from `lists`. |
| `--output-dir`, `-o` | yes | - | Directory for the downloaded models, one file per set, created if missing. |
| `--reference`, `-r` | no | `STONE_WARS` | Source whose sets decide what is worth downloading. |
| `--dry-run`, `-dr` | no | off | Resolve what would be fetched and log it, write nothing. |

Downloaders run in the order they are given. Each one is asked only for the sets that are in the reference,
listed by that source, and missing from the output directory. Later sources fill what earlier ones missed, and
rerunning the command resumes instead of refetching. A dry run walks the same cascade in memory and never
touches the output directory.

Each downloader gets its own progress bar. Per-set failures are counted by kind and logged as warnings while
the batch runs. A `DownloadError` means the whole source is unusable, so that downloader is aborted and the run
moves on to the next one. Each batch ends with a summary of `total`, `successes`, `failures`, `not_attempted`,
the success rate and the failure count per kind.
