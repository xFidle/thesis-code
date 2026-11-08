# Scraping
Scraping finds which LEGO Star Wars sets exist as digital 3D models and downloads them. It has three programs.
`lists` scrapes the set catalogs of fan sites into JSON files. `compare` checks how many sets of the reference
catalog, Stone Wars, each site covers. `download` fetches a model for every reference set that a site has.

## Requirements
1. Mecabricks allows only a few downloads per day for each account. Create one or more accounts on
   [Mecabricks](https://www.mecabricks.com) and put their credentials in `.env`, numbered from 1:
   ```bash
   cp .env.example .env
   ```
   ```bash
   MECABRICKS_USERNAME_1=<your-username>
   MECABRICKS_PASSWORD_1=<your-password>
   MECABRICKS_USERNAME_2=<your-username>
   MECABRICKS_PASSWORD_2=<your-password>
   ```
   The downloader uses all accounts at once. When one account reaches its limit, the other accounts take
   over its remaining sets.
2. The Mecabricks downloader drives Firefox through Playwright. Install the browser:
   ```bash
   uv run playwright install firefox
   ```

## Sources
| Source | Site | Lists | Downloads | Formats |
|---|---|---|---|---|
| `STONE_WARS` | [Stone Wars](https://stonewars.com/star-wars/all-sets/) | yes | no | - |
| `EUROBRICKS_LDR` | [Eurobricks LDraw topic](https://www.eurobricks.com/forum/forums/topic/48285-key-topic-official-lego-sets-made-in-ldraw/) | yes | yes | `.ldr`, `.mpd`, `.l3b` |
| `EUROBRICKS_LDD` | [Eurobricks LDD topic](https://www.eurobricks.com/forum/forums/topic/41226-key-topic-official-lego-sets-made-in-ldd/) | yes | yes | `.lxf`, `.lxfml` |
| `SEYMOURIA_LDR` | [Seymouria LDraw](https://seymouria.pl/Download/official-lego-sets-ldr.php) | yes | no | - |
| `SEYMOURIA_LDD` | [Seymouria LDD](https://seymouria.pl/Download/official-lego-sets-lxf.php) | yes | no | - |
| `MECABRICKS` | [Mecabricks](https://www.mecabricks.com/en/library/sets/star-wars) | yes | yes | `.zmbx` |

Stone Wars is the reference catalog. It lists every LEGO Star Wars set, but it has no models.

## CLI interface
Options that take sources accept the names from the table above in any case, or `all`. Repeat the option to
pass more than one source.

### Lists
`lists` scrapes the given sources and saves one `<source>.json` catalog per source:
```bash
uv run lists -s all -o data/lists
```

| Option | Meaning |
|---|---|
| `-s`, `--sources` | Sources to scrape. |
| `-o`, `--output-dir` | Directory for the catalogs. |
| `-ll`, `--log-level` | Logging level. |

### Compare
`compare` saves a `<candidates>_vs_<reference>.json` report with the sets that are common to both catalogs,
missing from the candidate and extra in the candidate. `individual` writes one report per candidate, `combined`
writes one report for all candidates merged:
```bash
uv run compare individual -c all -l data/lists -o data/comparison
uv run compare combined -c eurobricks_ldr -c mecabricks -l data/lists -o data/comparison
```

| Option | Meaning |
|---|---|
| `-c`, `--candidates` | Sources compared against the reference. |
| `-l`, `--lists-dir` | Directory with the catalogs from `lists`. |
| `-o`, `--output-dir` | Directory for the reports. |
| `-r`, `--reference` | Source the candidates are compared against. Defaults to `STONE_WARS`. |
| `-ll`, `--log-level` | Logging level. |

### Download
`download` fetches a model for every set in the reference catalog. It tries the downloaders in the given order
and skips sets that already have a file in the output directory:
```bash
uv run download -d eurobricks_ldr -d mecabricks -d eurobricks_ldd -l data/lists -o data/raw_models
```

| Option | Meaning |
|---|---|
| `-d`, `--downloaders` | Sources to download from, the most preferred first. |
| `-l`, `--lists-dir` | Directory with the catalogs from `lists`. |
| `-o`, `--output-dir` | Directory for the models. |
| `-r`, `--reference` | Source whose sets get downloaded. Defaults to `STONE_WARS`. |
| `-dr`, `--dry-run` | Logs which sets each downloader would fetch, and downloads nothing. |
| `-ll`, `--log-level` | Logging level. |
