# Collector
Collector is a web app for gathering real training photos of LEGO Star Wars sets from eBay listings and YouTube
reviews. It uses pHash to drop near-duplicate images and CLIP to drop photos that do not show an assembled set.
A person still makes the final call on every photo that passes, and only accepted photos end up in the dataset.

## Pipeline
```mermaid
flowchart LR
    fetch["fetch"] --> url["url check"]
    url --> phash["phash check"]
    phash --> clip["clip check"]
    clip --> human["human in the loop"]
    human --> download["download"]
    url -.->|already seen url| skipped["skipped"]
    phash -.->|near duplicate| discarded["discarded"]
    clip -.->|not an assembled set| discarded
```

1. `fetch` - one click on a fetcher asks a single source for more photos of the
   current set. eBay searches the US, GB and DE marketplaces. YouTube downloads
   review videos and samples sharp frames from them.
2. `url` - photos whose URL is already stored for the set are skipped
3. `phash` - a photo within a Hamming distance of 12 from any stored photo's
   perceptual hash is discarded.
4. `clip` - zero-shot CLIP (`ViT-B-32`) scores each photo against the prompts
   in `config.toml`. A photo is discarded when set is not classified as
   assembled set within probability greater than configured threshold.
5. `human` - you accept a photo and pick the submodel it shows or reject it.
   The Rebrickable reference image of the set is shown for comparison. If photo
   contains many submodels and you believe it would be valuable for later `YOLO`
   training it can be labeled as well.
6. `download` -  downloads `dataset.zip` with accepted photos in one directory
   per set, or per `<set>_<submodel>` for sets with more than one submodel.
   Eventually can return `yolo.zip` with the photos marked `YOLO`.

## Requirements
1. Install Docker with Compose and uv. The compose file passes an AMD GPU
   (`/dev/kfd`, `/dev/dri`) to the app container, so adjust `devices` in
   `docker-compose.yaml` for other hardware (e.g. NVIDIA GPUs).
2. Create `.env` and fill in the [_eBay_](https://developer.ebay.com/develop),
   [_Rebrickable_](https://rebrickable.com/api/) and _Postgres_ credentials. 
   ```bash
   cp .env.example .env 
   ```
3. Export your YouTube cookies in Netscape format to `cookiefile`:
   ```bash
   uv run yt-dlp --cookies-from-browser chrome --cookies cookiefile
   ```
4. List the sets to collect in `sets.toml`, each mapped to its number of submodels.
5. Build and start the database and the app:
   ```bash
   docker compose up --build
   ```
6. Open http://localhost:8000.
7. After some annotating done it is worth performing snapshot of database to
   prevent unfortunate data losses:
   ```bash
   export POSTGRES_USER="<postgres-user>"
   export POSTGRES_DB="<postgres-db>"
   docker compose exec -T db pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc > collector_snapshot.dump
   ```

## Preview
<img width="2560" height="1291" alt="image" src="https://github.com/user-attachments/assets/b88fbf03-84b8-41fd-8c95-9c26e65f8ba7" />
<img width="2560" height="1291" alt="image" src="https://github.com/user-attachments/assets/b01b1838-7e0a-4ef0-8f23-77cd9b111cc3" />

