"""Embed every image of a dataset directory (`<dir>/<label>/**/*.{jpg,jpeg,png}`) into the gallery table.

Usage: uv run scripts/ingest.py ../machine-learning/dataset/real --source primary
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from microservice.database import ImageEmbedding, ImageSource, init_db
from microservice.database.schema import ImageType
from microservice.prediction import EmbeddingModel, TransformationConfig
from microservice.settings import Settings
from microservice.storage import Storage, storage_from_settings


@dataclass(frozen=True)
class DatasetImage:
    label: str
    path: Path
    key: str


def scan(root: Path, image_type: ImageType) -> list[DatasetImage]:
    return [
        DatasetImage(
            label=label_dir.name, path=path, key=f"{image_type.lower()}/{root.name}/{path.relative_to(root).as_posix()}"
        )
        for label_dir in sorted(d for d in root.iterdir() if d.is_dir())
        for path in sorted(label_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]


async def ingest(
    session: AsyncSession,
    storage: Storage,
    model: EmbeddingModel,
    root: Path,
    source_type: ImageSource,
    image_type: ImageType,
    batch_size: int,
) -> list[ImageEmbedding]:
    inserted: list[ImageEmbedding] = []
    existing = set(await session.scalars(select(ImageEmbedding.uri)))
    todo = [img for img in scan(root, image_type) if img.key not in existing]
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        embeddings = model.embed([img.path.read_bytes() for img in batch])
        entries = [
            ImageEmbedding(
                installation_id=None, label=img.label, source=source_type, type=image_type, uri=img.key, embedding=emb
            )
            for img, emb in zip(batch, embeddings, strict=True)
        ]

        for dataset_image in batch:
            await storage.put(Path(dataset_image.key), dataset_image.path.read_bytes())

        session.add_all(entries)
        await session.commit()

        inserted.extend(entries)
        print(f"{min(i + batch_size, len(todo))}/{len(todo)}", flush=True)

        await session.commit()
    return inserted


async def calibrate(session: AsyncSession, inserted: list[ImageEmbedding]) -> None:
    gallery_images = (
        await session.scalars(
            select(ImageEmbedding).where(ImageEmbedding.type == ImageType.GALLERY, ImageEmbedding.label.is_not(None))
        )
    ).all()

    gallery_labels = np.array([item.label for item in gallery_images])
    calibration_labels = np.array([item.label for item in inserted])

    gallery_embeddings = np.array([item.embedding for item in gallery_images])
    calibration_embeddings = np.array([item.embedding for item in inserted])
    sim = calibration_embeddings @ gallery_embeddings.T

    for i, label in enumerate(calibration_labels):
        mask = gallery_labels == label
        true_distance = 1 - sim[i, mask].max()
        nearest_distance = max(1 - sim[i].max(), 1e-6)
        inserted[i].calibration_score = float(true_distance / nearest_distance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=ImageSource, choices=[ImageSource.REAL, ImageSource.RENDER], required=True)
    parser.add_argument("--type", type=ImageType, choices=[ImageType.GALLERY, ImageType.CALIBRATION], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    async def go() -> None:
        settings = Settings()
        model = EmbeddingModel.load(settings.model.uri, TransformationConfig())
        storage = storage_from_settings(settings.storage)

        engine = create_async_engine(settings.database.url)
        await init_db(engine)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            entries = await ingest(session, storage, model, args.root.resolve(), args.source, args.type, args.batch_size)
            if args.type == ImageType.CALIBRATION:
                await calibrate(session, entries)
            await session.commit()
        await engine.dispose()

    asyncio.run(go())


# czwartek -> must be done!
# TODO: tutaj zfinishować (ingest dorzuca image do fileservera, mozemy wybrać submodel + na podstawie img z backendu)
# pogrubić headery
# dodać tflite

if __name__ == "__main__":
    main()
