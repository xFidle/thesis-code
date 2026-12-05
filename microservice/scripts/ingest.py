"""Embed every image of a dataset directory (`<dir>/<label>/**/*.{jpg,jpeg,png}`) into the gallery table.

Usage: uv run scripts/ingest.py ../machine-learning/dataset/real --source primary
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from microservice.database import ImageEmbedding, Source, init_db
from microservice.prediction import EmbeddingModel, TransformationConfig
from microservice.settings import Settings


@dataclass(frozen=True)
class DatasetImage:
    label: str
    path: Path
    key: str


def scan(root: Path) -> list[DatasetImage]:
    return [
        DatasetImage(label=label_dir.name, path=path, key=f"dataset/{root.name}/{path.relative_to(root).as_posix()}")
        for label_dir in sorted(d for d in root.iterdir() if d.is_dir())
        for path in sorted(label_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]


async def ingest(root: Path, source: Source, batch_size: int) -> None:
    settings = Settings()  # pyright: ignore[reportCallIssue]
    engine = create_async_engine(settings.postgres_url)
    await init_db(engine)
    model = EmbeddingModel.load(settings.onnx_model_uri, TransformationConfig())
    async with AsyncSession(engine) as session:
        existing = set(await session.scalars(select(ImageEmbedding.uri)))
        todo = [img for img in scan(root) if img.key not in existing]
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            embeddings = model.embed([img.path.read_bytes() for img in batch])
            session.add_all(
                ImageEmbedding(label=img.label, source=source, uri=img.key, embedding=emb)
                for img, emb in zip(batch, embeddings, strict=True)
            )
            await session.commit()
            print(f"{min(i + batch_size, len(todo))}/{len(todo)}", flush=True)
    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Source, choices=[Source.REAL, Source.RENDER], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    asyncio.run(ingest(args.root.resolve(), args.source, args.batch_size))


if __name__ == "__main__":
    main()
