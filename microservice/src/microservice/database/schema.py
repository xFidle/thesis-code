from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

import numpy as np
import numpy.typing as npt
from pgvector.sqlalchemy import Vector  # pyright: ignore[reportMissingTypeStubs]
from sqlalchemy import DateTime, Enum, ForeignKey, String, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class ImageSource(StrEnum):
    REAL = "REAL"
    RENDER = "RENDER"
    UPLOADED = "UPLOADED"


class ImageType(StrEnum):
    GALLERY = "GALLERY"
    CALIBRATION = "CALIBRATION"


class Base(DeclarativeBase):
    pass


class Installation(Base):
    __tablename__ = "installations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    installation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Installation.id, ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ImageEmbedding(Base):
    __tablename__ = "images"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    installation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(Installation.id), index=True)
    label: Mapped[str | None]
    source: Mapped[ImageSource] = mapped_column(Enum(ImageSource))
    type: Mapped[ImageType] = mapped_column(Enum(ImageType))
    uri: Mapped[str | None] = mapped_column(unique=True)
    calibration_score: Mapped[float | None]
    calibration_similarity: Mapped[float | None]
    embedding: Mapped[npt.NDArray[np.float32]] = mapped_column(Vector(512))
