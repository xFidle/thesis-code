from __future__ import annotations

import re
from enum import Enum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class EbayAPIAuthResponse(BaseModel):
    access_token: str
    expires_in: int
    model_config = ConfigDict(extra="allow")


class EbayImage(BaseModel):
    _SIZE_SUFFIX: ClassVar[re.Pattern[str]] = re.compile(r"/s-l\d+(\.\w+)(?=$|\?)")

    class ImageSize(Enum):
        THUMBNAIL = 140
        FULL = 1600

    image_url: HttpUrl = Field(alias="imageUrl")

    @property
    def thumbnail(self) -> HttpUrl:
        return self._resize(EbayImage.ImageSize.THUMBNAIL)

    @property
    def full(self) -> HttpUrl:
        return self._resize(EbayImage.ImageSize.FULL)

    def _resize(self, size: ImageSize) -> HttpUrl:
        resized, count = self._SIZE_SUFFIX.subn(lambda match: f"/s-l{size.value}{match[1]}", str(self.image_url))
        if count == 0:
            return self.image_url
        return HttpUrl(resized)


class EbayItemSummary(BaseModel):
    item_id: str = Field(alias="itemId")
    image: EbayImage = Field(alias="image")
    additional_images: list[EbayImage] = Field(default_factory=list, alias="additionalImages")
    model_config = ConfigDict(extra="allow")

    @property
    def item_web_url(self) -> HttpUrl:
        id_parts = self.item_id.split("|")
        return HttpUrl(f"https://www.ebay.com/itm/{id_parts[1]}")


class EbaySearchResponse(BaseModel):
    item_summaries: list[EbayItemSummary] = Field(default_factory=list, alias="itemSummaries")
    next: HttpUrl | None = Field(default=None, alias="next")
