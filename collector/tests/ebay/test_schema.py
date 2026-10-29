import pytest
from pydantic import HttpUrl

from collector.ebay.schema import EbayImage, EbayItemSummary


# ===================
# `EbayImage._resize`
# ===================
@pytest.mark.parametrize(
    ("url", "size", "expected"),
    [
        (
            "https://i.ebayimg.com/images/g/abc/s-l500.jpg",
            EbayImage.ImageSize.FULL,
            "https://i.ebayimg.com/images/g/abc/s-l1600.jpg",
        ),
        (
            "https://i.ebayimg.com/images/g/abc/s-l500.jpg",
            EbayImage.ImageSize.THUMBNAIL,
            "https://i.ebayimg.com/images/g/abc/s-l140.jpg",
        ),
        (
            "https://i.ebayimg.com/images/g/abc/photo.jpg",
            EbayImage.ImageSize.FULL,
            "https://i.ebayimg.com/images/g/abc/photo.jpg",
        ),
    ],
    ids=["full", "thumbnail", "no_suffix"],
)
def test_resize_replaces_size_suffix(url: str, size: EbayImage.ImageSize, expected: str) -> None:
    image = EbayImage.model_validate({"imageUrl": url})
    assert image._resize(size) == HttpUrl(expected)


# ==============================
# `EbayItemSummary.item_web_url`
# ==============================
@pytest.mark.parametrize(
    ("item_id", "expected"),
    [
        ("v1|123456789|0", "https://www.ebay.com/itm/123456789"),
        ("v1|123456789|987654321", "https://www.ebay.com/itm/123456789"),
    ],
    ids=["single", "variation"],
)
def test_item_web_url_uses_legacy_id(item_id: str, expected: str) -> None:
    summary = EbayItemSummary.model_validate(
        {"itemId": item_id, "image": {"imageUrl": "https://i.ebayimg.com/images/g/abc/s-l500.jpg"}}
    )
    assert summary.item_web_url == HttpUrl(expected)
