import io
from unittest.mock import MagicMock

import pytest
from PIL import Image
from pydantic import HttpUrl

from collector.clip import ClipModel, ClipPrediction, Label
from collector.contract import CandidatePhoto, DiscardedReason, Source, dedup
from collector.phash import PHash
from tests._helpers import image

SET_ID = "1234"


# =======
# helpers
# =======
def candidate(id: int = 1, img_seed: int = 67, fetch_id: str = "f1") -> CandidatePhoto:
    return CandidatePhoto(
        set_id=SET_ID,
        fetch_id=fetch_id,
        image=Image.open(io.BytesIO(image(seed=img_seed))),
        fetcher=Source.EBAY,
        source_url=HttpUrl("https://www.example.com/listing"),
        photo_url=HttpUrl(f"https://www.example.com/{id}.png"),
    )


@pytest.fixture
def clip() -> MagicMock:
    mock = MagicMock(spec=ClipModel)
    mock.forward.return_value = ClipPrediction(
        label=Label.ASSEMBLED_SET,
        probas={Label.ASSEMBLED_SET: 0.99, Label.BOX: 0.01},
        embedding=[0.0] * 512,
        is_assembled_set=True,
    )
    return mock


# =======
# `dedup`
# =======
async def test_dedup_accepts_unique_candidates(clip: MagicMock) -> None:
    candidates = [
        candidate(id=1, img_seed=67),
        candidate(id=2, img_seed=420),
    ]
    results, discarded = await dedup(candidates, already_fetched=[], clip=clip)
    assert [p.photo_url for p in results] == [c.photo_url for c in candidates]
    assert all(p.clip_label == Label.ASSEMBLED_SET for p in results)
    assert discarded == []


async def test_dedup_skips_candidate_with_known_url(clip: MagicMock) -> None:
    already_fetched = [
        candidate(id=1, img_seed=67).to_photo(phash=PHash(0), clip_label=Label.ASSEMBLED_SET, clip_embedding=[])
    ]
    results, discarded = await dedup([candidate(id=1, img_seed=420)], already_fetched, clip=clip)
    assert results == []
    assert discarded == []


async def test_dedup_discards_duplicates_within_batch(clip: MagicMock) -> None:
    first = candidate(id=1, img_seed=67)
    copy = candidate(id=1, img_seed=420)
    results, discarded = await dedup([first, copy], already_fetched=[], clip=clip)
    assert [p.photo_url for p in results] == [first.photo_url]
    assert discarded == []


async def test_dedup_discards_near_duplicate_image(clip: MagicMock) -> None:
    first = candidate(id=1, img_seed=67)
    same_image = candidate(id=2, img_seed=67)
    results, discarded = await dedup([first, same_image], already_fetched=[], clip=clip)
    assert [p.photo_url for p in results] == [first.photo_url]
    assert [(p.photo_url, p.discarded, p.discarded_reason) for p in discarded] == [
        (same_image.photo_url, True, DiscardedReason.PHASH)
    ]


async def test_dedup_discards_when_clip_is_not_confident_about_assembled_set(clip: MagicMock) -> None:
    clip.forward.return_value = ClipPrediction(
        label=Label.BOX,
        probas={Label.ASSEMBLED_SET: 0.3, Label.BOX: 0.7},
        embedding=[0.0] * 512,
        is_assembled_set=False,
    )
    results, discarded = await dedup([candidate(id=1)], already_fetched=[], clip=clip)
    assert results == []
    assert [(p.discarded, p.discarded_reason, p.clip_label) for p in discarded] == [
        (True, DiscardedReason.CLIP, Label.BOX)
    ]
