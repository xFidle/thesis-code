import sys
import uuid
from typing import Protocol

import pytest
from pydantic import HttpUrl

from collector.contract import CandidatePhoto, Source, dedup
from collector.phash import PHash

SET_ID = "1234"
DIFFERENT_PHASHSES = (PHash(-sys.maxsize), PHash(sys.maxsize))


# ========
# fixtures
# ========
class CandidatePhotoFactory(Protocol):
    def __call__(self, id: int = ..., phash: PHash = ...) -> CandidatePhoto: ...


@pytest.fixture
def candidate() -> CandidatePhotoFactory:
    default_fetch_id = str(uuid.uuid4())
    default_phash = PHash(0)

    def _make(id: int = 1, phash: PHash = default_phash) -> CandidatePhoto:
        return CandidatePhoto(
            set_id=SET_ID,
            fetch_id=default_fetch_id,
            phash=phash,
            source=Source.EBAY,
            source_url=HttpUrl("https://www.example.com/listing"),
            photo_url=HttpUrl(f"https://www.example.com/{id}.png"),
        )

    return _make


# =======
# `dedup`
# =======
async def test_dedup_accepts_unique_candidates(candidate: CandidatePhotoFactory) -> None:
    ph1, ph2 = DIFFERENT_PHASHSES
    candidates = [
        candidate(id=1, phash=ph1),
        candidate(id=2, phash=ph2),
    ]
    results, discarded = await dedup(candidates, already_fetched=[])
    assert [p.photo_url for p in results] == [c.photo_url for c in candidates]
    assert discarded == []


async def test_dedup_skips_candidate_with_known_url(candidate: CandidatePhotoFactory) -> None:
    ph1, ph2 = DIFFERENT_PHASHSES
    already_fetched = [candidate(id=1, phash=ph1).to_photo()]
    results, discarded = await dedup([candidate(id=1, phash=ph2)], already_fetched)
    assert results == []
    assert discarded == []


async def test_dedup_discards_duplicates_within_batch(candidate: CandidatePhotoFactory) -> None:
    ph1, ph2 = DIFFERENT_PHASHSES
    first = candidate(id=1, phash=ph1)
    copy = candidate(id=1, phash=ph2)
    results, discarded = await dedup([first, copy], already_fetched=[])
    assert [p.photo_url for p in results] == [first.photo_url]
    assert discarded == []
