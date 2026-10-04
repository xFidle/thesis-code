from __future__ import annotations

from dataclasses import dataclass

from scraping.models import SetsCatalog


@dataclass(frozen=True)
class ScrapeMetadata:
    """
    Counters describing how much of a source was rejected while scraping, used for run reporting only.
    Addable so per-page or per-source runs can be folded into one total.
    """

    seen: int
    kept: int
    skipped: int

    @staticmethod
    def default() -> ScrapeMetadata:
        return ScrapeMetadata(seen=0, kept=0, skipped=0)

    @property
    def skip_rate(self) -> float:
        return self.skipped / self.seen if self.seen else 0.0

    def __add__(self, other: ScrapeMetadata) -> ScrapeMetadata:
        return ScrapeMetadata(
            seen=self.seen + other.seen,
            kept=self.kept + other.kept,
            skipped=self.skipped + other.skipped,
        )


@dataclass(frozen=True)
class ScrapeResult:
    """
    What a source returns from a scrape: the catalog itself plus the counters that explain how it was reached.
    Addable, so a source split over several pages reports as a single run.
    """

    catalog: SetsCatalog
    metadata: ScrapeMetadata

    @staticmethod
    def default() -> ScrapeResult:
        return ScrapeResult(catalog=SetsCatalog.default(), metadata=ScrapeMetadata.default())

    @property
    def summary(self) -> str:
        duplicates = self.catalog.total_count - self.catalog.unique_count
        fields = {
            "seen": self.metadata.seen,
            "kept": self.metadata.kept,
            "skipped": self.metadata.skipped,
            "duplicates": duplicates,
            "unique": self.catalog.unique_count,
            "skip_rate": f"{self.metadata.skip_rate:.1%}",
        }
        return " ".join(f"{key}={value}" for key, value in fields.items())

    def __add__(self, other: ScrapeResult) -> ScrapeResult:
        return ScrapeResult(
            catalog=self.catalog + other.catalog,
            metadata=self.metadata + other.metadata,
        )
