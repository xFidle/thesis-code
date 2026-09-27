from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class DownloadMetadata:
    """
    Immutable outcome of one downloader's batch, returned to the CLI for reporting.
    Failures are grouped by kind so a systematic breakage stands out from scattered per-set errors.
    """

    total: int
    successes: int
    failure_kinds: Counter[str] = field(default_factory=Counter)
    not_attempted: int = 0

    @property
    def failures(self) -> int:
        return sum(self.failure_kinds.values())

    @property
    def attempted(self) -> int:
        return self.successes + self.failures

    @property
    def success_percent(self) -> float:
        return self.successes / self.attempted * 100 if self.attempted else 0.0

    @property
    def summary(self) -> str:
        fields = {
            "total": self.total,
            "successes": self.successes,
            "failures": self.failures,
            "not_attempted": self.not_attempted,
            "success_rate": f"{self.success_percent:.2f}%",
        }
        if self.failure_kinds:
            fields["failure_kinds"] = " ".join(f"{kind}:{count}" for kind, count in self.failure_kinds.most_common())

        return " ".join(f"{key}={value}" for key, value in fields.items())


@dataclass
class ProgressTracker:
    """
    Owns the per-set counters of one batch and moves its progress bar as sets finish.
    Shared by every worker of a batch, so only the tracker should write to the counters.
    """

    total: int
    logger: logging.LoggerAdapter[logging.Logger]
    advance: Callable[[], None] = lambda: None
    successes: int = 0
    not_attempted: int = 0
    failure_kinds: Counter[str] = field(default_factory=Counter)

    def succeeded(self, set_id: str) -> None:
        self.successes += 1
        self.logger.debug(f"Downloaded set {set_id!r}")
        self.advance()

    def failed(self, set_id: str, kind: str, reason: str) -> None:
        self.failure_kinds[kind] += 1
        self.logger.warning(f"Failed to download set {set_id!r}: {kind}: {reason}")
        self.advance()

    def skipped(self, set_id: str, reason: str) -> None:
        self.not_attempted += 1
        self.logger.warning(f"Not attempted to download set {set_id!r}: {reason}")
        self.advance()

    def to_metadata(self) -> DownloadMetadata:
        return DownloadMetadata(self.total, self.successes, self.failure_kinds, self.not_attempted)
