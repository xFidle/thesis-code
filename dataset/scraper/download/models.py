import logging
import time
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class DownloadMetadata:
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
    def unaccounted(self) -> int:
        """Sets that neither finished nor were skipped, i.e. workers died holding them."""
        return self.total - self.attempted - self.not_attempted

    @property
    def success_percent(self) -> float:
        return self.successes / self.attempted * 100 if self.attempted else 0.0

    @property
    def summary(self) -> str:
        fields = {
            "total": self.total,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": f"{self.success_percent:.2f}%",
        }
        if self.not_attempted:
            fields["not_attempted"] = self.not_attempted
        if self.unaccounted:
            fields["unaccounted"] = self.unaccounted
        if self.failure_kinds:
            fields["failure_kinds"] = " ".join(f"{kind}:{count}" for kind, count in self.failure_kinds.most_common())

        return " ".join(f"{key}={value}" for key, value in fields.items())


@dataclass
class ProgressInfo:
    total: int
    successes: int = 0
    not_attempted: int = 0
    failure_kinds: Counter[str] = field(default_factory=Counter)

    def to_metadata(self) -> DownloadMetadata:
        return DownloadMetadata(self.total, self.successes, self.failure_kinds, self.not_attempted)


@dataclass
class ProgressTracker:
    """
    Owns the per-set counters and decides when progress is worth a log line.
    Pacing is time-based, so concurrent workers cannot flood or skip the output.
    """

    info: ProgressInfo
    logger: logging.LoggerAdapter[logging.Logger]
    every_seconds: float = 15.0
    _started: float = field(default_factory=time.monotonic, init=False)
    _last_log: float = field(default_factory=time.monotonic, init=False)

    def succeeded(self, set_id: str) -> None:
        self.info.successes += 1
        self.logger.debug(f"Downloaded set {set_id!r}")
        self._log_progress()

    def failed(self, set_id: str, kind: str, reason: str) -> None:
        self.info.failure_kinds[kind] += 1
        self.logger.warning(f"Failed to download set {set_id!r}: {kind}: {reason}")
        self._log_progress()

    def not_attempted(self, count: int) -> None:
        self.info.not_attempted += count

    def _log_progress(self) -> None:
        now = time.monotonic()
        if now - self._last_log < self.every_seconds:
            return
        self._last_log = now

        done = self.info.successes + sum(self.info.failure_kinds.values())
        elapsed = now - self._started
        rate = done / elapsed if elapsed else 0.0
        eta = (self.info.total - done) / rate if rate else float("inf")
        self.logger.info(
            f"{done}/{self.info.total} done, {self.info.successes} ok, "
            f"{done - self.info.successes} failed, {rate * 60:.0f}/min, eta {eta / 60:.0f}m"
        )
