import logging
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


@dataclass
class DownloadMetadata:
    successes: int
    failures: int
    failure_kinds: Counter[str] = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return self.successes + self.failures

    @property
    def success_percent(self) -> float:
        return self.successes / self.total * 100 if self.total else 0.0

    @property
    def summary(self) -> str:
        fields = {
            "total": self.total,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": f"{self.success_percent:.2f}%",
        }
        if self.failure_kinds:
            fields["failure_kinds"] = ",".join(f"{kind}:{count}" for kind, count in self.failure_kinds.most_common())
        return " ".join(f"{key}={value}" for key, value in fields.items())


@dataclass
class ProgressInfo:
    completed: int = 0
    total: int = 0
    failure_kinds: Counter[str] = field(default_factory=Counter)

    def to_metadata(self) -> DownloadMetadata:
        failures = sum(self.failure_kinds.values())
        successes = self.total - failures
        return DownloadMetadata(successes, failures, self.failure_kinds)


@dataclass
class ProgressTracker:
    logger: logging.LoggerAdapter[logging.Logger]
    progress_every: int = 10
    info: ProgressInfo = field(default_factory=ProgressInfo)

    @asynccontextmanager
    async def track(self) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            self.info.completed += 1
            if self.info.completed % self.progress_every == 0 or self.info.completed == self.info.total:
                failures = sum(self.info.failure_kinds.values())
                self.logger.info(f"Examined {self.info.completed}/{self.info.total} sets so far ({failures} failures)")
