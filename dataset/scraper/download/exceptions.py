from scraper.models import SourceName


class DownloadError(Exception):
    pass


class LimitExhausted(DownloadError):
    def __init__(self, name: SourceName, message: str) -> None:
        super().__init__(f"Download limit on {name} has been exhausted: {message}")
