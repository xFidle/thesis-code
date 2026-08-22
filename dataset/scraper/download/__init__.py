from scraper.download.downloader import Downloader, get_downloader_by_name

from scraper.download import downloaders  # noqa: F401  isort:skip

__all__ = [
    "Downloader",
    "get_downloader_by_name",
]
