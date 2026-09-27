from scraper.download import downloaders  # noqa: F401
from scraper.download.downloader import Downloader, get_downloader_by_name

__all__ = [
    "Downloader",
    "get_downloader_by_name",
]
