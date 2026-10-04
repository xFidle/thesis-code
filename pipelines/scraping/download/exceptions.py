from aiohttp import ClientResponse


class DownloadError(Exception):
    """
    Raised when a downloader cannot continue at all, as opposed to a single set failing.
    The download stage catches it per source, gives up on that downloader and moves to the next one.
    """


class InvalidContentTypeError(DownloadError):
    def __init__(self, response: ClientResponse, expected: str) -> None:
        super().__init__(f"Expected Content-Type '{expected}', got '{response.content_type}' for {response.url}")
