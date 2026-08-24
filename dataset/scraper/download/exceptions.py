class DownloadError(Exception):
    """
    Raised when a downloader cannot continue at all, as opposed to a single set failing.
    The download stage catches it per source, gives up on that downloader and moves to the next one.
    """
