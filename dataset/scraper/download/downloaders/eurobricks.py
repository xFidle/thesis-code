from scraper.download.downloader import Downloader


class EurobricksBlueprint(Downloader, register=False):
    pass


class EurobricksLDRDownloader(EurobricksBlueprint, register=False):
    pass


class EurobricksLDDDownloader(EurobricksBlueprint, register=False):
    pass
