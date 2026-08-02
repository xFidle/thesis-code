from __future__ import annotations

from bs4 import BeautifulSoup, Tag


class ScrapeError(Exception):
    pass


class ResourceNotFoundError(ScrapeError):
    def __init__(self, scope: Tag, resource: str) -> None:
        super().__init__(f"{resource!r} not found under {self._describe(scope)}")

    @classmethod
    def _path(cls, scope: Tag | BeautifulSoup) -> str:
        chain = [tag for tag in scope.parents]
        return " > ".join(cls._describe(tag) for tag in reversed(chain))

    @staticmethod
    def _describe(tag: Tag) -> str:
        if tag_id := tag.get("id"):
            return f"{tag.name}#{tag_id}"

        if classes := tag.get("class"):
            return f"{tag.name}.{'.'.join(classes)}"

        return tag.name


# TODO: extend capabilities/descriptions if needed
class ExtractionError(ScrapeError):
    pass
