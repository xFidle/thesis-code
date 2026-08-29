from __future__ import annotations

from enum import StrEnum

from bs4 import Tag


class HTMLAssumption(StrEnum):
    NODES_EXISTANCE = "NODES_EXISTANCE"
    NODES_RELATIONS = "NODES_RELATIONS"
    TEXT_FORMAT = "TEXT_FORMAT"


def assumption_to_str(type: HTMLAssumption) -> str:
    return type.value.replace("_", " ").lower()


class HTMLError(Exception):
    def __init__(self, msg: str, html_assumption: HTMLAssumption) -> None:
        super().__init__(f"Assumptions about HTML {assumption_to_str(html_assumption)} were not met: {msg}")


class HTMLNodeNotFound(HTMLError):
    def __init__(self, scope: Tag | None, resource: str) -> None:
        msg = f"{resource!r} not found under {self._describe(scope)}" if scope else f"{resource!r} not found in HTML"
        super().__init__(msg, HTMLAssumption.NODES_EXISTANCE)

    @staticmethod
    def _describe(tag: Tag) -> str:
        if tag_id := tag.get("id"):
            return f"{tag.name}#{tag_id}"

        if classes := tag.get("class"):
            return f"{tag.name}.{'.'.join(classes)}"

        return tag.name


class HTMLMalformedError(HTMLError):
    def __init__(self, msg: str) -> None:
        super().__init__(msg, HTMLAssumption.NODES_RELATIONS)


class HTMLTextFormatError(HTMLError):
    def __init__(self, msg: str) -> None:
        super().__init__(msg, HTMLAssumption.TEXT_FORMAT)
