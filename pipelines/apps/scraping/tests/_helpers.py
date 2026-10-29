from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup, Tag

from scraping.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog

HTML_DIR = Path(__file__).parent / "fixtures"
DEFAULT_SOURCE = next(iter(SourceName))
DUMMY_URL = "https://www.dummy.com"


def soup(source: str | Path) -> BeautifulSoup:
    markup = (HTML_DIR / source).read_text(encoding="utf-8") if isinstance(source, Path) else source
    return BeautifulSoup(markup, "lxml")


def tag(markup: str) -> Tag:
    tag = BeautifulSoup(markup, "html.parser").contents[0]
    assert isinstance(tag, Tag), f"{markup!r} is not a single tag"
    return tag


def overview(
    id: str,
    source: SourceName = DEFAULT_SOURCE,
    name: str | None = None,
    url: str | None = None,
) -> SetOverview:
    return SetOverview(id=id, name=name if name is not None else id, source=source, url=url)


def catalog(*sets: SetOverview) -> SetsCatalog:
    return convert_results_to_catalog([s for s in sets])
