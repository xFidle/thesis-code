from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override
from urllib.parse import parse_qs, urlparse

import aiohttp
from bs4 import BeautifulSoup, Tag

from scraper.download.downloader import Downloader
from scraper.download.exceptions import InvalidContentTypeError
from scraper.download.models import DownloadMetadata, ProgressInfo, ProgressTracker
from scraper.exceptions import HTMLError, HTMLMalformedError, HTMLNodeNotFound
from scraper.models import SourceName


async def _get_soup(url: str, session: aiohttp.ClientSession) -> BeautifulSoup:
    async with session.get(url) as response:
        response.raise_for_status()
        html = await response.text()
        soup = BeautifulSoup(html, "lxml")
    return soup


@dataclass(frozen=True)
class DownloadedSet:
    set_id: str
    direct_download_url: str
    ext: str


@dataclass(frozen=True)
class SetHTMLBlock:
    """
    The slice of a forum comment that belongs to one set, since a single post usually offers many of them
    with no markup separating one from the next.
    A block runs from the tag naming the set until the tag naming a different one, and the anchors caught
    in between are the files the post offers for it.
    """

    class Selectors:
        COMMENT_WRAP: ClassVar[str] = "div#comment-{post_id}_wrap"
        COMMENT_CONTENT: ClassVar[str] = "[data-role=commentContent]"
        LOOKUP_TAGS: ClassVar[list[str]] = ["p", "li"]

    class Patterns:
        KNOWN_SET = r"(?<!\d){set_id}(?!\d)"
        UNKNOWN_SET = r"(?<!\d)(\d{4,5}(?:-\d+)?)(?!\d)"

    set_id: str
    tags: list[Tag]

    @classmethod
    def from_soup(cls, soup: BeautifulSoup, set_id: str, post_id: str) -> SetHTMLBlock:
        block_start = cls._find_block_start(soup, set_id, post_id)
        anchor_tags = cls._find_block_anchors(block_start, set_id)
        return cls(set_id=set_id, tags=anchor_tags)

    def find_download_url(self, extensions: list[str]) -> tuple[str, str]:
        if not self.tags:
            raise HTMLMalformedError(f"No tags found for block {self.set_id}")

        for tag in self.tags:
            assert tag.name == "a" and tag.get("href") is not None, "Block's tag should hold only anchors"

            href = str(tag.get("href"))
            path = urlparse(href).path.lower()
            for ext in extensions:
                if path.endswith(ext.lower()):
                    return href, ext

        raise HTMLNodeNotFound(None, "anchor holding download URL")

    @classmethod
    def _find_block_start(cls, soup: BeautifulSoup, set_id: str, post_id: str) -> Tag:
        comment_wrap_selector = cls.Selectors.COMMENT_WRAP.format(post_id=post_id)
        comment = soup.select_one(comment_wrap_selector)
        if comment is None:
            raise HTMLNodeNotFound(soup, comment_wrap_selector)

        comment_content_selector = cls.Selectors.COMMENT_CONTENT
        comment_content = comment.select_one(comment_content_selector)
        if comment_content is None:
            raise HTMLNodeNotFound(comment, comment_content_selector)

        for tag in comment_content.find_all(cls.Selectors.LOOKUP_TAGS, recursive=True):
            pattern = cls.Patterns.KNOWN_SET.format(set_id=set_id)
            regex = re.compile(pattern)
            if regex.search(tag.get_text(" ", strip=True)):
                return tag

        raise HTMLNodeNotFound(comment_content, f"lookup tag ({', '.join(cls.Selectors.LOOKUP_TAGS)}) holding {set_id}")

    @classmethod
    def _find_block_anchors(cls, block_start: Tag, current_block_set_id: str) -> list[Tag]:
        tags: list[Tag] = []
        tag = block_start
        while tag is not None and not cls._is_another_block(tag, current_block_set_id):
            tags.extend(tag.find_all("a", href=True))
            tag = tag.find_next_sibling()

        return tags

    @classmethod
    def _is_another_block(cls, tag: Tag, current_block_set_id: str) -> bool:
        regex = re.compile(cls.Patterns.UNKNOWN_SET)
        match = regex.match(tag.get_text(" ", strip=True))
        return match is not None and match.group(1) != current_block_set_id


class EurobricksBlueprint(Downloader, register=False):
    """
    Shared logic for the Eurobricks key topics, whose catalog entries link to a forum post rather than a model.
    Resolving a set therefore takes a second request: fetch the post, then locate the file the post offers for it.
    """

    MODEL_EXTENSIONS: ClassVar[list[str]]

    @override
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> DownloadMetadata:
        """
        Runs the two phases separately so that the posts are fetched once each: sets are grouped by the post
        that hosts them, every post is parsed for the URLs of all its sets, and only then are the files pulled.
        Phase one decides what is reachable, so a set lost there is 'not attempted' rather than a failure.
        """
        tracker = ProgressTracker(info=ProgressInfo(total=len(set_ids)), logger=self.logger)
        if not set_ids:
            return tracker.info.to_metadata()

        posts = self._group_by_post(set_ids)
        async with aiohttp.ClientSession() as session:
            collect_tasks = [
                asyncio.create_task(self._collect_sets_to_download(url, ids, session, tracker))
                for url, ids in posts.items()
            ]
            collected = await asyncio.gather(*collect_tasks)

            downloaded_sets = [s for post_sets in collected for s in post_sets]
            download_tasks = [
                asyncio.create_task(self._download_guarded(s, session, output_dir, tracker)) for s in downloaded_sets
            ]
            _ = await asyncio.gather(*download_tasks)

        return tracker.info.to_metadata()

    @override
    async def dry_run(self, set_ids: list[str]) -> list[str]:
        """
        Which sets this source can actually serve is only known once its posts are parsed, so the dry-run
        still runs the resolving phase of 'download_batch' and stops before anything is written to disk.
        The reported ids let the caller see what the next source in line would be left to cover.
        """
        dummy_tracker = ProgressTracker(info=ProgressInfo(total=len(set_ids)), logger=self.logger)
        posts = self._group_by_post(set_ids)
        async with aiohttp.ClientSession() as session:
            collect_tasks = [
                asyncio.create_task(self._collect_sets_to_download(url, ids, session, dummy_tracker))
                for url, ids in posts.items()
            ]
            collected = await asyncio.gather(*collect_tasks)
            downloaded_sets = [s for post_sets in collected for s in post_sets]

        self.logger.info(f"Not found {dummy_tracker.info.not_attempted} sets while searching")
        return [x.set_id for x in downloaded_sets]

    def _group_by_post(self, set_ids: list[str]) -> dict[str, list[str]]:
        posts: dict[str, list[str]] = defaultdict(list)
        for set_id in set_ids:
            url = self.catalog_as_dict[set_id].url
            assert url is not None, f"Missing url for {set_id}; every set in {self.NAME} should have url attached"
            posts[url].append(set_id)
        return posts

    async def _collect_sets_to_download(
        self, url: str, set_ids: list[str], session: aiohttp.ClientSession, tracker: ProgressTracker
    ) -> list[DownloadedSet]:
        post_id = self._resolve_post_id(url)
        soup = await _get_soup(url, session)

        collected: list[DownloadedSet] = []
        for set_id in set_ids:
            try:
                block = SetHTMLBlock.from_soup(soup, set_id, post_id)
                download_url, ext = block.find_download_url(self.MODEL_EXTENSIONS)
                collected.append(DownloadedSet(set_id=set_id, direct_download_url=download_url, ext=ext))
                self.logger.debug(f"Found download url {download_url!r} for {set_id!r}")

            except HTMLError as e:
                tracker.not_attempted(set_id, str(e))

        return collected

    def _resolve_post_id(self, url: str) -> str:
        post_ids = parse_qs(urlparse(url).query).get("p", [])
        assert post_ids, f"Missing post_id for {url}; every link in {self.NAME} should have properly formatted url"
        return post_ids[0]

    async def _download_guarded(
        self, downloaded_set: DownloadedSet, session: aiohttp.ClientSession, output_dir: Path, tracker: ProgressTracker
    ) -> None:
        try:
            download_timeout = aiohttp.ClientTimeout(total=30_000)
            async with session.get(downloaded_set.direct_download_url, timeout=download_timeout) as response:
                response.raise_for_status()
                expected_type = "application/octet-stream"
                if response.content_type != expected_type:
                    raise InvalidContentTypeError(response, expected_type)

                file = output_dir / f"{downloaded_set.set_id}{downloaded_set.ext}"
                with file.open("wb") as f:
                    async for chunk in response.content.iter_chunked(n=1 << 13):
                        f.write(chunk)

            tracker.succeeded(f"{downloaded_set.set_id}{downloaded_set.ext}")

        except (aiohttp.ClientResponseError, aiohttp.ConnectionTimeoutError, InvalidContentTypeError, OSError) as e:
            tracker.failed(downloaded_set.set_id, type(e).__name__, str(e))


class EurobricksLDRDownloader(EurobricksBlueprint, register=True):
    """Downloads the LDraw models shared in the Eurobricks 'made in LDraw' key topic."""

    NAME: ClassVar[SourceName] = SourceName.EUROBRICKS_LDR
    MODEL_EXTENSIONS: ClassVar[list[str]] = [".ldr", ".mpd", ".l3b"]


class EurobricksLDDDownloader(EurobricksBlueprint, register=True):
    """Downloads the LDD models shared in the Eurobricks 'made in LDD' key topic."""

    NAME: ClassVar[SourceName] = SourceName.EUROBRICKS_LDD
    MODEL_EXTENSIONS: ClassVar[list[str]] = [".lxf", ".lxfml"]
