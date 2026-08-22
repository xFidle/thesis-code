from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from http.cookiejar import Cookie
from pathlib import Path
from typing import ClassVar, override

import browser_cookie3  # pyright: ignore[reportMissingTypeStubs]
from playwright._impl._api_structures import SetCookieParam
from playwright.sync_api import Page, sync_playwright

from scraper.download.downloader import Downloader
from scraper.models import SourceName


class MecabricksDownloader(Downloader, register=True):
    NAME: ClassVar[SourceName] = SourceName.MECABRICKS
    DOMAIN_NAME: ClassVar[str] = ".mecabricks.com"

    class Selectors:
        MENU_FILE: ClassVar[str] = "#menu-file span"
        MENU_EXPORT: ClassVar[str] = "#menu-export"
        EXPORT_FORMAT: ClassVar[str] = "#export-format select"
        EXPORT_BUTTON: ClassVar[str] = "#export-button"
        EXPORT_FORMAT_VALUE: ClassVar[str] = "mbx"

    @override
    def download(self, url: str, set_id: str, output_dir: Path) -> None:
        with self._open_workshop(url) as page:
            self._export_model(page, set_id, output_dir)
        self.logger.info(f"Downloaded {set_id}")

    @contextmanager
    def _open_workshop(self, url: str) -> Generator[Page]:
        with sync_playwright() as playwright:
            browser = playwright.firefox.launch(headless=True)
            try:
                context = browser.new_context(accept_downloads=True)
                context.add_cookies(self._get_user_cookies())
                page = context.new_page()
                page.goto(url)
                page.wait_for_load_state("networkidle")
                yield page
            finally:
                browser.close()

    def _export_model(self, page: Page, set_id: str, output_dir: Path) -> None:
        page.click(self.Selectors.MENU_FILE)
        page.click(self.Selectors.MENU_EXPORT)
        page.select_option(self.Selectors.EXPORT_FORMAT, self.Selectors.EXPORT_FORMAT_VALUE)

        with page.expect_download() as download_info:
            page.click(self.Selectors.EXPORT_BUTTON)

        download = download_info.value
        filepath = output_dir / f"{set_id}.zmbx"
        download.save_as(filepath)
        self.logger.debug(f"Saved {download.suggested_filename!r} as {filepath}")

    def _get_user_cookies(self) -> list[SetCookieParam]:
        jar = browser_cookie3.firefox(domain_name=self.DOMAIN_NAME)  # pyright: ignore[reportUnknownMemberType]
        return [self._to_playwright(jar_cookie) for jar_cookie in jar]

    @staticmethod
    def _to_playwright(cookie: Cookie) -> SetCookieParam:
        return SetCookieParam(
            name=cookie.name,
            value=cookie.value or "",
            domain=cookie.domain,
            path=cookie.path,
            expires=MecabricksDownloader._expires_in_seconds(cookie),
            httpOnly=bool(cookie.has_nonstandard_attr("HttpOnly")),
            secure=bool(cookie.secure),
            sameSite="Lax",
        )

    @staticmethod
    def _expires_in_seconds(cookie: Cookie) -> float:
        if cookie.expires is None:
            return -1

        seconds = float(cookie.expires) / 1000
        return seconds if seconds > 0 else -1
