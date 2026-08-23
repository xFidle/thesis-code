from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from http.cookiejar import Cookie
from pathlib import Path
from typing import ClassVar, override

import browser_cookie3  # pyright: ignore[reportMissingTypeStubs]
import playwright.async_api as playwright
from playwright._impl._api_structures import SetCookieParam

from scraper.download.downloader import Downloader
from scraper.models import SourceName


class MecabricksDownloader(Downloader, register=True):
    """
    Exports sets as '.zmbx' models from the Mecabricks workshop.
    Drives one headless browser created by 'playwright' for the whole batch.
    """

    NAME: ClassVar[SourceName] = SourceName.MECABRICKS
    DOMAIN_NAME: ClassVar[str] = ".mecabricks.com"

    class Config:
        MAX_CONCURRENCY: ClassVar[int] = 8
        TIMEOUT_MS: ClassVar[float] = 60_000

    class Selectors:
        MENU_FILE: ClassVar[str] = "#menu-file span"
        MENU_EXPORT: ClassVar[str] = "#menu-export"
        EXPORT_FORMAT: ClassVar[str] = "#export-format select"
        EXPORT_BUTTON: ClassVar[str] = "#export-button"
        EXPORT_FORMAT_VALUE: ClassVar[str] = "mbx"

    @override
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> tuple[int, int]:
        if not set_ids:
            return 0, 0

        semaphore = asyncio.Semaphore(self.Config.MAX_CONCURRENCY)
        async with self._open_context() as context:
            outcomes = await asyncio.gather(
                *(self._download_guarded(semaphore, context, set_id, output_dir) for set_id in set_ids)
            )

        successes = sum(1 for outcome in outcomes if outcome)
        failures = len(outcomes) - successes
        return successes, failures

    @asynccontextmanager
    async def _open_context(self) -> AsyncGenerator[playwright.BrowserContext]:
        cookies = self._get_user_cookies()
        async with playwright.async_playwright() as pw:
            browser = await pw.firefox.launch(headless=True)
            try:
                context = await browser.new_context(accept_downloads=True)
                context.set_default_timeout(self.Config.TIMEOUT_MS)
                await context.add_cookies(cookies)
                yield context
            finally:
                await browser.close()

    async def _download_guarded(
        self, semaphore: asyncio.Semaphore, context: playwright.BrowserContext, set_id: str, output_dir: Path
    ) -> bool:
        async with semaphore:
            try:
                url = self.catalog_as_dict[set_id].url
                assert url is not None

                async with await context.new_page() as page:
                    await page.goto(url)
                    await page.wait_for_load_state("networkidle")
                    await self._export_model(page, set_id, output_dir)

                self.logger.info(f"Succesfully downloaded set {set_id!r}")
                return True

            except playwright.TimeoutError as e:
                self.logger.error(f"Timed out while downloading {set_id!r}: {e}")
                return False

            except playwright.Error as e:
                self.logger.error(f"Browser failed while downloading {set_id!r}: {e}")
                return False

    async def _export_model(self, page: playwright.Page, set_id: str, output_dir: Path) -> None:
        await page.click(self.Selectors.MENU_FILE)
        await page.click(self.Selectors.MENU_EXPORT)
        await page.select_option(self.Selectors.EXPORT_FORMAT, self.Selectors.EXPORT_FORMAT_VALUE)

        async with page.expect_download() as download_info:
            await page.click(self.Selectors.EXPORT_BUTTON)

        download = await download_info.value
        filepath = output_dir / f"{set_id}.zmbx"
        await download.save_as(filepath)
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
