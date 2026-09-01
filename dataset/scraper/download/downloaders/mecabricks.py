from __future__ import annotations

import asyncio
import itertools
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, cast, override

import playwright.async_api as playwright
from dotenv import load_dotenv

from scraper.download.downloader import Downloader
from scraper.download.exceptions import DownloadError
from scraper.download.models import DownloadMetadata, ProgressInfo, ProgressTracker
from scraper.models import SourceName


class MecabricksLimitExhausted(DownloadError):
    def __init__(self, name: SourceName, account: MecabricksAccount, message: str) -> None:
        super().__init__(f"Download limit on {name} for {account.username!r} has been exhausted: {message}")


class MecabricksMissingCredentials(DownloadError):
    def __init__(self) -> None:
        super().__init__(
            "No Mecabricks accounts configured. Set variables in .env, look at .env.example for reference."
        )


class MecabricksInvalidCredentials(DownloadError):
    def __init__(self, account: MecabricksAccount) -> None:
        super().__init__(f"Password for {account.username!r} is not valid")


class MecabricksNoUsableAccounts(DownloadError):
    def __init__(self, accounts: list[MecabricksAccount]) -> None:
        super().__init__(
            f"None of the  configured Mecabricks ({', '.join(a.username for a in accounts)}) account(s) could be logged in"
        )


@dataclass(frozen=True)
class MecabricksAccount:
    """
    One set of Mecabricks credentials, read from the environment.
    Several accounts may be configured, since each carries its own daily export allowance.
    """

    username: str
    password: str

    @staticmethod
    def from_env() -> list[MecabricksAccount]:
        load_dotenv()
        accounts: list[MecabricksAccount] = []
        for i in itertools.count(start=1):
            username = os.getenv(f"MECABRICKS_USERNAME_{i}")
            password = os.getenv(f"MECABRICKS_PASSWORD_{i}")
            if username is None or password is None:
                break

            acc = MecabricksAccount(username=username, password=password)
            accounts.append(acc)

        return accounts

    def __repr__(self) -> str:
        return f"Account {self.username}"


@dataclass(frozen=True)
class MecabricksUserContext:
    """
    A logged-in browser context bound to the account whose allowance it spends.
    The event is the pool's retirement flag: once set, workers stop taking work on this account.
    """

    account: MecabricksAccount
    playwright_ctx: playwright.BrowserContext
    exhausted: asyncio.Event = field(default_factory=asyncio.Event)


class MecabricksAuthService:
    """
    Turns a browser context into a logged-in one, isolating the login page's markup from the downloader.
    The session lives in the context's cookies, so nothing is returned.
    """

    URL: ClassVar[str] = "https://www.mecabricks.com/en/login"

    class Config:
        TIMEOUT_MS: ClassVar[int] = 3_000

    class Selectors:
        USERNAME_INPUT: ClassVar[str] = "#field-identifier"
        PASSWORD_INPUT: ClassVar[str] = "#field-password"
        LOGIN_BUTTON: ClassVar[str] = "#button"

    async def login(self, ctx: MecabricksUserContext) -> None:
        async with await ctx.playwright_ctx.new_page() as page:
            await page.goto(self.URL)
            await page.fill(self.Selectors.USERNAME_INPUT, ctx.account.username)
            await page.fill(self.Selectors.PASSWORD_INPUT, ctx.account.password)
            await page.click(self.Selectors.LOGIN_BUTTON)

            try:
                await page.wait_for_url(lambda url: "login" not in url, timeout=self.Config.TIMEOUT_MS)
            except playwright.TimeoutError:
                raise MecabricksInvalidCredentials(ctx.account)


class MecabricksDownloader(Downloader, register=True):
    """
    Exports sets as '.zmbx' models from the Mecabricks workshop.
    Drives one headless browser created by 'playwright' for the whole batch.
    """

    NAME: ClassVar[SourceName] = SourceName.MECABRICKS

    class Config:
        ACCOUNT_MAX_CONCURRENCY: ClassVar[int] = 1
        TIMEOUT_MS: ClassVar[float] = 60_000
        ALERT_TIMEOUT_MS: ClassVar[float] = 5_000

    class Selectors:
        MENU_FILE: ClassVar[str] = "#menu-file span"
        MENU_EXPORT: ClassVar[str] = "#menu-export"
        EXPORT_FORMAT: ClassVar[str] = "#export-format select"
        EXPORT_BUTTON: ClassVar[str] = "#export-button"
        EXPORT_FORMAT_VALUE: ClassVar[str] = "mbx"
        ALERT: ClassVar[str] = ".alert"
        ALERT_MESSAGE: ClassVar[str] = ".message"
        POPUP_WINDOW: ClassVar[str] = "#popup-helper"
        POPUP_CLOSE: ClassVar[str] = "#popup-helper .button"

    @override
    async def download_batch(self, set_ids: list[str], output_dir: Path) -> DownloadMetadata:
        """
        Spreads the batch over one worker per logged-in account, since each account's export allowance runs out
        on its own. Ends early once every account is exhausted, leaving the untried sets for a later run.
        """
        tracker = ProgressTracker(info=ProgressInfo(total=len(set_ids)), logger=self.logger)
        if not set_ids:
            return tracker.info.to_metadata()

        accounts = MecabricksAccount.from_env()
        if not accounts:
            raise MecabricksMissingCredentials()

        q: asyncio.Queue[str] = asyncio.Queue(maxsize=len(set_ids))
        for set_id in set_ids:
            await q.put(set_id)

        async with self._open_pool(accounts) as contexts:
            workers = [
                asyncio.create_task(self._worker(q, ctx, output_dir, tracker))
                for ctx in contexts
                for _ in range(self.Config.ACCOUNT_MAX_CONCURRENCY)
            ]
            self.logger.info(f"Logged in with {len(contexts)} account(s), running {len(workers)} worker(s)")
            await self._drain(q, workers)

        self._mark_remaining_as_not_attempted(q, tracker)
        return tracker.info.to_metadata()

    @asynccontextmanager
    async def _open_pool(self, accounts: list[MecabricksAccount]) -> AsyncGenerator[list[MecabricksUserContext]]:
        auth_service = MecabricksAuthService()
        async with playwright.async_playwright() as pw:
            browser = await pw.firefox.launch(headless=True)

            try:
                contexts: list[MecabricksUserContext] = []
                for account in accounts:
                    playwright_ctx = await browser.new_context(accept_downloads=True)
                    playwright_ctx.set_default_timeout(self.Config.TIMEOUT_MS)

                    try:
                        ctx = MecabricksUserContext(account, playwright_ctx)
                        await auth_service.login(ctx)
                        self.logger.info(f"Assigned credentials of {account.username!r} to context")
                        contexts.append(ctx)

                    except MecabricksInvalidCredentials as e:
                        self.logger.warning(f"{e}")

                if not contexts:
                    raise MecabricksNoUsableAccounts(accounts)

                yield contexts

            finally:
                await browser.close()

    async def _worker(
        self, q: asyncio.Queue[str], ctx: MecabricksUserContext, output_dir: Path, tracker: ProgressTracker
    ):
        while True:
            set_id = await q.get()
            try:
                if ctx.exhausted.is_set():
                    q.put_nowait(set_id)
                    return

                await self._download_guarded(ctx, set_id, output_dir, tracker)

            except MecabricksLimitExhausted as e:
                if not ctx.exhausted.is_set():
                    ctx.exhausted.set()
                    self.logger.warning(f"{e}")
                q.put_nowait(set_id)
                return

            finally:
                q.task_done()

    async def _drain(self, q: asyncio.Queue[str], workers: list[asyncio.Task[None]]) -> None:
        join = asyncio.create_task(q.join())
        all_workers_quit = asyncio.gather(*workers)
        try:
            await asyncio.wait({join, all_workers_quit}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            join.cancel()
            all_workers_quit.cancel()
            for worker in workers:
                worker.cancel()
            # Await every future we cancelled so their CancelledError is retrieved
            await asyncio.gather(join, all_workers_quit, *workers, return_exceptions=True)

    def _mark_remaining_as_not_attempted(self, q: asyncio.Queue[str], tracker: ProgressTracker) -> None:
        sets_left: list[str] = []
        while not q.empty():
            s = q.get_nowait()
            sets_left.append(s)

        if len(sets_left) > 0:
            for set_left in sets_left:
                tracker.not_attempted(set_left, "No account with allowance left")

    async def _download_guarded(
        self, ctx: MecabricksUserContext, set_id: str, output_dir: Path, tracker: ProgressTracker
    ) -> None:
        try:
            url = self.catalog_as_dict[set_id].url
            assert url is not None, f"Missing url for {set_id}; every set in {self.NAME} should have url attached"

            async with await ctx.playwright_ctx.new_page() as page:
                await page.goto(url)
                await page.wait_for_load_state("networkidle")
                await self._export_model(page, ctx, set_id, output_dir)
            tracker.succeeded(f"{set_id}.zmbx")

        except (playwright.Error, OSError) as e:
            tracker.failed(set_id, type(e).__name__, str(e).split("\nCall log:", 1)[0].strip())

    async def _export_model(
        self, page: playwright.Page, ctx: MecabricksUserContext, set_id: str, output_dir: Path
    ) -> None:
        popup = page.locator(self.Selectors.POPUP_WINDOW)
        if await popup.count() > 0:
            await page.click(self.Selectors.POPUP_CLOSE)

        await page.click(self.Selectors.MENU_FILE)
        await page.click(self.Selectors.MENU_EXPORT)
        await page.select_option(self.Selectors.EXPORT_FORMAT, self.Selectors.EXPORT_FORMAT_VALUE)

        download_task = asyncio.create_task(page.wait_for_event("download"))

        alert = page.locator(self.Selectors.ALERT)
        alert_task = asyncio.create_task(alert.wait_for(state="visible", timeout=self.Config.ALERT_TIMEOUT_MS))

        try:
            await page.click(self.Selectors.EXPORT_BUTTON)
            done, _ = await asyncio.wait({download_task, alert_task}, return_when=asyncio.FIRST_COMPLETED)
            if alert_task in done:
                msg = await alert.locator(self.Selectors.ALERT_MESSAGE).text_content()
                raise MecabricksLimitExhausted(self.NAME, ctx.account, cast(str, msg))

            download = await download_task

            filepath = output_dir / f"{set_id}.zmbx"
            await download.save_as(filepath)

        finally:
            download_task.cancel()
            alert_task.cancel()
            # Wait for CancellationError to propagate
            await asyncio.gather(download_task, alert_task, return_exceptions=True)
