# from __future__ import annotations
#
# import itertools
# from functools import reduce
# from typing import Iterator, override
#
# import requests
# from bs4 import BeautifulSoup, Tag
# from dataclasses import dataclass
#
# from scraper.exceptions import ResourceNotFoundError
# from scraper.lists import Source
# from scraper.models import SetOverview, SetsCatalog, SourceName, convert_results_to_catalog, merge_catalogs
#
#
# class MecabricksSource(Source, register=True):
#     """Star WArs sets recreated in Mecabricks, scraped from the official website library."""
#
#     NAME = SourceName.MECABRICKS
#     URL = "https://www.mecabricks.com/en/library/sets/star-wars?page={page}"
#
#     class Selectors:
#         LIST_ID = "models-grid"
#
#     # class="title" -> anchor (href + text as result), class="reference" + regex
#
#     @override
#     def scrape(self, session: requests.Session) -> SetsCatalog:
#         catalogs: list[SetsCatalog] = []
#         for page in itertools.count(1):
#             try:
#                 soup = self._get_soup(session, page=str(page))
#                 catalog = self.extract(soup)
#                 catalogs.append(catalog)
#             except requests.HTTPError:
#                 self.logger.info(f"Finshied scraping website on page {page}")
#
#         return reduce(lambda s1, s2: merge_catalogs(s1, s2), catalogs, SetsCatalog(0, 0, []))
#
#     def extract(self, soup: BeautifulSoup) -> SetsCatalog:
#         list = self._extract_list(soup)
#         records = self._extract_records(list)
#         results = self._extract_results(records)
#         return convert_results_to_catalog(results)
#
#     def _extract_list(self, soup: BeautifulSoup) -> Tag:
#         list_selector = f"ul#{self.Selectors.LIST_ID}"
#         list = soup.select_one(list_selector)
#         if list is None:
#             raise ResourceNotFoundError(soup, list_selector)
#         return list
#
#     def _extract_records(self, list: Tag) -> Iterator[Tag]:
#         records = list.select("li")
#         self.logger.info(f"Found {len(records)} in ul#{self.Selectors.LIST_ID}")
#         for record in records:
#             yield record
#
#     def _extract_results(self, records: Iterator[Tag]) -> list[SetOverview]:
#         #title_div get_text() (_to_resolve_set_name)
#         #reference_div get_text() (to _resolve_set_name)
#         pass
#
#
#     def _extract_title_and_refrence(self, record: Iterator[Tag]) -> tuple[Tag]
#
#     def _resolve_set_id(self, text: str) -> str:
#         # seelct[class="refrenece"] -> get_text + regex
#         return ""
#
#     def _resolve_set_name(self, text: str) -> str:
#         # select[class="ttile"] -> <div class="title">
#         # next_sibling <a href="...">
#         return ""
#
#     def _resolve_set_url(self: ) -> str:
