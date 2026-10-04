# Importing a module registers its sources; 'get_source_by_name' imports this package on first lookup
from scraping.lists.sources import eurobricks, mecabricks, seymouria, stone_wars  # noqa: F401
