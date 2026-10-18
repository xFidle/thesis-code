from __future__ import annotations

import logging
from pathlib import Path

from common.runner import UNFLAGGED
from scraping.comparison.compare import compare_against
from scraping.models import SetsCatalog

logger = logging.getLogger(__name__)


def compare(reference: SetsCatalog, output_dir: Path, candidate: SetsCatalog) -> bool:
    result = compare_against(reference, candidate)
    logger.info(f"Compared {candidate.name} against {reference.name}: {result.summary}")

    filepath = output_dir / f"{candidate.name}_vs_{reference.name}.json".lower()
    result.save(filepath)
    logger.info(f"Saved comparison report under {filepath}")

    return UNFLAGGED
