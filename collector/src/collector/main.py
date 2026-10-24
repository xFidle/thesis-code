from __future__ import annotations

import logging

import uvicorn


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    uvicorn.run("collector.app:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
