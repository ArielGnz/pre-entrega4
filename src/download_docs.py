"""Descarga páginas de la documentación de FastAPI (markdown) a data/docs/."""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/"
PAGES = [
    "first-steps.md",
    "path-params.md",
    "query-params.md",
    "body.md",
    "handling-errors.md",
    "middleware.md",
    "cors.md",
    "background-tasks.md",
]

DATA_DIR = Path("data/docs")


def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for page in PAGES:
        dest = DATA_DIR / page
        try:
            with urllib.request.urlopen(BASE + page, timeout=15) as r:
                dest.write_bytes(r.read())
            print(f"✔ {page}")
        except Exception as e:
            print(f"✘ {page}: {e}")


if __name__ == "__main__":
    download()