"""Index documents into Qdrant.

    python -m app.ingest data/docs --recreate
    python -m app.ingest report.hwp scan.pdf meeting.m4a
    python -m app.ingest data/docs --dry-run     # parse and chunk only

Each file replaces its previous chunks (matched by file name), so files can
be added or re-indexed one at a time. Use --recreate after changing the
collection layout or the embedding model.
"""

import argparse
import logging
import sys
from pathlib import Path

from app.ingest.loaders import SUPPORTED_SUFFIXES, LoadOptions, loadDocument

logger = logging.getLogger("app.ingest")


def collectFiles(paths: list[Path]) -> list[Path]:
    files: list[Path] = []

    for path in paths:
        if path.is_dir():
            files += sorted(
                file
                for file in path.rglob("*")
                if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)

    names: dict[str, Path] = {}

    for file in files:
        if file.name in names:
            raise ValueError(
                f"Two files share the name {file.name!r} ({names[file.name]} and {file}); "
                "documents are identified by file name, so rename one."
            )

        names[file.name] = file

    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Index documents into Qdrant.")
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories")
    parser.add_argument(
        "--recreate", action="store_true", help="Drop and rebuild the collection"
    )
    parser.add_argument(
        "--ocr",
        choices=["auto", "force", "off"],
        default="auto",
        help="PDF OCR: auto (pages that need it), force (every page), off",
    )
    parser.add_argument("--ocr-dpi", type=int, default=300)
    parser.add_argument(
        "--hwp",
        choices=["auto", "libreoffice", "native"],
        default="auto",
        help="HWP/HWPX: LibreOffice+H2Orestart when available, else native",
    )
    parser.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--asr-language", default="korean")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and chunk only; print a summary without indexing",
    )
    parser.add_argument(
        "--keep-going", action="store_true", help="Skip files that fail to load"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    files = collectFiles(args.paths)

    if not files:
        print("No supported files found.")
        return 1

    options = LoadOptions(
        ocr=args.ocr,
        ocrDpi=args.ocr_dpi,
        hwp=args.hwp,
        asrModel=args.asr_model,
        asrLanguage=args.asr_language,
    )

    indexer = None

    if not args.dry_run:
        from app.ingest.indexer import Indexer

        indexer = Indexer(recreate=args.recreate)

    failures = 0

    for file in files:
        try:
            loaded = loadDocument(file, options)
        except Exception:
            failures += 1
            logger.exception("Failed to load %s", file)

            if not args.keep_going:
                return 1

            continue

        if not loaded.chunks:
            failures += 1
            logger.error("%s: no text extracted", file.name)
            continue

        if indexer is None:
            first = loaded.chunks[0]
            print(
                f"{file.name}: kind={loaded.kind} method={loaded.method} "
                f"chunks={len(loaded.chunks)}\n"
                f"  first chunk (section={first.section!r}, pages={first.page_start}-"
                f"{first.page_end}, time={first.time_start}-{first.time_end}):\n"
                f"  {first.text[:300]!r}"
            )
            continue

        count = indexer.index(file.name, loaded.kind, loaded.method, loaded.chunks)
        print(f"{file.name}: {count} chunks ({loaded.kind}, {loaded.method})")

    if failures:
        print(f"{failures} file(s) failed.")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
