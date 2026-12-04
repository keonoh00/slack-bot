"""Turn source files into chunks.

.pdf                    layout-aware chunks; scanned pages get Korean OCR
images                  OCR (the image is treated as a one-page scan)
.hwp / .hwpx            LibreOffice + H2Orestart → PDF when available
                        (keeps page numbers and table layout), otherwise
                        the built-in HWP/HWPX text extractor
.docx .pptx .xlsx ...   LibreOffice → PDF
audio / video           speech-to-text (Whisper) with timestamps
.txt / .md              paragraphs
"""

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.ingest.chunking import DocChunk, chunkParagraphs, tidyChunks
from app.ingest.hwp import UnsupportedHwp, hwpParagraphs, hwpxParagraphs

logger = logging.getLogger(__name__)

OcrMode = Literal["auto", "force", "off"]
HwpMode = Literal["auto", "libreoffice", "native"]

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
HWP_SUFFIXES = {".hwp", ".hwpx"}
OFFICE_SUFFIXES = {
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".odt",
    ".odp",
    ".ods",
    ".rtf",
}
AUDIO_SUFFIXES = {
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
    ".wma",
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
}
TEXT_SUFFIXES = {".txt", ".md"}
SUPPORTED_SUFFIXES = (
    PDF_SUFFIXES
    | IMAGE_SUFFIXES
    | HWP_SUFFIXES
    | OFFICE_SUFFIXES
    | AUDIO_SUFFIXES
    | TEXT_SUFFIXES
)


@dataclass
class LoadOptions:
    ocr: OcrMode = "auto"
    ocrDpi: int = 300
    hwp: HwpMode = "auto"
    asrModel: str = "openai/whisper-large-v3-turbo"
    asrLanguage: str = "korean"


@dataclass
class LoadedDocument:
    kind: str
    chunks: list[DocChunk]
    # How the text was obtained, e.g. "pdf", "pdf+ocr", "libreoffice", "native".
    method: str


def loadDocument(path: Path, options: LoadOptions) -> LoadedDocument:
    suffix = path.suffix.lower()

    if suffix in PDF_SUFFIXES:
        return LoadedDocument("pdf", loadPdf(path, options), f"pdf(ocr={options.ocr})")

    if suffix in IMAGE_SUFFIXES:
        return LoadedDocument("image", loadPdf(path, options, ocr="force"), "ocr")

    if suffix in HWP_SUFFIXES:
        return loadHwp(path, options)

    if suffix in OFFICE_SUFFIXES:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = convertToPdf(path, Path(tmp))

            if pdf is None:
                raise RuntimeError(f"{path.name}: LibreOffice conversion failed")

            return LoadedDocument("office", loadPdf(pdf, options), "libreoffice")

    if suffix in AUDIO_SUFFIXES:
        return LoadedDocument("audio", loadAudio(path, options), "asr")

    if suffix in TEXT_SUFFIXES:
        return LoadedDocument("text", loadText(path), "text")

    raise ValueError(f"Unsupported file type: {path.name}")


def loadPdf(
    path: Path, options: LoadOptions, ocr: OcrMode | None = None
) -> list[DocChunk]:
    import pymupdf4llm
    from pymupdf4llm.ocr import OCRMode

    from app.ingest.ocr import koreanOcr

    ocr = ocr or options.ocr
    kwargs: dict = {
        "max_tokens": 500,
        "sentence_splitter": "multilingual",
        "table_mode": "preserve",
        "table_output": "html",
        "header_footer_mode": "auto",
    }

    if ocr == "off":
        kwargs["use_ocr"] = OCRMode.NEVER
    else:
        kwargs |= {
            "use_ocr": OCRMode.SELECT_KEEP_OLD,
            "force_ocr": ocr == "force",
            "ocr_function": koreanOcr,
            "ocr_dpi": options.ocrDpi,
        }

    document = pymupdf4llm.to_chunks(str(path), **kwargs)
    logger.info("%s diagnostics: %s", path.name, getattr(document, "diagnostics", None))

    return tidyChunks(
        [
            DocChunk(
                text=chunk.text,
                section=" > ".join(chunk.metadata.section_path),
                page_start=chunk.metadata.page_start,
                page_end=chunk.metadata.page_end,
                types=list(chunk.metadata.types),
            )
            for chunk in document
            if chunk.text.strip()
        ]
    )


def loadHwp(path: Path, options: LoadOptions) -> LoadedDocument:
    kind = path.suffix.lower().lstrip(".")

    if options.hwp != "native" and hwpConverterAvailable():
        with tempfile.TemporaryDirectory() as tmp:
            pdf = convertToPdf(path, Path(tmp))

            if pdf is not None:
                chunks = loadPdf(pdf, options)

                if chunks:
                    return LoadedDocument(kind, chunks, "libreoffice")

        logger.warning("%s: LibreOffice conversion failed", path.name)

    if options.hwp == "libreoffice":
        raise RuntimeError(
            f"{path.name}: LibreOffice HWP conversion unavailable "
            "(install the H2Orestart extension)"
        )

    paragraphs = hwpxParagraphs(path) if kind == "hwpx" else hwpParagraphs(path)

    if not paragraphs:
        raise UnsupportedHwp(f"{path.name}: no text found")

    return LoadedDocument(kind, chunkParagraphs(paragraphs), "native")


def sofficePath() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


@lru_cache(maxsize=1)
def hwpConverterAvailable() -> bool:
    """LibreOffice reads HWP 5.x/HWPX only with the H2Orestart extension."""
    soffice = sofficePath()

    if soffice is None:
        return False

    unopkg = Path(soffice).resolve().parent / "unopkg"

    if not unopkg.exists():
        found = shutil.which("unopkg")

        if found is None:
            return False

        unopkg = Path(found)

    try:
        listing = subprocess.run(
            [str(unopkg), "list"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return False

    return "h2orestart" in (listing.stdout + listing.stderr).lower()


def convertToPdf(path: Path, outDir: Path) -> Path | None:
    soffice = sofficePath()

    if soffice is None:
        return None

    try:
        subprocess.run(
            [
                soffice,
                "--headless",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(outDir),
                str(path),
            ],
            capture_output=True,
            timeout=600,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        logger.warning("LibreOffice failed for %s", path.name, exc_info=True)
        return None

    pdf = outDir / f"{path.stem}.pdf"

    return pdf if pdf.exists() and pdf.stat().st_size > 0 else None


def loadAudio(path: Path, options: LoadOptions, maxChars: int = 1000) -> list[DocChunk]:
    import torch
    from transformers import pipeline

    useCuda = torch.cuda.is_available()
    recognizer = pipeline(
        "automatic-speech-recognition",
        model=options.asrModel,
        device=0 if useCuda else -1,
        dtype=torch.float16 if useCuda else torch.float32,
    )
    output = recognizer(
        str(path),
        chunk_length_s=30,
        batch_size=8,
        return_timestamps=True,
        generate_kwargs={"language": options.asrLanguage, "task": "transcribe"},
    )

    segments = []

    for segment in output.get("chunks", []):
        text = segment.get("text", "").strip()
        start, end = segment.get("timestamp", (None, None))

        if text and start is not None:
            segments.append(
                (float(start), float(end if end is not None else start), text)
            )

    if not segments and output.get("text", "").strip():
        segments.append((0.0, 0.0, output["text"].strip()))

    return groupSegments(segments, maxChars)


def groupSegments(
    segments: list[tuple[float, float, str]],
    maxChars: int = 1000,
) -> list[DocChunk]:
    """Group timestamped transcript segments into chunks of about maxChars."""
    chunks: list[DocChunk] = []
    texts: list[str] = []
    start = end = 0.0

    for segmentStart, segmentEnd, text in segments:
        if texts and sum(len(t) + 1 for t in texts) + len(text) > maxChars:
            chunks.append(
                DocChunk(text=" ".join(texts), time_start=start, time_end=end)
            )
            texts = []

        if not texts:
            start = segmentStart

        texts.append(text)
        end = segmentEnd

    if texts:
        chunks.append(DocChunk(text=" ".join(texts), time_start=start, time_end=end))

    return chunks


def loadText(path: Path) -> list[DocChunk]:
    raw = path.read_bytes()

    for encoding in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")

    paragraphs = [block.strip() for block in text.replace("\r\n", "\n").split("\n\n")]

    return chunkParagraphs([p for p in paragraphs if p])
