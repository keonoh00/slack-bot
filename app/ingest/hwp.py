"""Text extraction from Hangul (HWP 5.x and HWPX) documents.

HWP 5.x is an OLE compound file. Body text lives in BodyText/Section{n}
streams as (usually deflate-compressed) records; HWPTAG_PARA_TEXT records
hold UTF-16LE text with inline control codes. Tables are a CTRL_HEADER
('tbl ') followed by a TABLE record (rows and cells per row) and one
LIST_HEADER per cell, then the cell's paragraphs.

HWPX is a zip of XML parts (Contents/section{n}.xml) using hp:p paragraphs,
hp:t text runs and hp:tbl/hp:tr/hp:tc tables.

Tables are rendered one row per line with cells separated by " | ".
"""

import re
import zipfile
import zlib
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

HWPTAG_BEGIN = 0x10
TAG_PARA_TEXT = HWPTAG_BEGIN + 51
TAG_CTRL_HEADER = HWPTAG_BEGIN + 55
TAG_LIST_HEADER = HWPTAG_BEGIN + 56
TAG_TABLE = HWPTAG_BEGIN + 61

# Control ID 'tbl ' as stored (little-endian uint32 of MAKE_4CHID).
CTRL_TABLE = b" lbt"

# Control characters that occupy one UTF-16 unit; every other code below 32
# is an inline/extended control occupying eight units.
SINGLE_UNIT_CONTROLS = {0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31}

FLAG_COMPRESSED = 1 << 0
FLAG_PASSWORD = 1 << 1
FLAG_DISTRIBUTION = 1 << 2


class UnsupportedHwp(ValueError):
    pass


def iterRecords(data: bytes) -> Iterator[tuple[int, int, bytes]]:
    """Yield (tag, level, payload) for each record in a section stream."""
    pos = 0

    while pos + 4 <= len(data):
        header = int.from_bytes(data[pos : pos + 4], "little")
        pos += 4
        tag = header & 0x3FF
        level = (header >> 10) & 0x3FF
        size = (header >> 20) & 0xFFF

        if size == 0xFFF:
            size = int.from_bytes(data[pos : pos + 4], "little")
            pos += 4

        yield tag, level, data[pos : pos + size]
        pos += size


def decodeParaText(payload: bytes) -> str:
    units = len(payload) // 2
    out = bytearray()
    i = 0

    while i < units:
        code = int.from_bytes(payload[2 * i : 2 * i + 2], "little")

        if code >= 32:
            out += payload[2 * i : 2 * i + 2]
            i += 1
            continue

        if code in SINGLE_UNIT_CONTROLS:
            if code == 10:
                out += "\n".encode("utf-16-le")
            elif code == 24:
                out += "-".encode("utf-16-le")
            elif code in (30, 31):
                out += " ".encode("utf-16-le")
            i += 1
        else:
            if code == 9:
                out += "\t".encode("utf-16-le")
            i += 8

    return out.decode("utf-16-le", errors="ignore")


class _Table:
    def __init__(self, level: int):
        self.level = level
        # Set once the TABLE record is seen; list headers before it belong
        # to the caption, not to cells.
        self.started = False
        self.rowSizes: list[int] = []
        self.cells: list[list[str]] = []

    def setLayout(self, payload: bytes) -> None:
        self.started = True

        if len(payload) < 18:
            return

        rows = int.from_bytes(payload[4:6], "little")
        end = 18 + 2 * rows

        if rows and len(payload) >= end:
            self.rowSizes = [
                int.from_bytes(payload[18 + 2 * k : 20 + 2 * k], "little")
                for k in range(rows)
            ]

    def newCell(self) -> None:
        self.cells.append([])

    def addText(self, text: str) -> None:
        if not self.cells:
            self.newCell()

        if text:
            self.cells[-1].append(text)

    def render(self) -> list[str]:
        cells = [" ".join(" ".join(parts).split()) for parts in self.cells]

        if self.rowSizes and sum(self.rowSizes) == len(cells) and all(self.rowSizes):
            lines = []
            start = 0

            for size in self.rowSizes:
                row = cells[start : start + size]
                start += size

                if any(row):
                    lines.append(" | ".join(row))

            return lines

        return [cell for cell in cells if cell]


def sectionParagraphs(data: bytes) -> list[str]:
    paragraphs: list[str] = []
    table: _Table | None = None

    for tag, level, payload in iterRecords(data):
        if table is not None and level <= table.level:
            paragraphs.extend(table.render())
            table = None

        if tag == TAG_CTRL_HEADER and payload[:4] == CTRL_TABLE:
            if table is None:
                table = _Table(level)
        elif table is not None and tag == TAG_TABLE and level == table.level + 1:
            table.setLayout(payload)
        elif (
            table is not None
            and table.started
            and tag == TAG_LIST_HEADER
            and level == table.level + 1
        ):
            table.newCell()
        elif tag == TAG_PARA_TEXT:
            text = decodeParaText(payload).strip()

            if table is not None and table.started:
                table.addText(text)
            elif text:
                paragraphs.append(text)

    if table is not None:
        paragraphs.extend(table.render())

    return paragraphs


def _sectionNumber(name: str) -> int:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else 0


def hwpParagraphs(path: Path) -> list[str]:
    import olefile

    if not olefile.isOleFile(str(path)):
        raise UnsupportedHwp(f"{path.name}: not an HWP 5.x file")

    with olefile.OleFileIO(str(path)) as ole:
        header = ole.openstream("FileHeader").read()

        if not header.startswith(b"HWP Document File"):
            raise UnsupportedHwp(f"{path.name}: missing HWP signature")

        flags = int.from_bytes(header[36:40], "little")

        if flags & (FLAG_PASSWORD | FLAG_DISTRIBUTION):
            raise UnsupportedHwp(
                f"{path.name}: password-protected or distribution (배포용) document"
            )

        sections = sorted(
            (entry for entry in ole.listdir() if entry[0] == "BodyText"),
            key=lambda entry: _sectionNumber(entry[-1]),
        )
        paragraphs: list[str] = []

        for entry in sections:
            data = ole.openstream(entry).read()

            if flags & FLAG_COMPRESSED:
                data = zlib.decompress(data, -15)

            paragraphs.extend(sectionParagraphs(data))

    return paragraphs


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _hwpxParagraph(paragraph: ElementTree.Element) -> list[str]:
    lines: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "".join(buffer).strip()

        if text:
            lines.append(text)

        buffer.clear()

    for run in paragraph:
        if _local(run.tag) != "run":
            continue

        for child in run:
            name = _local(child.tag)

            if name == "t":
                buffer.append("".join(child.itertext()))
            elif name == "tbl":
                flush()
                lines.extend(_hwpxTable(child))

    flush()

    return lines


def _hwpxCell(cell: ElementTree.Element) -> str:
    parts: list[str] = []

    for subList in cell:
        if _local(subList.tag) != "subList":
            continue

        for paragraph in subList:
            if _local(paragraph.tag) == "p":
                parts.extend(_hwpxParagraph(paragraph))

    return " ".join(" ".join(parts).split())


def _hwpxTable(table: ElementTree.Element) -> list[str]:
    lines = []

    for row in table:
        if _local(row.tag) != "tr":
            continue

        cells = [_hwpxCell(cell) for cell in row if _local(cell.tag) == "tc"]

        if any(cells):
            lines.append(" | ".join(cells))

    return lines


def hwpxParagraphs(path: Path) -> list[str]:
    paragraphs: list[str] = []

    with zipfile.ZipFile(path) as archive:
        names = sorted(
            (
                name
                for name in archive.namelist()
                if re.fullmatch(r"Contents/section\d+\.xml", name)
            ),
            key=_sectionNumber,
        )

        if not names:
            raise UnsupportedHwp(f"{path.name}: no HWPX sections found")

        for name in names:
            root = ElementTree.fromstring(archive.read(name))

            for paragraph in root:
                if _local(paragraph.tag) == "p":
                    paragraphs.extend(_hwpxParagraph(paragraph))

    return paragraphs
