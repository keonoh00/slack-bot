import zipfile

from app.ingest.hwp import (
    CTRL_TABLE,
    TAG_CTRL_HEADER,
    TAG_LIST_HEADER,
    TAG_PARA_TEXT,
    TAG_TABLE,
    decodeParaText,
    hwpxParagraphs,
    iterRecords,
    sectionParagraphs,
)

TAG_PARA_HEADER = 0x10 + 50


def record(tag: int, level: int, payload: bytes) -> bytes:
    if len(payload) >= 0xFFF:
        header = tag | (level << 10) | (0xFFF << 20)
        return (
            header.to_bytes(4, "little") + len(payload).to_bytes(4, "little") + payload
        )

    header = tag | (level << 10) | (len(payload) << 20)
    return header.to_bytes(4, "little") + payload


def unit(code: int) -> bytes:
    return code.to_bytes(2, "little")


def paraText(text: str) -> bytes:
    return text.encode("utf-16-le") + unit(13)


def inlineControl(code: int) -> bytes:
    # Eight UTF-16 units: the code, six units of data, the code again.
    return unit(code) + b"\x00" * 12 + unit(code)


def tableRecord(rowSizes: list[int]) -> bytes:
    rows = len(rowSizes)
    cols = max(rowSizes)
    return (
        (0).to_bytes(4, "little")
        + rows.to_bytes(2, "little")
        + cols.to_bytes(2, "little")
        + (0).to_bytes(2, "little")
        + b"\x00" * 8
        + b"".join(size.to_bytes(2, "little") for size in rowSizes)
        + (1).to_bytes(2, "little")
    )


def cell(text: str) -> bytes:
    return (
        record(TAG_LIST_HEADER, 2, b"\x00" * 40)
        + record(TAG_PARA_HEADER, 2, b"\x00" * 22)
        + record(TAG_PARA_TEXT, 3, paraText(text))
    )


def test_decode_skips_controls_and_keeps_text():
    payload = (
        "앞".encode("utf-16-le")
        + inlineControl(9)  # tab
        + "뒤".encode("utf-16-le")
        + inlineControl(11)  # table anchor (extended control)
        + unit(10)  # line break
        + "😀".encode("utf-16-le")  # surrogate pair
        + unit(13)
    )

    assert decodeParaText(payload) == "앞\t뒤\n😀"


def test_iter_records_reads_extended_size():
    big = b"x" * 5000
    data = record(TAG_PARA_TEXT, 1, big) + record(TAG_PARA_TEXT, 0, b"ab")

    records = list(iterRecords(data))

    assert [(tag, level, len(payload)) for tag, level, payload in records] == [
        (TAG_PARA_TEXT, 1, 5000),
        (TAG_PARA_TEXT, 0, 2),
    ]


def test_section_with_table_renders_rows():
    data = (
        record(TAG_PARA_HEADER, 0, b"\x00" * 22)
        + record(TAG_PARA_TEXT, 1, paraText("본문 문단"))
        + record(TAG_CTRL_HEADER, 1, CTRL_TABLE + b"\x00" * 40)
        + record(TAG_TABLE, 2, tableRecord([2, 2]))
        + cell("구분")
        + cell("2026년")
        + cell("목표")
        + cell("30%")
        + record(TAG_PARA_HEADER, 0, b"\x00" * 22)
        + record(TAG_PARA_TEXT, 1, paraText("다음 문단"))
    )

    assert sectionParagraphs(data) == [
        "본문 문단",
        "구분 | 2026년",
        "목표 | 30%",
        "다음 문단",
    ]


def test_table_caption_before_layout_is_a_paragraph():
    data = (
        record(TAG_CTRL_HEADER, 1, CTRL_TABLE + b"\x00" * 40)
        + record(TAG_LIST_HEADER, 2, b"\x00" * 30)
        + record(TAG_PARA_TEXT, 3, paraText("표 1. 연도별 예산"))
        + record(TAG_TABLE, 2, tableRecord([2]))
        + cell("2025")
        + cell("2026")
    )

    assert sectionParagraphs(data) == ["표 1. 연도별 예산", "2025 | 2026"]


def test_table_with_unexpected_layout_lists_cells():
    data = (
        record(TAG_CTRL_HEADER, 1, CTRL_TABLE + b"\x00" * 40)
        + record(TAG_TABLE, 2, tableRecord([2, 2]))
        + cell("a")
        + cell("b")
        + cell("c")
    )

    assert sectionParagraphs(data) == ["a", "b", "c"]


SECTION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section"
        xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">
  <hp:p><hp:run><hp:t>{first}</hp:t></hp:run></hp:p>
  <hp:p>
    <hp:run><hp:t>표 앞 <hp:tab/>문장</hp:t>
      <hp:tbl>
        <hp:tr>
          <hp:tc><hp:subList><hp:p><hp:run><hp:t>구분</hp:t></hp:run></hp:p></hp:subList></hp:tc>
          <hp:tc><hp:subList><hp:p><hp:run><hp:t>목표</hp:t></hp:run></hp:p></hp:subList></hp:tc>
        </hp:tr>
        <hp:tr>
          <hp:tc><hp:subList><hp:p><hp:run><hp:t>2026년</hp:t></hp:run></hp:p></hp:subList></hp:tc>
          <hp:tc><hp:subList><hp:p><hp:run><hp:t>30%</hp:t></hp:run></hp:p></hp:subList></hp:tc>
        </hp:tr>
      </hp:tbl>
    </hp:run>
    <hp:run><hp:t>표 뒤</hp:t></hp:run>
  </hp:p>
</hs:sec>
"""


def test_hwpx_paragraphs_and_tables(tmp_path):
    path = tmp_path / "doc.hwpx"

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/hwp+zip")
        archive.writestr(
            "Contents/section10.xml", SECTION_XML.format(first="열 번째 구역")
        )
        archive.writestr(
            "Contents/section2.xml", SECTION_XML.format(first="두 번째 구역")
        )

    paragraphs = hwpxParagraphs(path)

    assert paragraphs[:5] == [
        "두 번째 구역",
        "표 앞 문장",
        "구분 | 목표",
        "2026년 | 30%",
        "표 뒤",
    ]
    assert paragraphs[5] == "열 번째 구역"
