"""Korean OCR for scanned PDF pages and images.

pymupdf4llm decides per page whether OCR is needed (it ships a small
classifier for that) and accepts an `ocr_function` callback. Its bundled
RapidOCR backend uses the default Chinese/English recognizer, which cannot
read Hangul, so this module supplies the same callback backed by RapidOCR's
Korean PP-OCRv5 recognizer. Models download on first use.
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def getOcrEngine():
    from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    return RapidOCR(
        params={
            "Global.log_level": "warning",
            "Det.lang_type": LangDet.MULTI,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )


def recognize(image) -> list[tuple]:
    """Detect and read text: [(box, text, score), ...]."""
    result = getOcrEngine()(image)

    if result.boxes is None or result.txts is None or result.scores is None:
        return []

    return list(zip(result.boxes, result.txts, result.scores, strict=False))


def koreanOcr(page, dpi=150, pixmap=None, language=None, keep_ocr_text=False):
    """pymupdf4llm ocr_function: OCR the page and add an invisible text layer."""
    from pymupdf4llm.ocr.exec_ocr_interface import exec_ocr_full

    return exec_ocr_full(
        page,
        recognize,
        dpi=dpi,
        language=language,
        keep_ocr_text=keep_ocr_text,
    )
