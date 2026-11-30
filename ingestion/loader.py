
from pathlib import Path
import logging
import pymupdf

from ingestion.text_quality import inspect_text

logger = logging.getLogger(__name__)


def validate_extracted_text(
    text: str,
    page_number: int
) -> None:
    """
    Detect potentially corrupted characters.
    Preserve the original extracted text.
    """

    result = inspect_text(text)

    for finding in result["findings"]:

        logger.warning(
            "Potential extraction issue | "
            "Page: %s | "
            "Position: %s | "
            "Sequence: %r | "
            "Context: %r",
            page_number,
            finding["position"],
            finding["sequence"],
            finding["context"],
        )


def load_pdf(pdf_path: str) -> list[dict]:
    """
    Extract PDF text and preserve page-level metadata.

    Suspicious characters are detected and logged.
    Original extracted text is preserved.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if not path.is_file():
        raise ValueError(
            f"Expected a PDF file, received: {path}"
        )

    documents = []

    try:
        with pymupdf.open(path) as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    f"Encrypted PDF requires authentication: {path}"
                )

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if not text:
                    logger.warning(
                        "No extractable text found on page %s of %s",
                        page_number,
                        path.name,
                    )
                    continue

                validate_extracted_text(text, page_number)

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": path.name,
                        "page": page_number,
                    },
                })

    except pymupdf.FileDataError as exc:
        raise ValueError(
            f"Unable to read PDF: {path}"
        ) from exc

    logger.info(
        "Successfully extracted %s pages from %s",
        len(documents),
        path.name,
    )

    return documents
