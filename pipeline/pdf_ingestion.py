"""
PDF Ingestion module using PyMuPDF to extract text and render page images as base64 PNGs.
Provides the input data payload for the Research Analyst agent.
"""

import base64
import pymupdf as fitz
from pathlib import Path
from typing import List, Dict, Any

class PDFIngestion:
    """Ingests a PDF file, extracting text and page images for vision models."""

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")
        self._doc = None

    def __enter__(self):
        self._doc = fitz.open(self.pdf_path)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._doc:
            self._doc.close()

    @property
    def page_count(self) -> int:
        if not self._doc:
            raise RuntimeError("PDF document is not open. Use with statement.")
        return len(self._doc)

    def extract_pages(self) -> List[str]:
        """Return raw extracted text in PDF order (one item per page)."""
        if self._doc is None:
            raise RuntimeError("PDF document is not open. Use with statement.")
        return [page.get_text() for page in self._doc]

    def extract_text(self) -> str:
        """Return page-labelled text for legacy component checks."""
        return "\n\n".join(
            f"--- Page {i} ---\n{text}" for i, text in enumerate(self.extract_pages(), 1)
        )

    def extract_page_images(self, max_pages: int = 3, dpi: int = 150, *, image_pages=None) -> List[str]:
        """
        Renders PDF pages as images and returns them as base64-encoded strings.
        Suitable for feeding directly into OpenAI GPT-4o API.
        """
        if not self._doc:
            raise RuntimeError("PDF document is not open. Use with statement.")
        
        base64_images = []
        numbers = list(range(1, min(max_pages, len(self._doc)) + 1)) if image_pages is None else list(image_pages)
        if (len(numbers) > 3 or any(type(n) is not int or not 1 <= n <= len(self._doc) for n in numbers)
                or len(set(numbers)) != len(numbers)):
            raise ValueError("select at most three distinct existing PDF pages")
        for number in numbers:
            page = self._doc[number - 1]
            # Set resolution zoom
            zoom = dpi / 72  # 72 is default PDF points per inch
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix)
            
            # Save pixmap as PNG in memory
            png_bytes = pix.tobytes("png")
            base64_str = base64.b64encode(png_bytes).decode("utf-8")
            base64_images.append(base64_str)
            
        return base64_images

    def get_ingestion_payload(self, max_pages: int = 0, *, image_pages=None) -> Dict[str, Any]:
        """
        Extracts both text and base64 page images and packages them into a payload.
        """
        pages = self.extract_pages()
        numbers = list(range(1, min(max_pages, len(pages)) + 1)) if image_pages is None else list(image_pages)
        return {
            "pages": pages,
            "text": "\n\n".join(f"--- Page {i} ---\n{text}" for i, text in enumerate(pages, 1)),
            "page_images": self.extract_page_images(image_pages=numbers),
            "image_pages": numbers,
            "filename": self.pdf_path.name,
            "page_count": self.page_count
        }