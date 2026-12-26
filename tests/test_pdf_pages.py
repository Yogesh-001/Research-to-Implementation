"""Verify actual PDF page selection independently of API dependencies."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("pymupdf"), "Install PyMuPDF")
class PDFPageTests(unittest.TestCase):
    def test_text_only_and_explicit_page_render(self):
        import pymupdf
        from pipeline.pdf_ingestion import PDFIngestion
        with tempfile.TemporaryDirectory() as temp:
            filename = Path(temp) / "synthetic.pdf"
            with pymupdf.open() as doc:
                for n in range(1, 4):
                    page = doc.new_page()
                    page.insert_text((40, 40), f"Research page number {n}")
                doc.save(filename)
            with PDFIngestion(filename) as pdf:
                default = pdf.get_ingestion_payload()
                self.assertEqual(default["page_count"], 3)
                self.assertEqual(default["page_images"], [])
                self.assertEqual(default["image_pages"], [])
                self.assertIn("Research page number 3", default["pages"][2])
                selected = pdf.get_ingestion_payload(image_pages=[3, 1])
                self.assertEqual(selected["image_pages"], [3, 1])
                self.assertEqual(len(selected["page_images"]), 2)
                self.assertEqual(selected["page_images"][0], pdf.extract_page_images(image_pages=[3])[0])
                with self.assertRaises(ValueError):
                    pdf.get_ingestion_payload(image_pages=[4])
