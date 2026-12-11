import os
import pytesseract
import pymupdf
from PIL import Image
from pypdf import PdfReader
from docx import Document


# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_pdf_text(file_path):
    """
    First try normal PDF text extraction.
    If the PDF is scanned/image-based, use OCR.
    """

    text = ""

    # -----------------------------------
    # 1. Try normal PDF text extraction
    # -----------------------------------
    try:
        reader = PdfReader(file_path)

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    except Exception:
        text = ""

    text = text.strip()

    # -----------------------------------
    # 2. If text exists, return it
    # -----------------------------------
    if text:
        return text

    # -----------------------------------
    # 3. Scanned PDF → OCR
    # -----------------------------------
    ocr_text = ""

    try:
        pdf_document = pymupdf.open(file_path)

        for page in pdf_document:

            # Render PDF page as image
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2)
            )

            image = Image.frombytes(
                "RGB",
                [pixmap.width, pixmap.height],
                pixmap.samples
            )

            # OCR
            page_text = pytesseract.image_to_string(
                image,
                lang="eng"
            )

            if page_text.strip():
                ocr_text += page_text + "\n"

        pdf_document.close()

    except Exception as e:
        raise RuntimeError(
            f"OCR failed: {str(e)}"
        )

    return ocr_text.strip()


def extract_docx_text(file_path):
    """
    Extract text from DOCX resume.
    """

    document = Document(file_path)

    text = ""

    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            text += paragraph.text + "\n"

    return text.strip()


def extract_resume_text(file_path):
    """
    Extract resume text from PDF or DOCX.

    PDF:
        Normal text PDF → pypdf
        Scanned PDF → Tesseract OCR

    DOCX:
        python-docx
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "Resume file not found."
        )

    extension = os.path.splitext(
        file_path
    )[1].lower()

    if extension == ".pdf":

        return extract_pdf_text(
            file_path
        )

    elif extension == ".docx":

        return extract_docx_text(
            file_path
        )

    else:

        raise ValueError(
            "Unsupported resume format. "
            "Please use PDF or DOCX."
        )


if __name__ == "__main__":

    file_path = input(
        "Enter resume file path: "
    ).strip()

    try:

        resume_text = extract_resume_text(
            file_path
        )

        print("\n==============================")
        print("RESUME TEXT")
        print("==============================")

        print(resume_text)

        print("\n==============================")
        print(
            "Text extraction successful."
        )
        print("==============================")

        print(
            "\nTEXT LENGTH:",
            len(resume_text)
        )

    except Exception as e:

        print(
            "\nError:",
            e
        )