import os

from pptx import Presentation
from langchain_core.documents import Document


def load_pptx(file_path: str) -> list[Document]:
    filename = os.path.basename(file_path)
    try:
        prs = Presentation(file_path)
    except Exception as e:
        raise ValueError(f"Could not load PPTX {filename}: {str(e)}")

    docs = []
    for slide_number, slide in enumerate(prs.slides, start=1):
        text = "\n".join(
            shape.text_frame.text
            for shape in slide.shapes
            if shape.has_text_frame
        )
        if not text.strip():
            continue

        title = slide.shapes.title.text if slide.shapes.title else "Untitled"

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "slide": slide_number,
                    "title": title,
                    "file_type": "pptx",
                },
            )
        )

    return docs
