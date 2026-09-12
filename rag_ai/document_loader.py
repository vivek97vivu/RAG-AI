"""
Document Loader and Text Splitter module.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import os
import re


@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None


class RecursiveTextSplitter:
    """Recursively splits text by primary separators (paragraphs, sentences, spaces)."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        if not text:
            return []
        
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            if end < text_len:
                # Try to break at logical boundaries
                for sep in self.separators:
                    pos = text.rfind(sep, start, end)
                    if pos != -1 and pos > start:
                        end = pos + len(sep)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break
                
            start = max(start + 1, end - self.chunk_overlap)

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        split_docs = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for idx, chunk in enumerate(chunks):
                meta = doc.metadata.copy()
                meta["chunk_index"] = idx
                meta["source_id"] = doc.doc_id or "doc"
                split_docs.append(Document(page_content=chunk, metadata=meta))
        return split_docs


class DocumentLoader:
    """Loads documents from raw text or local files."""

    @staticmethod
    def load_from_text(text: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None) -> Document:
        return Document(page_content=text, metadata=metadata or {}, doc_id=doc_id)

    @staticmethod
    def load_from_file(file_path: str) -> Document:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        filename = os.path.basename(file_path)
        return Document(
            page_content=content,
            metadata={"source": file_path, "filename": filename},
            doc_id=filename,
        )
