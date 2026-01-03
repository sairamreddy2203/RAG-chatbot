"""Document processing module for loading and chunking documents."""

import hashlib
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


@dataclass
class DocumentChunk:
    """Represents a chunk of a document with metadata."""
    text: str
    metadata: Dict[str, Any]
    chunk_id: str


class DocumentProcessor:
    """Handles document loading and chunking."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_document(self, file_path: Path) -> str:
        """Load document content based on file type."""
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(file_path)
        elif suffix == ".docx":
            return self._load_docx(file_path)
        elif suffix in {".txt", ".md"}:
            return self._load_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF document."""
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n\n".join(text_parts)

    def _load_docx(self, file_path: Path) -> str:
        """Load DOCX document."""
        from docx import Document

        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    def _load_text(self, file_path: Path) -> str:
        """Load text or markdown document."""
        return file_path.read_text(encoding="utf-8")

    def chunk_document(
        self,
        text: str,
        filename: str,
        file_path: str = ""
    ) -> List[DocumentChunk]:
        """Split document into chunks with metadata."""
        chunks = self.text_splitter.split_text(text)

        document_chunks = []
        for idx, chunk_text in enumerate(chunks):
            # Generate unique chunk ID
            chunk_id = self._generate_chunk_id(filename, idx, chunk_text)

            metadata = {
                "filename": filename,
                "file_path": file_path,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunk_size": len(chunk_text)
            }

            document_chunks.append(DocumentChunk(
                text=chunk_text,
                metadata=metadata,
                chunk_id=chunk_id
            ))

        return document_chunks

    def _generate_chunk_id(self, filename: str, index: int, text: str) -> str:
        """Generate a unique ID for a chunk."""
        content = f"{filename}_{index}_{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()

    def process_file(self, file_path: Path) -> List[DocumentChunk]:
        """Load and chunk a document file."""
        text = self.load_document(file_path)
        return self.chunk_document(
            text=text,
            filename=file_path.name,
            file_path=str(file_path)
        )

    def process_uploaded_file(
        self,
        file_content: bytes,
        filename: str,
        save_to_disk: bool = True
    ) -> List[DocumentChunk]:
        """Process an uploaded file from Streamlit."""
        # Save file if requested
        if save_to_disk:
            save_path = config.DOCUMENTS_DIR / filename
            save_path.write_bytes(file_content)
            file_path = save_path
        else:
            # Create temp file for processing
            import tempfile
            suffix = Path(filename).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_content)
                file_path = Path(tmp.name)

        return self.process_file(file_path)
