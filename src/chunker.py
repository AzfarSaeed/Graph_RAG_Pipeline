from dataclasses import dataclass
from typing import List

from src.document_loader import LoadedDocument


@dataclass
class DocumentChunk:
    filename: str
    file_path: str
    file_type: str
    locator: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int


class TextChunker:

    def __init__(
        self,
        chunk_size: int = 1200,
        overlap: int = 200
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and "
                "smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

    def find_boundary(self, text, start, end):

        search_start = start + int(
            (end - start) * 0.65
        )

        separators = [
            "\n\n", "\n", ". ", "? ",
            "! ", "; ", ": ", " "
        ]

        for separator in separators:

            position = text.rfind(
                separator,
                search_start,
                end
            )

            if position >= search_start:
                return position + len(separator)

        return end

    # NEW: Align overlap with a word boundary.
    def find_overlap_start(self, text, previous_start, end):

        target = max(
            previous_start + 1,
            end - self.overlap
        )

        if target >= end:
            return end

        # Search forward for the next whitespace.
        candidate = target

        while (
            candidate < end
            and not text[candidate].isspace()
        ):
            candidate += 1

        if candidate < end:

            while (
                candidate < end
                and text[candidate].isspace()
            ):
                candidate += 1

            return candidate

        # If no forward boundary exists, search backward.
        candidate = target

        while (
            candidate > previous_start
            and not text[candidate - 1].isspace()
        ):
            candidate -= 1

        if candidate > previous_start:
            return candidate

        return target

    def split_text(self, text):

        text = text.replace(
            "\r\n", "\n"
        ).replace("\r", "\n").strip()

        if not text:
            return []

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:

            hard_end = min(
                start + self.chunk_size,
                text_length
            )

            end = hard_end

            if hard_end < text_length:

                end = self.find_boundary(
                    text,
                    start,
                    hard_end
                )

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": end
                })

            if end >= text_length:
                break

            # NEW: Avoid splitting words at overlap boundaries.
            next_start = self.find_overlap_start(
                text,
                start,
                end
            )

            if next_start <= start:
                next_start = end

            start = next_start

        return chunks

    def chunk_document(
        self,
        document: LoadedDocument
    ) -> List[DocumentChunk]:

        document_chunks = []
        global_chunk_index = 1

        for unit in document.units:

            chunks = self.split_text(unit.text)

            for chunk in chunks:

                document_chunks.append(
                    DocumentChunk(
                        filename=document.filename,
                        file_path=document.file_path,
                        file_type=document.file_type,
                        locator=unit.locator,
                        chunk_index=global_chunk_index,
                        text=chunk["text"],
                        start_char=chunk["start_char"],
                        end_char=chunk["end_char"]
                    )
                )

                global_chunk_index += 1

        return document_chunks


if __name__ == "__main__":

    import sys

    from src.document_loader import DocumentLoader

    if len(sys.argv) != 2:
        print(
            "Usage: python -m src.chunker <file_path>"
        )
        sys.exit(1)

    try:

        loader = DocumentLoader()
        document = loader.load(sys.argv[1])

        chunker = TextChunker(
            chunk_size=500,
            overlap=100
        )

        chunks = chunker.chunk_document(document)

        print("\nCHUNKING SUCCESSFUL")
        print("-------------------")
        print("Filename:", document.filename)
        print("Chunk size:", chunker.chunk_size)
        print("Overlap:", chunker.overlap)
        print("Total chunks:", len(chunks))

        for chunk in chunks:

            print("\nChunk:", chunk.chunk_index)
            print("Characters:", len(chunk.text))
            print("Location:", chunk.locator)
            print("Content:", chunk.text[:200])

    except Exception as error:

        print("ERROR:", error)
        sys.exit(1)
