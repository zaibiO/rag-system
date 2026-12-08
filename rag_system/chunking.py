"""Split documents into overlapping chunks that respect natural text boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field

# Tried in order: paragraph, line, sentence, word. A piece that is still too long
# after the last separator is cut at a fixed width.
SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str = ""
    position: int = 0

    def render(self) -> str:
        """Text used for embedding and BM25: the title gives short chunks context."""
        return f"{self.title}\n{self.text}" if self.title else self.text


def _split(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    if not separators:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if not piece:
            continue
        if len(piece) > max_chars:
            pieces.extend(_split(piece, max_chars, rest))
        else:
            pieces.append(piece)
    return pieces


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Pack boundary-aligned pieces into chunks of at most ``max_chars``.

    Each new chunk starts with up to ``overlap`` characters from the end of the
    previous chunk (trimmed to a word boundary) so facts that straddle a
    boundary stay retrievable.
    """
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    pieces = _split(text.strip(), max_chars, SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > max_chars:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = tail if len(tail) + len(piece) <= max_chars else ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(
    documents: list[Document], max_chars: int = 800, overlap: int = 100
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        for i, text in enumerate(chunk_text(doc.text, max_chars, overlap)):
            chunks.append(
                Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, text=text, title=doc.title, position=i)
            )
    return chunks
