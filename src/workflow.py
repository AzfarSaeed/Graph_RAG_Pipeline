"""Each function takes the current request state and shared services."""
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, TypeVar, Iterable
import os
import re

import numpy as np
from .chunker import TextChunker, DocumentChunk
from .document_loader import DocumentLoader, LoadedDocument
from .embedding_engine import OllamaEmbeddingEngine
from .vector_store import FAISSVectorStore
from .graph import Graph, Limits, grounded_fact
from .language import Language


@dataclass(frozen=True, kw_only=True)
class State:
    trace: tuple[str, ...] = ()
    extras: dict = field(default_factory=dict)
    done: bool = False


@dataclass(frozen=True)
class Ingest(State):
    path: str
    digest: str = ""
    document: LoadedDocument | None = None
    chunks: tuple[DocumentChunk, ...] = ()
    vectors: np.ndarray | None = None
    batches: tuple = ()
    receipt: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Query(State):
    question: str
    hits: tuple = ()
    paths: tuple = ()
    passages: tuple = ()
    section_matched: bool = False
    answer: str = ""
    citations: tuple[int, ...] = ()


@dataclass
class Services:
    store: FAISSVectorStore
    graph: Graph
    embeddings: OllamaEmbeddingEngine
    language: Language
    limits: Limits = field(default_factory=Limits)
    loader: DocumentLoader = field(default_factory=DocumentLoader)
    chunker: TextChunker = field(default_factory=TextChunker)
    report: Callable[[str], None] = field(default=lambda message: None)


S = TypeVar("S", bound=State)


def run(state: S, services: Services, steps: Iterable[Callable[[S, Services], S]]) -> S:
    for step in steps:
        if state.done:
            break
        try:
            updated = step(state, services)
            if not isinstance(updated, type(state)):
                raise TypeError("Step must return the same state type")
        except Exception as exc:
            raise RuntimeError(f"{step.__name__} failed: {exc}") from exc
        state = replace(updated, trace=state.trace + (step.__name__,))
    return state


def load(s: Ingest, ctx: Services):
    path = Path(s.path).expanduser()
    digest = ctx.store.calculate_file_hash(path)
    existing = ctx.store.db.execute(
        "SELECT id FROM documents WHERE file_hash=?", (digest,)
    ).fetchone()
    if existing:
        return replace(s, done=True, receipt={"status": "already_exists",
                                             "document_id": existing["id"]})
    return replace(s, digest=digest, document=ctx.loader.load(path))


def split(s: Ingest, ctx: Services):
    return replace(s, chunks=tuple(ctx.chunker.chunk_document(s.document)))


def extract(s: Ingest, ctx: Services):
    batches = []
    for index, chunk in enumerate(s.chunks, start=1):
        ctx.report(f"Extracting relationships from passage {index}/{len(s.chunks)} ({chunk.locator})")
        candidates = ctx.language.extract(chunk.text)
        accepted = [fact for fact in candidates if grounded_fact(fact, chunk.text) is not None]
        skipped = len(candidates) - len(accepted)
        if skipped:
            ctx.report(f"Skipped {skipped} unsupported fact(s) from passage {index}")
        batches.append(accepted)
    return replace(s, batches=tuple(batches))


def embed(s: Ingest, ctx: Services):
    ctx.report(f"Embedding {len(s.chunks)} passages")
    return replace(s, vectors=ctx.embeddings.embed_documents([c.text for c in s.chunks]))


def persist(s: Ingest, ctx: Services):
    ctx.report("Saving passages and graph, then rebuilding the search index")
    receipt = ctx.store.add_document(
        s.document, s.chunks, s.vectors, expected_hash=s.digest,
        after_insert=lambda doc_id: ctx.graph.write(doc_id, s.batches)
    )
    return replace(s, receipt=receipt)


def search(s: Query, ctx: Services):
    vector = ctx.embeddings.embed_query(s.question)
    hits = ctx.store.search(vector, top_k=ctx.limits.passages)
    return replace(s, hits=tuple(hits))


def expand(s: Query, ctx: Services):
    paths = ctx.graph.paths(s.question, s.hits, ctx.limits)
    return replace(s, paths=tuple(paths))


def heading_match(question, content):
    """Score explicit references to the start of an uppercase section heading."""
    question_words = " ".join(re.findall(r"\w+", question.casefold()))
    longest = 0
    for line in content.splitlines()[:8]:
        if not line.isupper():
            continue
        words = re.findall(r"\w+", line.casefold())
        for length in range(2, len(words) + 1):
            phrase = " ".join(words[:length])
            if f" {phrase} " not in f" {question_words} ":
                break
            longest = max(longest, length)
    return longest


def select(s: Query, ctx: Services):
    chosen = {}
    anchor = max(s.hits, key=lambda hit: heading_match(s.question, hit["content"]), default=None)
    section_matched = bool(anchor and heading_match(s.question, anchor["content"]))
    if section_matched:
        chosen.update(dict.fromkeys(ctx.graph.section_chunks(
            anchor["chunk_id"], ctx.limits.passages
        )))
    else:
        for path in s.paths:
            ids = dict.fromkeys(edge["chunk"] for edge in path)
            if 1 < len(path) and len(ids) <= ctx.limits.passages:
                chosen.update(ids)
                break
        for hit in s.hits:
            if len(chosen) >= ctx.limits.passages:
                break
            chosen[hit["chunk_id"]] = None
    passages = tuple(ctx.graph.passage(cid) for cid in chosen)
    supported = {}
    for path in s.paths:
        if all(edge["chunk"] in chosen for edge in path):
            signature = tuple(tuple(edge.values()) for edge in path)
            supported.setdefault(min(signature, signature[::-1]), path)
    return replace(s, passages=passages, paths=tuple(supported.values()),
                   section_matched=section_matched)


def section_outline(s: Query):
    if not s.section_matched or not re.search(r"\b(?:steps|tasks|checklist)\b", s.question, re.I):
        return None
    headings = {}
    for passage in s.passages:
        for line in passage["content"].splitlines():
            line = line.strip()
            if re.fullmatch(r"[A-Za-z]+ +\d+(?:[–-]\d+)? *[·:] *\S.*", line):
                headings.setdefault(line, passage["chunk_id"])
    if len(headings) < 2:
        return None
    return replace(s, answer="\n".join(f"- {line}" for line in headings),
                   citations=tuple(dict.fromkeys(headings.values())))


def generate(s: Query, ctx: Services):
    fallback = replace(s, answer="Insufficient supporting evidence.", citations=())
    if not s.passages:
        return fallback
    outline = section_outline(s)
    if outline is not None:
        return outline
    result = ctx.language.answer(s.question, s.passages)
    ids = result["citations"]
    allowed = {p["chunk_id"] for p in s.passages}
    if (not ids or not result["answer"].strip()
            or any(type(i) is not int or i not in allowed for i in ids)):
        return fallback
    return replace(s, answer=result["answer"], citations=tuple(dict.fromkeys(ids)))


INDEX = (load, split, extract, embed, persist)
VECTOR = (search, select)
HYBRID = (search, expand, select)


@contextmanager
def open_services(folder="storage/graph", limits=Limits()):
    folder = Path(folder)
    dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
    with closing(OllamaEmbeddingEngine(expected_dimensions=dimensions)) as embeddings:
        with closing(FAISSVectorStore(
            dimension=dimensions, embedding_model=embeddings.model,
            db_path=folder / "graph.db", index_path=folder / "graph.index"
        )) as store:
            language = Language(embeddings.base_url, os.getenv("CHAT_MODEL", "qwen2.5:7b"))
            yield Services(store, Graph(store.db), embeddings, language, limits)
