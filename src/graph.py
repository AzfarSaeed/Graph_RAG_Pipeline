"""One row per supporting chunk and directed fact. Entities use normalized names."""
from dataclasses import dataclass
import re


def key(text):
    return " ".join(text.casefold().split())


def grounded_fact(fact, content):
    """Return the normalized fields when the passage supports their wording."""
    fields = ("subject", "relation", "object", "quote")
    if not isinstance(fact, dict) or any(
        not isinstance(fact.get(field), str) for field in fields
    ):
        return None
    subject, relation, obj = (key(fact[field]) for field in fields[:3])
    quote = fact["quote"].strip()
    if not all((subject, relation, obj, quote)) or quote not in content:
        return None
    normalized_quote = key(quote)
    if subject not in normalized_quote or obj not in normalized_quote:
        return None
    return subject, relation, obj, quote


@dataclass(frozen=True)
class Limits:
    hops: int = 2
    seeds: int = 6
    neighbors: int = 24
    beam: int = 24
    passages: int = 5

    def __post_init__(self):
        if min(vars(self).values()) < 1:
            raise ValueError("All retrieval limits must be positive")


class Graph:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS facts (
                chunk INTEGER REFERENCES chunks(id) ON DELETE CASCADE,
                subject TEXT, relation TEXT, object TEXT, quote TEXT,
                PRIMARY KEY(chunk, subject, relation, object, quote)
            );
            CREATE INDEX IF NOT EXISTS outgoing ON facts(subject);
            CREATE INDEX IF NOT EXISTS incoming ON facts(object);
        """)

    def write(self, document_id, batches):
        rows = self.db.execute(
            "SELECT id,content FROM chunks WHERE document_id=? ORDER BY chunk_index",
            (document_id,)
        ).fetchall()
        for row, facts in zip(rows, batches, strict=True):
            for fact in facts:
                values = grounded_fact(fact, row["content"])
                if values is None:
                    raise ValueError(f"Unverified graph fact in chunk {row['id']}")
                self.db.execute("INSERT OR IGNORE INTO facts VALUES (?,?,?,?,?)",
                                (row["id"], *values))

    def seeds(self, question, hits, limits):
        # Prefer explicit names. Fall back to entities from semantic matches.
        words = list(re.finditer(r"\w+", question))
        names = {key(question[a.start():b.end()])
                 for i, a in enumerate(words) for b in words[i:i+8]}
        found = []
        for name in sorted(names, key=lambda n: (-len(n), n)):
            if self.db.execute(
                "SELECT 1 FROM facts WHERE subject=? OR object=? LIMIT 1",
                (name, name)
            ).fetchone():
                found.append(name)
                if len(found) == limits.seeds:
                    break
        if found:
            return found
        for hit in hits:
            rows = self.db.execute(
                "SELECT subject,object FROM facts WHERE chunk=? LIMIT ?",
                (hit["chunk_id"], limits.neighbors)
            )
            for row in rows:
                found.extend(row)
        return list(dict.fromkeys(found))[:limits.seeds]

    def paths(self, question, hits, limits):
        # Traverse either way, preserving the original assertion direction.
        frontier = [((name,), []) for name in self.seeds(question, hits, limits)]
        candidates = []
        scores = {hit["chunk_id"]: hit["score"] for hit in hits}
        terms = set(re.findall(r"\w+", key(question)))

        def rank(path):
            relations = " ".join(edge["relation"] for edge in path)
            coverage = len(terms.intersection(re.findall(r"\w+", relations)))
            return coverage, max(scores.get(e["chunk"], -1) for e in path), len(path)

        cache = {}
        for _ in range(limits.hops):
            following = []
            for visited, path in frontier:
                node = visited[-1]
                if node not in cache:
                    cache[node] = self.db.execute("""
                        SELECT * FROM facts WHERE subject=? OR object=? LIMIT ?
                    """, (node, node, limits.neighbors)).fetchall()
                seen = set()
                for row in cache[node]:
                    edge = dict(row)
                    other = edge["object"] if node == edge["subject"] else edge["subject"]
                    signature = tuple(edge[k] for k in ("subject","relation","object","quote"))
                    if other in visited or signature in seen:
                        continue
                    seen.add(signature)
                    following.append((visited + (other,), path + [edge]))
            following.sort(key=lambda item: rank(item[1]), reverse=True)
            frontier = following[:limits.beam]
            candidates.extend(path for _, path in frontier)
            if not frontier:
                break
        return sorted(candidates, key=rank, reverse=True)

    def section_chunks(self, chunk, limit):
        """Read forward from a heading within its original source unit."""
        rows = self.db.execute("""
            SELECT c.id
            FROM chunks anchor JOIN chunks c
              ON c.document_id=anchor.document_id AND c.locator=anchor.locator
            WHERE anchor.id=? AND c.chunk_index>=anchor.chunk_index
            ORDER BY c.chunk_index
            LIMIT ?
        """, (chunk, limit))
        return [row["id"] for row in rows]

    def passage(self, chunk):
        row = self.db.execute("""
            SELECT c.id AS chunk_id,d.filename,c.locator,c.content
            FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id=?
        """, (chunk,)).fetchone()
        return dict(row)
