"""Synthetic model outputs only. Storage, retrieval and state transitions are real."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from src.chunker import TextChunker
from src.workflow import Ingest, Query, Limits, INDEX, HYBRID, VECTOR, generate, run, open_services


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.ctx = self.enterContext(open_services(folder, Limits(passages=2)))
        self.ctx.language = Mock()
        self.ctx.embeddings = Mock()
        self.ctx.embeddings.embed_query.return_value = self.vector(1)

    def vector(self, value):
        return [value, 1] + [0] * (self.ctx.store.dimension - 2)

    def add(self, name, subject, relation, obj, value, quote=None):
        self.ctx.language.extract.side_effect = lambda text: [
            dict(subject=subject, relation=relation, object=obj, quote=quote or text)
        ]
        self.ctx.embeddings.embed_documents.return_value = [self.vector(value)]
        return run(Ingest(f"demo/{name}.txt"), self.ctx, INDEX)

    def test_two_hops_and_delete(self):
        self.add("projects", "Project Atlas", "owned by", "Payments team", 1)
        self.add("orbit", "Project Orbit", "owned by", "Growth team", .8)
        lead = self.add("teams", "Payments team", "led by", "Maya Chen", -1)
        q = Query("Who leads the team that owns Project Atlas?")
        baseline = run(q, self.ctx, VECTOR)
        result = run(q, self.ctx, HYBRID)
        self.assertEqual([p["filename"] for p in baseline.passages], ["projects.txt","orbit.txt"])
        self.assertEqual([p["filename"] for p in result.passages], ["projects.txt","teams.txt"])
        self.assertEqual(len(result.paths[0]), 2)
        self.ctx.language.answer.return_value = {"answer": "Maya Chen", "citations": [1,3]}
        self.assertEqual(generate(result, self.ctx).citations, (1,3))
        self.ctx.language.answer.return_value["citations"] = [999]
        self.assertFalse(generate(result, self.ctx).citations)
        self.ctx.store.delete_document(lead.receipt["document_id"])
        self.assertEqual(len(run(q, self.ctx, HYBRID).paths[0]), 1)

    def test_skips_unsupported_facts_and_keeps_the_passage(self):
        def extract(text):
            supported = dict(subject="Project Atlas", relation="owned by",
                             object="Payments team", quote=text)
            return [supported, {**supported, "quote": "invented"},
                    {**supported, "subject": "coding AI"}]

        self.ctx.language.extract.side_effect = extract
        self.ctx.embeddings.embed_documents.return_value = [self.vector(1)]
        self.ctx.report = Mock()
        state = run(Ingest("demo/projects.txt"), self.ctx, INDEX)

        self.assertEqual(state.receipt["status"], "success")
        self.assertEqual(len(state.batches[0]), 1)
        self.assertEqual(self.ctx.store.db.execute("SELECT count(*) FROM facts").fetchone()[0], 1)
        result = run(Query("Project Atlas"), self.ctx, VECTOR)
        self.assertEqual(result.passages[0]["filename"], "projects.txt")
        self.ctx.report.assert_any_call("Skipped 2 unsupported fact(s) from passage 1")

    def test_rollback_and_retry(self):
        args = ("projects", "Project Atlas", "owned by", "Payments team", 1)
        self.ctx.store.db.execute("""
            CREATE TRIGGER reject_fact BEFORE INSERT ON facts
            BEGIN SELECT RAISE(ABORT, 'write failed'); END
        """)
        with self.assertRaisesRegex(RuntimeError, "write failed"):
            self.add(*args)
        self.assertEqual(self.ctx.store.list_documents(), [])
        self.ctx.store.db.execute("DROP TRIGGER reject_fact")
        self.assertEqual(self.add(*args).receipt["status"], "success")
        self.assertEqual(self.add(*args).trace, ("load",))

    def test_heading_retrieves_continuation_outside_semantic_hits(self):
        self.add("orbit", "Project Orbit", "owned by", "Growth team", 1)
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "checklist.txt"
        path.write_text("PHASE 7 / RELEASE CHECKLIST\nRecord the baseline.\nReview the measurements.")
        self.ctx.chunker = TextChunker(chunk_size=45, overlap=0)
        self.ctx.language.extract.side_effect = None
        self.ctx.language.extract.return_value = []
        self.ctx.embeddings.embed_documents.return_value = [self.vector(.8), self.vector(-1)]
        run(Ingest(str(path)), self.ctx, INDEX)

        query = run(Query("What do we do in phase 7?"), self.ctx, HYBRID)
        self.assertEqual([hit["chunk_id"] for hit in query.hits], [1, 2])
        self.assertEqual([passage["chunk_id"] for passage in query.passages], [2, 3])

    def test_checklist_preserves_separate_actions_on_the_same_day(self):
        state = Query("What are the steps in phase 7?", section_matched=True, passages=(
            {"chunk_id": 1, "content": "Day 1 · Record baseline\nDay 1 · Verify sensors"},
            {"chunk_id": 2, "content": "Day 1 · Verify sensors\nDay 2 · Review results"},
        ))
        result = generate(state, self.ctx)
        self.assertEqual(result.answer.splitlines(), [
            "- Day 1 · Record baseline", "- Day 1 · Verify sensors", "- Day 2 · Review results"
        ])
        self.assertEqual(result.citations, (1, 2))
        self.ctx.language.answer.assert_not_called()

    def test_extension(self):
        def count(state, services):
            return replace(state, extras={**state.extras, "count": len(state.passages)})
        state = Query("anything")
        result = run(state, self.ctx, (*HYBRID, count))
        self.assertEqual(result.extras["count"], 0)
        self.assertEqual(state.extras, {})
