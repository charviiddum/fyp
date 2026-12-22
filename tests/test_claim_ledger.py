"""The claim ledger: copies count once, rows are versioned, and an edit that independent sources contradict is held."""
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from contracts.models import Claim, Edge, Fact, Node
from p1_data.graph_store import BiTemporalGraph
from p1_data.provenance import EditGenerator, ProvenanceLog
from p3_optimization.claim_ledger import (ClaimLedger, LinkLineage, NoLineage, RecordedLineage, WordingLineage,
                                          claim_value, document_of, statement_tokens, wording_similarity)
from tests.test_linked_loop import AT, PAGE, TestLinkedLoop as _Loop

ROOT = Path(__file__).resolve().parent.parent
KEY = ("checkout_page", "latency_p99")
SENT = "The p99 latency target is 270 ms."
COPIES = {"a#c0": "FYI: The p99 latency target is 270 ms.", "b#c0": "Reminder for the team — the p99 latency target is 270 ms."}
OWN = "Checkout page contract annex. Latency may reach at most 270 ms (p99), signed on both sides."


def fact(cid, text, value="270 ms", **kw):
    lo = text.index(value)
    return Fact(f"{cid}:f", *KEY, value, "NUMERIC", float(value.split()[0]), "ms", "slack", cid, t_created=AT,
                span=(lo, lo + len(value)), **kw)


def store(texts):
    g = BiTemporalGraph()
    for cid, t in texts.items():
        g.add_node(Node(cid, "CHUNK", "slack", "sre", t, t_created=AT))
        g.add_fact(fact(cid, t))
    return g


class TestRows(unittest.TestCase):
    def test_wording_masks_the_value_and_ignores_prefixes(self):
        toks = lambda t, v: statement_tokens(t, (t.index(v), t.index(v) + len(v)))  # noqa: E731
        self.assertEqual(wording_similarity(toks(SENT, "270 ms"), toks("Heads up. The p99 latency target is 0.27 seconds.",
                                                                       "0.27 seconds")), 1.0)
        self.assertLess(wording_similarity(toks(SENT, "270 ms"), toks(OWN, "270 ms")), 0.6)
        # naming the same subject is not copying
        a, b = "Annex for the checkout page billing service: 270 ms.", "Checkout page billing service, my notes, 270 ms."
        cut = lambda t: statement_tokens(t, (t.index("270"), t.index("270") + 6), "checkout_page_billing_service")  # noqa: E731
        self.assertGreater(wording_similarity(toks(a, "270 ms"), toks(b, "270 ms")), 0.6)
        self.assertEqual(wording_similarity(cut(a), cut(b)), 0.0)
        self.assertEqual(wording_similarity(toks("270 ms", "270 ms"), toks("270 ms", "270 ms")), 0.0)  # a bare value

    def test_copies_count_once(self):
        g = store({"page#c0": SENT, "page#c1": "Page 2 says 270 ms again.", **COPIES, "own#c0": OWN})
        facts = g.all_facts()
        c = ClaimLedger(g).claim(facts)
        self.assertEqual(c.support, 2)
        self.assertEqual(c.holders, ("a#c0", "b#c0", "own#c0", "page#c0", "page#c1"))
        self.assertEqual(ClaimLedger(g, NoLineage()).claim(facts).support, 4)      # one document still counts once
        self.assertEqual(document_of("page#c12"), "page")
        self.assertNotEqual(document_of("xs:page#c1:2"), document_of("xs:page#c1:3"))   # two planted copies

    def test_recorded_and_link_lineage(self):
        g = store({"page#c0": SENT, **COPIES, "own#c0": OWN})
        gen, log = EditGenerator(seed=1), ProvenanceLog()
        gen.record(log, "a#c0", "slack", "COPY", AT, parent="page#c0")
        gen.record(log, "b#c0", "slack", "COPY", AT, parent="a#c0")
        self.assertEqual(ClaimLedger(g, RecordedLineage(log)).claim(g.all_facts()).support, 2)
        g.add_edge(Edge("e", "page#c0", "a#c0", "CONTAINS", 1.0))
        self.assertEqual(ClaimLedger(g, LinkLineage(g)).claim(g.all_facts()).support, 3)

    def test_one_value_written_two_ways_is_one_claim(self):
        f = fact("x", "270 ms")
        g = Fact(**{**f.__dict__, "value": "270.00000000000006 ms", "numeric_value": 0.27 * 1000})
        self.assertEqual(claim_value(f), claim_value(g))

    def test_rows_are_versioned_forked_and_saved(self):
        g = store({"page#c0": SENT, **COPIES})
        led = ClaimLedger(g)
        later = AT + timedelta(days=1)
        self.assertEqual(led.build(AT), 1)
        self.assertEqual(led.build(later), 0)                                       # nothing changed, nothing written
        g.add_node(Node("own#c0", "CHUNK", "slack", "sre", OWN, t_created=later))
        g.add_fact(fact("own#c0", OWN))
        h = g.fork()
        self.assertEqual(led.refresh([KEY], later), 1)
        self.assertEqual([c.support for c in g.claims(KEY)], [2])
        self.assertEqual([c.support for c in g.snapshot(AT).claims(KEY)], [1])      # what the ledger said before
        self.assertEqual([c.support for c in h.claims(KEY)], [1])                   # the fork did not move
        with tempfile.TemporaryDirectory() as d:
            g.save(Path(d) / "g.sqlite")
            back = BiTemporalGraph.load(Path(d) / "g.sqlite")
        self.assertEqual(back._claims, g._claims)
        for c in ("page#c0", "a#c0", "b#c0", "own#c0"):
            g.set_retrievable(c, False)
        led.refresh([KEY], later + timedelta(days=1))
        self.assertEqual(g.claims(KEY), [])
        self.assertEqual(len(g.claims(KEY, as_of=later)), 1)

    def test_a_store_saved_before_the_ledger_still_loads(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.sqlite"
            store({"page#c0": SENT}).save(p)
            con = sqlite3.connect(p)
            con.execute("DROP TABLE claim")
            con.commit()
            con.close()
            self.assertEqual(BiTemporalGraph.load(p).claims(), [])


class TestLedgerInTheLoop(_Loop):
    """Inherits the store and worker helpers; the inherited tests are switched off below."""

    def run_with(self, extra, ledger=True, new="The p99 latency target is 400 ms.", **kw):
        g, bm25, pipe = self.store()
        for cid, (t, src) in extra.items():
            g.add_node(Node(cid, "CHUNK", src, "sre", t, t_created=AT))
            bm25.update(cid, t)
        if ledger:
            pipe.ledger = ClaimLedger(g, registry=self.s.registry, **kw)
        _, out = self.run_worker(g, bm25, pipe, self.change(new))
        return g, bm25, pipe, out

    def test_copies_alone_never_hold_an_update(self):
        g, _, _, out = self.run_with({})
        self.assertEqual((out.disputes, out.contested_by), ([], []))
        self.assertTrue(out.linked_facts)
        self.assertNotIn("270", " ".join(n.content for n in g.nodes("CHUNK", retrievable_only=True)
                                          if n.artifact_id in ("copy#c0", "drive#c0")))
        self.assertEqual([c.value for c in g.claims(KEY)], ["400 ms"])

    def test_counting_artifacts_would_hold_it(self):
        *_, out = self.run_with({}, lineage=NoLineage(), require_name=False)
        self.assertEqual(len(out.disputes[0].against), 2)
        self.assertEqual(out.linked_facts, [])

    def test_an_independent_source_holds_the_edit_for_review(self):
        g, bm25, pipe, out = self.run_with({"own#c0": (OWN, "slack")})
        self.assertEqual(out.contested_by, ["own#c0"])                    # a chat message, far below the page's tier
        self.assertIn("270 ms", g.get_node("copy#c0").content)
        self.assertTrue(g.get_node("copy#c0").retrievable)
        self.assertIn("copy#c0", {c.artifact_id for c in out.review_queue})
        rows = {c.value: c for c in g.claims(KEY)}
        self.assertEqual({v: c.disputed for v, c in rows.items()}, {"270 ms": True, "400 ms": True})
        self.assertEqual((rows["270 ms"].support, rows["400 ms"].support), (2, 1))   # the page's old line + the annex
        self.assertNotIn("page#c0", rows["270 ms"].holders)
        # a later change elsewhere leaves the dispute open; a decision closes it
        pipe.ledger.commit(["page#c0"], [], [], AT + timedelta(days=1))
        self.assertTrue(all(c.disputed for c in g.claims(KEY)))
        pipe.ledger.refresh([KEY], AT + timedelta(days=2))
        self.assertEqual([(c.value, c.disputed) for c in g.claims(KEY)], [("400 ms", False)])

    def test_a_held_edit_repairs_no_other_document_even_without_a_link(self):
        """A source the extractor can already compare is held back as well, not only the linked copies."""
        named = Fact(**{**fact("own#c0", OWN).__dict__, "source_id": "jira", "domain": "sre"})
        for ledger in (False, True):
            g, bm25, pipe = self.store()
            g.add_node(Node("own#c0", "CHUNK", "jira", "sre", OWN, t_created=AT))
            bm25.update("own#c0", OWN)
            g.add_fact(named)
            pipe.ledger = ClaimLedger(g) if ledger else None
            _, out = self.run_worker(g, bm25, pipe, self.change())
            acted = {p.artifact_id for p in out.plans if p.action != "RETAIN"}
            self.assertEqual("own#c0" in acted, not ledger)
            self.assertEqual("copy#c0" in acted, not ledger)
            self.assertIn("400 ms", g.get_node("page#c0").content)            # the page itself keeps its edit

    def test_a_statement_that_names_nothing_is_not_evidence(self):
        text = OWN.replace("Checkout page contract annex", "Signed today")
        g, _, pipe, out = self.run_with({"own#c0": (text, "slack")})
        self.assertEqual(out.disputes, [])
        self.assertFalse(pipe.ledger.names("own#c0", KEY[0]))
        g.add_node(Node("own", "DOCUMENT", "slack", "sre", "Checkout page contract", t_created=AT))
        self.assertTrue(pipe.ledger.names("own#c0", KEY[0]))                       # the title may name it instead

    def test_the_new_value_can_be_confirmed_too(self):
        new = "Checkout page amendment. Finance accepts at most 400 ms from now on for latency (p99)."
        *_, out = self.run_with({"own#c0": (OWN, "slack"), "new#c0": (new, "gmail")})
        self.assertEqual(out.disputes, [])                                 # one against one
        self.assertTrue(out.linked_facts)

    def test_min_independent(self):
        *_, out = self.run_with({"own#c0": (OWN, "slack")}, min_independent=2)
        self.assertEqual(out.disputes, [])
        with self.assertRaises(ValueError):
            ClaimLedger(BiTemporalGraph(), min_independent=0)

    def test_planning_writes_no_rows(self):
        g, bm25, pipe = self.store()
        pipe.ledger = ClaimLedger(g)
        pipe.apply_detected(self.change(), AT, AT)
        from tests.test_linked_loop import plan_kw
        pipe.plan_change(self.change().event, AT, [], **plan_kw(self.s, g, bm25))
        self.assertEqual(g.claims(), [])


for _name in [n for n in dir(_Loop) if n.startswith("test_")]:
    setattr(TestLedgerInTheLoop, _name, None)
del _Loop


class TestLedgerScript(unittest.TestCase):
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            xs, out = Path(d) / "xs", Path(d) / "ledger"
            for cmd in (["scripts.run_cross_source", "--synthetic", "--cases", "6", "--out", str(xs)],
                        ["scripts.run_claim_ledger", "--synthetic", "--data", str(xs), "--out", str(out), "--seeds", "41",
                         "--dev-seeds", "12", "--cases", "3", "--dev-cases", "2", "--count-cases", "4", "--epochs", "3",
                         "--rsage-seeds", "0", "--act-threshold", "0"]):
                r = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=600)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            res = json.loads((out / "claim_ledger_summary.json").read_text())
        for table in res["counting"]["heldout"].values():
            self.assertEqual(table["recorded"]["count_exact"], 1.0)
        for lv, table in res["loop"]["heldout"].items():
            if lv != "0":
                self.assertGreater(table["+ ledger (recorded)"]["held_by_ledger"], 0)
            else:
                self.assertGreater(table["+ count artifacts"]["held_by_ledger"], 0)


if __name__ == "__main__":
    unittest.main()
