"""Roadmap step 8: RAGBench documents (E4), TemporalWiki loader + E5 experiment, entity-value UPDATE."""
import io
import json
import tempfile
import unittest
import zipfile
from datetime import datetime
from pathlib import Path

from contracts.models import Fact
from p1_data.executor import rewrite_by_fact
from p1_data.loaders.ragbench import documents_from_examples
from p1_data.loaders.temporalwiki import FactChange, load_probes, pair_changes
from eval.temporal_eval import TemplateExtractor, _sentence, run_temporal

T = datetime(2026, 3, 1)
LONG = "Technote: configuring the gateway. " * 10


class TestRagbench(unittest.TestCase):
    def test_documents_deduplicated_and_mapped(self):
        exs = [{"documents": [LONG, "short"]}, {"documents": [LONG, LONG + " v2"]}]
        docs = documents_from_examples(exs, source="confluence")
        self.assertEqual(len(docs), 2)                                  # LONG once, LONG+v2 once, 'short' dropped
        self.assertTrue(all(d.source_type == "confluence" and d.doc_id.startswith("rb_") for d in docs))


class TestTemporalWikiLoader(unittest.TestCase):
    def _zip(self, d):
        path = Path(d) / "probes.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("TWiki_Probes/0809/unchanged.json", json.dumps(
                [{"subject": "Ruritania", "relation": "head of government", "object": "Anna Berg"},
                 {"subject": "FC Volta", "relation": "head coach", "object": "Lena Fox"}]))
            buf = io.StringIO()
            buf.write("sub,rel,obj\nRuritania,head of government,Karl Moss\nNowhere,capital,X Town\n")
            z.writestr("TWiki_Probes/0910/changed.csv", buf.getvalue())
        return path

    def test_load_and_pair_old_values(self):
        with tempfile.TemporaryDirectory() as d:
            triples = load_probes(self._zip(d))
            self.assertEqual(len(triples), 4)
            self.assertEqual({(t.period, t.changed) for t in triples}, {("0809", False), ("0910", True)})
            ch = pair_changes(triples)
            self.assertEqual([(c.subject, c.old, c.new) for c in ch], [("Ruritania", "Anna Berg", "Karl Moss")])


class TestTemplateExtractor(unittest.TestCase):
    def test_all_copy_variants_and_tricky_names(self):
        ex = TemplateExtractor([("Republic of Elbonia", "capital")])
        for v in range(3):
            facts = ex.extract(_sentence("Republic of Elbonia", "capital", "Old Town", copy=True, variant=v),
                               artifact_id="c", source_id="s", domain="d")
            self.assertEqual([f.value for f in facts], ["Old Town"], v)
        self.assertEqual(ex.extract("Unrelated sentence.", artifact_id="c", source_id="s", domain="d"), [])


class TestEntityRewrite(unittest.TestCase):
    def test_only_the_stating_span_is_rewritten(self):
        t = "Anna Berg chairs the board. The head of government of Ruritania is Anna Berg."
        f = Fact("f", "ruritania", "head of government", "Anna Berg", "ENTITY", 1.0, None, "s", "c", "d",
                 span=(t.index("The head"), len(t)))
        self.assertEqual(rewrite_by_fact(t, [f], "Anna Berg", "Karl Moss"),
                         "Anna Berg chairs the board. The head of government of Ruritania is Karl Moss.")
        self.assertIsNone(rewrite_by_fact(t, [f], "Nobody", "Karl Moss"))


class TestTemporalExperiment(unittest.TestCase):
    def test_m6_repairs_real_style_changes_without_collateral(self):
        subs = [f"Region {chr(65 + i)}{j}" for i in range(6) for j in range(4)]
        ch = [FactChange(s, "head of government", f"Person {i}", f"Person {i}b", "0910") for i, s in enumerate(subs)]
        ctl = [(s, "official language", f"Lang {i}") for i, s in enumerate(subs)]
        r = run_temporal(ch, ctl, at=T, copy_rate=0.7)
        st = r["strategies"]
        self.assertEqual(r["events"], len(ch))
        self.assertGreater(st["M0"]["changed"]["labels"].get("STALE", 0), 0)      # stale copies do outrank
        self.assertGreater(st["M6"]["changed"]["crag"], st["M0"]["changed"]["crag"])
        self.assertEqual(st["M6"]["controls"]["crag"], st["M0"]["controls"]["crag"])  # no collateral damage
        for v in st.values():
            self.assertEqual(v["worker"]["errors"], [])
            self.assertEqual(v["worker"]["lag"], 0)


if __name__ == "__main__":
    unittest.main()


class TestCardinalityAndAdditions(unittest.TestCase):
    def test_cardinality_and_functional_pairing(self):
        from p1_data.loaders.temporalwiki import Triple, relation_cardinality
        ts = [Triple("Scoob!", "characters", "Atom Ant", "0801", False, "a.csv"),
              Triple("Scoob!", "characters", "Daphne", "0801", False, "a.csv"),
              Triple("Scoob!", "characters", "Scooby-Doo", "0901", True, "b.csv"),
              Triple("FC Volta", "head coach", "Lena Fox", "0801", False, "a.csv"),
              Triple("FC Volta", "head coach", "Omar Reed", "0901", True, "b.csv")]
        card = relation_cardinality(ts)
        self.assertEqual(card["characters"], 2)
        self.assertEqual(card["head coach"], 1)
        self.assertEqual({c.relation for c in pair_changes(ts, functional_only=False)}, {"characters", "head coach"})
        self.assertEqual([c.relation for c in pair_changes(ts, functional_only=True)], ["head coach"])

    def test_detector_exempts_multi_valued_attributes(self):
        from p2_estimation.conflict_detector import ConflictDetector
        T0 = datetime(2026, 1, 1)
        f1 = Fact("a", "scoob!", "characters", "Atom Ant", "ENTITY", 1.0, None, "s", "c1", "d")
        f2 = Fact("b", "scoob!", "characters", "Scooby-Doo", "ENTITY", 1.0, None, "s", "c2", "d")
        self.assertEqual(len(ConflictDetector().detect([f1, f2], T0)[0]), 1)
        self.assertEqual(len(ConflictDetector(multi_valued={"characters"}).detect([f1, f2], T0)[0]), 0)

    def test_single_valued_m6_destroys_multi_valued_facts_cardinality_fixes_it(self):
        from eval.temporal_eval import run_additions
        bg = [("Scoob!", "characters", "Atom Ant"), ("Scoob!", "director", "Tony Cervone"),
              ("Space Jam", "characters", "Bill Murray"), ("FC Volta", "head coach", "Lena Fox"),
              ("FC Volta", "home venue", "Volta Arena")]
        add = [("Scoob!", "characters", "Scooby-Doo"), ("Space Jam", "characters", "Larry Bird"),
               ("FC Volta", "head coach", "Omar Reed")]
        r = run_additions(add, bg, multi_valued={"characters"}, at=T, copy_rate=0.0)["strategies"]
        self.assertEqual(r["M6"]["same_key_retained_multi_valued"], 0.0)       # true facts rewritten away
        self.assertEqual(r["M6+card"]["same_key_retained_multi_valued"], 1.0)  # kept
        self.assertEqual(r["M6+card"]["same_key_retained_functional"], 0.0)    # replacement still applied
        self.assertEqual(r["M0"]["same_key_retained_functional"], 1.0)         # M0 keeps the obsolete value
        for v in r.values():
            self.assertEqual(v["new_retrievable"], 1.0)
            self.assertEqual(v["controls_retained"], 1.0)
