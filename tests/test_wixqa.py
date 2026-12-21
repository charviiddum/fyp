"""WixQA loader tests on schema-identical rows (no network needed)."""
import unittest
from datetime import datetime

from p1_data.loaders.wixqa import SOURCE_OF_TYPE, parse_kb, parse_qa, summary, title_from
from scripts.build_wixqa_cache import subsample
from eval.erb_setup import build, typed_only_audit

T = datetime(2026, 1, 1)
FILLER = ("Go to your site's dashboard and click Settings. Changes are saved automatically and appear on your live "
          "site after you publish. ") * 3

KB = [
    {"id": "a1", "url": "https://support.wix.com/en/article/wix-stores-adding-product-options",
     "contents": "You can add up to 6 product options to each product, with up to 100 choices per option. " + FILLER,
     "article_type": "article"},
    {"id": "a2", "url": "https://support.wix.com/en/article/wix-stores-managing-inventory",
     "contents": "Each product can have up to 6 product options. Track inventory per variant. " + FILLER,
     "article_type": "article"},
    {"id": "k1", "url": "https://support.wix.com/en/article/known-issue-coupon-not-applied",
     "contents": "Known issue: coupons are not applied when the cart has more than 50 items. " + FILLER,
     "article_type": "Known Issue"},
    {"id": "f1", "url": "https://support.wix.com/en/article/request-more-product-options",
     "contents": "This feature is not yet available. We are always working to update our features. " + FILLER,
     "article_type": "feature_request"},
    {"id": "a1", "url": "dup", "contents": "duplicate id, dropped " + FILLER, "article_type": "article"},
    {"id": "tiny", "url": "", "contents": "too short", "article_type": "article"},
]
QA = [
    {"question": "How many product options can I add?", "answer": "Up to 6.", "article_ids": ["a1", "a2"]},
    {"question": "Why is my coupon not applied?", "answer": "Known issue.", "article_ids": ["k1", "missing"]},
    {"question": "  ", "answer": "", "article_ids": []},
]


class TestWixqaLoader(unittest.TestCase):
    def test_kb_mapping_and_dedup(self):
        docs = parse_kb(KB)
        self.assertEqual([d.doc_id for d in docs], ["wix_a1", "wix_a2", "wix_k1", "wix_f1"])
        by = {d.doc_id: d.source_type for d in docs}
        self.assertEqual(by["wix_a1"], "confluence")
        self.assertEqual(by["wix_k1"], "jira")                 # "Known Issue" normalised
        self.assertEqual(by["wix_f1"], "linear")
        self.assertEqual(set(SOURCE_OF_TYPE.values()) - {"confluence", "jira", "linear"}, set())

    def test_title_from_slug_and_fallback(self):
        self.assertEqual(title_from("https://x/en/article/any", "## Setting up email\nbody"), "Setting up email")
        self.assertEqual(title_from("https://support.wix.com/en/article/wix-stores-adding-product-options",
                                    "x" * 200), "Wix stores adding product options")

    def test_questions_ids_types_and_gold_filter(self):
        ids = {d.doc_id for d in parse_kb(KB)}
        qs = parse_qa(QA, "wixqa_expertwritten", known_ids=ids)
        self.assertEqual(len(qs), 2)
        self.assertEqual(qs[0].question_id, "expertwritten_00000")
        self.assertEqual(qs[0].question_type, "expertwritten")
        self.assertEqual(qs[0].expected_doc_ids, ("wix_a1", "wix_a2"))
        self.assertEqual(qs[1].expected_doc_ids, ("wix_k1",))     # unknown article id dropped
        self.assertEqual(qs[0].gold_answer, "Up to 6.")
        self.assertEqual(summary(parse_kb(KB), qs)["questions_without_gold_in_kb"], 0)

    def test_subsample_keeps_gold(self):
        docs = parse_kb(KB)
        qs = parse_qa(QA[:1], "wixqa_simulated")
        kept, reasons = subsample(docs, qs, 2, seed=1)
        self.assertEqual({d.doc_id for d in kept}, {"wix_a1", "wix_a2"})
        self.assertEqual(reasons, {"gold": 2, "fill": 0})
        self.assertEqual(len(subsample(docs, qs, 0, seed=1)[0]), len(docs))

    def test_pipeline_builds_on_wixqa_docs(self):
        docs = parse_kb(KB)
        qs = parse_qa(QA, "wixqa_expertwritten", known_ids={d.doc_id for d in docs})
        s = build(docs, qs, ingest_time=T)
        self.assertEqual(s.ingest_stats.documents, 4)
        self.assertGreater(s.ingest_stats.chunks, 0)
        typed_only_audit(s, T)                                  # runs end to end on the ERB registry


if __name__ == "__main__":
    unittest.main()


class TestCorpusProfiles(unittest.TestCase):
    SENT = "A SEPA payment can take up to 7 business days to process. The transaction fee is 2.9%."

    def _attrs(self, env):
        import os
        from p2_estimation.erb_lexicon import erb_extractor
        old = os.environ.pop("KGEVO_CORPUS", None)
        try:
            if env:
                os.environ["KGEVO_CORPUS"] = env
            fs = erb_extractor({"sepa"}).extract(self.SENT, artifact_id="c", source_id="confluence",
                                                 domain="general", subject_hint="payments")
            return {f.attribute for f in fs}
        finally:
            os.environ.pop("KGEVO_CORPUS", None)
            if old is not None:
                os.environ["KGEVO_CORPUS"] = old

    def test_default_is_unchanged_erb(self):
        self.assertEqual(self._attrs(None), set())
        self.assertEqual(self._attrs("erb"), set())

    def test_wixqa_profile_adds_attributes(self):
        self.assertEqual(self._attrs("wixqa"), {"processing_time", "fee"})

    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError):
            self._attrs("nope")

    def test_profile_never_overrides_erb_attributes(self):
        from p2_estimation.corpus_profiles import PROFILES, merge_lexicon
        from p2_estimation.erb_lexicon import ERB_LEXICON
        for p in PROFILES.values():
            merged = merge_lexicon(ERB_LEXICON, p)
            for k, v in ERB_LEXICON.attributes.items():
                self.assertEqual(merged.attributes[k], v)


class TestCacheProfile(unittest.TestCase):
    def test_cache_switches_profile_on_and_rejects_a_clash(self):
        import json, os, tempfile
        from pathlib import Path
        from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, save_jsonl
        old = os.environ.pop("KGEVO_CORPUS", None)
        try:
            with tempfile.TemporaryDirectory() as d:
                save_jsonl(Path(d) / "subset_docs.jsonl", parse_kb(KB))
                load_documents_jsonl(Path(d) / "subset_docs.jsonl")              # no plan: ERB, unchanged
                self.assertNotIn("KGEVO_CORPUS", os.environ)
                (Path(d) / "subset_plan.json").write_text(json.dumps({"hf_repo": "Wix/WixQA"}))  # older cache
                load_documents_jsonl(Path(d) / "subset_docs.jsonl")
                self.assertEqual(os.environ["KGEVO_CORPUS"], "wixqa")
                os.environ["KGEVO_CORPUS"] = "handbook"
                with self.assertRaises(SystemExit):
                    load_documents_jsonl(Path(d) / "subset_docs.jsonl")
        finally:
            os.environ.pop("KGEVO_CORPUS", None)
            if old is not None:
                os.environ["KGEVO_CORPUS"] = old
