"""Roadmap step 3: supervised impact estimator (B9) with a document-level split."""
import unittest
from datetime import datetime

import numpy as np

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p2_estimation.lgbm_estimator import BASE_FEATURES, FACT_FEATURES, CaseFeatures, ImpactModel, _doc
from eval.e1_supervised import run_e1_supervised, split_documents

T = datetime(2026, 1, 1)


class TestSplitAndLeakage(unittest.TestCase):
    def test_split_disjoint_and_deterministic(self):
        docs = [f"dsid_{i:04d}" for i in range(500)]
        a, b = split_documents(docs)
        self.assertFalse(a & b)
        self.assertEqual(a | b, set(docs))
        self.assertEqual(split_documents(docs), (a, b))
        self.assertTrue(0.6 < len(a) / 500 < 0.8)

    def test_planted_copy_follows_its_source_document(self):
        self.assertEqual(_doc("inj:dsid_conf01#c0:3:1"), "dsid_conf01")
        self.assertEqual(_doc("dsid_conf01#c4"), "dsid_conf01")

    def test_label_defining_feature_is_never_used(self):
        names = BASE_FEATURES + FACT_FEATURES
        self.assertNotIn("same_value", names)
        self.assertNotIn("same_key_value", names)


class TestModel(unittest.TestCase):
    def _cases(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        names = BASE_FEATURES + FACT_FEATURES
        out = []
        for i in range(n):
            X = rng.random((30, len(names))).astype(np.float32)
            y = (X[:, names.index("bm25")] > 0.7).astype(np.int8)       # signal lives in bm25
            out.append(CaseFeatures(f"c{i}", [f"x{j}" for j in range(30)], X, y, names))
        return out

    def test_learns_signal_and_reports_backend(self):
        cases = self._cases()
        m = ImpactModel(use_fact_features=False).fit(cases[:30])
        self.assertIn(m.backend, ("lightgbm", "sklearn-histgb"))
        self.assertNotIn("same_attr", m.feature_names)
        imp = m.importances(cases[30:])
        self.assertEqual(next(iter(imp)), "bm25")

    def test_single_class_training_rejected(self):
        names = BASE_FEATURES + FACT_FEATURES
        c = CaseFeatures("c", ["a"], np.zeros((1, len(names)), np.float32), np.zeros(1, np.int8), names)
        with self.assertRaises(ValueError):
            ImpactModel().fit([c])


class TestE1Supervised(unittest.TestCase):
    def test_injected_end_to_end(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        r = run_e1_supervised(s, 20, 10, mode="INJECTED", at=T)
        self.assertIn("B9_LGBM", r["metrics"])
        self.assertEqual(r["metrics"]["B1_ALL"]["recall"], 1.0)
        self.assertTrue(r["B9_LGBM_backend"])
        self.assertGreater(r["B9_LGBM_train_positives"], 0)


if __name__ == "__main__":
    unittest.main()


class TestBackendFallback(unittest.TestCase):
    def test_broken_lightgbm_install_falls_back(self):
        """A lightgbm that is installed but cannot load its native library (macOS without libomp raises
        OSError at import) must fall back to scikit-learn instead of crashing."""
        import builtins
        real_import = builtins.__import__

        def broken(name, *a, **k):
            if name == "lightgbm":
                raise OSError("Library not loaded: @rpath/libomp.dylib")
            return real_import(name, *a, **k)
        names = BASE_FEATURES + FACT_FEATURES
        rng = np.random.default_rng(1)
        cases = []
        for i in range(10):
            X = rng.random((20, len(names))).astype(np.float32)
            cases.append(CaseFeatures(f"c{i}", [f"x{j}" for j in range(20)], X, (X[:, 3] > 0.5).astype(np.int8), names))
        builtins.__import__ = broken
        try:
            m = ImpactModel().fit(cases)
        finally:
            builtins.__import__ = real_import
        self.assertEqual(m.backend, "sklearn-histgb")



class TestNoFeatureLeakForPlantedCopies(unittest.TestCase):
    def test_planted_copy_is_not_same_doc_as_its_source(self):
        """Regression (corpus E1): planted copies of the changed chunk must NOT get same_doc = 1 / title_sim = 1."""
        from datetime import datetime
        from p1_data.mutation_engine import MutationEngine
        from p2_estimation.erb_lexicon import erb_extractor
        from p2_estimation.lgbm_estimator import BASE_FEATURES, FeatureBuilder, _real_doc
        from serving.bm25 import BM25
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        T0 = datetime(2026, 1, 1)
        s = build(DOCS, parse_questions(QROWS), ingest_time=T0)
        self.assertEqual(_real_doc("inj:dsid_conf01#c0:0:0"), "inj:dsid_conf01")
        g = s.graph.fork()
        f0 = next(f for f in MutationEngine(g, seed=1).candidates(require_copies=False))
        case = MutationEngine(g, seed=1, extractor=erb_extractor(s.whitelist)).make_case(
            g.get_fact(f0.fact_id), mode="INJECTED", at=T0, effective=T0)
        idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)})
        cf = FeatureBuilder(s.registry, s.titles).build(g, case, bm25=idx, retrieval_log=s.exposure_log)
        names = list(cf.names)
        for c, row in zip(cf.candidates, cf.X):
            if c.startswith("inj:"):
                self.assertEqual(row[names.index("same_doc")], 0.0, c)
                self.assertLess(row[names.index("title_sim")], 1.0, c)


class TestContentOnlyModel(unittest.TestCase):
    def test_content_only_uses_estimator_scores_only(self):
        from p2_estimation.lgbm_estimator import CONTENT_FEATURES
        rng = np.random.default_rng(3)
        names = BASE_FEATURES + FACT_FEATURES
        cases = []
        for i in range(20):
            X = rng.random((25, len(names))).astype(np.float32)
            cases.append(CaseFeatures(f"c{i}", [f"x{j}" for j in range(25)], X,
                                      (X[:, names.index("cand_tier")] > 0.6).astype(np.int8), names))
        m = ImpactModel(content_only=True).fit(cases)
        self.assertEqual(m.feature_names, CONTENT_FEATURES)
        self.assertNotIn("cand_tier", m.feature_names)
