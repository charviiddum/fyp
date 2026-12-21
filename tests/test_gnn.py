"""P2-5 graph impact rankers: gradients, metrics, case materialisation, and learning a structural signal."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from p2_estimation.gnn import (Case, Reducer, RelSAGE, SGCRanker, _rownorm, average_precision, ndcg_at,
                               prepare_cases, r_precision)
from p2_estimation.graph_dataset import RELATIONS, GraphData, ImpactExample, _sym, case_view

ROOT = Path(__file__).resolve().parent.parent


class _Emb:                       # tests never embed new text; planted nodes get a fixed vector
    def encode(self, texts):
        return np.full((len(texts), 16), 0.1, np.float32)


def structural_dataset(n=300, cases=80, seed=0):
    """Positives are CONTAINS-linked to the changed node, distractors SIBLING-linked; features carry no signal."""
    rng = np.random.default_rng(seed)
    names = tuple(f"emb_{k}" for k in range(16)) + tuple(f"tier_{k}" for k in range(6)) + \
        tuple(f"logdeg_{r}" for r in RELATIONS) + ("log_len",)
    X = rng.standard_normal((n, len(names))).astype(np.float32)
    edges = {r: ([], [], []) for r in RELATIONS}
    exs = []
    for i in range(cases):
        nodes = rng.choice(n, 21, replace=False)
        c, cand = int(nodes[0]), [int(v) for v in nodes[1:]]
        pos, dis = cand[:5], cand[5:10]
        for v in pos:
            edges["CONTAINS"][0].append(c), edges["CONTAINS"][1].append(v), edges["CONTAINS"][2].append(1.0)
        for v in dis:
            edges["SIBLING"][0].append(c), edges["SIBLING"][1].append(v), edges["SIBLING"][2].append(0.3)
        order = rng.permutation(20)
        cand = [cand[k] for k in order]
        y = [int(v in pos) for v in cand]
        pf = rng.standard_normal((20, 2)).tolist()            # uninformative pair features
        exs.append(ImpactExample(f"c{i}", "dev" if i < cases * 3 // 4 else "heldout", "UPDATE", f"n{c}",
                                 [f"n{v}" for v in cand], y, pf, ["noise_a", "noise_b"], {}, []))
    for _ in range(n):                                        # background CONTAINS noise
        a, b = rng.choice(n, 2, replace=False)
        edges["CONTAINS"][0].append(int(a)), edges["CONTAINS"][1].append(int(b)), edges["CONTAINS"][2].append(1.0)
    adj = {r: _sym(*map(list, edges[r]), n) for r in RELATIONS}
    return GraphData([f"n{k}" for k in range(n)], X, adj, names), exs


class TestGNN(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(1)
        d, p, R, nT, nN = 5, 3, len(RELATIONS), 5, 12
        M2 = [_rownorm(csr_matrix((rng.random((nT, nN)) > 0.6).astype(float))) for _ in range(R)]
        c = Case("x", "dev", "UPDATE", np.array([1, 0, 1, 0], np.float32), rng.standard_normal((4, p)),
                 np.zeros(4, bool), np.zeros((4, 1)), rng.standard_normal((nN, d)), rng.standard_normal((R, nN, d)),
                 M2, nT)
        m = RelSAGE(d, p, hidden=7, seed=3)
        m.P["wp"] = rng.standard_normal(p)
        _, g = m.loss_and_grads(c, 2.0)
        for k in m.P:
            for _ in range(4):
                idx = tuple(int(rng.integers(0, s)) for s in m.P[k].shape)
                old = m.P[k][idx]
                m.P[k][idx] = old + 1e-6
                lp = m.loss_and_grads(c, 2.0)[0]
                m.P[k][idx] = old - 1e-6
                lm = m.loss_and_grads(c, 2.0)[0]
                m.P[k][idx] = old
                num = (lp - lm) / 2e-6
                self.assertLess(abs(num - g[k][idx]) / (abs(num) + abs(g[k][idx]) + 1e-9), 1e-5, k)

    def test_metrics(self):
        y = np.array([1, 0, 1, 0], np.float32)
        self.assertAlmostEqual(average_precision(np.array([4, 3, 2, 1.0]), y), (1 + 2 / 3) / 2)
        self.assertAlmostEqual(average_precision(np.array([4, 1, 3, 2.0]), y), 1.0)
        self.assertAlmostEqual(r_precision(np.array([4, 1, 3, 2.0]), y), 1.0)
        self.assertAlmostEqual(ndcg_at(np.array([4, 1, 3, 2.0]), y), 1.0)
        self.assertTrue(np.isnan(average_precision(np.zeros(3), np.zeros(3))))

    def test_case_view_adds_planted_nodes_and_symmetric_edges(self):
        data, exs = structural_dataset(n=50, cases=4)
        ex = exs[0]
        ex.new_nodes = {"xs:new": {"text": "copied text", "source_id": "unknown"}}
        ex.new_edges = [("xs:new", ex.changed, "CONTAINS", 0.8)]
        ex.candidates = ex.candidates + ["xs:new"]
        ex.labels = ex.labels + [1]
        X, adj, ci, cand = case_view(data, ex, embedder=_Emb())
        self.assertEqual(X.shape[0], 51)
        j = data.n
        self.assertEqual(adj["CONTAINS"][j, ci], 0.8)
        self.assertEqual(adj["CONTAINS"][ci, j], 0.8)
        self.assertEqual((adj["CONTAINS"][:50, :50] != data.adj["CONTAINS"]).nnz, 0)
        self.assertEqual(cand[-1], j)

    def test_graph_models_learn_structure_pair_features_cannot(self):
        data, exs = structural_dataset()
        red = Reducer.fit(data, 8)
        cases = prepare_cases(data, exs, reducer=red, embedder=_Emb())
        dev = [c for c in cases if c.split == "dev"]
        test = [c for c in cases if c.split != "dev"]
        chance = np.mean([average_precision(c.pf[:, 0], c.y) for c in test])
        sgc = SGCRanker().fit(dev)
        ap_sgc = np.mean([average_precision(sgc.score(c), c.y) for c in test])
        m = RelSAGE(dev[0].X1.shape[1], dev[0].pf.shape[1], hidden=16, seed=0).fit(dev[:45], dev[45:], epochs=40)
        ap_sage = np.mean([average_precision(m.score(c), c.y) for c in test])
        self.assertLess(chance, 0.5)
        self.assertGreater(ap_sgc, 0.9)
        self.assertGreater(ap_sage, 0.9)
        # without CONTAINS the signal is gone: the relation typing is what carries it
        nc = prepare_cases(data, exs, reducer=red, embedder=_Emb(), relations=[r for r in RELATIONS if r != "CONTAINS"])
        sgc2 = SGCRanker().fit([c for c in nc if c.split == "dev"])
        ap2 = np.mean([average_precision(sgc2.score(c), c.y) for c in nc if c.split != "dev"])
        self.assertLess(ap2, 0.6)

    def test_run_gnn_eval_smoke_on_exported_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-m", "scripts.run_cross_source", "--synthetic", "--cases", "8",
                                "--out", d], cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = subprocess.run([sys.executable, "-m", "scripts.run_gnn_eval", "--data", d, "--epochs", "3",
                                "--seeds", "0"], cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn("R-SAGE", r.stdout)
            self.assertTrue((Path(d) / "gnn_results.json").exists())


if __name__ == "__main__":
    unittest.main()
