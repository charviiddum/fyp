"""
p2_estimation/gnn.py — graph impact rankers trained on the exported cross-source dataset (Phase 2, P2-5).

Task. For a change event, rank the candidate pool (Phase 1 pool ∪ containment ∪ edit-focus candidates) so the truly
impacted chunks come first. Recall of the pool is already ~1.0 on the cross-source benchmark, so what is left is
PRECISION: which candidates does a maintainer actually have to touch. Labels come from construction (gold impact
sets), never from the links the model reads.

Two models, both over the typed chunk graph from p2_estimation.graph_dataset (one adjacency per relation):

  SGC  (Wu et al., ICML 2019)   parameter-free propagation S^2 X with S = D^-1/2 (A + I) D^-1/2, once on the union
                                graph and once per relation; a logistic ranker over pair features of (changed node,
                                candidate): per-view cosine, propagated proximity (S)[c,v] and (S^2)[c,v] per view,
                                Hadamard products, and the Phase 1/2 pair scores.
  R-SAGE                        two-layer GraphSAGE (Hamilton et al., NeurIPS 2017) with one mean aggregator per
                                relation (as in R-GCN, Schlichtkrull et al., 2018):
                                  h1_u = relu(x_u W0 + sum_r mean_{v in N_r(u)} x_v W_r + b1)     (exact first hop)
                                  h2_t = h1_t V0 + sum_r mean_{v in S_r(t)} h1_v V_r + b2          (sampled, <= k per r)
                                score(c, v) = (h2_c * h2_v) . w1 + |h2_c - h2_v| . w2 + h2_v . w3 + pair_features_v . wp + b
                                x carries one extra column marking the changed node (labeling trick: Zhang et al.,
                                NeurIPS 2021; ID-GNN, You et al., AAAI 2021), so representations are conditioned on
                                the change and a message says "I am linked to the changed chunk via r".
                                Trained with class-weighted logistic loss, Adam, early stopping on a DEV validation
                                slice. numpy/scipy only, with hand-written gradients (checked in tests).

Both see the pair features the pair-only baselines see, so any gain is the graph's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.special import expit

from p2_estimation.graph_dataset import RELATIONS, GraphData, ImpactExample, case_view, normalized


# ───────────────────────────── feature reduction (fit on the base graph only) ─────────────────────────────
@dataclass
class Reducer:
    """Standardise base node features, compress the text-embedding block with SVD, keep structural columns."""
    mean: np.ndarray
    std: np.ndarray
    emb_cols: np.ndarray
    other_cols: np.ndarray
    proj: np.ndarray
    mask: np.ndarray = None          # 0 for structural columns switched off (kept, so shapes and inits are paired)

    @classmethod
    def fit(cls, data: GraphData, dim: int = 64, drop: Sequence[str] = ()) -> "Reducer":
        names = list(data.feature_names)
        emb = np.array([i for i, n in enumerate(names) if n.startswith("emb_")], dtype=np.int64)
        other = np.array([i for i, n in enumerate(names) if not n.startswith("emb_")], dtype=np.int64)
        mask = np.array([0.0 if names[i] in set(drop) else 1.0 for i in other], dtype=np.float32)
        X = data.X.astype(np.float64)
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std < 1e-8] = 1.0
        Z = (X[:, emb] - mean[emb]) / std[emb]
        k = int(min(dim, max(1, min(Z.shape) - 1)))
        _, _, vt = np.linalg.svd(Z[:: max(1, len(Z) // 20000)], full_matrices=False)  # <= 20k rows for the fit
        return cls(mean, std, emb, other, vt[:k].T.astype(np.float32), mask)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        return np.hstack([Z[:, self.emb_cols] @ self.proj, Z[:, self.other_cols] * self.mask]).astype(np.float32)

    @property
    def dim(self) -> int:
        return self.proj.shape[1] + len(self.other_cols)


def _rownorm(A: csr_matrix) -> csr_matrix:
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    return (diags(inv) @ A).tocsr()


# ───────────────────────────── one prepared case ─────────────────────────────
@dataclass
class Case:
    case_id: str
    split: str
    attack: str
    y: np.ndarray                    # (n_cand,) 0/1
    pf: np.ndarray                   # (n_cand, p) pair features
    planted: np.ndarray              # (n_cand,) bool — candidate is a planted benchmark node
    sgc: np.ndarray                  # (n_cand, q) SGC pair features
    X1: np.ndarray                   # (|N1|, d) reduced features of the sampled 1-hop set (targets first)
    agg1: np.ndarray                 # (R, |N1|, d) exact mean-neighbour features per relation
    M2: List[csr_matrix] = field(default_factory=list)   # R x (|T|, |N1|) sampled, row-normalised
    n_targets: int = 0               # T = [changed] + candidates, rows 0..|T|-1 of N1


def _cos(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a) + 1e-8
    nb = np.linalg.norm(B, axis=1) + 1e-8
    return (B @ a) / (na * nb)


def prepare_cases(data: GraphData, examples: Sequence[ImpactExample], *, reducer: Reducer, embedder=None,
                  registry=None, relations: Sequence[str] = RELATIONS, k_sample: int = 10, seed: int = 0,
                  K: int = 2) -> List[Case]:
    """Materialise every example once: SGC pair features and the R-SAGE computation graph."""
    rng = np.random.default_rng(seed)
    rels = [r for r in RELATIONS if r in set(relations)]
    Xr_base = reducer(data.X)                             # base rows never change; reduce them once
    out: List[Case] = []
    for ex in examples:
        X, adj, ci, cand = case_view(data, ex, embedder=embedder, registry=registry)
        n = X.shape[0]
        empty = csr_matrix((n, n), dtype=np.float64)
        A = {r: (adj[r] if r in rels else empty) for r in RELATIONS}
        Xr = np.vstack([Xr_base, reducer(X[data.n:])]) if n > data.n else Xr_base
        T = np.concatenate([[ci], cand]).astype(np.int64)

        # SGC views: raw, union graph, one per relation — rows T only on the outer product
        views = [Xr[T]]
        prox = []                                         # (S^k)[changed, candidate], k = 1..K: propagated proximity
        A_all = sum((A[r] for r in rels), empty)
        for M in [A_all] + [A[r] for r in rels]:
            S = normalized(M)
            views.append(np.asarray(S[T] @ (S @ Xr) if K == 2 else S[T] @ Xr))
            e1 = S.getrow(int(ci))
            prox.append(e1[:, cand].toarray().ravel())
            if K == 2:
                prox.append((e1 @ S)[:, cand].toarray().ravel())
        c, Cn = views[1][0], views[1][1:]
        sgc = np.hstack([np.stack([_cos(v[0], v[1:]) for v in views] + prox, axis=1), Cn * c,
                         views[0][1:] * views[0][0]])

        # R-SAGE: sampled second hop around T, exact first-hop means for every node of N1
        nbrs: List[int] = list(T)
        seen = {int(t): i for i, t in enumerate(T)}
        rows: Dict[str, Tuple[List[int], List[int]]] = {r: ([], []) for r in RELATIONS}
        for ti, t in enumerate(T):
            for r in rels:
                row = A[r].getrow(int(t))
                idx, w = row.indices, row.data
                if len(idx) == 0:
                    continue
                if len(idx) > k_sample:
                    order = np.lexsort((rng.random(len(idx)), -w))[:k_sample]
                    idx = idx[order]
                for v in idx:
                    v = int(v)
                    if v not in seen:
                        seen[v] = len(nbrs)
                        nbrs.append(v)
                    rows[r][0].append(ti)
                    rows[r][1].append(seen[v])
        N1 = np.array(nbrs, dtype=np.int64)
        M2 = []
        for r in RELATIONS:
            rr, cc = rows[r]
            M = csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(T), len(N1)))
            M2.append(_rownorm(M).astype(np.float32))
        # labeling trick: one extra input column marks the changed node, so messages say "I touch the change"
        Xl = np.hstack([Xr, np.zeros((n, 1), np.float32)])
        Xl[ci, -1] = 1.0
        agg1 = np.stack([np.asarray(_rownorm(A[r])[N1] @ Xl, dtype=np.float32) for r in RELATIONS])
        planted = np.array([c in ex.new_nodes for c in ex.candidates], dtype=bool)
        out.append(Case(ex.case_id, ex.split, ex.attack, np.array(ex.labels, dtype=np.float32),
                        np.array(ex.pair_features, dtype=np.float32).reshape(len(ex.candidates), -1), planted,
                        sgc.astype(np.float32), Xl[N1], agg1, M2, len(T)))
    return out


# ───────────────────────────── SGC ranker ─────────────────────────────
class SGCRanker:
    def __init__(self, use_pair_features: bool = True):
        self.use_pf = use_pair_features

    def _X(self, cases: Sequence[Case]) -> np.ndarray:
        return np.vstack([np.hstack([c.sgc, c.pf]) if self.use_pf else c.sgc for c in cases])

    def fit(self, cases: Sequence[Case]) -> "SGCRanker":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        y = np.concatenate([c.y for c in cases])
        self.model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        self.model.fit(self._X(cases), y)
        return self

    def score(self, case: Case) -> np.ndarray:
        return self.model.decision_function(self._X([case]))


# ───────────────────────────── relational GraphSAGE (numpy) ─────────────────────────────
class RelSAGE:
    """Two-layer relational GraphSAGE with a bilinear-ish pair head. Hand-written gradients."""

    def __init__(self, d: int, p: int, hidden: int = 64, R: int = len(RELATIONS), seed: int = 0,
                 lr: float = 1e-2, weight_decay: float = 1e-2):
        rng = np.random.default_rng(seed)
        g = lambda *s: (rng.standard_normal(s) * np.sqrt(2.0 / s[-2])).astype(np.float64)  # noqa: E731
        h = hidden
        self.P = {"W0": g(d, h), "W": g(R, d, h), "b1": np.zeros(h), "V0": g(h, h) * 0.5, "V": g(R, h, h) * 0.5,
                  "b2": np.zeros(h), "w1": rng.standard_normal(h) * 0.1, "w2": rng.standard_normal(h) * 0.1, "w3": np.zeros(h),
                  "wp": np.zeros(p), "b": np.zeros(1)}
        self.lr, self.wd = lr, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0
        self.pf_mean = np.zeros(p)
        self.pf_std = np.ones(p)

    # forward pass, returning the cache needed by backward
    def _forward(self, c: Case):
        P = self.P
        Z1 = c.X1 @ P["W0"] + np.einsum("rnd,rdh->nh", c.agg1, P["W"]) + P["b1"]
        H1 = np.maximum(Z1, 0.0)
        G = [M @ H1 for M in c.M2]                                    # R x (|T|, h)
        H2 = H1[: c.n_targets] @ P["V0"] + sum(Gr @ P["V"][r] for r, Gr in enumerate(G)) + P["b2"]
        a, B = H2[0], H2[1:]
        pf = (c.pf - self.pf_mean) / self.pf_std
        diff = a - B
        s = (B * a) @ P["w1"] + np.abs(diff) @ P["w2"] + B @ P["w3"] + pf @ P["wp"] + P["b"][0]
        return s, (Z1, H1, G, H2, a, B, pf, diff)

    def score(self, c: Case) -> np.ndarray:
        return self._forward(c)[0]

    def loss_and_grads(self, c: Case, pos_weight: float):
        P = self.P
        s, (Z1, H1, G, H2, a, B, pf, diff) = self._forward(c)
        y = c.y
        w = np.where(y > 0, pos_weight, 1.0)
        prob = expit(s)                                              # overflow-safe sigmoid
        loss = float(np.mean(w * (np.logaddexp(0, s) - y * s)))
        gs = w * (prob - y) / len(y)                                 # dL/ds
        gr: Dict[str, np.ndarray] = {}
        gr["w1"] = (B * a).T @ gs
        gr["w2"] = np.abs(diff).T @ gs
        gr["w3"] = B.T @ gs
        gr["wp"] = pf.T @ gs
        gr["b"] = np.array([gs.sum()])
        sg = np.sign(diff)
        dB = gs[:, None] * (a * P["w1"] - sg * P["w2"] + P["w3"])
        da = (gs[:, None] * (B * P["w1"] + sg * P["w2"])).sum(axis=0)
        dH2 = np.vstack([da[None, :], dB])
        gr["b2"] = dH2.sum(axis=0)
        gr["V0"] = H1[: c.n_targets].T @ dH2
        gr["V"] = np.stack([Gr.T @ dH2 for Gr in G])
        dH1 = np.zeros_like(H1)
        dH1[: c.n_targets] += dH2 @ P["V0"].T
        for r, M in enumerate(c.M2):
            dH1 += M.T @ (dH2 @ P["V"][r].T)
        dZ1 = dH1 * (Z1 > 0)
        gr["b1"] = dZ1.sum(axis=0)
        gr["W0"] = c.X1.T @ dZ1
        gr["W"] = np.einsum("rnd,nh->rdh", c.agg1, dZ1)
        return loss, gr

    def _step(self, gr: Mapping[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in gr.items():
            if k not in ("b", "b1", "b2"):
                g = g + self.wd * self.P[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.P[k] = self.P[k] - self.lr * mh / (np.sqrt(vh) + eps)

    def fit(self, train: Sequence[Case], val: Sequence[Case] = (), epochs: int = 40, seed: int = 0,
            patience: int = 8, verbose: bool = False) -> "RelSAGE":
        rng = np.random.default_rng(seed)
        pf = np.vstack([c.pf for c in train])
        self.pf_mean, self.pf_std = pf.mean(axis=0), pf.std(axis=0)
        self.pf_std[self.pf_std < 1e-8] = 1.0
        y = np.concatenate([c.y for c in train])
        pos_weight = float((len(y) - y.sum()) / max(y.sum(), 1.0))
        best, best_P, bad = -np.inf, None, 0
        self.history: List[Tuple[int, float, float]] = []
        for ep in range(epochs):
            losses = []
            for i in rng.permutation(len(train)):
                if train[i].y.sum() == 0 or len(train[i].y) == 0:
                    continue
                loss, gr = self.loss_and_grads(train[i], pos_weight)
                self._step(gr)
                losses.append(loss)
            v = float(np.mean([average_precision(self.score(c), c.y) for c in val if c.y.sum() > 0])) if val \
                else -float(np.mean(losses))
            self.history.append((ep, float(np.mean(losses)), v))
            if verbose:
                print(f"      epoch {ep:3d}  loss {np.mean(losses):.4f}  val AP {v:.4f}")
            if v > best + 1e-4:
                best, best_P, bad = v, {k: x.copy() for k, x in self.P.items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_P is not None:
            self.P = best_P
        return self


# ───────────────────────────── ranking metrics ─────────────────────────────
def _order(s: np.ndarray) -> np.ndarray:
    """Descending score; ties broken at random (fixed seed) so candidate order can't leak into the metric."""
    return np.lexsort((np.random.default_rng(len(s)).random(len(s)), -np.asarray(s, dtype=np.float64)))


def average_precision(s: np.ndarray, y: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = _order(s)
    hits = y[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((prec * hits).sum() / hits.sum())


def ndcg_at(s: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    if y.sum() == 0:
        return float("nan")
    order = _order(s)[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((y[order] * disc[: len(order)]).sum())
    ideal = float(disc[: int(min(k, y.sum()))].sum())
    return dcg / ideal


def r_precision(s: np.ndarray, y: np.ndarray) -> float:
    g = int(y.sum())
    if g == 0:
        return float("nan")
    return float(y[_order(s)[:g]].mean())
