"""
serving/router.py — query router + access-control pre-filter (handoff §7 L8: "soft domain routing; role ->
allowed domains; pre-filter, not post-filter").

AccessPolicy   role -> allowed sources (config/erb/acl.yaml, a declared assumption); a node's own
               `allowed_roles` overrides it when set.
QueryRouter    SOFT routing: the query is classified to a domain with the corpus keyword classifier and
               in-domain chunks get a multiplicative boost when re-ranking a wider candidate pool. Nothing is
               excluded by routing — only access control excludes.
RoutedRetriever  search(query, k, role):
               access="pre"   forbidden chunks are skipped INSIDE the ranking, so the user gets k allowed hits
               access="post"  rank everything, then drop forbidden hits (fewer than k results; the baseline the
                              handoff warns against)
               access="none"  no access control (leaks)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

Hit = Tuple[str, str, str]


class AccessPolicy:
    def __init__(self, roles: Dict[str, Sequence[str]]):
        self.roles = {r: set(s) for r, s in roles.items()}

    @classmethod
    def load(cls, path) -> "AccessPolicy":
        return cls(yaml.safe_load(Path(path).read_text())["roles"])

    def allowed(self, role: str, node) -> bool:
        if node is None:
            return False
        if getattr(node, "allowed_roles", ()):
            return role in node.allowed_roles
        if role not in self.roles:
            raise KeyError(f"unknown role {role!r}; known: {sorted(self.roles)}")
        return node.source_id in self.roles[role]


class QueryRouter:
    def __init__(self, classifier, boost: float = 0.25):
        self.clf, self.boost = classifier, boost

    def route(self, query: str) -> str:
        return self.clf.classify("", query)

    def rerank(self, query: str, scored: Sequence[Tuple[str, float]], domain_of) -> List[Tuple[str, float]]:
        d = self.route(query)
        if d == self.clf.default:
            return list(scored)                                    # no confident domain: leave ranking alone
        out = [(c, s * (1 + self.boost) if domain_of(c) == d else s) for c, s in scored]
        return sorted(out, key=lambda t: (-t[1], t[0]))


class RoutedRetriever:
    def __init__(self, index, graph, *, policy: Optional[AccessPolicy] = None, router: Optional[QueryRouter] = None,
                 pool: int = 4):
        self.index, self.g, self.policy, self.router, self.pool = index, graph, policy, router, pool

    def _node(self, cid):
        return self.g.get_node(cid) if self.g.has_node(cid) else None

    def search(self, query: str, k: int = 5, *, role: Optional[str] = None, access: str = "pre") -> List[Hit]:
        ok = (lambda c: self.policy.allowed(role, self._node(c))) if (role and self.policy and access != "none") else None
        want = k * self.pool if self.router else k
        if access == "pre" and ok is not None:
            scored = self.index.search(query, want, allowed=ok)
        else:
            scored = self.index.search(query, want)
        if self.router:
            scored = self.router.rerank(query, scored, lambda c: self._node(c).domain if self._node(c) else "")
        if access == "post" and ok is not None:
            scored = [(c, s) for c, s in scored[:k] if ok(c)]          # post-filter the user's top-k
        hits = []
        for c, _ in scored[:k]:
            n = self._node(c)
            if n is not None and n.retrievable:
                hits.append((c, n.content, n.source_id))
        return hits
