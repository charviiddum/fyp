"""
demo/scenario.py — canonical walkthrough (handoff §9 'Canonical demo scenario').

  chunk_exp_02  (hr_policy_master, tier 1)  "…line item exceeding $500."
  chunk_faq_17  (intranet_faq, tier 3)      DUPLICATES chunk_exp_02
  chunk_slack_88(support_slack, tier 4)     CITES chunk_faq_17   ← third, low-trust copy (N4)
  gen_sum_01    (GENERATED)                 DERIVED_FROM chunk_exp_02
  chunk_it_pw_1 vs chunk_it_pw_2            pre-existing 90 vs 60 day conflict — no change event
                                            will ever surface it; only the audit can (N2)

Change: $500 → $750 in the policy only, effective 2026-03-01.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Tuple

from contracts.models import ChangeEvent, Edge, Node
from p1_data.executor import HashingEmbedder
from p1_data.graph_store import BiTemporalGraph, content_hash
from p3_optimization.conflict_graph import RetrievalRecord

T0 = datetime(2025, 1, 10)
POLICY_EFFECTIVE = datetime(2023, 1, 1)
CHANGE_EFFECTIVE = datetime(2026, 3, 1)
NOW = datetime(2026, 3, 2)

CHUNKS: List[Tuple[str, str, str, str, datetime]] = [
    # id, source, domain, text, t_created
    ("chunk_exp_01", "hr_policy_master", "finance", "Submit expense reports within 30 days of purchase.", T0),
    ("chunk_exp_02", "hr_policy_master", "finance",
     "Manager approval required for any single line item exceeding $500.", T0),
    ("chunk_exp_05", "hr_policy_master", "finance", "Per diem for domestic travel is $75 per day.", T0),
    ("chunk_faq_03", "intranet_faq", "finance", "Expense reports must be submitted within 30 days.", datetime(2024, 6, 1)),
    ("chunk_faq_17", "intranet_faq", "finance",
     "Q: When do I need approval? A: Manager approval is required for any line item over $500.", datetime(2024, 6, 1)),
    ("chunk_slack_88", "support_slack", "finance",
     "fyi per the FAQ you need manager sign-off for a line item above $500.", datetime(2025, 2, 3)),
    ("chunk_it_pw_1", "it_wiki", "it_howto", "Passwords expire every 90 days.", T0),
    ("chunk_it_pw_2", "intranet_faq", "it_howto", "Your password expires every 60 days.", datetime(2024, 9, 1)),
    ("chunk_it_vpn", "it_wiki", "it_howto", "Install the GlobalProtect VPN client before connecting.", T0),
    ("chunk_it_misc", "it_wiki", "it_howto", "Restart the laptop after installing updates.", T0),
    ("chunk_leave_1", "hr_leave_policy", "hr_leave", "Employees receive 20 days of annual leave per year.", T0),
]
GENERATED = [("gen_sum_01", "kb_summarizer", "finance",
              "Summary: expense line items above $500 need manager approval.", datetime(2025, 3, 1))]
EDGES = [
    ("DUPLICATES", "chunk_faq_17", "chunk_exp_02", 1.0),
    ("DUPLICATES", "chunk_faq_03", "chunk_exp_01", 1.0),
    ("CITES", "chunk_slack_88", "chunk_faq_17", 0.8),
    ("DERIVED_FROM", "gen_sum_01", "chunk_exp_02", 0.9),
    ("PARENT_OF", "doc_expense_policy", "chunk_exp_01", 1.0),
    ("PARENT_OF", "doc_expense_policy", "chunk_exp_02", 1.0),
    ("PARENT_OF", "doc_expense_policy", "chunk_exp_05", 1.0),
]


def build_graph() -> BiTemporalGraph:
    g = BiTemporalGraph()
    emb = HashingEmbedder()
    g.add_node(Node("doc_expense_policy", "DOCUMENT", "hr_policy_master", "finance", "", t_created=T0))
    for cid, src, dom, text, tc in CHUNKS + GENERATED:
        atype = "GENERATED" if cid.startswith("gen_") else "CHUNK"
        g.add_node(Node(cid, atype, src, dom, text, content_hash(text), t_created=tc))
        eid = f"emb_{cid}"
        g.add_node(Node(eid, "EMBEDDING", src, dom, "", t_created=tc))
        g.set_embedding(eid, emb(text))
        g.add_edge(Edge(f"e:{cid}:EMBEDS", cid, eid, "EMBEDS", 1.0, t_valid=tc, t_created=tc))
    for i, (et, s, d, w) in enumerate(EDGES):
        g.add_edge(Edge(f"e{i}:{et}", s, d, et, w, t_valid=T0, t_created=T0))
    return g


def t_valid_map():
    """World-time validity: master policy statements have been true since 2023-01-01."""
    m = {cid: tc for cid, _, _, _, tc in CHUNKS + GENERATED}
    for cid, src, *_ in CHUNKS:
        if src == "hr_policy_master":
            m[cid] = POLICY_EFFECTIVE
    return m


RETRIEVAL_LOG = [
    # Exposure-split query log (disjoint from eval queries — VALIDITY_REVIEW §B7)
    RetrievalRecord("q_approval_1", 1.0, ("chunk_exp_02", "chunk_faq_17", "chunk_slack_88", "gen_sum_01")),
    RetrievalRecord("q_approval_2", 0.8, ("chunk_faq_17", "chunk_exp_02", "chunk_exp_05")),
    RetrievalRecord("q_approval_3", 0.4, ("chunk_slack_88", "chunk_faq_17", "chunk_exp_02")),
    RetrievalRecord("q_pw_1", 1.0, ("chunk_it_pw_1", "chunk_it_pw_2", "chunk_it_misc")),
    RetrievalRecord("q_pw_2", 0.5, ("chunk_it_pw_2", "chunk_it_pw_1")),
    RetrievalRecord("q_deadline", 0.7, ("chunk_exp_01", "chunk_faq_03")),
    RetrievalRecord("q_leave", 0.6, ("chunk_leave_1",)),
]

NEW_POLICY_TEXT = "Manager approval required for any single line item exceeding $750. Effective 2026-03-01."

CHANGE = ChangeEvent("evt_0001", "chunk_exp_02", "UPDATE", content_hash(NEW_POLICY_TEXT), NOW)
