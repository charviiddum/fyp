"""
eval/synthetic_corpus.py — small, schema-identical EnterpriseRAG-Bench-style corpus for offline checks.

Purpose: smoke tests and a no-download walkthrough of the Phase 2 linkers. It is NOT an evaluation corpus:
every number reported in the review must come from the cached EnterpriseRAG-Bench subset (data/erb).

Each service (a hyphenated codename the ERB extractor recognises) has a few operational facts stated in a
Confluence/Drive page, embedded in varied filler so that chunks are not near-duplicates of each other.
"""
from __future__ import annotations

import random
from typing import List

from p1_data.loaders.enterprise_rag_bench import ErbDocument

SERVICES = ["orion-gateway", "vega-router", "lyra-cache", "atlas-batch", "nova-billing", "hydra-sync",
            "kepler-auth", "rigel-search", "sirius-ingest", "draco-queue", "polaris-edge", "cygnus-store",
            "pavo-metrics", "ursa-scheduler", "corvus-audit", "aquila-export"]
FACTS = [
    "The {s} service has a p99 latency target of {n} ms.",
    "The rate limit for {s} is {r} rps for the enterprise tier.",
    "For {s} the RTO is {m} minutes.",
    "Logs for {s} are retained for {d} days.",
]
FILLER = [
    "The owning team reviewed the dashboards during the weekly operations sync.",
    "Alerts route to the primary on-call engineer through the paging policy.",
    "Capacity planning for next quarter is tracked in the planning board.",
    "Customer Success coordinates with SRE before any customer-visible cutover.",
    "Runbooks are reviewed after every incident retrospective.",
    "Feature flags are cleaned up at the end of each release train.",
    "Dependencies are pinned and upgraded during the monthly maintenance window.",
    "The migration checklist lists owners, rollback steps and verification queries.",
    "Load tests run nightly against the staging environment with production-like traffic.",
    "Access to production requires a ticket and approval from the service owner.",
    "Postmortems are blameless and published to the engineering wiki within five days.",
    "The deprecation notice gives integrators at least ninety days of warning.",
]
_WHO = ["The owning team", "SRE", "Customer Success", "The platform group", "Release management", "Security",
        "The data team", "Support engineering", "The on-call engineer", "Finance operations"]
_DID = ["reviewed", "updated", "signed off on", "walked through", "archived", "re-prioritised", "audited",
        "documented", "escalated", "simplified"]
_WHAT = ["the dashboards", "the migration checklist", "the paging policy", "the capacity plan", "the release notes",
         "the access review", "the deprecation notice", "the incident timeline", "the load-test report",
         "the dependency upgrade plan", "the rollback steps", "the onboarding guide"]
_WHEN = ["during the weekly sync", "after the incident review", "before the quarterly planning cycle",
         "at the end of the release train", "ahead of the customer cutover", "in the monthly maintenance window",
         "as part of the audit", "following the escalation"]


def _filler(rng: random.Random) -> str:
    return f"{rng.choice(_WHO)} {rng.choice(_DID)} {rng.choice(_WHAT)} {rng.choice(_WHEN)}."


SOURCES = ["confluence", "google_drive", "jira", "github", "linear", "hubspot"]


def make_corpus(n_docs_per_service: int = 2, seed: int = 0, n_filler_docs: int = 20) -> List[ErbDocument]:
    rng = random.Random(seed)
    docs: List[ErbDocument] = []
    for si, s in enumerate(SERVICES):
        vals = dict(n=rng.choice([150, 200, 250, 300, 400]), r=rng.choice([200, 500, 800, 1000]),
                    m=rng.choice([15, 30, 45, 60]), d=rng.choice([14, 30, 90]))
        for k in range(n_docs_per_service):
            facts = [t.format(s=s, **vals) for t in FACTS]
            rng.shuffle(facts)
            parts = []
            for f in facts:
                parts += [_filler(rng) for _ in range(3)] + [f]
            body = " ".join(parts + [_filler(rng) for _ in range(4)])
            src = SOURCES[(si + k) % len(SOURCES)]
            docs.append(ErbDocument(f"dsid_{si:02d}{k}", src, f"{s} operations guide part {k + 1}", body))
    for i in range(n_filler_docs):
        docs.append(ErbDocument(f"dsid_fill{i:03d}", SOURCES[i % len(SOURCES)], f"Weekly notes {i}",
                                " ".join(_filler(rng) for _ in range(8)) + f" Item {i}."))
    return docs
