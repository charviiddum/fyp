"""GitLab Handbook adapter + REAL_HISTORY evaluation on a tiny git repository built in the test (no network)."""
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from p1_data.loaders.gitlab_handbook import (commits_between, doc_id_for, md_to_text, read_pages, real_changes,
                                             rev_at, snapshot, value_changes)

FILLER = ("This page is maintained by the team and reviewed regularly. Questions go to the team channel. "
          "Please keep the page up to date when the process changes. ") * 3


def page(title, body):
    return f"---\ntitle: {title}\ndescription: test\n---\n\n## Overview\n\n{body}\n\n{FILLER}\n"


PLANS = "Customer success plans are required for opportunities over $300k ARR."
LOGGING = "Logging is required for all opportunities over $300k ARR in the system."
PARKING = "Parking is reimbursed up to $325 per month for each team member."


@unittest.skipIf(shutil.which("git") is None, "git not installed")
class TestHandbookHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._env = os.environ.get("KGEVO_CORPUS")
        os.environ["KGEVO_CORPUS"] = "handbook"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Path(cls.tmp.name) / "hb"
        cls.repo.mkdir()
        cls._git("init", "-q", "-b", "main")
        cls._git("config", "user.email", "t@example.com")
        cls._git("config", "user.name", "t")
        root = cls.repo / "content" / "handbook"
        (root / "sales").mkdir(parents=True)
        (root / "finance").mkdir(parents=True)
        (root / "sales" / "plans.md").write_text(page("Customer Success Plans", PLANS))
        (root / "sales" / "logging.md").write_text(page("SFDC Logging", LOGGING))
        (root / "finance" / "benefits.md").write_text(page("US Benefits", PARKING))
        cls._commit("initial", "2025-01-10T10:00:00")
        # one MR lowers the threshold in BOTH pages (the author propagates the change)
        for name, text in (("plans.md", PLANS), ("logging.md", LOGGING)):
            p = root / "sales" / name
            p.write_text(p.read_text().replace("$300k", "$100k"))
        cls._commit("Lower CSP threshold to 100k", "2025-03-01T10:00:00")
        # the benefits page moves, then is edited at its new path
        cls._git("mv", "content/handbook/finance/benefits.md", "content/handbook/finance/us-benefits.md")
        cls._commit("Move benefits page", "2025-03-05T10:00:00")
        p = root / "finance" / "us-benefits.md"
        p.write_text(p.read_text().replace("$325", "$340"))
        cls._commit("Raise parking allowance", "2025-04-01T10:00:00")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("KGEVO_CORPUS", None)
        if cls._env is not None:
            os.environ["KGEVO_CORPUS"] = cls._env

    @classmethod
    def _git(cls, *args, env=None):
        subprocess.run(["git", "-C", str(cls.repo), *args], check=True, capture_output=True,
                       env={**os.environ, **(env or {})})

    @classmethod
    def _commit(cls, msg, when):
        cls._git("add", "-A")
        cls._git("commit", "-q", "-m", msg, env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})

    def _extract_for(self, docs):
        from p2_estimation.erb_lexicon import build_codename_whitelist, erb_extractor, normalise_title
        ex = erb_extractor(build_codename_whitelist([d.content for d in docs]))
        hint = {d.doc_id: normalise_title(d.title) for d in docs}
        return lambda did: (lambda line: ex.extract(line, artifact_id="l", source_id="confluence", domain="general",
                                                    subject_hint=hint[did]))

    def test_markdown_to_text(self):
        title, text = md_to_text("---\ntitle: \"A page\"\n---\n## Head {#x}\n- [link](http://x) **bold**\n"
                                 "| a | b |\n|---|---|\n| 1 | 2 |\n```\ncode\n```\n{{< note >}}\n<!-- c -->")
        self.assertEqual(title, "A page")
        self.assertEqual(text.splitlines(), ["Head", "link bold", "a | b", "1 | 2"])
        self.assertEqual(doc_id_for("content/handbook/sales/_index.md"), "ghb:sales")
        self.assertEqual(doc_id_for("content/handbook/sales/plans.md"), "ghb:sales/plans")

    def test_snapshot_commits_and_renames(self):
        r0 = rev_at(self.repo, "2025-02-01")
        docs, paths = snapshot(self.repo, r0)
        self.assertEqual(sorted(d.doc_id for d in docs), ["ghb:finance/benefits", "ghb:sales/logging", "ghb:sales/plans"])
        cs = commits_between(self.repo, r0, "HEAD")
        self.assertEqual([c.subject for c in cs], ["Lower CSP threshold to 100k", "Move benefits page",
                                                    "Raise parking allowance"])
        self.assertEqual(cs[1].renames, (("content/handbook/finance/benefits.md",
                                          "content/handbook/finance/us-benefits.md"),))

    def test_real_changes_follow_renames(self):
        r0 = rev_at(self.repo, "2025-02-01")
        docs, paths = snapshot(self.repo, r0)
        changes, stats, paths_t1 = real_changes(self.repo, r0, rev_at(self.repo, "2026-01-01"), paths,
                                                self._extract_for(docs))
        got = sorted((c.doc_id, c.attribute, c.old_value, c.new_value) for c in changes)
        self.assertIn(("ghb:sales/plans", "contract_value", "300000 USD", "100000 USD"), got)
        self.assertIn(("ghb:sales/logging", "contract_value", "300000 USD", "100000 USD"), got)
        self.assertIn(("ghb:finance/benefits", "expense_limit", "325 USD", "340 USD"), got)   # edited after the move
        self.assertEqual(stats["renames_followed"], 1)
        self.assertEqual(paths_t1["ghb:finance/benefits"], "content/handbook/finance/us-benefits.md")
        self.assertEqual(len(read_pages(self.repo, "HEAD", paths_t1)), 3)

    def test_value_changes_pairs_lines(self):
        ext = lambda line: [type("F", (), {"subject": "s", "attribute": "a", "value": v, "value_type": "NUMERIC"})()
                            for v in ("1 USD",) if "$1" in line] + \
            [type("F", (), {"subject": "s", "attribute": "a", "value": "2 USD", "value_type": "NUMERIC"})()
             for _ in [0] if "$2" in line]
        ch = value_changes("intro\nlimit is $1\nend", "intro\nlimit is $2\nend", ext, doc_id="d", sha="x",
                           date="2025-01-01T00:00:00", commit_subject="m")
        self.assertEqual([(c.old_value, c.new_value, c.old_line, c.new_line) for c in ch],
                         [("1 USD", "2 USD", "limit is $1", "limit is $2")])

    def test_real_history_cases_labels_and_eval(self):
        from eval.erb_setup import build
        from eval.maintenance_eval import run
        from eval.real_history_eval import MODE, cases_from_changes, label_summary, staleness_labels
        from serving.bm25 import BM25
        r0 = rev_at(self.repo, "2025-02-01")
        docs, paths = snapshot(self.repo, r0)
        changes, _, _ = real_changes(self.repo, r0, rev_at(self.repo, "2026-01-01"), paths, self._extract_for(docs))
        s = build(docs, [], ingest_time=datetime(2025, 2, 1))
        at = datetime(2026, 1, 2)
        cases, skipped, origin = cases_from_changes(s, changes, at=at)
        # the two threshold edits are each other's copies (history gold, different page titles = subjects);
        # the parking edit has no copy
        self.assertEqual(sorted(c.artifact_id.split("#c")[0] for c in cases), ["ghb:sales/logging", "ghb:sales/plans"])
        self.assertEqual(skipped["no_copy"], 1)
        for c in cases:
            self.assertIn("$100k", c.new_content)
            self.assertEqual(c.effective, datetime(2025, 3, 1, 10, 0))
        labels = staleness_labels(s, cases, changes, origin, lambda *a: False)
        self.assertEqual(label_summary(labels)["by_label"], {"propagated_same_commit": 2})
        chunks = {n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)}
        recs = run(s, BM25(chunks), n_cases=len(cases), mode=MODE, at=at, strategies=("M0", "M6"), cases=cases,
                   include_v1=False, ablation=False)
        self.assertEqual(len(recs), 2 * len(cases))
        self.assertEqual({r.case_id for r in recs}, {c.case_id for c in cases})     # records keep the case id
        with self.assertRaises(ValueError):
            run(s, BM25(chunks), n_cases=1, mode="ADVERSARIAL", at=at, cases=cases)


if __name__ == "__main__":
    unittest.main()


class TestLineFacts(unittest.TestCase):
    def _ex(self, text):
        from p2_estimation.line_facts import LineFactExtractor
        return [(f.attribute, f.value) for f in LineFactExtractor().extract(
            text, artifact_id="c", source_id="confluence", domain="g", subject_hint="page")]

    def test_attribute_is_the_words_around_the_value(self):
        self.assertEqual(self._ex("Up to $340/month for transit"), [("ctx_up_month_transit", "340 USD")])
        self.assertEqual(self._ex("Up to $350/month for transit"), [("ctx_up_month_transit", "350 USD")])
        self.assertEqual(self._ex("Due date: 2025-08-01"), [("ctx_due_date", "2025-08-01")])

    def test_rows_versions_and_bare_numbers(self):
        self.assertEqual(self._ex("Urgent | Emergency | 30 minutes | 4 hours"),
                         [("ctx_urgent_emergency_1", "30 minutes"), ("ctx_urgent_emergency_2", "4 hours")])
        self.assertEqual(self._ex("Upgrade from 17.4.1 to 17.5.0 within 3 days"), [("ctx_upgrade_within", "3 days")])
        self.assertEqual(self._ex("Step 5"), [])
        self.assertEqual(self._ex("5 days"), [])                       # no context words: no identity

    def test_spans_point_at_the_value(self):
        from p2_estimation.line_facts import LineFactExtractor
        text = "intro line\nUp to $340/month for transit"
        f = LineFactExtractor().extract(text, artifact_id="c", source_id="s", domain="g", subject_hint="p")[0]
        self.assertEqual(text[f.span[0]:f.span[1]], "$340")
