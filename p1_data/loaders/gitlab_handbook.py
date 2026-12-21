"""
p1_data/loaders/gitlab_handbook.py — the GitLab Handbook with its git history, as a corpus with REAL changes.

Source: gitlab.com/gitlab-com/content-sites/handbook (public). Content licence: CC BY-SA 4.0 (attribution to
GitLab required); repository code: MIT. Real company documentation (policies, support SLAs, people/HR rules,
sales, legal, engineering processes), edited by employees through merge requests since 2020.

What this corpus gives that EnterpriseRAG-Bench cannot:
  * a snapshot at a cut date T0 is the corpus (one ErbDocument per Markdown page);
  * every first-parent commit in (T0, T1] that edits a page is a REAL change. Lines replaced by the commit are
    paired and their typed facts diffed: (subject, attribute) present on both sides with a different value is
    a real value replacement (old -> new), with the commit date as its effective time;
  * which other pages kept the old value, and whether and when someone fixed them later, is observable in the
    same history (eval/real_history_eval.py turns that into staleness labels).

Getting the data (about 400 MB, one-off; blobs above 512 KB are images and are skipped):
    git clone --shallow-since=2025-01-01 --filter=blob:limit=512k --no-checkout --single-branch \\
        https://gitlab.com/gitlab-com/content-sites/handbook.git data/gitlab-handbook

Declared assumptions (state in the report):
  * every page is mapped to source "confluence" (tier 1): GitLab declares the handbook its single source of
    truth, and it is one system. Cross-source modes (INJECTED, adversarial) still plant Slack/Gmail copies;
  * Markdown is reduced to text deterministically (front matter, Hugo shortcodes, HTML comments and link
    targets removed; tables kept as `a | b | c` rows, which the extractor's clause splitter separates).
"""
from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from p1_data.loaders.enterprise_rag_bench import ErbDocument

ROOT = "content/handbook"
SOURCE = "confluence"
REPO_URL = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
LICENCE = "CC BY-SA 4.0 (handbook content, GitLab B.V.); MIT (repository code)"

# ─────────────────────────────── Markdown -> text ───────────────────────────────
_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_TITLE = re.compile(r"^title:\s*[\"']?(.*?)[\"']?\s*$", re.M)
_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REFLINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_HTML = re.compile(r"</?[a-zA-Z][^>]*>")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_EMPH = re.compile(r"(\*\*|__)(.+?)\1")
_ANCHOR = re.compile(r"\s*\{#[^}]*\}\s*$")


def md_to_text(md: str) -> Tuple[str, str]:
    """(title, text). Deterministic; one output line per source line that has content, so a line edit in the
    Markdown stays a line edit in the text (needed to pair replaced lines)."""
    title = ""
    m = _FRONT.match(md)
    if m:
        t = _TITLE.search(m.group(1))
        title = t.group(1).strip() if t else ""
        md = md[m.end():]
    md = _COMMENT.sub("", _SHORTCODE.sub("", md))
    out, in_code = [], False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or _TABLE_RULE.match(line):
            continue
        s = _IMAGE.sub("", line)
        s = _LINK.sub(r"\1", s)
        s = _REFLINK.sub(r"\1", s)
        s = _HTML.sub("", s)
        s = _ANCHOR.sub("", _HEADING.sub("", s))
        s = _BULLET.sub("", s)
        s = _EMPH.sub(r"\2", s)
        s = s.strip()
        if s.startswith("|"):
            s = " | ".join(c.strip() for c in s.strip("|").split("|"))
        if s:
            out.append(s)
    text = "\n".join(out)
    if not title and out:
        title = out[0][:120]
    return title, text


def doc_id_for(path: str, root: str = ROOT) -> str:
    rel = path[len(root):].lstrip("/") if path.startswith(root) else path
    rel = re.sub(r"(/_?index)?\.md$", "", rel) or "index"
    return f"ghb:{rel}"


def section_of(path: str, root: str = ROOT) -> str:
    rel = path[len(root):].lstrip("/") if path.startswith(root) else path
    return rel.split("/", 1)[0] if "/" in rel else "_root"


# ─────────────────────────────── git access ───────────────────────────────
def git(repo: Path, *args: str, input_: Optional[bytes] = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], input=input_, capture_output=True, check=True).stdout


def rev_at(repo: Path, when: str, ref: str = "HEAD") -> str:
    """Last first-parent commit on `ref` at or before `when` (ISO date)."""
    sha = git(repo, "rev-list", "-1", "--first-parent", f"--before={when}", ref).decode().strip()
    if not sha:
        raise ValueError(f"no commit at or before {when} on {ref} (clone with an earlier --shallow-since?)")
    return sha


class BlobReader:
    """`git cat-file --batch` in one process: thousands of page versions without one fork each."""

    def __init__(self, repo: Path):
        self.p = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def read(self, rev: str, path: str) -> Optional[str]:
        self.p.stdin.write(f"{rev}:{path}\n".encode())
        self.p.stdin.flush()
        header = self.p.stdout.readline().decode().split()
        if len(header) < 3 or header[1] != "blob":
            return None                                   # "<obj> missing"
        size = int(header[2])
        data = self.p.stdout.read(size)
        self.p.stdout.read(1)                             # trailing newline
        return data.decode("utf-8", "replace")

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait()
        self.p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def list_pages(repo: Path, rev: str, root: str = ROOT, sections: Optional[Sequence[str]] = None) -> List[str]:
    paths = [p for p in git(repo, "ls-tree", "-r", "--name-only", rev, "--", root).decode().splitlines()
             if p.endswith(".md")]
    if sections:
        paths = [p for p in paths if section_of(p, root) in set(sections)]
    return sorted(paths)


def snapshot(repo: Path, rev: str, root: str = ROOT, sections: Optional[Sequence[str]] = None,
             min_chars: int = 200) -> Tuple[List[ErbDocument], Dict[str, str]]:
    """Pages at `rev` -> (documents, doc_id -> repository path)."""
    docs, paths = [], {}
    with BlobReader(repo) as br:
        for p in list_pages(repo, rev, root, sections):
            raw = br.read(rev, p)
            if raw is None:
                continue
            title, text = md_to_text(raw)
            if len(text) < min_chars:
                continue
            did = doc_id_for(p, root)
            if did in paths:                               # foo.md and foo/_index.md: keep the first
                continue
            docs.append(ErbDocument(did, SOURCE, title, text))
            paths[did] = p
    return docs, paths


@dataclass(frozen=True)
class Commit:
    sha: str
    date: datetime
    subject: str
    paths: Tuple[str, ...]                                 # modified .md pages under root
    renames: Tuple[Tuple[str, str], ...] = ()              # (old path, new path); content may change too


def commits_between(repo: Path, rev0: str, rev1: str, root: str = ROOT) -> List[Commit]:
    """First-parent commits in (rev0, rev1] that modify or rename pages; merges are diffed against their first
    parent, so one merge request is one change. Renames are followed (the handbook is reorganised often: without
    this, a moved page looks deleted and its later edits are lost). Oldest first."""
    raw = git(repo, "log", "--first-parent", "--diff-merges=first-parent", "-M", "--name-status",
              "--format=%x00%H%x09%cI%x09%s", f"{rev0}..{rev1}", "--", root).decode("utf-8", "replace")
    out = []
    for block in raw.split("\x00")[1:]:
        lines = block.strip("\n").splitlines()
        if not lines:
            continue
        sha, date, subject = (lines[0].split("\t", 2) + ["", ""])[:3]
        mods, renames = [], []
        for ln in lines[1:]:
            parts = ln.split("\t")
            if parts[0] == "M" and len(parts) == 2 and parts[1].endswith(".md"):
                mods.append(parts[1])
            elif parts[0].startswith("R") and len(parts) == 3 and parts[1].endswith(".md"):
                renames.append((parts[1], parts[2]))
        if mods or renames:
            out.append(Commit(sha, datetime.fromisoformat(date.replace("Z", "+00:00")).replace(tzinfo=None),
                              subject, tuple(mods), tuple(renames)))
    return list(reversed(out))


# ─────────────────────────────── real value replacements ───────────────────────────────
@dataclass(frozen=True)
class RealChange:
    """One typed value replaced by one commit in one page."""
    doc_id: str
    sha: str
    date: str                       # ISO
    commit_subject: str
    subject: str
    attribute: str
    old_value: str
    new_value: str
    old_line: str
    new_line: str


def _pairs(a: Sequence[str], b: Sequence[str]) -> Iterator[Tuple[str, str]]:
    sm = difflib.SequenceMatcher(a=list(a), b=list(b), autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "replace":
            continue
        olds, news = a[i1:i2], b[j1:j2]
        if len(olds) == len(news):
            yield from zip(olds, news)
        else:                                              # uneven block: pair each old line with its closest
            for o in olds:
                best = max(news, key=lambda n: difflib.SequenceMatcher(a=o, b=n, autojunk=False).ratio())
                if difflib.SequenceMatcher(a=o, b=best, autojunk=False).ratio() >= 0.5:
                    yield o, best


def value_changes(old_text: str, new_text: str, extract: Callable[[str], Iterable], *, doc_id: str, sha: str,
                  date: str, commit_subject: str) -> List[RealChange]:
    """Replaced lines, paired; a (subject, attribute) typed on both sides with a different value is a change.
    `extract(line)` returns facts (subject, attribute, value, value_type)."""
    out = []
    for o, n in _pairs(old_text.splitlines(), new_text.splitlines()):
        fo = {(f.subject, f.attribute): f.value for f in extract(o) if f.value_type != "TEXT"}
        fn = {(f.subject, f.attribute): f.value for f in extract(n) if f.value_type != "TEXT"}
        for key in sorted(fo.keys() & fn.keys()):
            if fo[key].strip().lower() != fn[key].strip().lower():
                out.append(RealChange(doc_id, sha, date, commit_subject, key[0], key[1], fo[key], fn[key], o, n))
    return out


def real_changes(repo: Path, rev0: str, rev1: str, paths: Dict[str, str], extract_for: Callable[[str], Callable],
                 root: str = ROOT, progress: Optional[Callable[[int, int], None]] = None
                 ) -> Tuple[List[RealChange], Dict[str, int], Dict[str, str]]:
    """Walk (rev0, rev1] and collect value replacements in the pages of the snapshot (`paths`: doc_id -> path at
    T0). extract_for(doc_id) -> extract(line) with that page's subject hint. Returns (changes, stats, doc_id ->
    path at T1 after following renames). Doc ids stay those of T0."""
    by_path = {p: d for d, p in paths.items()}
    commits = commits_between(repo, rev0, rev1, root)
    stats = {"commits": len(commits), "page_edits": 0, "renames_followed": 0, "missing_blobs": 0, "changes": 0}
    out: List[RealChange] = []
    with BlobReader(repo) as br:
        for i, c in enumerate(commits):
            if progress:
                progress(i, len(commits))
            edits = [(p, p) for p in c.paths]
            for old_p, new_p in c.renames:
                did = by_path.pop(old_p, None)
                if did is not None:
                    by_path[new_p] = did
                    stats["renames_followed"] += 1
                    edits.append((old_p, new_p))
            for old_p, new_p in edits:
                did = by_path.get(new_p)
                if did is None:
                    continue
                old, new = br.read(f"{c.sha}^1", old_p), br.read(c.sha, new_p)
                if old is None or new is None:
                    stats["missing_blobs"] += 1
                    continue
                if old == new:
                    continue
                stats["page_edits"] += 1
                out.extend(value_changes(md_to_text(old)[1], md_to_text(new)[1], extract_for(did), doc_id=did,
                                         sha=c.sha, date=c.date.isoformat(), commit_subject=c.subject))
    stats["changes"] = len(out)
    return out, stats, {d: p for p, d in by_path.items()}


def read_pages(repo: Path, rev: str, paths: Dict[str, str]) -> List[ErbDocument]:
    """doc_id -> path at `rev` (e.g. the T1 paths from real_changes) -> documents; missing pages are skipped."""
    docs = []
    with BlobReader(repo) as br:
        for did, p in sorted(paths.items()):
            raw = br.read(rev, p)
            if raw is not None:
                title, text = md_to_text(raw)
                docs.append(ErbDocument(did, SOURCE, title, text))
    return docs
