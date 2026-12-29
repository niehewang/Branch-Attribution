"""Check distributed source files, commit messages, paths and reachable blobs."""

from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
required = {
    "README.md",
    ".gitignore",
    "SECURITY.md",
    "CITATION.cff",
    "requirements.txt",
    ".github/workflows/checks.yml",
    "tools/verify.py",
    "tools/audit.py",
    "tests/test_models.py",
    "data/sources.json",
}
patterns = {
    "credential": r"\b(?:gh[pousr]_[\w]{20,}|github_pat_\w{18,}|AKIA[A-Z0-9]{16}|sk-[a-z0-9_-]{22,})|BEGIN [A-Z ]*PRIVATE KEY|(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*\S{5,}|https?://[^/\s]+:[^/\s]+@",
    "machine": r"(?:[A-Z]:[/\\](?!/)|/(?:home|Users|mnt|root|scratch|media|srv|opt)/|(?:\d{1,3}\.){3}\d{1,3}\b|ProxyJump\s+\S|ssh\s+\S+@|drive\.google\.com/)",
    "private notes": r"\b(?:TODO|FIXME|HANDOFF|INTERNAL[_ -]ONLY|PRIVATE[_ -]DRAFT|PROJECT[_ -]STATE|WORK[_ -]LOG|CHAT[_ -]HISTORY)\b",
    "publication notes": r"\b(?:submitted to|under review|planned submission|target venue|camera.ready|transactions on|submission deadline|journal decision|reviewer comments)\b",
}
# Form each pattern from its raw spelling only inside this scanner.
checks = {k: re.compile(v, re.I) for k, v in patterns.items()}


def scan(name, data):
    if len(data) > 1_000_000 or b"\0" in data:
        raise ValueError(f"Large or binary file: {name}")
    if re.search(
        r"(^|/)(?:\.env|\.ssh|\.idea|\.vscode|__pycache__|\.ipynb_checkpoints|results)(/|\.|$)|\.(?:log|pem|key|zip|tar|pkl|npy|npz|pt|pth|ckpt|ipynb|docx?|pdf|pyc)$",
        name,
        re.I,
    ):
        raise ValueError(f"Unexpected path: {name}")
    s = data.decode("utf8")
    if name == "tools/audit.py":
        s = re.sub(r"(?ms)^patterns = \{\n.*?^\}", "", s, count=1)
    for kind, pattern in checks.items():
        if pattern.search(name + "\n" + s):
            raise ValueError(f"Check {kind} in {name}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def audit():
    repo = (ROOT / ".git").exists()
    if repo:
        files = set(
            git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
            .decode()
            .split("\0")
        ) - {""}
    else:
        files = {
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and ".venv" not in p.parts
            and "results" not in p.parts
        }
    if not required <= files:
        raise ValueError("Missing required files: " + str(required - files))
    for f in files:
        if (ROOT / f).is_symlink():
            raise ValueError("Symlink: " + f)
        scan(f, (ROOT / f).read_bytes())
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    if "No software license" not in readme or "LICENSE" in files:
        raise ValueError("Reconcile the license statement and files")
    if "github.com/niehewang/Branch-Attribution" not in (
        ROOT / "CITATION.cff"
    ).read_text(encoding="utf8"):
        raise ValueError("Check repository identity")
    print(len(files), "current files checked")
    if not repo:
        print("Source snapshot. No Git history present.")
        return
    seen = set()
    commits = git("rev-list", "--all", "HEAD").decode().split()
    for commit in commits:
        scan("message", git("show", "-s", "--format=%B", commit))
        for item in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not item:
                continue
            meta, name = item.decode().split("\t", 1)
            mode, typ, oid = meta.split()
            if typ != "blob" or mode not in ("100644", "100755"):
                raise ValueError("Unexpected object: " + name)
            if (oid, name) not in seen:
                scan(name, git("cat-file", "blob", oid))
                seen.add((oid, name))
    scan("refs", git("for-each-ref", "--format=%(refname)"))
    print(len(commits), "commits and", len(seen), "file versions checked")


if __name__ == "__main__":
    audit()
