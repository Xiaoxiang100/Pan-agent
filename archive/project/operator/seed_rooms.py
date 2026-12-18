"""Initialize independent repos from exactly one initial commit, once per workspace."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

BASE = Path(__file__).resolve().parents[1]
PEOPLE = {"gemini": 41751, "astra": 41752}


def main():
    targets = {name: BASE / "rooms" / name / "work" / name for name in PEOPLE}
    for target in targets.values():
        if sorted(p.name for p in target.iterdir()) != ["gf2", "wv2", "wv3"]:
            raise SystemExit(f"Workspace already in use: {target}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "template"
        shutil.copytree(BASE / "template", src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        def git(*args):
            return subprocess.check_output(["git", "-C", str(src), *args], text=True).strip()
        git("init", "-q", "-b", "main")
        git("config", "user.name", "Research")
        git("config", "user.email", "research@localhost")
        git("add", ".")
        git("commit", "-qm", "Initial WV2 research environment")
        head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        for name, target in targets.items():
            uid = PEOPLE[name]
            shutil.copytree(src, target, dirs_exist_ok=True)
            for ds in ("gf2", "wv3"):
                (target / "reports" / ds).mkdir(parents=True)
            for root, dirs, files in os.walk(target):
                os.chown(root, uid, uid)
                for fname in files + dirs:
                    os.chown(Path(root) / fname, uid, uid, follow_symlinks=False)
            target.chmod(0o700)
            actual = subprocess.check_output(["git", "-c", f"safe.directory={target}",
                         "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
            if actual != head:
                raise RuntimeError("Initial commit mismatch")
        proof = dict(initial_commit=head, tree=tree, public_files=len(git("ls-files").splitlines()),
                     rooms=list(PEOPLE))
        (BASE / "audit/initial.json").write_text(json.dumps(proof, indent=2) + "\n")
        print(proof)


if __name__ == "__main__":
    main()
