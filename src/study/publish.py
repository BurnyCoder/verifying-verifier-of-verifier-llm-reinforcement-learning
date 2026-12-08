"""Publish committed study artifacts and role adapters to the registered public repositories."""

import gzip
import re
import shutil
import subprocess

from .design import GITHUB
from .storage import ORIGINAL_RESULTS, ROOT, SCOPE, STATE, adapter, log_directory, read_json, stamp, write_json

DATA = "BurnyCoder/recursive-judge-grpo-study"
MODELS = "BurnyCoder/recursive-judge-grpo-adapters"


def absolute_links(markdown, folder=""):
    """Point repository-relative Markdown links at GitHub.

    The Hub resolves a relative link in a card against the repository root URL, not `/blob/main/`, so links such as
    `src/study/training.py` would 404 there. Absolute URLs, page anchors and mail links are left unchanged.
    """
    base = f"{GITHUB}/blob/main/{folder}"
    return re.sub(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", lambda m: f"]({base}{m[1]})", markdown)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def publish(milestone, run=None):
    from huggingface_hub import CommitOperationAdd, HfApi
    from .report import build

    receipt = STATE/"publication"/(milestone+".json")
    if receipt.exists():
        return
    if ORIGINAL_RESULTS != (ROOT/"results").resolve():
        raise RuntimeError("Independent replication results use local reporting; the public release uses the registered results directory")
    if milestone.startswith("new-judges-"):
        from .frozen_device import close_device_records
        close_device_records()
    build()
    if git("branch", "--show-current") != "main":
        raise RuntimeError("Publish experiment milestones from the merged main checkout")
    git("add", "--", "README.md", "results", "reports", "docs")
    release = f"{SCOPE}/{milestone}" if SCOPE else milestone
    if git("diff","--cached","--name-only"):
        git("commit","-m",f"Record {release} study milestone")
    git("push","origin","main")
    head = git("rev-parse","HEAD")
    api = HfApi()
    previous = read_json(STATE/"publication"/"latest.json", {})
    changed = (git("diff","--name-only","--diff-filter=ACMRT",previous["git"],head) if previous
               else git("ls-files"))
    paths = [p for p in changed.splitlines() if (ROOT/p).is_file() and p!=".env"]
    operations = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(ROOT/p)) for p in paths if p!="README.md"]
    dataset_card = ("---\npretty_name: Recursive judge evidence and GRPO outcomes\nviewer: false\n---\n"
                    + absolute_links((ROOT/"README.md").read_text(encoding="utf-8")))
    operations.append(CommitOperationAdd(path_in_repo="README.md",path_or_fileobj=dataset_card.encode()))
    logdir = log_directory()/(milestone if not run else run)
    if milestone.endswith("-development") or milestone.endswith("-final"):
        logdir = log_directory()/(run+"-development" if run and run.startswith("new-judges/") else milestone)
    native_logs = list(logdir.glob("*-server.log")) if milestone.startswith(("new-judges-","solver-fit-")) else []
    for path in sorted([*logdir.glob("*.jsonl"),*native_logs]):
        packed=STATE/"publication"/"compressed"/logdir.name/(path.name+".gz")
        packed.parent.mkdir(parents=True,exist_ok=True)
        with path.open("rb") as source, gzip.open(packed,"wb",compresslevel=5) as target:
            shutil.copyfileobj(source,target)
        relative = logdir.relative_to(ROOT).as_posix()
        operations.append(CommitOperationAdd(path_in_repo=f"{relative}/{packed.name}",path_or_fileobj=str(packed)))
    if operations:
        api.create_commit(repo_id=DATA,repo_type="dataset",operations=operations,commit_message=f"{release} · {head[:12]}")
    base_model = "base_model: Qwen/Qwen2.5-1.5B-Instruct"
    base_probe = read_json(ORIGINAL_RESULTS/"solver-fit/base-2b/result.json", {})
    if base_probe.get("updates")==1:
        base_model = f"base_model:\n- Qwen/Qwen2.5-1.5B-Instruct\n- {base_probe['model']}"
    card = (f"---\n{base_model}\nlibrary_name: peft\nlicense: apache-2.0\n---\n"
            "# Recursive judge GRPO adapters\n\nRole-specific adapters use runs/RUN_ID for the original study and runs/calibrated/RUN_ID for the amended comparison. "
            "The original solver revision is 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. "
            "The matched solvers rewarded by frozen Qwen3.5-4B use runs/new-judges/winner-d1, winner-d2 and winner-d3 for one, two and three judges respectively; "
            "the suffixes -29 and -43 mark seed replicates and winner-d2-17r a same-seed rerun. One-step hardware trials use runs/solver-fit/ and record their own base model, revision and precision. "
            f"[Study, run matrix and evaluation]({GITHUB}). "
            f"[Raw data, logs and paper](https://huggingface.co/datasets/{DATA}). "
            f"[Load an adapter]({GITHUB}/blob/main/docs/usage.md#using-a-published-adapter).\n\n"
            +absolute_links((ROOT/"reports/summary.md").read_text(encoding="utf-8"), "reports/"))
    api.upload_file(path_or_fileobj=card.encode(),path_in_repo="README.md",repo_id=MODELS,
                    commit_message=f"Update study card at {release}")
    probe = read_json(ORIGINAL_RESULTS/run/"result.json", {}) if run and run.startswith("solver-fit/") else {}
    if run and (adapter(run)/"adapter_config.json").is_file() and (milestone.endswith("-trained") or probe.get("updates")==1):
        folder = "/".join(part for part in ("runs", SCOPE, run) if part)
        api.upload_folder(folder_path=str(adapter(run)), path_in_repo=folder,repo_id=MODELS,
                          commit_message=f"Publish {folder} role adapter")
    marker={"git":head,"time":stamp(),"milestone":release}
    write_json(receipt,marker)
    write_json(STATE/"publication"/"latest.json",marker)
