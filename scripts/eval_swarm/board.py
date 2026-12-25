#!/usr/bin/env python3
"""Atomic eval-swarm task board and verification gate (Python 3.11+ stdlib only)."""

import argparse
import datetime
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

DEFAULT_QUEUE = Path(__file__).resolve().parent / "queue.json"
VALID_STATUSES = {
    "open",
    "claimed",
    "in_progress",
    "ready_for_review",
    "needs_revision",
    "accepted",
}


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def _locked_queue(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            else:
                data = {"version": 1, "tasks": []}
            yield data
            tmp = path.with_suffix(path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
                fh.write("\n")
            os.replace(tmp, path)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _find_task(data, task_id: str):
    for task in data["tasks"]:
        if task["id"] == task_id:
            return task
    raise SystemExit(f"error: task not found: {task_id}")


def cmd_init(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        if "tasks" not in data:
            data["tasks"] = []
    print(f"initialized {path} ({len(data['tasks'])} tasks)")


def cmd_create(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        if any(t["id"] == args.id for t in data["tasks"]):
            raise SystemExit(f"error: task already exists: {args.id}")
        task = {
            "id": args.id,
            "title": args.title,
            "category": args.category,
            "pattern": args.pattern,
            "target_files": [f.strip() for f in args.targets.split(",") if f.strip()],
            "acceptance_cmds": args.cmd or [],
            "status": "open",
            "claimed_by": None,
            "created_at": _now(),
            "updated_at": _now(),
            "verify": None,
            "summary": None,
            "review_history": [],
        }
        data["tasks"].append(task)
    print(f"created {args.id}: {args.title}")


def cmd_claim(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        chosen = None
        if args.id:
            t = _find_task(data, args.id)
            if t["status"] not in ("open", "needs_revision"):
                raise SystemExit(
                    f"error: task {args.id} is {t['status']} (claimed_by={t.get('claimed_by')}), cannot claim"
                )
            chosen = t
        else:
            for status_pref in ("needs_revision", "open"):
                for t in data["tasks"]:
                    if t["status"] != status_pref:
                        continue
                    if args.category and t["category"] != args.category:
                        continue
                    chosen = t
                    break
                if chosen:
                    break
        if not chosen:
            print("no claimable tasks")
            sys.exit(2)
        chosen["status"] = "claimed"
        chosen["claimed_by"] = args.agent
        chosen["updated_at"] = _now()
    print(json.dumps(chosen, indent=2))


def cmd_verify(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        task = _find_task(data, args.id)
        cmds = list(task.get("acceptance_cmds") or [])
        cwd = args.cwd or os.getcwd()
    if not cmds:
        raise SystemExit(f"error: task {args.id} has no acceptance_cmds")

    results = []
    all_ok = True
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        results.append({
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
            "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
        })

    record = {
        "ok": all_ok,
        "at": _now(),
        "cwd": cwd,
        "results": results,
    }
    with _locked_queue(path) as data:
        task = _find_task(data, args.id)
        task["verify"] = record
        task["updated_at"] = _now()
        if task["status"] == "claimed":
            task["status"] = "in_progress"

    print(f"verify {args.id}: {'PASS' if all_ok else 'FAIL'}")
    for r in results:
        status = "OK" if r["returncode"] == 0 else f"EXIT {r['returncode']}"
        print(f"  [{status}] {r['cmd']}")
        if r["returncode"] != 0 and r["stderr_tail"]:
            print(r["stderr_tail"])
    if not all_ok:
        sys.exit(1)


def cmd_submit(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        task = _find_task(data, args.id)
        if task.get("claimed_by") and task["claimed_by"] != args.agent:
            raise SystemExit(
                f"error: task {args.id} is claimed by {task['claimed_by']}, not {args.agent}"
            )
        verify = task.get("verify")
        if not verify or not verify.get("ok"):
            raise SystemExit(
                f"error: task {args.id} cannot move to ready_for_review without a passing verify"
            )
        task["status"] = "ready_for_review"
        task["summary"] = args.summary
        task["submitted_at"] = _now()
        task["updated_at"] = _now()
    print(f"submitted {args.id} -> ready_for_review")


def cmd_review(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        task = _find_task(data, args.id)
        if task["status"] not in ("ready_for_review", "needs_revision", "accepted"):
            raise SystemExit(f"error: task {args.id} is {task['status']}, not ready for review")
        entry = {
            "reviewer": args.reviewer,
            "verdict": args.verdict,
            "notes": args.notes,
            "at": _now(),
        }
        task.setdefault("review_history", []).append(entry)
        if args.verdict == "ready":
            task["status"] = "ready_for_review"
        elif args.verdict == "accepted":
            task["status"] = "accepted"
        else:
            task["status"] = "needs_revision"
            task["claimed_by"] = None
        task["updated_at"] = _now()
    print(f"reviewed {args.id}: {args.verdict} (status={task['status']})")


def _format_table(tasks):
    lines = ["id\tstatus\tpattern\tclaimed_by\tverified\ttitle"]
    for t in tasks:
        v = t.get("verify")
        vstr = "pass" if v and v.get("ok") else ("fail" if v else "-")
        lines.append(
            f"{t['id']}\t{t['status']}\t{t['pattern']}\t{t.get('claimed_by') or '-'}\t{vstr}\t{t['title']}"
        )
    return "\n".join(lines)


def cmd_status(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        tasks = list(data["tasks"])
    print(_format_table(tasks))


def cmd_report(args):
    path = Path(args.queue)
    with _locked_queue(path) as data:
        tasks = list(data["tasks"])
    counts = {}
    for t in tasks:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    lines = [
        "# Eval Swarm Report",
        "",
        f"Generated: {_now()}",
        "",
        "## Summary",
        "",
    ]
    for st in ("accepted", "ready_for_review", "in_progress", "claimed", "needs_revision", "open"):
        if counts.get(st):
            lines.append(f"- **{st}**: {counts[st]}")
    lines += [
        "",
        "## Tasks",
        "",
        "| ID | Status | Pattern | Owner | Verify | Title |",
        "|---|---|---|---|---|---|",
    ]
    for t in tasks:
        v = t.get("verify")
        vstr = "pass" if v and v.get("ok") else ("fail" if v else "-")
        lines.append(
            f"| {t['id']} | {t['status']} | {t['pattern']} | {t.get('claimed_by') or '-'} | {vstr} | {t['title']} |"
        )
    lines.append("")
    for t in tasks:
        if t.get("summary") or t.get("review_history"):
            lines.append(f"### {t['id']}: {t['title']}")
            if t.get("summary"):
                lines.append(f"- Summary: {t['summary']}")
            for r in t.get("review_history") or []:
                lines.append(f"- Review ({r['reviewer']}, {r['verdict']}): {r['notes']}")
            lines.append("")
    report_text = "\n".join(lines)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text, encoding="utf-8")
        print(f"wrote report to {out_path}")
    else:
        print(report_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE), help="path to queue.json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init")

    p = sub.add_parser("create")
    p.add_argument("--id", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--pattern", required=True)
    p.add_argument("--targets", default="")
    p.add_argument("--cmd", action="append", default=[])

    p = sub.add_parser("claim")
    p.add_argument("--agent", required=True)
    p.add_argument("--id", default="")
    p.add_argument("--category", default="")

    p = sub.add_parser("verify")
    p.add_argument("id")
    p.add_argument("--cwd", default="")

    p = sub.add_parser("submit")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--summary", required=True)

    p = sub.add_parser("review")
    p.add_argument("id")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--verdict", choices=("ready", "needs_revision", "accepted"), required=True)
    p.add_argument("--notes", required=True)

    sub.add_parser("status")

    p = sub.add_parser("report")
    p.add_argument("--out", default="")

    args = parser.parse_args()
    dispatch = {
        "init": cmd_init,
        "create": cmd_create,
        "claim": cmd_claim,
        "verify": cmd_verify,
        "submit": cmd_submit,
        "review": cmd_review,
        "status": cmd_status,
        "report": cmd_report,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
