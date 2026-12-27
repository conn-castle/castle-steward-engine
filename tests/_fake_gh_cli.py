"""Stdlib-only fake `gh` CLI executable used by coding workflow tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def gh_comment(
    cid: int, body: str, user: str = "alice", ts: str = "2026T01Z", **kw: Any
) -> dict[str, Any]:
    utype = "Bot" if kw.pop("bot", False) else "User"
    return {
        "id": cid,
        "body": body,
        "user": {"login": user, "type": utype},
        "created_at": ts,
        "updated_at": kw.pop("updated_at", ts),
        "html_url": f"https://example.test/c/{cid}",
        **kw,
    }


def gh_tcomment(
    cid: int, body: str, author: str = "alice", ts: str = "2026T01Z", updated_at: str | None = None
) -> dict[str, Any]:
    return {
        "fullDatabaseId": str(cid),
        "author": {"login": author},
        "body": body,
        "url": f"https://example.test/c/{cid}",
        "createdAt": ts,
        "updatedAt": updated_at or ts,
    }


def save(sf: Path, data: dict[str, Any]) -> None:
    tmp = sf.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(sf)


def _fail(msg: str, code: int = 1) -> None:
    sys.stderr.write(f"{msg}\n")
    sys.exit(code)


def _pr_json(st: dict[str, Any], args: list[str], **overrides: Any) -> dict[str, Any]:
    data = {
        **st,
        "number": st.get("view_number", st["number"]),
        "isDraft": st.get("isDraft", False),
        "mergeStateStatus": st.get("mergeStateStatus", "CLEAN"),
        "statusCheckRollup": st.get("checks", []),
        "mergeCommit": {"oid": st.get("mergeCommit", "deadbeef")},
        **overrides,
    }
    fields = args[args.index("--json") + 1].split(",")
    return {key: data[key] for key in fields if key in data}


def _pr_view(sf: Path, st: dict[str, Any], args: list[str]) -> None:
    if error := st.pop("gh_error_once", None):
        save(sf, st)
        _fail(error)
    if st.get("gh_error"):
        _fail(str(st["gh_error"]))
    if len(args) > 2 and not args[2].startswith("--") and int(args[2]) != st.get("number"):
        _fail("pull request not found")
    if st.get("no_pr"):
        _fail(f'no pull requests found for branch "{st.get("headRefName", "feat/task")}"')
    v = st["views"] = st.get("views", 0) + 1
    st.update(st.pop("on_view", {}))
    mstatus = st.get("mergeStateStatus", "CLEAN")
    if str(v) in st.get("checks_by_view", {}):
        checks = st["checks_by_view"][str(v)]
    elif st.get("pending_views", 0) >= v:
        checks = st.get(
            "pending_checks", [{"name": "ci", "status": "IN_PROGRESS", "conclusion": ""}]
        )
        mstatus = st.get("pending_merge_state", "UNKNOWN")
    else:
        checks = st.get("checks", [])
    if v in st.get("flip_dirty_on_views", []):
        mstatus = "DIRTY"
    st["viewed_checks"] = checks
    save(sf, st)
    print(json.dumps(_pr_json(st, args, mergeStateStatus=mstatus, statusCheckRollup=checks)))


def _pr_merge(sf: Path, st: dict[str, Any], args: list[str]) -> None:
    st["merge_attempts"] = st.get("merge_attempts", 0) + 1
    if failure := st.pop("merge_failure", None):
        st.update(failure[1])
        save(sf, st)
        code = failure[0]
        _fail(code if isinstance(code, str) else f"gh: Merge failed (HTTP {code})")
    methods = [m for m in ("--squash", "--merge", "--rebase") if m in args]
    if len(methods) != 1:
        _fail("merge method flag required", 2)
    if args[args.index("--match-head-commit") + 1] != st["headRefOid"]:
        _fail("head sha mismatch")
    st.update(state="MERGED", merge_method=methods[0], merges=st.get("merges", 0) + 1)
    save(sf, st)
    print("merged")


def _api_slurp(st: dict[str, Any], ep: str, rest: list[str]) -> None:
    num = str(st["number"])
    if ep == "graphql" and f"head={st['headRefOid']}" in rest:
        nodes = [{"id": f"run-{i}", **check} for i, check in enumerate(st["viewed_checks"])]
        commit = {"statusCheckRollup": {"contexts": {"nodes": nodes}}}
        print(json.dumps([{"data": {"repository": {"commit": commit}}}]))
    elif ep == "graphql":
        pages = st.get("graphql_pages") or [
            {
                "data": {
                    "repository": {
                        "pullRequest": {"reviewThreads": {"nodes": st.get("review_threads", [])}}
                    }
                }
            }
        ]
        print(json.dumps(pages))
    elif ep.endswith(f"/pulls/{num}/reviews"):
        print(json.dumps(st.get("review_pages", [st.get("reviews", [])])))
    elif ep.endswith(f"/pulls/{num}/comments"):
        replies = [
            {
                "id": p["id"],
                "body": p["body"],
                "in_reply_to_id": int(p["endpoint"].split("/")[-2]),
                "user": {"login": "pr-owner"},
            }
            for p in st.get("posted_replies", [])
            if p["endpoint"].endswith("/replies")
        ]
        unrelated: list[dict[str, Any]] = [{"id": 7, "body": None}]
        if replies and st.get("reply_error_after_post"):
            unrelated.append({**replies[0], "id": 8, "user": {"login": "someone-else"}})
        print(json.dumps([[*unrelated, *replies]]))
    elif ep.endswith(f"/issues/{num}/comments"):
        print(json.dumps(st.get("issue_comment_pages", [st.get("issue_comments", [])])))
    elif ep.endswith("/check-suites"):
        if st.get("check_suites_error"):
            _fail(str(st["check_suites_error"]))
        suites = st.get("check_suites_by_view", {}).get(
            str(st.get("views", 0)), st.get("check_suites", [])
        )
        print(json.dumps([{"check_suites": suites}]))
    else:
        _fail(f"unsupported gh api endpoint: {ep}", 2)


def _api_post(sf: Path, st: dict[str, Any], ep: str, rest: list[str]) -> None:
    if "-F" in rest:
        _fail("must use -f, not -F, for reply body", 2)
    body = rest[rest.index("-f") + 1].removeprefix("body=")
    rid = st.get("next_reply_id", 1000)
    st["next_reply_id"] = rid + 1
    ts = f"2026-01-01T00:00:{rid % 60:02d}Z"
    posted = st.setdefault("posted_replies", [])
    posted.append({"endpoint": ep, "id": rid, "body": body})
    if ep.endswith("/replies"):
        root = str(int(ep.split("/")[-2]))
        node = gh_tcomment(rid, body, "pr-owner", ts)
        for t in st.get("review_threads", []):
            nodes = t.setdefault("comments", {}).setdefault("nodes", [])
            if nodes and nodes[0].get("fullDatabaseId") == root:
                nodes.append(node)
                break
    else:
        st.setdefault("issue_comments", []).append(gh_comment(rid, body, "pr-owner", ts))
    save(sf, st)
    if st.get("reply_error_after_post") and len(posted) == 1:
        _fail("gh: Server Error (HTTP 502)")
    print(json.dumps({"id": rid}))


def _api(sf: Path, st: dict[str, Any], args: list[str]) -> None:
    rest = [a for a in args[1:] if a not in ("--paginate", "--slurp")]
    ep = rest[0]
    if ep.endswith("/update-branch"):
        assert args[args.index("--method") + 1] == "PUT"
        assert "expected_head_sha=" + st["headRefOid"] in args
        if rejection := st.get("update_error"):
            sys.exit(rejection)
        st.update(
            headRefOid=st.pop("updated_head"),
            mergeStateStatus="CLEAN",
            pending_views=st["views"] + 2,
            pending_checks=[],
            pending_merge_state="BLOCKED",
        )
        save(sf, st)
    elif ep == "user":
        print(json.dumps({"login": "pr-owner"}))
    elif "/compare/" in ep:
        if "compare" not in st:
            _fail("compare unavailable")
        print(json.dumps(st["compare"]))
    elif "--paginate" in args and "--slurp" in args:
        _api_slurp(st, ep, rest)
    elif ep == f"repos/{{owner}}/{{repo}}/pulls/{st['number']}":
        print(
            json.dumps(
                {
                    "merged": st["state"] == "MERGED",
                    "head": {"sha": st["headRefOid"]},
                    "merge_commit_sha": st.get("mergeCommit", "deadbeef"),
                    **{
                        k: st.get(k, 0)
                        for k in ("changed_files", "commits", "additions", "deletions")
                    },
                }
            )
        )
    else:
        _api_post(sf, st, ep, rest)


def main() -> None:
    sf, args = Path(__file__).with_name("gh_state.json"), sys.argv[1:]
    st: dict[str, Any] = json.loads(sf.read_text(encoding="utf-8"))
    cmd = args[:2]
    if cmd == ["pr", "view"]:
        _pr_view(sf, st, args)
    elif cmd == ["pr", "list"]:
        if st.get("gh_error"):
            _fail(str(st["gh_error"]))
        head = args[args.index("--head") + 1] if "--head" in args else None
        empty = (
            st.get("no_pr") or st.get("state") != "OPEN" or (head and head != st.get("headRefName"))
        )
        print("[]" if empty else json.dumps([_pr_json(st, args)]))
    elif cmd == ["repo", "view"]:
        st["repo_views"] = st.get("repo_views", 0) + 1
        save(sf, st)
        print(
            json.dumps(
                {
                    k: st.get(k, True)
                    for k in ("squashMergeAllowed", "mergeCommitAllowed", "rebaseMergeAllowed")
                }
            )
        )
    elif cmd == ["pr", "merge"]:
        _pr_merge(sf, st, args)
    elif cmd == ["pr", "checks"]:
        if st.get("checks_error"):
            _fail(str(st["checks_error"]))
        if (req := st.get("required_checks")) is None:
            _fail("no required checks reported")
        print(json.dumps(req))
        sys.exit(st.get("checks_exit", 0))
    elif args[:1] == ["api"]:
        _api(sf, st, args)
    else:
        _fail(f"unsupported gh args: {args}", 2)


if __name__ == "__main__":
    main()
