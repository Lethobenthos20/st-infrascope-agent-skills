#!/usr/bin/env python3
"""
team-pitfall-guard CLI (zero external dependencies, Python 3.8+)
- search: query InfraScope /kb (with offline cache fallback + 24h throttled self-update check)
- hit: report telemetry (solved | partial | outdated) to InfraScope
- check-dup: check potential duplicate cases before recording
- env-info: inspect current git branch, short commit id, and recent cherry-pick/PR hints
- record: sanitize + validate + Priority 1 GitHub private repo branch & PR -> Priority 2 InfraScope fallback
- update: pull latest team-pitfall-guard bundle from InfraScope
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

SKILL_VERSION = "0.1.1"
DEFAULT_KB_REPO = os.environ.get("KB_REPO", "Nothing-98/team-infra-kb")
CACHE_DIR = Path.home() / ".cache" / "team-pitfall-guard"
SKILL_DIR = Path(__file__).resolve().parent.parent


def _resolve_default_st_url() -> str:
    env_url = os.environ.get("ST_URL") or os.environ.get("KERNELSCOPE_URL")
    if env_url:
        return env_url.rstrip("/")
    manifest_file = SKILL_DIR / ".skill-bundle-manifest.json"
    if manifest_file.is_file():
        try:
            meta = json.loads(manifest_file.read_text(encoding="utf-8"))
            origin = str(meta.get("origin") or meta.get("serverUrl") or "").strip()
            if origin.startswith(("http://", "https://")):
                return origin.rstrip("/")
        except Exception:
            pass
    return "http://100.105.32.131:8088"


DEFAULT_ST_URL = _resolve_default_st_url()

SANITIZE_RULES = [
    (
        "内网 IPv4",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "GitHub Token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    ),
    ("API Key (sk-...)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("私钥块", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
    (
        "硬编码密码",
        re.compile(r"\b(?:password|passwd|pwd|api_key|secret_key)\s*[:=]\s*[\"']?[^\s\"'<>]{6,}[\"']?", re.I),
    ),
]


def http_json(method: str, url: str, payload=None, timeout: int = 8):
    data = None
    headers = {"Accept": "application/json", "User-Agent": f"team-pitfall-guard/{SKILL_VERSION}"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_cmd(cmd, cwd=None, timeout=15):
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


def resolve_github_login() -> str:
    """Always query live GitHub login via `gh api user` instead of stale keyring labels."""
    rc, out, _ = run_cmd(["gh", "api", "user", "--jq", ".login"], timeout=8)
    if rc == 0 and out:
        return out.strip()
    return ""


def resolve_actor() -> str:
    login = resolve_github_login()
    if login:
        return f"@{login}"
    rc, out, _ = run_cmd(["git", "config", "user.name"], timeout=5)
    if rc == 0 and out:
        return f"@{out.strip()}"
    return f"@{os.environ.get('USER') or os.environ.get('USERNAME') or 'anonymous'}"


def check_sanitization(text: str):
    hits = []
    for idx, line in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        if "kb-sanitize-ignore" in line:
            continue
        for name, rx in SANITIZE_RULES:
            m = rx.search(line)
            if m:
                hits.append(f"L{idx} 命中「{name}」({m.group(0)[:10]}...)")
    return hits


def parse_frontmatter(text: str):
    norm = text.replace("\r\n", "\n")
    m = re.match(r"^---\n([\s\S]*?)\n---\n?([\s\S]*)$", norm)
    if not m:
        return None, norm
    yaml_text, body = m.group(1), m.group(2)
    fm = {}
    cur_key = None
    cur_type = None
    lines = yaml_text.split("\n")

    def clean_scalar(v: str) -> str:
        s = v.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        return s

    for i, line in enumerate(lines):
        if not line.strip() or line.strip().startswith("#"):
            continue
        lm = re.match(r"^\s*-\s+(.*)$", line)
        if lm and cur_key:
            fm.setdefault(cur_key, [])
            if isinstance(fm[cur_key], list):
                fm[cur_key].append(clean_scalar(lm.group(1)))
                cur_type = "array"
            continue
        nm = re.match(r"^(\s+)([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if nm and cur_key and cur_type != "array":
            if not isinstance(fm.get(cur_key), dict):
                fm[cur_key] = {}
            fm[cur_key][nm.group(2)] = clean_scalar(nm.group(3))
            cur_type = "object"
            continue
        tm = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if not tm:
            continue
        k, rest = tm.group(1), tm.group(2).strip()
        cur_key = k
        if rest == "":
            nxt = ""
            for j in range(i + 1, len(lines)):
                if lines[j].strip() and not lines[j].strip().startswith("#"):
                    nxt = lines[j]
                    break
            if re.match(r"^\s*-\s+", nxt):
                fm[k] = []
                cur_type = "array"
            elif re.match(r"^\s+[A-Za-z0-9_-]+\s*:", nxt):
                fm[k] = {}
                cur_type = "object"
            else:
                fm[k] = ""
                cur_type = None
        elif rest.startswith("[") and rest.endswith("]"):
            inner = rest[1:-1].strip()
            fm[k] = [clean_scalar(x) for x in inner.split(",") if x.strip()] if inner else []
            cur_type = None
        else:
            fm[k] = clean_scalar(rest)
            cur_type = None
    return fm, body.strip()


def maybe_auto_update_check(st_url: str):
    if os.environ.get("KB_AUTO_UPDATE", "1") == "0":
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = CACHE_DIR / "last_update_check.json"
    now = int(time.time())
    if stamp.exists():
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
            if now - int(meta.get("ts", 0)) < 86400:
                return
        except Exception:
            pass
    try:
        manifest = http_json("GET", f"{st_url}/api/skills/manifest.json", timeout=4)
        stamp.write_text(json.dumps({"ts": now, "bundleVersion": manifest.get("version", "")}), encoding="utf-8")
        skills = manifest.get("catalog") or manifest.get("skills") or []
        remote_ver = ""
        for sk in skills:
            if sk.get("id") == "team-pitfall-guard":
                remote_ver = str(sk.get("version") or "")
                break
        if remote_ver and remote_ver != SKILL_VERSION:
            print(
                f"[team-pitfall-guard] 发现新版本 {remote_ver}（当前 {SKILL_VERSION}），可运行 `python scripts/pitfall_cli.py update` 自动升级。",
                file=sys.stderr,
            )
        # Refresh lightweight offline cache of top pitfalls
        top = http_json("GET", f"{st_url}/api/kb/cases?limit=60", timeout=5)
        (CACHE_DIR / "top-pitfalls-cache.json").write_text(
            json.dumps(top.get("items", []), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def cmd_search(args):
    st_url = args.url.rstrip("/")
    maybe_auto_update_check(st_url)
    q = urllib.parse.quote(args.query)
    url = f"{st_url}/api/kb/search?q={q}&limit={args.limit}"
    items = []
    source = "infrascope"
    try:
        res = http_json("GET", url, timeout=6)
        items = res.get("items", [])
    except Exception:
        source = "offline-cache"
        cache_file = CACHE_DIR / "top-pitfalls-cache.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            ql = args.query.lower()
            items = [
                c
                for c in cached
                if ql in (c.get("title", "") + " " + c.get("tldr", "") + " " + " ".join(c.get("errorSignatures", []))).lower()
            ][: args.limit]

    if args.json:
        print(json.dumps({"source": source, "count": len(items), "items": items}, ensure_ascii=False, indent=2))
        return

    print(f"# 避坑库检索结果（来源: {source} | 命中 {len(items)} 条）\n")
    if not items:
        print("未命中历史记录。若后续排查并验证解决，请用 `pitfall_cli.py record` 沉淀。")
        return
    for idx, c in enumerate(items, start=1):
        print(f"## {idx}. [{c.get('severity', 'P1')} · {c.get('categoryLabel', c.get('category', ''))}] {c.get('title')}")
        print(f"- **ID**: `{c.get('id')}` | **命中**: {c.get('hitCount', 0)} 次（解决 {c.get('solvedCount', 0)}） | **状态**: {c.get('statusLabel', c.get('status'))}")
        print(f"- **一句话结论**: {c.get('tldr')}")
        sigs = c.get("errorSignatures") or []
        if sigs:
            print(f"- **报错指纹**: {', '.join(sigs[:4])}")
        print()


def cmd_hit(args):
    st_url = args.url.rstrip("/")
    actor = args.actor or resolve_actor()
    payload = {
        "outcome": args.outcome,
        "envInfo": args.env or "",
        "note": args.note or "",
        "source": "skill",
        "actor": actor,
    }
    res = http_json("POST", f"{st_url}/api/kb/cases/{urllib.parse.quote(args.case_id)}/hit", payload=payload, timeout=6)
    print(json.dumps(res, ensure_ascii=False))


def cmd_check_dup(args):
    st_url = args.url.rstrip("/")
    sigs = [s.strip() for s in (args.signatures or "").split(",") if s.strip()]
    ops = [s.strip() for s in (args.operators or "").split(",") if s.strip()]
    res = http_json(
        "POST",
        f"{st_url}/api/kb/check-duplicate",
        payload={"title": args.title or "", "errorSignatures": sigs, "operators": ops},
        timeout=6,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_env_info(_args):
    rc_b, branch, _ = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    rc_c, commit, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"])
    rc_l, log_out, _ = run_cmd(["git", "log", "-n", "10", "--oneline"])
    pr_hints = sorted(set(re.findall(r"#(\d{3,6})", log_out))) if rc_l == 0 else []
    info = {
        "actor": resolve_actor(),
        "git_branch": branch if rc_b == 0 else "",
        "git_commit": commit if rc_c == 0 else "",
        "recent_pr_numbers_in_log": [f"#{n}" for n in pr_hints],
        "cwd": os.getcwd(),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


def record_via_github_pr(raw_md: str, fm: dict, repo: str, st_url: str):
    login = resolve_github_login()
    if not login:
        return None, "gh 未登录或无法连通 GitHub"

    repo_cache = CACHE_DIR / "repo-mirror"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (repo_cache / ".git").exists():
        rc, _, err = run_cmd(["gh", "repo", "clone", repo, str(repo_cache)], timeout=30)
        if rc != 0:
            return None, f"克隆私仓失败: {err[:120]}"
    else:
        run_cmd(["git", "checkout", "main"], cwd=repo_cache)
        rc, _, err = run_cmd(["git", "pull", "--ff-only", "origin", "main"], cwd=repo_cache, timeout=20)
        if rc != 0:
            return None, f"拉取私仓 main 失败: {err[:120]}"

    case_id = fm["id"]
    created = str(fm.get("created_at") or datetime.date.today().isoformat())
    yyyy, mm = created[:4], created[5:7]
    slug = re.sub(r"[^a-z0-9]+", "-", str(fm.get("title", "case")).lower()).strip("-")[:36] or "pitfall"
    rel_path = Path("cases") / yyyy / mm / f"{case_id}-{slug}.md"
    branch = f"kb/{case_id.lower()}"

    run_cmd(["git", "checkout", "-B", branch, "origin/main"], cwd=repo_cache)
    target = repo_cache / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(raw_md, encoding="utf-8")

    # Rebuild manifest.json and CATALOG.md if node is available
    if shutil.which("node"):
        rc_v, out_v, err_v = run_cmd(["node", "scripts/validate-kb.mjs"], cwd=repo_cache, timeout=15)
        if rc_v != 0:
            return None, f"私仓校验脚本未通过: {err_v or out_v}"
        run_cmd(["node", "scripts/build-index.mjs"], cwd=repo_cache, timeout=15)

    run_cmd(["git", "add", "-A"], cwd=repo_cache)
    commit_msg = f"kb({case_id}): {fm.get('title', '')[:72]}"
    rc_c, _, err_c = run_cmd(["git", "commit", "-m", commit_msg], cwd=repo_cache)
    if rc_c != 0:
        return None, f"git commit 失败: {err_c[:120]}"

    rc_p, _, err_p = run_cmd(["git", "push", "-u", "origin", branch, "--force"], cwd=repo_cache, timeout=25)
    if rc_p != 0:
        return None, f"git push 失败: {err_p[:120]}"

    pr_body = (
        f"## 团队踩坑自动沉淀 ({case_id})\n\n"
        f"- **一句话结论**：{fm.get('tldr', '')}\n"
        f"- **分类 / 严重度**：`{fm.get('category', '')}` / `{fm.get('severity', '')}`\n"
        f"- **作者**：`@{login}`\n"
        f"- **文件**：`{rel_path.as_posix()}`\n"
    )
    rc_pr, pr_url, err_pr = run_cmd(
        ["gh", "pr", "create", "--repo", repo, "--base", "main", "--head", branch, "--title", commit_msg, "--body", pr_body],
        cwd=repo_cache,
        timeout=20,
    )
    if rc_pr != 0:
        return None, f"gh pr create 失败: {err_pr[:160]}"

    # Best-effort ping InfraScope to sync
    try:
        http_json("POST", f"{st_url}/api/kb/sync", payload={"gitPull": True}, timeout=6)
    except Exception:
        pass

    return {"channel": "github_pr", "caseId": case_id, "branch": branch, "prUrl": pr_url.strip(), "author": f"@{login}"}, None


def cmd_record(args):
    st_url = args.url.rstrip("/")
    raw_md = Path(args.file).read_text(encoding="utf-8")
    leaks = check_sanitization(raw_md)
    if leaks:
        print(json.dumps({"ok": False, "error": "脱敏门禁拦截，已中止上传", "leaks": leaks}, ensure_ascii=False, indent=2))
        sys.exit(2)

    fm, body = parse_frontmatter(raw_md)
    if not fm:
        print(json.dumps({"ok": False, "error": "缺少标准 YAML Frontmatter"}, ensure_ascii=False))
        sys.exit(2)

    today = datetime.date.today().isoformat()
    if not fm.get("id") or not re.match(r"^KB-\d{8}-[a-z0-9]{4}$", str(fm.get("id"))):
        new_id = f"KB-{today.replace('-', '')}-{secrets.token_hex(2)}"
        fm["id"] = new_id
        raw_md = re.sub(r"^id:\s*.*$", f"id: {new_id}", raw_md, count=1, flags=re.M)

    # Priority 1: GitHub Private Repo Branch + PR
    gh_err = None
    if not args.fallback_only:
        res, gh_err = record_via_github_pr(raw_md, fm, args.repo, st_url)
        if res:
            print(json.dumps({"ok": True, **res}, ensure_ascii=False, indent=2))
            return

    # Priority 2: Fallback upload to InfraScope platform
    payload = {
        "id": fm.get("id"),
        "title": fm.get("title", ""),
        "tldr": fm.get("tldr", ""),
        "category": fm.get("category", "operator-perf"),
        "severity": fm.get("severity", "P1"),
        "status": fm.get("status", "active"),
        "stage": fm.get("stage", "general"),
        "deployment": fm.get("deployment", ""),
        "hardware": fm.get("hardware") or ["A3"],
        "stack": fm.get("stack") if isinstance(fm.get("stack"), dict) else {},
        "appliedPrs": fm.get("applied_prs") or [],
        "models": fm.get("models") or [],
        "operators": fm.get("operators") or [],
        "errorSignatures": fm.get("error_signatures") or [],
        "relatedPrs": fm.get("related_prs") or [],
        "relatedRuns": fm.get("related_runs") or [],
        "fixedIn": fm.get("fixed_in", ""),
        "tags": fm.get("tags") or [],
        "author": fm.get("author") or resolve_actor(),
        "bodyMd": body,
    }
    try:
        res = http_json("POST", f"{st_url}/api/kb/cases", payload=payload, timeout=8)
        print(
            json.dumps(
                {
                    "ok": True,
                    "channel": "infrascope_fallback",
                    "fallbackReason": gh_err or "manual fallback",
                    "caseId": res.get("item", {}).get("id"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "error": f"私仓 PR 与平台兜底均失败: gh={gh_err}; platform={exc}"},
                ensure_ascii=False,
                indent=2,
            )
        )
        sys.exit(1)


def cmd_update(args):
    st_url = args.url.rstrip("/")
    bundle_url = f"{st_url}/api/skills/team-pitfall-guard.zip"
    req = urllib.request.Request(bundle_url, headers={"User-Agent": f"team-pitfall-guard/{SKILL_VERSION}"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
    updated_files = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if not name.startswith("team-pitfall-guard/") or name.endswith("/"):
                continue
            rel = name[len("team-pitfall-guard/") :]
            dest = SKILL_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(name))
            updated_files.append(rel)
    print(json.dumps({"ok": True, "updatedFiles": updated_files}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="team-pitfall-guard CLI")
    parser.add_argument("--url", default=DEFAULT_ST_URL, help="InfraScope base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Query historical pitfalls")
    p_search.add_argument("query", help="Error snippet, operator, or keyword")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_hit = sub.add_parser("hit", help="Report hit telemetry")
    p_hit.add_argument("case_id")
    p_hit.add_argument("--outcome", choices=["solved", "partial", "outdated"], default="solved")
    p_hit.add_argument("--env", default="")
    p_hit.add_argument("--note", default="")
    p_hit.add_argument("--actor", default="")
    p_hit.set_defaults(func=cmd_hit)

    p_dup = sub.add_parser("check-dup", help="Check duplicate cases")
    p_dup.add_argument("--title", default="")
    p_dup.add_argument("--signatures", default="")
    p_dup.add_argument("--operators", default="")
    p_dup.set_defaults(func=cmd_check_dup)

    p_env = sub.add_parser("env-info", help="Collect current git commit and PR hints")
    p_env.set_defaults(func=cmd_env_info)

    p_rec = sub.add_parser("record", help="Sanitize and publish pitfall (GitHub PR first, InfraScope fallback)")
    p_rec.add_argument("--file", required=True, help="Path to markdown case file")
    p_rec.add_argument("--repo", default=DEFAULT_KB_REPO)
    p_rec.add_argument("--fallback-only", action="store_true")
    p_rec.set_defaults(func=cmd_record)

    p_upd = sub.add_parser("update", help="Self-update skill from InfraScope")
    p_upd.set_defaults(func=cmd_update)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
