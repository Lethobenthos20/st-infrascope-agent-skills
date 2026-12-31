#!/usr/bin/env python3
"""Zero-dependency intranet self-updater for ascend-precision-guard via KernelScope.

Allows any internal user (without GitHub private-repo access or Node.js) to check
and atomically self-update `ascend-precision-guard` (or all bundled skills) directly
from KernelScope's open `/api/skills/{manifest.json,bundle.zip}` endpoints.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_ORIGIN = os.environ.get("KERNELSCOPE_URL") or "http://100.105.32.131:8088"
SKILL_NAME = "ascend-precision-guard"
ALL_BUNDLE_SKILLS = (
    "ascend-precision-guard",
    "kernelscope-workbench",
    "ascend-operator-analysis",
    "model-architecture-analysis",
    "kernelscope-publish",
)
CACHE_TTL_SECONDS = 900  # 15 minutes


def compare_semver(a: str, b: str) -> int:
    pa = [int(x) if x.isdigit() else 0 for x in str(a or "0.0.0").lstrip("vV").split(".")[:3]]
    pb = [int(x) if x.isdigit() else 0 for x in str(b or "0.0.0").lstrip("vV").split(".")[:3]]
    while len(pa) < 3:
        pa.append(0)
    while len(pb) < 3:
        pb.append(0)
    for da, db in zip(pa, pb):
        if da != db:
            return -1 if da < db else 1
    return 0


def _skill_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _parse_frontmatter_version(skill_md: Path) -> str | None:
    if not skill_md.is_file():
        return None
    text = skill_md.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^---\r?\n([\s\S]*?)\r?\n---", text)
    if not m:
        return None
    vm = re.search(r'^\s*version:\s*"?([^"\r\n]+)"?', m.group(1), re.MULTILINE)
    return vm.group(1).strip() if vm else None


def read_local_manifest(skill_dir: Path | None = None) -> dict[str, Any]:
    sdir = skill_dir or _skill_dir()
    fm_ver = _parse_frontmatter_version(sdir / "SKILL.md")
    installed_manifest = sdir / ".skill-bundle-manifest.json"
    if installed_manifest.is_file():
        try:
            parsed = json.loads(installed_manifest.read_text(encoding="utf-8"))
            m_ver = str(parsed.get("version") or "0.0.1")
            if fm_ver and compare_semver(fm_ver, m_ver) > 0:
                return {
                    "version": fm_ver,
                    "bundleHash": None,
                    "releasedAt": None,
                    "origin": str(parsed["origin"]).rstrip("/") if parsed.get("origin") else None,
                    "sourceCheckout": False,
                }
            return {
                "version": m_ver,
                "bundleHash": str(parsed["bundleHash"]) if parsed.get("bundleHash") else None,
                "releasedAt": parsed.get("releasedAt"),
                "origin": str(parsed["origin"]).rstrip("/") if parsed.get("origin") else None,
                "sourceCheckout": False,
            }
        except Exception:
            pass

    repo_meta = sdir.parent / "skill-bundle.json"
    if repo_meta.is_file():
        try:
            parsed = json.loads(repo_meta.read_text(encoding="utf-8"))
            return {
                "version": str(parsed.get("version") or "0.0.1"),
                "bundleHash": None,
                "releasedAt": parsed.get("releasedAt"),
                "origin": None,
                "sourceCheckout": True,
            }
        except Exception:
            pass

    fm_ver = _parse_frontmatter_version(sdir / "SKILL.md") or "0.0.1"
    return {
        "version": fm_ver,
        "bundleHash": None,
        "releasedAt": None,
        "origin": None,
        "sourceCheckout": False,
    }


def resolve_origin(explicit_url: str | None = None, local_manifest: dict[str, Any] | None = None) -> str:
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    env_url = os.environ.get("KERNELSCOPE_URL")
    if env_url and env_url.strip():
        return env_url.strip().rstrip("/")
    if local_manifest and local_manifest.get("origin"):
        return str(local_manifest["origin"]).rstrip("/")
    return DEFAULT_ORIGIN.rstrip("/")


def _cache_file() -> Path:
    return Path(tempfile.gettempdir()) / "ascend-precision-guard-update-cache.json"


def check_remote_update(
    base_url: str | None = None,
    skill_dir: Path | None = None,
    timeout: float = 2.0,
    use_cache: bool = False,
) -> dict[str, Any]:
    sdir = skill_dir or _skill_dir()
    local = read_local_manifest(sdir)
    origin = resolve_origin(base_url, local)

    cache_path = _cache_file()
    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("origin") == origin
                and cached.get("localVersion") == local["version"]
                and cached.get("localHash") == local["bundleHash"]
                and time.time() - float(cached.get("checkedAt", 0)) < CACHE_TTL_SECONDS
            ):
                return cached["result"]
        except Exception:
            pass

    manifest_url = f"{origin}/api/skills/manifest.json"
    req = urllib.request.Request(manifest_url, headers={"Cache-Control": "no-cache", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {
                    "checked": False,
                    "outdated": False,
                    "incompatible": False,
                    "origin": origin,
                    "localVersion": local["version"],
                    "localHash": local["bundleHash"],
                }
            remote = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {
            "checked": False,
            "outdated": False,
            "incompatible": False,
            "origin": origin,
            "localVersion": local["version"],
            "localHash": local["bundleHash"],
            "error": str(exc),
        }

    latest_ver = str(remote.get("version") or "0.0.1")
    min_compat = str(remote.get("minCompatibleVersion") or "0.0.1")
    latest_hash = str(remote["bundleHash"]) if remote.get("bundleHash") else None

    incompatible = compare_semver(local["version"], min_compat) < 0
    cmp_val = compare_semver(local["version"], latest_ver)
    if cmp_val > 0:
        outdated = False
    else:
        hash_mismatch = (
            not local["sourceCheckout"]
            and local["bundleHash"] is not None
            and latest_hash is not None
            and local["bundleHash"] != latest_hash
        )
        missing_manifest = (
            not local["sourceCheckout"]
            and cmp_val <= 0
            and local["bundleHash"] is None
            and latest_hash is not None
            and SKILL_NAME in (remote.get("skills") or [])
        )
        outdated = incompatible or (cmp_val < 0) or hash_mismatch or missing_manifest

    script_path = Path(__file__).resolve()
    result = {
        "checked": True,
        "outdated": outdated,
        "incompatible": incompatible,
        "sourceCheckout": local["sourceCheckout"],
        "origin": origin,
        "localVersion": local["version"],
        "localHash": local["bundleHash"],
        "latestVersion": latest_ver,
        "latestHash": latest_hash,
        "minCompatibleVersion": min_compat,
        "releasedAt": remote.get("releasedAt"),
        "changelog": str(remote.get("changelog") or ""),
        "updateCommand": f'python "{script_path}" self-update --url "{origin}"',
    }

    if use_cache:
        try:
            cache_path.write_text(
                json.dumps(
                    {
                        "checkedAt": time.time(),
                        "origin": origin,
                        "localVersion": local["version"],
                        "localHash": local["bundleHash"],
                        "result": result,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    return result


def _validate_and_extract_zip(zip_bytes: bytes, stage_dir: Path, skills_to_extract: set[str]) -> dict[str, Any] | None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"技能包 ZIP CRC-32 完整性校验失败: {bad_member}")

        manifest_obj: dict[str, Any] | None = None
        for info in zf.infolist():
            clean_rel = info.filename.replace("\\", "/").lstrip("/")
            if not clean_rel or clean_rel.endswith("/"):
                continue
            parts = clean_rel.split("/")
            if ".." in parts or Path(clean_rel).is_absolute():
                raise RuntimeError(f"拒绝解压包含越界路径的条目: {info.filename}")
            if clean_rel == "manifest.json":
                manifest_obj = json.loads(zf.read(info).decode("utf-8"))
                continue
            top_skill = parts[0]
            if top_skill not in skills_to_extract:
                continue
            out_path = stage_dir / Path(*parts)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(zf.read(info))
        return manifest_obj


def perform_self_update(
    base_url: str | None = None,
    skill_dir: Path | None = None,
    sync_checkout: bool = False,
    all_skills: bool = False,
    target_roots: list[Path] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    sdir = skill_dir or _skill_dir()
    before = read_local_manifest(sdir)
    origin = resolve_origin(base_url, before)
    candidate_urls = (
        [f"{origin}/api/skills/bundle.zip"]
        if all_skills
        else [f"{origin}/api/skills/{SKILL_NAME}.zip", f"{origin}/api/skills/bundle.zip"]
    )

    zip_bytes: bytes | None = None
    last_err: Exception | None = None
    for idx, bundle_url in enumerate(candidate_urls):
        req = urllib.request.Request(bundle_url, headers={"Cache-Control": "no-cache"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    zip_bytes = resp.read()
                    break
                last_err = RuntimeError(f"下载技能包失败: HTTP {resp.status} ({bundle_url})")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404 and idx + 1 < len(candidate_urls):
                continue
            raise RuntimeError(f"下载技能包失败: HTTP {exc.code} ({bundle_url})") from exc
        except Exception as exc:
            last_err = exc
            raise
    if zip_bytes is None:
        raise RuntimeError(str(last_err or f"下载技能包失败 ({origin})"))

    skills_to_extract = set(ALL_BUNDLE_SKILLS) if all_skills else {SKILL_NAME}

    roots: list[Path] = []
    if target_roots is not None:
        roots = list(target_roots)
    else:
        parent_dir = sdir.parent
        is_source_repo = (parent_dir / "skill-bundle.json").is_file()
        seen: set[Path] = set()

        def add_root(p: Path) -> None:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                roots.append(rp)

        if not is_source_repo:
            add_root(parent_dir)
        else:
            add_root(Path.home() / ".agents" / "skills")
            if sync_checkout:
                add_root(parent_dir)

        for candidate in (
            Path.home() / ".agents" / "skills",
            Path.home() / ".codex" / "skills",
            Path.home() / ".gemini" / "config" / "skills",
        ):
            if (candidate / SKILL_NAME).is_dir():
                add_root(candidate)

    new_manifest: dict[str, Any] | None = None
    updated_roots: list[str] = []

    for dest_root in roots:
        dest_root.mkdir(parents=True, exist_ok=True)
        stage_dir = dest_root / f".apg-update-{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            extracted_manifest = _validate_and_extract_zip(zip_bytes, stage_dir, skills_to_extract)
            if extracted_manifest is not None:
                new_manifest = extracted_manifest
            if not (stage_dir / SKILL_NAME / "SKILL.md").is_file():
                raise RuntimeError(f"远端技能包 ({origin}) 尚未包含 {SKILL_NAME}，请确认平台已发布包含该技能的版本。")

            for sk in skills_to_extract:
                staged_skill = stage_dir / sk
                if not staged_skill.is_dir():
                    continue
                final_skill = dest_root / sk
                backup_skill = dest_root / f".{sk}.bak-{uuid.uuid4().hex[:6]}"
                if final_skill.exists():
                    shutil.move(str(final_skill), str(backup_skill))
                try:
                    shutil.move(str(staged_skill), str(final_skill))
                except Exception:
                    if backup_skill.exists() and not final_skill.exists():
                        shutil.move(str(backup_skill), str(final_skill))
                    raise
                finally:
                    if backup_skill.exists():
                        shutil.rmtree(backup_skill, ignore_errors=True)
            updated_roots.append(str(dest_root))
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    # Clear throttle cache after update
    try:
        _cache_file().unlink(missing_ok=True)
    except Exception:
        pass

    return {
        "ok": True,
        "origin": origin,
        "previousVersion": before["version"],
        "previousHash": before["bundleHash"],
        "version": (new_manifest or {}).get("version", before["version"]),
        "bundleHash": (new_manifest or {}).get("bundleHash"),
        "changelog": (new_manifest or {}).get("changelog", ""),
        "updatedSkills": sorted(skills_to_extract),
        "updatedRoots": updated_roots,
    }


def maybe_notify_or_auto_update(
    auto_update: bool = False,
    no_update_check: bool = False,
    base_url: str | None = None,
) -> dict[str, Any] | None:
    if no_update_check or os.environ.get("PRECISION_GUARD_NO_UPDATE_CHECK") == "1":
        return None
    info = check_remote_update(base_url=base_url, timeout=1.8, use_cache=not auto_update)
    if not info.get("checked") or not info.get("outdated"):
        return info
    if auto_update:
        try:
            upd = perform_self_update(base_url=base_url)
            print(
                f"[ascend-precision-guard] 已自动从 {upd['origin']} 更新至 v{upd['version']} ({upd['bundleHash']})",
                file=sys.stderr,
            )
            return upd
        except Exception as exc:
            print(f"[ascend-precision-guard] 自动更新失败（继续使用本地版本）: {exc}", file=sys.stderr)
            return info
    print(
        f"[ascend-precision-guard] 发现平台新版本 v{info['latestVersion']} ({info['latestHash']})，"
        f"当前本地 v{info['localVersion']} ({info['localHash'] or 'untracked'})。\n"
        f"  免私仓权限一键升级: {info['updateCommand']}",
        file=sys.stderr,
    )
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or self-update ascend-precision-guard from KernelScope.")
    parser.add_argument("action", nargs="?", choices=["check", "self-update", "update"], default="check")
    parser.add_argument("--url", default=None, help="KernelScope base URL (default: KERNELSCOPE_URL or manifest origin).")
    parser.add_argument("--all-skills", action="store_true", help="Update all 5 KernelScope bundled skills together.")
    parser.add_argument("--sync-checkout", action="store_true", help="Allow updating a source repo checkout in-place.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args(argv)

    if args.action == "check":
        res = check_remote_update(base_url=args.url, timeout=5.0, use_cache=False)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            if not res["checked"]:
                print(f"[离线/不可达] 无法连接 {res['origin']}，继续使用本地版本 v{res['localVersion']} ({res.get('localHash') or 'local'})。")
            elif res["outdated"]:
                print(
                    f"[有可用更新] 本地 v{res['localVersion']} ({res['localHash'] or 'no-hash'}) -> "
                    f"远端 v{res['latestVersion']} ({res['latestHash']})\n"
                    f"  更新说明: {res['changelog']}\n"
                    f"  执行升级: {res['updateCommand']}"
                )
            else:
                print(f"[已是最新] v{res['localVersion']} ({res['localHash'] or 'source-checkout'}) @ {res['origin']}")
        return 0

    try:
        upd = perform_self_update(
            base_url=args.url,
            sync_checkout=args.sync_checkout,
            all_skills=args.all_skills,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[更新失败] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(upd, ensure_ascii=False, indent=2))
    else:
        print(
            f"[更新完成] {upd['previousVersion']} ({upd['previousHash'] or 'no-hash'}) -> "
            f"v{upd['version']} ({upd['bundleHash']})\n"
            f"  已更新目录: {', '.join(upd['updatedRoots'])}\n"
            f"  更新说明: {upd['changelog']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
