#!/usr/bin/env python3
"""Build a KiCad PCM (Plugin and Content Manager) ZIP package and custom repository feed.

Outputs in `--out` (default `dist/pcm`):
  - `kicad-pilot-<VERSION>.zip`  — installable KiCad PCM archive
  - `metadata.json`              — patched package metadata (ready for gitlab.com/kicad/addons PR)
  - `packages.json`              — PCM repository packages index
  - `resources.zip`              — PCM icon bundle for the repository feed
  - `repository.json`            — PCM v1 repository feed for GitHub Pages custom repo URL
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PCM_DIR = ROOT / "pcm"
PKG_IDENTIFIER = "com.github.ssbullock.kicad-pilot"

BACKEND_FILES = [
    "server.py",
    "mcp_server.py",
    "agent_runner.py",
    "ui.html",
    "requirements.txt",
    "router.lock",
    "VERSION",
    "LICENSE",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_version(explicit: str | None) -> str:
    if explicit:
        return explicit.strip().lstrip("v")
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip().lstrip("v")


def _build_zip_metadata(meta_tpl: dict, version: str) -> dict:
    """Inside the PCM ZIP, KiCad expects metadata.json with only the packaged version (no download_* fields)."""
    zip_meta = json.loads(json.dumps(meta_tpl))
    ver_entry = next((v for v in zip_meta.get("versions", []) if v.get("version") == version), None)
    if ver_entry is None:
        ver_entry = {
            "version": version,
            "status": "testing",
            "kicad_version": "9.0",
            "runtime": "swig",
            "platforms": ["linux", "macos", "windows"],
        }
    else:
        ver_entry = {
            k: v
            for k, v in ver_entry.items()
            if k not in ("download_url", "download_sha256", "download_size", "install_size")
        }
    zip_meta["versions"] = [ver_entry]
    return zip_meta


def build_pcm_package(
    *,
    version: str | None = None,
    repo: str = "Ssbullock/kicad-pilot",
    pages_base_url: str | None = None,
    out_dir: Path | None = None,
) -> dict:
    ver = _read_version(version)
    out = (out_dir or (ROOT / "dist" / "pcm")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta_tpl = json.loads((PCM_DIR / "metadata.json").read_text(encoding="utf-8"))
    icon_path = PCM_DIR / "icon.png"
    if not icon_path.is_file():
        raise FileNotFoundError(f"Missing PCM icon: {icon_path}")

    zip_name = f"kicad-pilot-{ver}.zip"
    zip_path = out / zip_name

    # Deterministic file ordering inside the archive
    entries: list[tuple[str, bytes]] = []
    zip_meta_bytes = (json.dumps(_build_zip_metadata(meta_tpl, ver), indent=2) + "\n").encode("utf-8")
    entries.append(("metadata.json", zip_meta_bytes))
    icon_bytes = icon_path.read_bytes()
    entries.append(("resources/icon.png", icon_bytes))
    entries.append(("plugins/icon.png", icon_bytes))
    entries.append(("plugins/__init__.py", (ROOT / "plugin" / "__init__.py").read_bytes()))
    entries.append(("plugins/kicad_ai_chat_plugin.py", (ROOT / "plugin" / "kicad_ai_chat_plugin.py").read_bytes()))

    for fname in BACKEND_FILES:
        fpath = ROOT / fname
        if fpath.is_file():
            entries.append((f"plugins/backend/{fname}", fpath.read_bytes()))

    tools_dir = ROOT / "tools"
    for py_file in sorted(tools_dir.glob("*.py")):
        entries.append((f"plugins/backend/tools/{py_file.name}", py_file.read_bytes()))

    install_size = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, data in entries:
            zi = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
            install_size += len(data)

    download_size = zip_path.stat().st_size
    download_sha256 = _sha256_file(zip_path)
    download_url = f"https://github.com/{repo}/releases/download/v{ver}/{zip_name}"

    # Build patched repo-level metadata.json (for gitlab.com/kicad/addons & packages.json)
    full_meta = json.loads(json.dumps(meta_tpl))
    ver_obj = {
        "version": ver,
        "status": "testing",
        "kicad_version": "9.0",
        "runtime": "swig",
        "platforms": ["linux", "macos", "windows"],
        "download_url": download_url,
        "download_sha256": download_sha256,
        "download_size": download_size,
        "install_size": install_size,
    }
    versions = [v for v in full_meta.get("versions", []) if v.get("version") != ver]
    versions.append(ver_obj)
    full_meta["versions"] = versions

    patched_meta_path = out / "metadata.json"
    patched_meta_path.write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")

    # Build packages.json
    packages_path = out / "packages.json"
    packages_bytes = (json.dumps({"packages": [full_meta]}, indent=2) + "\n").encode("utf-8")
    packages_path.write_bytes(packages_bytes)

    # Build resources.zip (icon archive for KiCad PCM repository feed)
    resources_zip_path = out / "resources.zip"
    with zipfile.ZipFile(resources_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as rz:
        zi = zipfile.ZipInfo(f"{PKG_IDENTIFIER}/icon.png", date_time=(2026, 1, 1, 0, 0, 0))
        rz.writestr(zi, icon_bytes)

    owner, repo_name = repo.split("/", 1)
    base_url = (pages_base_url or f"https://{owner.lower()}.github.io/{repo_name}").rstrip("/")
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    ts_utc = now_utc.strftime("%Y-%m-%d %H:%M:%S")
    ts_epoch = int(now_utc.timestamp())

    repository_json = {
        "$schema": "https://gitlab.com/kicad/code/kicad/-/raw/master/kicad/pcm/schemas/pcm.v1.schema.json#/definitions/Repository",
        "name": "KiCad Pilot Official PCM Repository",
        "maintainer": {
            "name": "Simon Bullock",
            "contact": {"web": f"https://github.com/{repo}"},
        },
        "packages": {
            "url": f"{base_url}/packages.json",
            "sha256": _sha256_bytes(packages_bytes),
            "update_time_utc": ts_utc,
            "update_timestamp": ts_epoch,
        },
        "resources": {
            "url": f"{base_url}/resources.zip",
            "sha256": _sha256_file(resources_zip_path),
            "update_time_utc": ts_utc,
            "update_timestamp": ts_epoch,
        },
    }
    repo_json_path = out / "repository.json"
    repo_json_path.write_text(json.dumps(repository_json, indent=2) + "\n", encoding="utf-8")

    return {
        "version": ver,
        "zip_path": str(zip_path),
        "download_url": download_url,
        "download_sha256": download_sha256,
        "download_size": download_size,
        "install_size": install_size,
        "metadata_path": str(patched_meta_path),
        "packages_path": str(packages_path),
        "repository_path": str(repo_json_path),
        "resources_path": str(resources_zip_path),
        "files_packed": len(entries),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build KiCad Pilot PCM ZIP & repository feed")
    ap.add_argument("--version", default=None, help="Release version (defaults to VERSION file)")
    ap.add_argument("--repo", default="Ssbullock/kicad-pilot", help="GitHub owner/repo")
    ap.add_argument("--pages-base-url", default=None, help="GitHub Pages base URL for repository.json")
    ap.add_argument("--out", default=str(ROOT / "dist" / "pcm"), help="Output directory")
    args = ap.parse_args()
    summary = build_pcm_package(
        version=args.version,
        repo=args.repo,
        pages_base_url=args.pages_base_url,
        out_dir=Path(args.out),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
