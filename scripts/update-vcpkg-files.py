#!/usr/bin/env python3
"""Update the vcpkg overlay port (ports/hydra) for a release.

Downloads the GitHub source archive for ``ref``, computes its SHA512, and
rewrites ``ports/hydra/vcpkg.json`` (version) and ``ports/hydra/portfile.cmake``
(REF and SHA512).

Usage:
    python scripts/update-vcpkg-files.py v4.0.0 4.0.0
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ARCHIVE_URL = "https://github.com/ericwait/hydra-image-processor/archive/{ref}.tar.gz"

REPO_ROOT = Path(__file__).resolve().parent.parent
PORT_DIR = REPO_ROOT / "ports" / "hydra"
MANIFEST_PATH = PORT_DIR / "vcpkg.json"
PORTFILE_PATH = PORT_DIR / "portfile.cmake"


def compute_archive_sha512(ref: str) -> str:
    """Download the source archive for ``ref`` and return its SHA512 hex digest."""
    url = ARCHIVE_URL.format(ref=ref)
    digest = hashlib.sha512()
    with urllib.request.urlopen(url) as response:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_manifest(version: str) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["version"] = version
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def replace_line(content: str, keyword: str, value: str) -> str:
    """Replace the whole ``<indent><keyword> ...`` line, keeping its indentation."""
    pattern = re.compile(rf"^([ \t]*){keyword}[ \t]+.*$", re.MULTILINE)
    content, count = pattern.subn(lambda m: f"{m.group(1)}{keyword} {value}", content, count=1)
    if count != 1:
        raise RuntimeError(f"No {keyword} line found in {PORTFILE_PATH}")
    return content


def update_portfile(ref: str, version: str, sha512: str) -> None:
    content = PORTFILE_PATH.read_text(encoding="utf-8")
    # Keep the portfile version-agnostic when the ref is the conventional tag.
    ref_value = '"v${VERSION}"' if ref == f"v{version}" else f'"{ref}"'
    content = replace_line(content, "REF", ref_value)
    content = replace_line(content, "SHA512", sha512)
    PORTFILE_PATH.write_text(content, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update ports/hydra (vcpkg.json and portfile.cmake) for a release."
    )
    parser.add_argument("ref", help="Git ref to package: tag, branch, or commit SHA (e.g. v4.0.0)")
    parser.add_argument("version", help="Port version to record (e.g. 4.0.0)")
    args = parser.parse_args()

    sha512 = compute_archive_sha512(args.ref)
    update_manifest(args.version)
    update_portfile(args.ref, args.version, sha512)

    print(f"ref:     {args.ref}")
    print(f"version: {args.version}")
    print(f"sha512:  {sha512}")
    print(f"updated: {MANIFEST_PATH.relative_to(REPO_ROOT)}, {PORTFILE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
