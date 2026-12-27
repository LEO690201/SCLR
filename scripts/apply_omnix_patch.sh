#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OMNIX_ROOT="${OMNIX_ROOT:-$ROOT/external/OmniX}"
TARGET="$OMNIX_ROOT/src/models/components/trajectory.py"
BASE_SHA="6eca26ca3db84b591a882810b2328fe311e548369378004704fe533be2b553e3"
PATCHED_SHA="d61c661b36a96a2e53073592e864371a927796ff87302f5ec1b80899d500ca81"

if [[ ! -f "$TARGET" ]]; then
    echo "OmniX trajectory source not found: $TARGET" >&2
    exit 2
fi

current_sha="$(sha256sum "$TARGET" | awk '{print $1}')"
if [[ "$current_sha" == "$PATCHED_SHA" ]]; then
    echo "SCLR patch is already applied."
    exit 0
fi
if [[ "$current_sha" != "$BASE_SHA" ]]; then
    echo "Unexpected OmniX trajectory source checksum: $current_sha" >&2
    echo "Expected the pinned upstream source ($BASE_SHA); refusing to overwrite it." >&2
    exit 2
fi

patch --dry-run -p1 -d "$OMNIX_ROOT" < "$ROOT/patches/omnix_trajectory.patch"
patch -p1 -d "$OMNIX_ROOT" < "$ROOT/patches/omnix_trajectory.patch"
echo "Applied SCLR trajectory patch to $TARGET"

