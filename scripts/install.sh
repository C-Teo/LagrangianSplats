#!/usr/bin/env bash
#
# One-shot setup. Run after `uv sync`:
#
#   uv sync
#   bash scripts/install.sh                 # scalarsyn (smallest scene, ~0.7 GB)
#   uv run --no-sync python main.py --configs configs/scenes/scalarsyn.py
#
#   bash scripts/install.sh sphere suzanne  # specific scenes
#   bash scripts/install.sh all             # every scene (~12.8 GB download)
#   bash scripts/install.sh none            # skip the dataset (weights and extensions still run)
#
# What it does, in order:
#   1. Downloads the requested scenes, checks each archive against a SHA-256 pinned
#      in this file, scans it, and only then moves it into data/smoke/ and gt/.
#   2. Downloads the pretrained ImageNet backbones used by the LPIPS metric into
#      weights/, each checked against a SHA-256 pinned in lpipsPyTorch/weights.sha256.
#   3. Clones the two CUDA extensions at pinned commits (standalone clones; nothing
#      here uses the parent repository's .git or `git submodule`).
#   4. Compiles them into .venv and checks that they import.
#
# Safe to re-run: finished scenes and existing clones are skipped.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

die() { echo "error: $*" >&2; exit 1; }

PY=.venv/bin/python
[[ -x "$PY" ]] || die "no .venv found; run 'uv sync' first"
for tool in uv git curl sha256sum nvcc; do
  command -v "$tool" >/dev/null || die "'$tool' not found on PATH"
done

# ----------------------------------------------------------------------------
# 1. Dataset
# ----------------------------------------------------------------------------

DATA_URL=https://huggingface.co/datasets/tnx123/LagrangianSplats-Dataset/resolve/main
ALL_SCENES=(scalarsyn scalarreal suzanne sphere biplume)

# Pinned copies of the dataset's SHA256SUMS (fetched 2026-11-16). Pinning them here
# means a later change to the hosted files is detected instead of trusted.
# scalarreal has no ground-truth archive.
declare -A SHA256=(
  [data/biplume]=02495e036d201e037fa9d2254d42220c8de192eca06b23fa57797b41a81ad9f0
  [data/scalarreal]=a5e83bf47ccde56abc4045916beb788b87a30e79debe7ee22f229a1c91537b64
  [data/scalarsyn]=26460ff1e8bb780b7ece48de05880c06d5e0332621c7a966bdad2320f14739bd
  [data/sphere]=5920c7933ad982663dcedec6d0526b27fd1610068bd5cf7c5506b6ffc92b5f63
  [data/suzanne]=ebe077536ddc92f5a6a7450058fabcb3ce6fb7c9cd5f09bdc58ccb6dad01f364
  [gt/biplume]=d4b80dafedb4228bd75b6ff19749cedc176870246951012b56b9b6d5662c2a5e
  [gt/scalarsyn]=48e1aece0b78e3cb65c9cf26c206971c39564e619d0a142abd98f45986ebf22d
  [gt/sphere]=772861647509065a8980f76b026f734f3389da30a95c5987bed440f1eb870186
  [gt/suzanne]=56a659f31ba6ada2a68407563ae0d185df903647839d214195511750ee4768f8
)

# Everything transient lives under data/, which is gitignored.
DOWNLOAD_DIR=data/.downloads   # verified archives, kept so re-runs do not re-download
STAGING_DIR=data/.staging      # archives are unpacked and scanned here first
VERIFIED_DIR=data/.verified    # one marker per archive that passed every check

trap 'rm -rf "$STAGING_DIR"' EXIT

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# Unpacks one archive into a staging directory and scans it. Standard library only,
# run in isolated mode, and it never hands the files to an image or numpy decoder:
# it only checks structure. Exits non-zero on the first problem.
scan_and_unpack() {
  "$PY" -I - "$1" "$2" <<'PY'
import ast
import json
import os
import re
import stat
import struct
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

archive, staging = sys.argv[1], Path(sys.argv[2])

# The dataset is images, camera JSON, point clouds and numpy volumes. Anything else
# is rejected; add an extension here only after looking at the file yourself.
ALLOWED = {".png", ".jpg", ".jpeg", ".ppm", ".pgm", ".json", ".npy", ".npz", ".ply", ".txt", ".md"}
# Harmless clutter from macOS-made archives: never written to disk.
SKIPPED_NAMES = {".DS_Store"}
MAX_TOTAL_BYTES = int(os.environ.get("LS_MAX_UNPACKED_GB", "100")) * 2**30
MAX_FILES = 1_000_000
MAX_IMAGE_SIDE = 16384
MAX_TEXT_BYTES = 256 * 2**20
MAX_NPY_HEADER = 1 << 20
SIMPLE_DTYPE = re.compile(r"[<>|=][biufc](\d+)")


class Reject(Exception):
    pass


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise Reject("file is truncated")
    return data


def check_png(f):
    if read_exact(f, 8) != b"\x89PNG\r\n\x1a\n":
        raise Reject("not a PNG (wrong signature)")
    first = True
    while True:
        length, ctype = struct.unpack(">I4s", read_exact(f, 8))
        if not ctype.isalpha():
            raise Reject("PNG chunk with an invalid type")
        crc = zlib.crc32(ctype)
        if first:
            if ctype != b"IHDR" or length != 13:
                raise Reject("PNG does not start with a valid IHDR chunk")
            body = read_exact(f, 13)
            width, height = struct.unpack(">II", body[:8])
            if not (1 <= width <= MAX_IMAGE_SIDE and 1 <= height <= MAX_IMAGE_SIDE):
                raise Reject(f"PNG dimensions {width}x{height} out of range")
            crc = zlib.crc32(body, crc)
            first = False
        else:
            remaining = length
            while remaining:
                block = read_exact(f, min(remaining, 1 << 20))
                crc = zlib.crc32(block, crc)
                remaining -= len(block)
        if struct.unpack(">I", read_exact(f, 4))[0] != crc & 0xFFFFFFFF:
            raise Reject("PNG chunk checksum mismatch")
        if ctype == b"IEND":
            if length != 0:
                raise Reject("PNG IEND chunk is not empty")
            break
    if f.read(1):
        raise Reject("extra data appended after the end of the PNG")


def check_jpeg(f):
    if read_exact(f, 2) != b"\xff\xd8":
        raise Reject("not a JPEG (wrong signature)")
    while True:
        if read_exact(f, 1) != b"\xff":
            raise Reject("malformed JPEG segment")
        marker = read_exact(f, 1)[0]
        while marker == 0xFF:
            marker = read_exact(f, 1)[0]
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xD9:
            raise Reject("JPEG contains no image data")
        seg_len = struct.unpack(">H", read_exact(f, 2))[0]
        if seg_len < 2:
            raise Reject("malformed JPEG segment length")
        body = read_exact(f, seg_len - 2)
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if len(body) < 5:
                raise Reject("malformed JPEG frame header")
            height, width = struct.unpack(">HH", body[1:5])
            if not (1 <= width <= MAX_IMAGE_SIDE and 1 <= height <= MAX_IMAGE_SIDE):
                raise Reject(f"JPEG dimensions {width}x{height} out of range")
        if marker == 0xDA:
            break
    f.seek(-2, os.SEEK_END)
    if f.read(2) != b"\xff\xd9":
        raise Reject("JPEG does not end with its end-of-image marker")


def check_netpbm(f, size):
    """Binary PGM (P5) / PPM (P6): fixed header, then exactly width*height samples."""
    head = f.read(512)
    channels = {b"P5": 1, b"P6": 3}.get(head[:2])
    if channels is None:
        raise Reject("not a binary PGM/PPM (expected P5 or P6)")
    pos, values = 2, []
    while len(values) < 3:
        while pos < len(head) and head[pos:pos + 1].isspace():
            pos += 1
        if head[pos:pos + 1] == b"#":  # comment runs to end of line
            end = head.find(b"\n", pos)
            if end < 0:
                raise Reject("malformed PGM/PPM header")
            pos = end + 1
            continue
        start = pos
        while pos < len(head) and head[pos:pos + 1].isdigit():
            pos += 1
        if pos == start or pos - start > 9:
            raise Reject("malformed PGM/PPM header")
        values.append(int(head[start:pos]))
    if not head[pos:pos + 1].isspace():
        raise Reject("malformed PGM/PPM header")
    width, height, maxval = values
    if not (1 <= width <= MAX_IMAGE_SIDE and 1 <= height <= MAX_IMAGE_SIDE):
        raise Reject(f"PGM/PPM dimensions {width}x{height} out of range")
    if not 1 <= maxval <= 65535:
        raise Reject("PGM/PPM maximum sample value out of range")
    expected = pos + 1 + width * height * channels * (1 if maxval < 256 else 2)
    if expected != size:
        raise Reject("PGM/PPM size does not match its header (missing or extra data)")


def npy_expected_size(f):
    """Parse a .npy header and return the exact byte size the file must have."""
    head = read_exact(f, 8)
    if head[:6] != b"\x93NUMPY":
        raise Reject("not a .npy file (wrong signature)")
    major = head[6]
    if major == 1:
        header_len, prefix = struct.unpack("<H", read_exact(f, 2))[0], 10
    elif major in (2, 3):
        header_len, prefix = struct.unpack("<I", read_exact(f, 4))[0], 12
    else:
        raise Reject(f"unsupported .npy format version {major}")
    if header_len > MAX_NPY_HEADER:
        raise Reject(".npy header is implausibly large")
    text = read_exact(f, header_len).decode("utf-8" if major == 3 else "latin-1")
    header = ast.literal_eval(text)  # literals only; never executes code
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise Reject("malformed .npy header")
    descr, shape = header["descr"], header["shape"]
    match = SIMPLE_DTYPE.fullmatch(descr) if isinstance(descr, str) else None
    if not match:
        # Object arrays are pickles (code execution on load); structured and string
        # dtypes are not expected in this dataset.
        raise Reject(f".npy dtype {descr!r} is not a plain numeric type")
    item_size = int(match.group(1))
    if not 1 <= item_size <= 32:
        raise Reject(f".npy dtype {descr!r} has an implausible item size")
    if not isinstance(shape, tuple) or not all(type(n) is int and n >= 0 for n in shape):
        raise Reject("malformed .npy shape")
    count = 1
    for n in shape:
        count *= n
    return prefix + header_len + item_size * count


def check_npy(f, size):
    if npy_expected_size(f) != size:
        raise Reject(".npy size does not match its header (missing or extra data)")


def check_npz(path):
    with open(path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            raise Reject("not an .npz (zip does not start at byte 0)")
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = info.filename
            if not name.endswith(".npy") or "/" in name or "\\" in name or ".." in name:
                raise Reject(f".npz member {name!r} is not a plain .npy entry")
            if info.flag_bits & 0x1:
                raise Reject(f".npz member {name!r} is encrypted")
            account(info.file_size)
            with z.open(info) as member:
                if npy_expected_size(member) != info.file_size:
                    raise Reject(f".npz member {name!r} size does not match its header")


def check_json(path, size):
    if size > MAX_TEXT_BYTES:
        raise Reject("JSON file is implausibly large")
    json.loads(path.read_bytes().decode("utf-8"))


def check_text(path, size):
    if size > MAX_TEXT_BYTES:
        raise Reject("text file is implausibly large")
    data = path.read_bytes()
    if b"\x00" in data:
        raise Reject("text file contains NUL bytes")
    data.decode("utf-8")


def check_ply(f):
    head = f.read(64)
    if not (head.startswith(b"ply\nformat ") or head.startswith(b"ply\r\nformat ")):
        raise Reject("not a PLY file (wrong header)")


total_bytes = 0
total_files = 0


def account(size):
    global total_bytes
    total_bytes += size
    if total_bytes > MAX_TOTAL_BYTES:
        raise Reject("unpacked size exceeds LS_MAX_UNPACKED_GB (possible archive bomb)")


def validate(path, size):
    ext = path.suffix.lower()
    if ext == ".npz":
        check_npz(path)
    elif ext == ".json":
        check_json(path, size)
    elif ext in (".txt", ".md"):
        check_text(path, size)
    else:
        with open(path, "rb") as f:
            if ext == ".png":
                check_png(f)
            elif ext in (".jpg", ".jpeg"):
                check_jpeg(f)
            elif ext in (".ppm", ".pgm"):
                check_netpbm(f, size)
            elif ext == ".npy":
                check_npy(f, size)
            elif ext == ".ply":
                check_ply(f)
            else:
                raise Reject(f"file type {ext or '(none)'} is not on the allow-list")


current = archive
try:
    # Pass 1: walk the archive member by member. Each member is checked before it is
    # written, and written with the standard library's "data" extraction filter.
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            current = member.name
            parts = PurePosixPath(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                raise Reject("path escapes the extraction directory")
            if any(ord(c) < 32 or ord(c) == 127 for c in member.name):
                raise Reject("control character in file name")
            if member.isdir():
                pass
            elif member.isreg():
                base = parts[-1]
                if base in SKIPPED_NAMES or base.startswith("._"):
                    continue
                if PurePosixPath(base).suffix.lower() not in ALLOWED:
                    raise Reject("file type is not on the allow-list")
                total_files += 1
                if total_files > MAX_FILES:
                    raise Reject("too many files in archive")
                account(member.size)
            else:
                raise Reject("symlink, hard link, device or other special entry")
            tar.extract(member, staging, filter="data")

    # Pass 2: check what actually landed on disk.
    for root, dirs, files in os.walk(staging):
        for name in dirs:
            path = Path(root, name)
            current = str(path.relative_to(staging))
            if path.is_symlink():
                raise Reject("symlink found after extraction")
            os.chmod(path, 0o755)
        for name in files:
            path = Path(root, name)
            current = str(path.relative_to(staging))
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise Reject("non-regular file found after extraction")
            os.chmod(path, 0o644)  # nothing from the dataset is executable
            validate(path, info.st_size)
except Reject as exc:
    sys.exit(f"REJECTED {archive}: {current}: {exc}")
except Exception as exc:  # malformed input of any kind fails closed
    sys.exit(f"REJECTED {archive}: {current}: {type(exc).__name__}: {exc}")

print(f"    scan passed: {total_files} files, {total_bytes / 2**20:.0f} MiB unpacked")
PY
}

# install_archive <data|gt> <scene> <destination directory>
install_archive() {
  local part="$1" scene="$2" dest="$3"
  local key="$part/$scene"
  local expected="${SHA256[$key]:-}"
  if [[ -z "$expected" ]]; then
    echo "  $key: not published for this scene, skipping"
    return 0
  fi

  local marker="$VERIFIED_DIR/$part-$scene"
  if [[ -f "$marker" && "$(cat "$marker")" == "$expected" ]]; then
    echo "  $key: already installed"
    return 0
  fi

  local archive="$DOWNLOAD_DIR/$part/$scene.tar.gz"
  mkdir -p "$(dirname "$archive")" "$dest" "$VERIFIED_DIR"

  if [[ ! -f "$archive" ]]; then
    echo "  $key: downloading"
    curl --fail --location --proto '=https' --proto-redir '=https' --tlsv1.2 \
      --retry 3 --continue-at - --output "$archive.part" "$DATA_URL/$key.tar.gz"
    if [[ "$(sha256_of "$archive.part")" != "$expected" ]]; then
      rm -f "$archive.part"
      die "$key: SHA-256 mismatch on download; the file was deleted. Re-run to retry."
    fi
    mv "$archive.part" "$archive"
  fi

  # Re-checked on every run, so a cached archive that changed on disk is caught too.
  [[ "$(sha256_of "$archive")" == "$expected" ]] \
    || die "$key: SHA-256 mismatch for $archive; delete it and re-run"
  echo "  $key: checksum OK"

  local stage="$STAGING_DIR/$part-$scene"
  rm -rf "$stage"
  mkdir -p "$stage"
  scan_and_unpack "$archive" "$stage" || die "$key: security scan failed; nothing was installed"

  # Only now does anything reach the directories the code reads from.
  local entry name moved=0
  while IFS= read -r -d '' entry; do
    name="$(basename "$entry")"
    [[ ! -e "$dest/$name" ]] \
      || die "$dest/$name already exists but was not installed by this script; remove it and re-run"
    mv "$entry" "$dest/$name"
    moved=1
  done < <(find "$stage" -mindepth 1 -maxdepth 1 -print0)
  [[ "$moved" == 1 ]] || die "$key: archive was empty"

  rm -rf "$stage"
  printf '%s\n' "$expected" > "$marker"
  echo "  $key: installed into $dest/"
}

if [[ $# -eq 0 ]]; then
  SCENES=(scalarsyn)
elif [[ "$1" == "all" ]]; then
  SCENES=("${ALL_SCENES[@]}")
elif [[ "$1" == "none" ]]; then
  SCENES=()
else
  SCENES=("$@")
fi

for scene in "${SCENES[@]}"; do
  [[ -n "${SHA256[data/$scene]:-}" ]] || die "unknown scene '$scene' (choose from: ${ALL_SCENES[*]})"
done

echo "== Dataset =="
if [[ ${#SCENES[@]} -eq 0 ]]; then
  echo "  skipped"
fi
for scene in "${SCENES[@]}"; do
  install_archive data "$scene" data/smoke
  install_archive gt "$scene" gt
done

# ----------------------------------------------------------------------------
# 2. Pretrained ImageNet backbones for the LPIPS metric
# ----------------------------------------------------------------------------
# torchvision's own downloader neither checks hashes nor uses the safe loader, so the
# code never calls it. The files are fetched here instead and pinned by full SHA-256 in
# lpipsPyTorch/weights.sha256, which the Python loader checks again before every load.
# (Each file name also carries the hash prefix PyTorch publishes for it.)

WEIGHTS_URL=https://download.pytorch.org/models
WEIGHTS_MANIFEST=lpipsPyTorch/weights.sha256

echo "== Pretrained weights =="
mkdir -p weights/torchvision
while read -r expected name; do
  [[ "$name" == torchvision/* ]] || continue
  file="weights/$name"
  if [[ -f "$file" && "$(sha256_of "$file")" == "$expected" ]]; then
    echo "  $name: already installed"
    continue
  fi
  rm -f "$file"
  echo "  $name: downloading"
  curl --fail --location --proto '=https' --proto-redir '=https' --tlsv1.2 \
    --retry 3 --output "$file.part" "$WEIGHTS_URL/$(basename "$name")"
  if [[ "$(sha256_of "$file.part")" != "$expected" ]]; then
    rm -f "$file.part"
    die "$name: SHA-256 mismatch on download; the file was deleted. Re-run to retry."
  fi
  chmod 444 "$file.part"
  mv "$file.part" "$file"
  echo "  $name: checksum OK"
done < "$WEIGHTS_MANIFEST"

# ----------------------------------------------------------------------------
# 3. CUDA extension sources, pinned by full commit hash
# ----------------------------------------------------------------------------

RASTER_DIR=submodules/depth-diff-gaussian-rasterization
RASTER_URL=https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
RASTER_COMMIT=59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d
GLM_COMMIT=5c46b9c07008ae65cb81ab79cd677ecc1934b903
KNN_DIR=submodules/simple-knn
KNN_URL=https://gitlab.inria.fr/bkerbl/simple-knn.git
KNN_COMMIT=86710c2d4b46680c02301765dd79e465819c8f19
RASTER_HDR=cuda_rasterizer/rasterizer_impl.h

export GIT_TERMINAL_PROMPT=0

# fetch_pinned <dir> <url> <commit>
# Every git call below is guarded by "$dir/.git" existing, so it can never fall
# through to the parent repository.
fetch_pinned() {
  local dir="$1" url="$2" commit="$3"
  if [[ ! -e "$dir/.git" ]]; then
    if [[ -d "$dir" ]]; then
      rmdir "$dir" 2>/dev/null || die "$dir exists, is not empty and is not a git clone; remove it and re-run"
    fi
    echo "  cloning $url"
    git clone --quiet "$url" "$dir"
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
    git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
  fi
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$commit" ]] || die "$dir is not at pinned commit $commit"
}

# Tracked files must match the pinned commit. The one permitted difference is the
# <cstdint> line this script adds to the rasterizer header.
require_clean() {
  local dir="$1" changes
  changes="$(git -C "$dir" status --porcelain --untracked-files=no | grep -v "^ M $RASTER_HDR\$" || true)"
  [[ -z "$changes" ]] || die "$dir has local modifications to tracked files:"$'\n'"$changes"
}

echo "== CUDA extension sources =="
mkdir -p submodules
fetch_pinned "$RASTER_DIR" "$RASTER_URL" "$RASTER_COMMIT"
git -C "$RASTER_DIR" submodule update --quiet --init third_party/glm
[[ -e "$RASTER_DIR/third_party/glm/.git" ]] || die "glm was not checked out"
[[ "$(git -C "$RASTER_DIR/third_party/glm" rev-parse HEAD)" == "$GLM_COMMIT" ]] \
  || die "glm is not at pinned commit $GLM_COMMIT"
fetch_pinned "$KNN_DIR" "$KNN_URL" "$KNN_COMMIT"
require_clean "$RASTER_DIR"
require_clean "$RASTER_DIR/third_party/glm"
require_clean "$KNN_DIR"

# The pinned rasterizer commit uses uint32_t etc. without including <cstdint>, which
# newer GCC rejects. Add the include once, then confirm that is the only change.
if ! grep -q '#include <cstdint>' "$RASTER_DIR/$RASTER_HDR"; then
  sed -i 's|^#include <iostream>$|#include <cstdint>\n#include <iostream>|' "$RASTER_DIR/$RASTER_HDR"
fi
[[ "$(git -C "$RASTER_DIR" diff --numstat -- "$RASTER_HDR")" == $'1\t0\t'"$RASTER_HDR" ]] \
  || die "$RASTER_DIR/$RASTER_HDR differs from the pinned commit by more than the <cstdint> line"
echo "  sources match their pinned commits"

# ----------------------------------------------------------------------------
# 4. Build the extensions into .venv
# ----------------------------------------------------------------------------
#   --no-config           pyproject.toml sets no-build = true (wheels only); lift it for
#                         these two local source trees only.
#   --offline --no-deps   nothing may be fetched while it is lifted.
#   --no-build-isolation  build against the locked torch + setuptools already in .venv.
# The extensions are not in uv.lock, so a plain `uv sync` or `uv run` removes them.
# Use `uv run --no-sync`, or re-run this script after syncing.

echo "== Building CUDA extensions =="
uv pip install --no-config --offline --no-deps --no-build-isolation "$RASTER_DIR" "$KNN_DIR"

uv run --no-sync python -c "import diff_gaussian_rasterization, simple_knn._C; print('  CUDA extensions OK')"

echo
echo "Done. Run a scene with:"
echo "  uv run --no-sync python main.py --configs configs/scenes/${SCENES[0]:-scalarsyn}.py"
