#!/usr/bin/env bash
# Download KuaiRec (432 MB zip) from the authors' Zenodo record and unzip it into data/raw/.
# Usage: bash scripts/download_data.sh
set -euo pipefail

RAW_DIR="data/raw"
URL="https://zenodo.org/records/18164998/files/KuaiRec.zip?download=1"
EXPECTED_MD5="261550d472c48eff4990fb13c0e5bcf7"
ZIP="${RAW_DIR}/KuaiRec.zip"

mkdir -p "${RAW_DIR}"

if [ ! -f "${ZIP}" ]; then
  echo "Downloading KuaiRec.zip (432 MB) ..."
  curl -L --fail --progress-bar -o "${ZIP}" "${URL}"
fi

# md5 on macOS, md5sum on Linux
if command -v md5 >/dev/null 2>&1; then
  ACTUAL_MD5="$(md5 -q "${ZIP}")"
else
  ACTUAL_MD5="$(md5sum "${ZIP}" | cut -d' ' -f1)"
fi
if [ "${ACTUAL_MD5}" != "${EXPECTED_MD5}" ]; then
  echo "md5 mismatch: got ${ACTUAL_MD5}, expected ${EXPECTED_MD5}." >&2
  echo "Delete ${ZIP} and run this script again." >&2
  exit 1
fi
echo "md5 OK"

unzip -q -o "${ZIP}" -d "${RAW_DIR}"
echo "Unzipped. Interaction files found:"
find "${RAW_DIR}" -name "*_matrix.csv"
