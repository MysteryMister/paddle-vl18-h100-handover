#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    printf 'Usage: %s ARCHIVE_DIR OUTPUT_MODEL_DIR\n' "$0" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
archives=$(cd -- "$1" && pwd)
if [[ -e "$2" || -L "$2" ]]; then
    printf 'Output path already exists: %s\n' "$2" >&2
    exit 2
fi
target=$(realpath -m -- "$2")
(
    cd -- "$archives"
    sha256sum --check "$root/models.sha256"
)
staging=$(mktemp -d -- "$(dirname -- "$target")/.ocr-models.XXXXXX")
trap 'if [[ -n "$staging" ]]; then printf "Partial extraction: %s\n" "$staging" >&2; fi' EXIT
for model in PaddleOCR-VL-1.8 PP-DocLayoutV4 PP-LCNet_x1_0_doc_ori; do
    tar --extract --file "$archives/${model}_infer.tar" --directory "$staging" --no-same-owner
    mv -- "$staging/${model}_infer" "$staging/$model"
done
test -f "$staging/PaddleOCR-VL-1.8/config.json"
test -f "$staging/PaddleOCR-VL-1.8/modeling_paddleocr_vl.py"
test -f "$staging/PP-DocLayoutV4/inference.pdiparams"
test -f "$staging/PP-LCNet_x1_0_doc_ori/inference.pdiparams"
mv --no-clobber -T -- "$staging" "$target"
test ! -e "$staging"
staging=""
printf 'Prepared model directory: %s\n' "$target"
