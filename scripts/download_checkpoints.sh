#!/usr/bin/env bash
# Download the trained clipcap models, so that they can be evaluated or used
# without training them again.
#
#   scripts/download_checkpoints.sh                 # the three runs
#   scripts/download_checkpoints.sh mlp_finetune    # only some of them
#
# Each model lands at outputs/<run>/best.pt, where 'clipcap evaluate' and
# 'clipcap caption' look for it with configs/<run>.yaml. The files hold the
# weights only (no optimizer state): they cannot resume a training run.
set -euo pipefail

release=https://github.com/amethystanas/image-captioning/releases/download/clipcap-checkpoints-v1

declare -A sha256=(
    [mlp_frozen]=28c0ee02f3bd510a1b71015f1239e71eb654165c2fb1b8d4010ac6483a511c1b
    [transformer_frozen]=03b774cafdff8be634279e7c8f3b2e80761f30842c69f8105829e334145a5c10
    [mlp_finetune]=c0dbbea6b702d870e7c635e7db22d6e2521411d2835598598080d1f00111deae
)

cd "$(dirname "$0")/.."
runs=("$@")
if [[ ${#runs[@]} -eq 0 ]]; then
    runs=(mlp_frozen transformer_frozen mlp_finetune)
fi

for run in "${runs[@]}"; do
    if [[ -z "${sha256[$run]:-}" ]]; then
        echo "error: unknown run '$run' (expected: ${!sha256[*]})" >&2
        exit 64
    fi
    target=outputs/$run/best.pt
    if [[ -f "$target" ]] && echo "${sha256[$run]}  $target" | sha256sum --check --status; then
        echo "$target is already up to date"
        continue
    fi
    mkdir -p "outputs/$run"
    echo "downloading $run..."
    curl --fail --location --progress-bar --output "$target.part" "$release/$run.pt"
    if ! echo "${sha256[$run]}  $target.part" | sha256sum --check --status; then
        rm -f "$target.part"
        echo "error: $run.pt is corrupted (checksum mismatch)" >&2
        exit 1
    fi
    mv "$target.part" "$target"
    echo "$target"
done
