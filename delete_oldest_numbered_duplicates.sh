#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./delete_oldest_numbered_duplicates.sh [--dry-run] <directory>

Description:
  Recursively finds files whose names differ only by a trailing integer
  before the extension, like:
    x_y_z_4
    x_y_z_5
    report_1.txt
    report_2.txt

  For each matching group within the same directory, deletes the oldest file.
  On Linux, creation time is not always available, so the script uses birth
  time when present and falls back to modification time.

Examples:
  ./delete_oldest_numbered_duplicates.sh /path/to/dir
  ./delete_oldest_numbered_duplicates.sh --dry-run /path/to/dir
EOF
}

dry_run=0

if [[ $# -eq 2 && $1 == "--dry-run" ]]; then
    dry_run=1
    shift
fi

if [[ $# -ne 1 ]]; then
    usage
    exit 1
fi

target_dir=$1

if [[ ! -d $target_dir ]]; then
    echo "Error: directory not found: $target_dir" >&2
    exit 1
fi

declare -A count oldest_ts oldest_file

while IFS= read -r -d '' f; do
    name=${f##*/}
    dir=${f%/*}

    if [[ $name =~ ^(.*)_([0-9]+)(\.[^/]*)?$ ]]; then
        key="$dir/${BASH_REMATCH[1]}${BASH_REMATCH[3]}"
    else
        continue
    fi

    birth=$(stat -c '%W' -- "$f")
    mtime=$(stat -c '%Y' -- "$f")

    if (( birth > 0 )); then
        ts=$birth
    else
        ts=$mtime
    fi

    if [[ -z ${count["$key"]+x} ]]; then
        count["$key"]=0
    fi
    (( count["$key"] += 1 ))

    if [[ -z ${oldest_ts["$key"]+x} || ts -lt oldest_ts["$key"] ]]; then
        oldest_ts["$key"]=$ts
        oldest_file["$key"]=$f
    fi
done < <(find "$target_dir" -type f -print0)

for key in "${!count[@]}"; do
    if (( count["$key"] > 1 )); then
        if (( dry_run )); then
            printf 'would delete %s\n' "${oldest_file["$key"]}"
        else
            printf 'deleting %s\n' "${oldest_file["$key"]}"
            rm -- "${oldest_file["$key"]}"
        fi
    fi
done
