#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <queries.faa> <db.faa> <out.tsv> <threads>" >&2
    exit 1
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/kestrel" "$1" "$2" "$3" "$4"
