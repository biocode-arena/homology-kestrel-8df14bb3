#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
g++ -O3 -march=native -std=c++20 -pthread -DNDEBUG \
    "$DIR/src/kestrel.cpp" -o "$DIR/kestrel"
