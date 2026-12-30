#!/bin/sh
# Host-side pack and byte comparison, then native inference on the packed data.
set -eu
cd "$(dirname "$0")/.."
experiments/pack/run.sh
mkdir -p build/tiny
"${CXX:-clang++}" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic \
    experiments/tiny/main.cpp -o build/tiny/demo
build/tiny/demo --packed --check
build/tiny/demo --packed
