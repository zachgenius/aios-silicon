#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
experiments/tiny/fetch.sh
mkdir -p build/tiny
"${CXX:-clang++}" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic \
    experiments/tiny/main.cpp -o build/tiny/tiny
build/tiny/tiny --check
build/tiny/tiny
