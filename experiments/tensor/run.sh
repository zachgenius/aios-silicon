#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build/tensor
xcrun clang++ -std=c++17 -O2 -Wall -Wextra -fobjc-arc -mmacosx-version-min=26.0 \
  -framework Foundation -framework Metal experiments/tensor/check.mm -o build/tensor/check
exec build/tensor/check "$@"
