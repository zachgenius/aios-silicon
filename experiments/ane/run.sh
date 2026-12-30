#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/ane
xcrun clang++ -std=c++17 -O2 -Wall -Wextra -fobjc-arc -framework Foundation -framework IOSurface \
  experiments/ane/project.mm -o build/ane/project
sysctl -n machdep.cpu.brand_string
sw_vers -productVersion
build/ane/project
