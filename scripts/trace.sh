#!/usr/bin/env bash
# Run from anywhere. Keep unreviewed output in build/, including failed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/traces
trace=$(mktemp "build/traces/$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
echo "Recording $trace"
exec > >(tee "$trace") 2>&1
trap 'rc=$?; echo "Suite exit=$rc"; exit "$rc"' EXIT
printf 'Started UTC %s\n' "$(date -u +%FT%TZ)"
printf 'Source %s\n' "$(git rev-parse HEAD)"
if [[ -n $(git status --porcelain) ]]; then
    echo "Working tree has changes"
else
    echo "Clean working tree"
fi
if [[ $(uname -s) == Darwin ]]; then
    sw_vers
    xcrun clang --version | head -n 2
else
    uname -smr
    g++ --version | head -n 1
fi
python3 --version
run() { printf '\n$ %s\n' "$*"; "$@"; }
case "${VM_STAGE:-release-smoke}" in
    guest-fixture)
        run python3 -B scripts/test_guest_fixture.py
        exit 0 ;;
    guest-bpe)
        run "${TEST_PYTHON:-python3}" -B scripts/test_guest_bpe.py "$@"
        exit 0 ;;
    guest-text)
        run "${TEST_PYTHON:-python3}" -B scripts/test_guest_text.py "$@"
        exit 0 ;;
    search-review)
        run "${TEST_PYTHON:-python3}" -B scripts/test_search.py "$@"
        exit 0 ;;
    machine-review)
        run "${TEST_PYTHON:-python3}" -B scripts/check_machine.py "$@"
        exit 0 ;;
    head-views)
        run "${TEST_PYTHON:-python3}" -B scripts/check_head_views.py --survey
        exit 0 ;;
    axis-products)
        run "${TEST_PYTHON:-python3}" -B scripts/check_axis_products.py
        exit 0 ;;
    source-variants)
        run "${TEST_PYTHON:-python3}" -B scripts/check_source_variants.py "$@"
        exit 0 ;;
    compiler-check)
        run "${TEST_PYTHON:-python3}" -B scripts/check_checkpoint.py "${SOURCE_MODEL:?}" "${PACKAGE:?}"
        exit 0 ;;
    compiler-smoke)
        run "${TEST_PYTHON:-python3}" -B scripts/test_cli.py
        exit 0 ;;
    release-smoke)
        run "${TEST_PYTHON:-python3}" -B scripts/runtime_rebuild.py
        run scripts/demo.sh
        run "${TEST_PYTHON:-python3}" -B -m unittest discover -s experiments/baremetal -p 'test_*.py'
        exit 0 ;;
    *)
        echo "Unknown VM_STAGE" >&2
        exit 2 ;;
esac
