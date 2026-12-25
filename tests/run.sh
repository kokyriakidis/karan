#!/usr/bin/env bash
# tests/run.sh [--no-strict-warnings] [TEST...]: build and run every tests/test_*.mojo (or the TESTs
# named, without .mojo) in parallel across all CPU cores. Binaries go to build/<name> and logs to
# build/tests/<name>.*.log.
set -u
cd "$(dirname "$0")/.."

strict_warnings=1
if [ "${1:-}" = "--no-strict-warnings" ]; then
    strict_warnings=0
    shift
fi

mkdir -p build/tests
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
    while IFS= read -r path; do
        names+=("$(basename "$path" .mojo)")
    done < <(ls tests/test_*.mojo | sort)
fi

cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
for n in "${names[@]}"; do
    rm -f "build/tests/$n.failed" "build/tests/$n.warn" "build/tests/$n.log" "build/tests/$n.build.log"
done

t0=$(date +%s)
printf "%s\n" "${names[@]}" | xargs -P "$cores" -I {} bash -c '
    n="$1"
    strict="$2"
    inc="-I ."
    case "$n" in
        test_long|test_redteam|test_determinism|test_alignment) inc="-I . -I tests" ;;
    esac
    extra=""
    case "$n" in
        test_alignment|test_redteam|test_determinism) extra="${MOJO_ACCELERATOR:-}" ;;
    esac
    # shellcheck disable=SC2086
    if ! mojo build $inc $extra "tests/$n.mojo" -o "build/$n" > "build/tests/$n.build.log" 2>&1; then
        echo "$n" > "build/tests/$n.failed"
        exit 0
    fi
    if [ "$strict" -eq 1 ] && grep -q "warning:" "build/tests/$n.build.log"; then
        echo "$n" > "build/tests/$n.warn"
    fi
' _ {} "$strict_warnings"

printf "%s\n" "${names[@]}" | xargs -P "$cores" -I {} bash -c '
    n="$1"
    [ -e "build/tests/$n.failed" ] && exit 0
    if ! "./build/$n" > "build/tests/$n.log" 2>&1; then
        echo "$n" > "build/tests/$n.failed"
    fi
' _ {}

elapsed=$(( $(date +%s) - t0 ))
status=0
for n in "${names[@]}"; do
    if [ -e "build/tests/$n.failed" ]; then
        status=1
        if [ -s "build/tests/$n.log" ]; then
            echo "FAIL  $n (build/tests/$n.log)"
            tail -25 "build/tests/$n.log"
        else
            echo "BUILD $n (build/tests/$n.build.log)"
            tail -25 "build/tests/$n.build.log"
        fi
    elif [ -e "build/tests/$n.warn" ]; then
        status=1
        echo "WARN  $n (build/tests/$n.build.log)"
        grep -E "warning:" "build/tests/$n.build.log" | head -15
    else
        summary=$(grep -h "Summary" "build/tests/$n.log" | tail -1 | sed "s/Summary //")
        echo "ok    $n  $summary"
    fi
done
echo "Total wall time: ${elapsed}s (${#names[@]} suites, $cores cores)"
exit $status
