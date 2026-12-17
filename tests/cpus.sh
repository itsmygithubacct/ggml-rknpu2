#!/usr/bin/env bash
# Checks llama-npu's choice of fast CPU cores against fake CPU topologies.
# usage: tests/cpus.sh
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# only the function, without running llama-npu itself
eval "$(sed -n '/^pick_cpus()/,/^}/p' "$here/scripts/llama-npu")"

fails=0
check() { # name expected capacity...
    local name=$1 want=$2 i=0 c
    shift 2
    rm -rf "${tmp:?}/cpu"
    mkdir -p "$tmp/cpu"
    for c in "$@"; do
        mkdir "$tmp/cpu/cpu$i"
        echo "$c" > "$tmp/cpu/cpu$i/cpu_capacity"
        i=$((i + 1))
    done
    cpu_args=()
    LLAMA_NPU_SYSFS_CPU=$tmp/cpu pick_cpus
    local got="${cpu_args[*]}"
    if [ "$got" = "$want" ]; then
        printf '  %-48s OK\n' "$name"
    else
        printf '  %-48s FAIL (got "%s", want "%s")\n' "$name" "$got" "$want"
        fails=$((fails + 1))
    fi
}

check "RK3588, A76 pairs rated alike"            "-t 4 -C 0xf0" 405 405 405 405 1024 1024 1024 1024
check "RK3588, A76 pairs binned differently"     "-t 4 -C 0xf0" 405 405 405 405 1024 1024 982 982
check "RK3576, A72 on cores 4 to 7"              "-t 4 -C 0xf0" 485 485 485 485 1024 1024 1024 1024
check "one kind of core: leave it to llama.cpp"  ""             1024 1024 1024 1024
cpu_args=()
pick_cpus -t 2
check_user=${cpu_args[*]}
if [ -z "$check_user" ]; then printf '  %-48s OK\n' "user's -t wins"; else echo "  user's -t wins FAIL"; fails=$((fails + 1)); fi

if [ "$fails" -ne 0 ]; then echo "cpu choice: $fails FAILED"; exit 1; fi
echo "cpu choice: all passed"
