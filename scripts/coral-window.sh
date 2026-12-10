#!/usr/bin/env bash
# Per-call inclusive and exclusive cycles of a traced Coral RTL run: the
# trace's retirements (coralview commits) and the ELF's symbols (nm -S) through
# bin/coral_window.exe. The trace needs only the commits model: record it with
# the selection `make coral.window.plan` writes.
#
# Usage: coral-window.sh CONFIG ELF FST [REGEX [ARG...]]
#   CONFIG  the hardware configuration the trace came from
#   REGEX   print only the functions whose name matches (empty: every one)
#   ARG     passed on to the executable, as --pc-range NAME
# CORAL_WINDOW names the executable (default: the dune build's) and NM the
# symbol dumper (default: nm).
set -euo pipefail

if [ $# -lt 3 ]; then
	echo "usage: coral-window.sh CONFIG ELF FST [REGEX [ARG...]]" >&2
	exit 2
fi
config=$1
elf=$2
fst=$3
regex=${4:-}
shift $(($# < 4 ? $# : 4))
exe=${CORAL_WINDOW:-_build/default/bin/coral_window.exe}

symbols=$(mktemp)
trap 'rm -f "$symbols"' EXIT
"${NM:-nm}" -S "$elf" >"$symbols"
coralview commits -p "$config" --format=jsonl "$fst" |
	"$exe" --symbols "$symbols" ${regex:+--function "$regex"} "$@"
