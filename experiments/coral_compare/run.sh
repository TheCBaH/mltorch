#!/usr/bin/env bash
# Run from the repository root under opam. Keep logs and traces for inspection.
set -euo pipefail
tag=$(sed -n 's/^tag //p' coralnpu.lock)
export CORALNPU_DATA=${CORALNPU_DATA:-$PWD/data/coralnpu/$tag/coralnpu-emulators-linux-$(uname -m)}
config=rvv-core-mini-highmem-axi
sim=rvv_core_mini_highmem_axi_sim
OUT=$(mktemp -d)
export OUT
echo "Traces in $OUT" >&2
# Large reference traces can exhaust the default OCaml stack in coral_window.
ulimit -s "$(ulimit -Hs)"
probe=experiments/coral_compare/probe.exe
dune build "$probe" bin/coral_window.exe
coralview plan -p "$config" --model=commits \
  --catalog="$CORALNPU_DATA/catalogs/$sim.catalog.fst" -o "$OUT/plan" >&2

measure() {
  local id=$1 elf=$2 pattern=$3
  scripts/coral-window.sh "$config" "$elf" "$OUT/$id.fst" "$pattern" >"$OUT/$id.windows"
  # coral_window indents nested calls two more spaces per level. INT8
  # matmul includes its own GEMV calls, which must not be counted again.
  awk '/^ *[0-9]+  [[:alnum:]_]/ {print $5}' "$OUT/$id.windows" >"$OUT/$id.cycles"
}

reference() {
  local id=$1 elf="$CORALNPU_DATA/examples/$1.elf"
  "$CORALNPU_DATA/bin/$sim" --cycles=100000000 --binary="$elf" \
    --trace_select="$OUT/plan/select" --trace_file="$OUT/$id.fst" >"$OUT/$id.log" 2>&1
  grep -q '_PASS cases=' "$OUT/$id.log"
  measure "$id" "$elf" '^(rvv_(residual|tanh|gemv|matmul|tiled)|RmsNorm)'
}

compare() {
  local op=$1 dtype=$2 id=$3 name i shape ref cycles
  local -a shapes refs
  mapfile -t shapes < <(awk '/_CASE / {print $2}' "$OUT/$id.log")
  mapfile -t refs <"$OUT/$id.cycles"
  [[ ${#shapes[@]} == "${#refs[@]}" ]]
  if [[ $op == mm ]]; then
    [[ ${#shapes[@]} == 9 ]]
  else
    [[ ${shapes[*]} == "2x160 1x67 1x33" ]]
  fi
  for i in "${!shapes[@]}"; do
    shape=${shapes[i]}
    name=${op}_${dtype}_$i
    if [[ $op == mm ]]; then name=${op}_${dtype}_$shape; fi
    "_build/default/$probe" "$name" >"$OUT/$name.log" 2>&1
    grep -q 'bitwise$' "$OUT/$name.log"
    measure "$name" "$OUT/$name.elf" '^(kernel$|mlt_contract_)'
    cycles=$(<"$OUT/$name.cycles")
    [[ $cycles =~ ^[0-9]+$ ]]
    ref=${refs[i]}
    echo "$op,$dtype,$shape,$ref,$cycles"
  done
}

echo 'operation,dtype,shape,coral_cycles,mltorch_cycles'
for dtype in f32 bf16; do
  for id in kernel_{residual_add,rms_norm,tanh_gelu_mul}_"$dtype"; do
    reference "$id"
    case $id in
      kernel_residual*) ops=(add) ;;
      kernel_rms*) ops=(rms strict) ;;
      kernel_tanh*) ops=(coarse approx gelu) ;;
    esac
    for op in "${ops[@]}"; do compare "$op" "$dtype" "$id"; done
  done
done
for dtype in f32 bf16 int8; do
  id=rvv_matmul_${dtype/f32/fp32}
  reference "$id"
  compare mm "$dtype" "$id"
done
