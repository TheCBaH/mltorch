(* The model's fastest variants of a problem, part 2. *)

open Dma_search_common

let%expect_test "the fastest variants of a problem, by the model, part 2" =
  report
    G.Engine.
      [
        ("32 KiB DTCM", normal, [ Rvv_bf16; Rvv_f32 ], 24, 1024, 128);
        ("32 KiB DTCM", normal, [ Rvv_i8; Zvt_i8 ], 256, 64, 1024);
        ("32 KiB DTCM", normal, [ Zvt_i8 ], 256, 32, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 128, 1024, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 128, 2048, 1024);
        ("1 MiB DTCM", highmem, [ Rvv_i8 ], 64, 1024, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 256, 256, 4096);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 256, 512, 2048);
      ];
  [%expect
    {|
    32 KiB DTCM, 24 x 1024 x 128:
      rvv f32: no variant fits 29696 bytes of DTCM; the least needs 45552
      512608 cycles, 12.3 ops/cycle: rvv bf16 resident-a/32 a-shared c-by-dma M=24 N=1024 K=128
      516452 cycles, 12.2 ops/cycle: rvv bf16 resident-a/32 a-by-dma c-by-dma M=24 N=1024 K=128
      551689 cycles, 11.4 ops/cycle: rvv bf16 resident-a/32 a-shared c-by-core M=24 N=1024 K=128
    32 KiB DTCM, 256 x 64 x 1024:
      1188612 cycles, 28.2 ops/cycle: rvv i8 split-k/128 b-shared c-by-dma M=256 N=64 K=1024
      1193738 cycles, 28.1 ops/cycle: rvv i8 split-k/128 b-by-dma c-by-dma M=256 N=64 K=1024
      1775357 cycles, 18.9 ops/cycle: rvv i8 split-k/64 b-shared c-by-dma M=256 N=64 K=1024
    32 KiB DTCM, 256 x 32 x 1024:
      736720 cycles, 22.8 ops/cycle: zvt i8 split-k/128 b-shared c-by-dma M=256 N=32 K=1024
      739282 cycles, 22.7 ops/cycle: zvt i8 split-k/128 b-by-dma c-by-dma M=256 N=32 K=1024
      1204625 cycles, 13.9 ops/cycle: zvt i8 split-k/64 b-shared c-by-dma M=256 N=32 K=1024
    1 MiB DTCM, 128 x 1024 x 1024:
      1209469 cycles, 221.9 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=128 N=1024 K=1024
      1231671 cycles, 217.9 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=128 N=1024 K=1024
      1278643 cycles, 209.9 ops/cycle: zvt i8 resident-a/128 a-shared c-by-core M=128 N=1024 K=1024
    1 MiB DTCM, 128 x 2048 x 1024:
      2362340 cycles, 227.3 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=128 N=2048 K=1024
      2382830 cycles, 225.3 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=128 N=2048 K=1024
      2428946 cycles, 221.0 ops/cycle: zvt i8 resident-a/128 a-shared c-by-core M=128 N=2048 K=1024
    1 MiB DTCM, 64 x 1024 x 1024:
      4370378 cycles, 30.7 ops/cycle: rvv i8 resident-a/64 a-shared c-by-dma M=64 N=1024 K=1024
      4411380 cycles, 30.4 ops/cycle: rvv i8 resident-a/64 a-by-dma c-by-dma M=64 N=1024 K=1024
      4418663 cycles, 30.4 ops/cycle: rvv i8 resident-a/64 a-shared c-by-core M=64 N=1024 K=1024
    1 MiB DTCM, 256 x 256 x 4096:
      3979023 cycles, 134.9 ops/cycle: zvt i8 split-k/1024 b-shared c-by-dma M=256 N=256 K=4096
      4143032 cycles, 129.6 ops/cycle: zvt i8 split-k/1024 b-by-dma c-by-dma M=256 N=256 K=4096
      5894892 cycles, 91.1 ops/cycle: zvt i8 split-k/512 b-shared c-by-dma M=256 N=256 K=4096
    1 MiB DTCM, 256 x 512 x 2048:
      1959276 cycles, 274.0 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=256 N=512 K=2048
      2016220 cycles, 266.3 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=256 N=512 K=2048
      2052472 cycles, 261.6 ops/cycle: zvt i8 resident-a/32 a-shared c-by-dma M=256 N=512 K=2048 |}]
