(* The model's fastest variants of a problem, part 1. *)

open Dma_search_common

let%expect_test "the fastest variants of a problem, by the model, part 1" =
  report
    G.Engine.
      [
        ("32 KiB DTCM", normal, [ Rvv_i8; Zvt_i8 ], 256, 64, 256);
        ("32 KiB DTCM", normal, [ Zvt_i8 ], 512, 32, 128);
        ("1 MiB DTCM", highmem, [ Rvv_i8; Zvt_i8 ], 512, 64, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 512, 256, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_i8 ], 512, 512, 1024);
        ("1 MiB DTCM", highmem, [ Zvt_f32 ], 512, 256, 512);
        ("32 KiB DTCM", normal, [ Rvv_i8; Zvt_i8 ], 32, 512, 128);
        ("32 KiB DTCM", normal, [ Rvv_i8; Zvt_i8 ], 32, 1024, 128);
      ];
  [%expect
    {|
    32 KiB DTCM, 256 x 64 x 256:
      279765 cycles, 30.0 ops/cycle: rvv i8 resident-b b-shared c-by-dma M=256 N=64 K=256
      289529 cycles, 29.0 ops/cycle: rvv i8 resident-b b-by-dma c-by-dma M=256 N=64 K=256
      293488 cycles, 28.6 ops/cycle: rvv i8 resident-b b-shared c-by-core M=256 N=64 K=256
    32 KiB DTCM, 512 x 32 x 128:
      65980 cycles, 63.6 ops/cycle: zvt i8 resident-b b-shared c-by-core M=512 N=32 K=128
      68543 cycles, 61.2 ops/cycle: zvt i8 resident-b b-by-dma c-by-core M=512 N=32 K=128
      72674 cycles, 57.7 ops/cycle: zvt i8 resident-b b-shared c-split-28 M=512 N=32 K=128
    1 MiB DTCM, 512 x 64 x 1024:
      411886 cycles, 162.9 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=512 N=64 K=1024
      417361 cycles, 160.8 ops/cycle: zvt i8 resident-a/32 a-shared c-by-dma M=512 N=64 K=1024
      437484 cycles, 153.4 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=512 N=64 K=1024
    1 MiB DTCM, 512 x 256 x 1024:
      1048399 cycles, 256.0 ops/cycle: zvt i8 resident-b b-shared c-split-16 M=512 N=256 K=1024
      1064018 cycles, 252.3 ops/cycle: zvt i8 resident-b b-shared c-split-20 M=512 N=256 K=1024
      1075910 cycles, 249.5 ops/cycle: zvt i8 resident-b b-shared c-split-24 M=512 N=256 K=1024
    1 MiB DTCM, 512 x 512 x 1024:
      1933611 cycles, 277.7 ops/cycle: zvt i8 resident-b b-shared c-split-4 M=512 N=512 K=1024
      1971228 cycles, 272.4 ops/cycle: zvt i8 resident-b b-shared c-split-8 M=512 N=512 K=1024
      2024895 cycles, 265.1 ops/cycle: zvt i8 resident-b b-shared c-by-dma M=512 N=512 K=1024
    1 MiB DTCM, 512 x 256 x 512:
      1894707 cycles, 70.8 ops/cycle: zvt f32 resident-b b-shared c-split-12 M=512 N=256 K=512
      1915581 cycles, 70.1 ops/cycle: zvt f32 resident-b b-shared c-split-16 M=512 N=256 K=512
      1928014 cycles, 69.6 ops/cycle: zvt f32 resident-b b-shared c-split-8 M=512 N=256 K=512
    32 KiB DTCM, 32 x 512 x 128:
      65980 cycles, 63.6 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=32 N=512 K=128
      67403 cycles, 62.2 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=32 N=512 K=128
      68543 cycles, 61.2 ops/cycle: zvt i8 resident-a/32 a-by-dma c-by-core M=32 N=512 K=128
    32 KiB DTCM, 32 x 1024 x 128:
      128661 cycles, 65.2 ops/cycle: zvt i8 resident-a/32 a-shared c-by-core M=32 N=1024 K=128
      129227 cycles, 64.9 ops/cycle: zvt i8 resident-a/64 a-shared c-by-core M=32 N=1024 K=128
      131223 cycles, 63.9 ops/cycle: zvt i8 resident-a/32 a-by-dma c-by-core M=32 N=1024 K=128 |}]
