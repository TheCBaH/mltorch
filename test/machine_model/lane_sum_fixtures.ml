module F = Native_test.Graph_fixtures

(* Sums whose relaxed schedule's horizontal combine is bit-sensitive: one row
   of [4 * lanes + tail] cells summed over C, every cell zero but
   [2^24, -2^24, 1, 0] at one lane offset of the first vector and the tail,
   which holds halves. The schedule adds its vectors lanewise (zeros: exact),
   so the combine sees the pattern alone, at the offset. Adjacent pairs give
   [2^24 + -2^24 = 0] and [1 + 0] at an even offset, and at an odd one
   [0 + 2^24] beside [-2^24 + 1], whose sum is 1 again; a tree that pairs
   lanes [i] and [i + n/2] first adds 1 to [2^24] and loses it. Call [k]
   (its salt) puts the pattern at offset [k mod (lanes - 3)], so [lanes - 3]
   calls cover every offset. *)
let graph ~hidden () =
  F.build "lane_sum"
    Graph_builder.(
      let* x = input ~shape:(F.s 1 1 1 1 1 hidden) () in
      sum { Reduce.Sum.dims = [ Axis.C ]; keepdim = true } x)

let input ~lanes ~salt (_ : int) (sg : Tensor_sig.t) =
  let offset = salt mod (lanes - 3) in
  let body = 4 * lanes in
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      let k = (Vec6.offset sg.Tensor_sig.shape c :> int) in
      if k >= body then 0.5
      else
        match k - offset with
        | 0 -> 16777216.
        | 1 -> -16777216.
        | 2 -> 1.
        | _ -> 0.)

(* (name, lanes, graph, input), a tail of one to three cells for each width:
   sixteen lanes (LMUL 4) and thirty-two (LMUL 8). *)
let cases =
  List.concat_map
    (fun lanes ->
      List.map
        (fun tail ->
          ( Fmt.str "lane sum %d+%d" (4 * lanes) tail,
            lanes,
            graph ~hidden:((4 * lanes) + tail),
            input ~lanes ))
        [ 1; 2; 3 ])
    [ 16; 32 ]
