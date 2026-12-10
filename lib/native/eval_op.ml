(* The single op-dispatch point, functorised over the semantics [S]. Applied once
   at [Direct] and once at [Symbolic], so the per-op wiring lives in exactly one
   place and cannot drift between the two execution modes.

   Each arm reads its operands off the op's TYPED FIELDS and resolves each
   [tensor_ref] to a data handle ([operand]) and shape ([shape_of]); an absent
   optional operand becomes a constant-filled handle via [fill] (zeros for a
   missing bias, ones for a missing rms-norm weight). [fill] is the only
   S-specific extra capability the caller supplies — Direct fills a real tensor,
   Symbolic mints a signature it will bind to a constant at ground time. See
   the `.ai/` native graph design. *)

open Graph_ir

(* Conv/Linear bias is laid out [1,1,1,1,1,Cout]; Cout is the weight's N extent.
   [Affine_bias] owns that definition, so the zero this synthesizes for an
   absent operand and the shape [Graph_shape] rejects a present one against
   cannot come to disagree. *)
let bias_shape ~weight_shape = Affine_bias.shape ~weight_shape

module Make (S : Semantics.SEMANTICS) = struct
  (* [output] selects which output edge's pixel to build, for multi-output ops
     (0-based, in [Node.outputs] order). Single-output ops ignore it.
     [activation] is tanh GELU's inner tanh ({!Activation_policy}); every other
     op ignores it. *)
  let pixel ?activation (op : op) ~output ~(operand : tensor_ref -> S.input)
      ~(shape_of : tensor_ref -> Vec6.shape)
      ~(fill : float -> Vec6.shape -> S.input)
      (out : Semantics.position S.index Vec6.t) : S.t =
    match op with
    | Abs { Pointwise.Abs.x } ->
        let module C = Pointwise.Abs.Compute (S) in
        C.pixel (operand x) out
    | Add { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Add.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Addcmul { Pointwise.Addcmul.self; tensor1; tensor2; value } ->
        let module C = Pointwise.Addcmul.Compute (S) in
        C.pixel ~self_shape:(shape_of self) ~tensor1_shape:(shape_of tensor1)
          ~tensor2_shape:(shape_of tensor2) ~value (operand self)
          (operand tensor1) (operand tensor2) out
    | Add_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Add_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Adaptive_avg_pool2d { Pool.AdaptiveAvgPool2d.params; x } ->
        let module C = Pool.AdaptiveAvgPool2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Adaptive_max_pool2d { Pool.AdaptiveMaxPool2d.params; x } ->
        let module C = Pool.AdaptiveMaxPool2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Adaptive_max_pool2d_with_indices
        { Pool.AdaptiveMaxPool2dWithIndices.params; x } ->
        let module C = Pool.AdaptiveMaxPool2dWithIndices.Compute (S) in
        let pix =
          if Output_ordinal.equal output Output_ordinal.zero then C.value_pixel
          else C.index_pixel
        in
        pix params ~x_shape:(shape_of x) ~x:(operand x) out
    | Amax { Reduce.Amax.params; x } ->
        let module C = Reduce.Amax.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Argmax { Reduce.Argmax.params; x } ->
        let module C = Reduce.Argmax.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Attention_layer _ ->
        invalid_arg
          "Eval_op.pixel: Attention_layer is evaluated through its \
           decomposition"
    | Avg_pool2d { Pool.AvgPool2d.params; x } ->
        let module C = Pool.AvgPool2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Batch_norm
        { Norm.BatchNorm.params; x; weight; bias; running_mean; running_var } ->
        let module C = Norm.BatchNorm.Compute (S) in
        let weight =
          match weight with Some w -> operand w | None -> fill 1. (shape_of x)
          (* absent weight = identity scale *)
        in
        let bias =
          match bias with Some b -> operand b | None -> fill 0. (shape_of x)
          (* absent bias = identity shift *)
        in
        C.pixel params ~x:(operand x) ~weight ~bias
          ~running_mean:(operand running_mean)
          ~running_var:(operand running_var) out
    | Batch_norm_no_stats { Norm.BatchNormNoStats.params; x; weight; bias } ->
        let module C = Norm.BatchNormNoStats.Compute (S) in
        let weight =
          match weight with Some w -> operand w | None -> fill 1. (shape_of x)
        in
        let bias =
          match bias with Some b -> operand b | None -> fill 0. (shape_of x)
        in
        C.pixel ~output params ~x_shape:(shape_of x) ~x:(operand x) ~weight
          ~bias out
    | Batched_matmul { Matmul.Batched_matmul.input; mat2 } ->
        let module C = Matmul.Batched_matmul.Compute (S) in
        C.pixel ~input_shape:(shape_of input) ~mat2_shape:(shape_of mat2)
          ~input:(operand input) ~mat2:(operand mat2) out
    | Bitwise_not { Pointwise.Bitwise_not.x } ->
        let module C = Pointwise.Bitwise_not.Compute (S) in
        C.pixel (operand x) out
    | Bmm { Matmul.Bmm.input; mat2 } ->
        let module C = Matmul.Bmm.Compute (S) in
        C.pixel ~input_shape:(shape_of input) ~input:(operand input)
          ~mat2:(operand mat2) out
    | Clamp { Pointwise.Clamp.params; x } ->
        let module C = Pointwise.Clamp.Compute (S) in
        C.pixel params (operand x) out
    | Clone { Pointwise.Clone.x } ->
        let module C = Pointwise.Clone.Compute (S) in
        C.pixel (operand x) out
    | Col2im { Im2col.Col2im.params; x } ->
        let module C = Im2col.Col2im.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Concat { Concat.Concat.params; xs } ->
        let module C = Concat.Concat.Compute (S) in
        C.pixel params ~xs:(List.map (fun r -> (shape_of r, operand r)) xs) out
    | Conv1d { Conv.Conv1d.params; x; weight; bias } ->
        let module C = Conv.Conv1d.Compute (S) in
        let bias =
          match bias with
          | None -> fill 0. (bias_shape ~weight_shape:(shape_of weight))
          | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~weight_shape:(shape_of weight)
          ~x:(operand x) ~weight:(operand weight) ~bias out
    | Conv2d { Conv.Conv2d.params; x; weight; bias } ->
        let module C = Conv.Conv2d.Compute (S) in
        let bias =
          match bias with
          | None -> fill 0. (bias_shape ~weight_shape:(shape_of weight))
          | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~weight_shape:(shape_of weight)
          ~x:(operand x) ~weight:(operand weight) ~bias out
    | Conv2d_padding { Conv.Conv2d_padding.params; x; weight; bias } ->
        let module C = Conv.Conv2d_padding.Compute (S) in
        let bias =
          match bias with
          | None -> fill 0. (bias_shape ~weight_shape:(shape_of weight))
          | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~weight_shape:(shape_of weight)
          ~x:(operand x) ~weight:(operand weight) ~bias out
    | Conv3d { Conv.Conv3d.params; x; weight; bias } ->
        let module C = Conv.Conv3d.Compute (S) in
        let bias =
          match bias with
          | None -> fill 0. (bias_shape ~weight_shape:(shape_of weight))
          | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~weight_shape:(shape_of weight)
          ~x:(operand x) ~weight:(operand weight) ~bias out
    | Convolution { Conv.Convolution.params; x; weight; bias } ->
        let module C = Conv.Convolution.Compute (S) in
        let bias =
          match bias with
          | None ->
              fill 0.
                (Conv.Convolution.bias_shape ~weight_shape:(shape_of weight)
                   params)
          | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~weight_shape:(shape_of weight)
          ~x:(operand x) ~weight:(operand weight) ~bias out
    | Cos { Pointwise.Cos.x } ->
        let module C = Pointwise.Cos.Compute (S) in
        C.pixel (operand x) out
    | Cumsum { Reduce.Cumsum.params; x } ->
        let module C = Reduce.Cumsum.Compute (S) in
        C.pixel params ~x:(operand x) out
    | Erf { Pointwise.Erf.x } ->
        let module C = Pointwise.Erf.Compute (S) in
        C.pixel (operand x) out
    | Exp { Pointwise.Exp.x } ->
        let module C = Pointwise.Exp.Compute (S) in
        C.pixel (operand x) out
    | Expand { Pointwise.Expand.params = _; x } ->
        let module C = Pointwise.Expand.Compute (S) in
        C.pixel ~x_shape:(shape_of x) (operand x) out
    | Eye { Factory.Eye.params } ->
        let module C = Factory.Eye.Compute (S) in
        C.pixel params out
    | Floor_div_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Floor_div_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Full_like { Pointwise.Full_like.value; _ } ->
        let module C = Pointwise.Full_like.Compute (S) in
        C.pixel ~value out
    | Gelu { Pointwise.Gelu.x; approximate } ->
        let module C = Pointwise.Gelu.Compute (S) in
        C.pixel ?activation approximate (operand x) out
    | Group_norm { Norm.GroupNorm.params; x; weight; bias } ->
        let module C = Norm.GroupNorm.Compute (S) in
        (* Absent weight = identity scale, absent bias = identity shift,
           filled HERE for the reason the [Layer_norm] arm's comment gives. *)
        let weight =
          match weight with None -> fill 1. (shape_of x) | Some w -> operand w
        in
        let bias =
          match bias with None -> fill 0. (shape_of x) | Some b -> operand b
        in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) ~weight ~bias out
    | Bitwise_and { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Bitwise_and.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Eq_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Eq_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Eq_tensor { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Eq_tensor.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Ge_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Ge_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Gt_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Gt_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Hardsigmoid { Pointwise.Hardsigmoid.x } ->
        let module C = Pointwise.Hardsigmoid.Compute (S) in
        C.pixel (operand x) out
    | Hardswish { Pointwise.Hardswish.x } ->
        let module C = Pointwise.Hardswish.Compute (S) in
        C.pixel (operand x) out
    | Hardtanh { Pointwise.Hardtanh.params; x } ->
        let module C = Pointwise.Hardtanh.Compute (S) in
        C.pixel params (operand x) out
    | Index_pair { Index_tensor.Index_pair.params; self; index0; index1 } ->
        let module C = Index_tensor.Index_pair.Compute (S) in
        C.pixel params ~self_shape:(shape_of self)
          ~index0_shape:(shape_of index0) ~index1_shape:(shape_of index1)
          ~self:(operand self) ~index0:(operand index0) ~index1:(operand index1)
          out
    | Index_tensor { Index_tensor.Index_tensor.params; self; index } ->
        let module C = Index_tensor.Index_tensor.Compute (S) in
        C.pixel params ~self_shape:(shape_of self) ~self:(operand self)
          ~index:(operand index) out
    | Im2col { Im2col.Im2col.params; x } ->
        let module C = Im2col.Im2col.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Layer_norm _ -> invalid_arg "Eval_op.pixel: LayerNorm is Region-authored"
    | Le_tensor { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Le_tensor.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Leaky_relu { Pointwise.Leaky_relu.params; x } ->
        let module C = Pointwise.Leaky_relu.Compute (S) in
        C.pixel params (operand x) out
    | Linear { Linear.Linear.params; x; weight; bias } ->
        let module C = Linear.Linear.Compute (S) in
        let bias =
          match bias with
          | None -> fill 0. (bias_shape ~weight_shape:(shape_of weight))
          | Some b -> operand b
        in
        C.pixel params ~x:(operand x) ~weight:(operand weight) ~bias out
    | Lstm _ -> invalid_arg "Eval_op.pixel: Lstm is Region-authored"
    | Lt_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Lt_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Log { Pointwise.Log.x } ->
        let module C = Pointwise.Log.Compute (S) in
        C.pixel (operand x) out
    | Log1p { Pointwise.Log1p.x } ->
        let module C = Pointwise.Log1p.Compute (S) in
        C.pixel (operand x) out
    | Max_dim { Reduce.MaxDim.params; x } ->
        let module C = Reduce.MaxDim.Compute (S) in
        let pix =
          if Output_ordinal.equal output Output_ordinal.zero then C.value_pixel
          else C.index_pixel
        in
        pix params ~x_shape:(shape_of x) ~x:(operand x) out
    | Max_pool2d { Pool.MaxPool2d.params; x } ->
        let module C = Pool.MaxPool2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Max_pool2d_with_indices { Pool.MaxPool2dWithIndices.params; x } ->
        let module C = Pool.MaxPool2dWithIndices.Compute (S) in
        let pix =
          if Output_ordinal.equal output Output_ordinal.zero then C.value_pixel
          else C.index_pixel
        in
        pix params ~x_shape:(shape_of x) ~x:(operand x) out
    | Mean { Reduce.Mean.params; x } ->
        let module C = Reduce.Mean.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Meshgrid { Meshgrid.Meshgrid.tensors } ->
        let module C = Meshgrid.Meshgrid.Compute (S) in
        let axis =
          List.nth
            (Aten_shape.used_axes ~rank:(Rank.of_list tensors))
            (output :> int)
        in
        C.pixel ~axis (operand (List.nth tensors (output :> int))) out
    | Diff { Diff.Diff.params; x; prepend; append } ->
        let module C = Diff.Diff.Compute (S) in
        let source r = (shape_of r, operand r) in
        C.pixel params ~x:(source x)
          ~prepend:(Option.map source prepend)
          ~append:(Option.map source append) out
    | Div { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Div.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Div_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Div_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Embedding { Embedding.Embedding.params; weight; indices } ->
        let module C = Embedding.Embedding.Compute (S) in
        C.pixel params ~weight_shape:(shape_of weight) ~weight:(operand weight)
          ~indices:(operand indices) out
    | Min_other { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Min_other.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Mul { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Mul.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Mul_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Mul_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Ne_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Ne_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Ne_tensor { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Ne_tensor.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Pad { Pad.Pad.params; x } ->
        let module C = Pad.Pad.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Permute { Permute.Permute.perm; x } ->
        let module C = Permute.Permute.Compute (S) in
        C.pixel perm ~x:(operand x) out
    | Pow { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Pow.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Relu { Pointwise.Relu.x } ->
        let module C = Pointwise.Relu.Compute (S) in
        C.pixel (operand x) out
    | Repeat { Repeat.Repeat.params = _; x } ->
        let module C = Repeat.Repeat.Compute (S) in
        C.pixel ~x_shape:(shape_of x) (operand x) out
    | RepeatInterleave { Repeat.RepeatInterleave.params; x } ->
        let module C = Repeat.RepeatInterleave.Compute (S) in
        C.pixel params (operand x) out
    | Reshape { Reshape.Reshape.params; x } ->
        let module C = Reshape.Reshape.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Rms_norm _ -> invalid_arg "Eval_op.pixel: RMSNorm is Region-authored"
    | Rpow_scalar { Pointwise.Scalar_bin.x; scalar } ->
        let module C = Pointwise.Rpow_scalar.Compute (S) in
        C.pixel ~scalar (operand x) out
    | Rsub_scalar { Pointwise.Rsub_scalar.params; x } ->
        let module C = Pointwise.Rsub_scalar.Compute (S) in
        C.pixel params (operand x) out
    | Sdpa _ -> invalid_arg "Eval_op.pixel: Sdpa is Region-authored"
    | Select { Split.Select.params; x } ->
        let module C = Split.Select.Compute (S) in
        C.pixel params ~x:(operand x) out
    | Select_scatter { Split.Select_scatter.params; self; src } ->
        let module C = Split.Select_scatter.Compute (S) in
        C.pixel params ~self:(operand self) ~src:(operand src) out
    | Sigmoid { Pointwise.Sigmoid.x } ->
        let module C = Pointwise.Sigmoid.Compute (S) in
        C.pixel (operand x) out
    | Silu { Pointwise.Silu.x } ->
        let module C = Pointwise.Silu.Compute (S) in
        C.pixel (operand x) out
    | Sin { Pointwise.Sin.x } ->
        let module C = Pointwise.Sin.Compute (S) in
        C.pixel (operand x) out
    | Softmax _ -> invalid_arg "Eval_op.pixel: Softmax is Region-authored"
    | Sqrt { Pointwise.Sqrt.x } ->
        let module C = Pointwise.Sqrt.Compute (S) in
        C.pixel (operand x) out
    | Stack { Concat.Stack.params; xs } ->
        let module C = Concat.Stack.Compute (S) in
        C.pixel params ~xs:(List.map operand xs) out
    | Sub { Pointwise.Bin.a; b } ->
        let module C = Pointwise.Sub.Compute (S) in
        C.pixel ~a_shape:(shape_of a) ~b_shape:(shape_of b) (operand a)
          (operand b) out
    | Sum { Reduce.Sum.params; x } ->
        let module C = Reduce.Sum.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Tanh { Pointwise.Tanh.x } ->
        let module C = Pointwise.Tanh.Compute (S) in
        C.pixel (operand x) out
    | To_copy { Pointwise.To_copy.target; x } ->
        let module C = Pointwise.To_copy.Compute (S) in
        C.pixel target (operand x) out
    | Slice { Split.Slice.params; x } ->
        let module C = Split.Slice.Compute (S) in
        C.pixel params ~x:(operand x) out
    (* Homogeneous multi-output: every ordinal runs the same algorithm and
       differs only in the coordinate it reads, so [~output] goes in as data
       rather than selecting between named pixel functions the way
       [Max_pool2d_with_indices] does above. *)
    | Unbind { Split.Unbind.params; x } ->
        let module C = Split.Unbind.Compute (S) in
        C.pixel params ~output ~x:(operand x) out
    | Unfold { Unfold.Unfold.params; x } ->
        let module C = Unfold.Unfold.Compute (S) in
        C.pixel params ~x:(operand x) out
    (* [offset] is the sum of every EARLIER piece's size -- [output]'s ordinal
       picks the prefix, [Compute.pixel] wants only the sum. *)
    | Split_with_sizes { Split.Split_with_sizes.params; x } ->
        let module C = Split.Split_with_sizes.Compute (S) in
        let offset =
          Split.Split_with_sizes.offset_of ~output
            params.Split.Split_with_sizes.sizes
        in
        C.pixel ~offset params ~x:(operand x) out
    | Upsample_bicubic2d { Resize.Bicubic2d.params; x } ->
        let module C = Resize.Bicubic2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Upsample_bilinear2d { Resize.Bilinear2d.params; x } ->
        let module C = Resize.Bilinear2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Upsample_nearest2d { Resize.Nearest2d.params; x } ->
        let module C = Resize.Nearest2d.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Vector_norm { Reduce.Vector_norm.params; x } ->
        let module C = Reduce.Vector_norm.Compute (S) in
        C.pixel params ~x_shape:(shape_of x) ~x:(operand x) out
    | Weight_norm { Weight_norm.Weight_norm.params; v; g } ->
        let module C = Weight_norm.Weight_norm.Compute (S) in
        C.pixel params ~v_shape:(shape_of v) ~v:(operand v) ~g:(operand g) out
    | Where_scalar_other { Pointwise.Where_scalar_other.condition; scalar; x }
      ->
        let module C = Pointwise.Where_scalar_other.Compute (S) in
        C.pixel ~scalar ~condition_shape:(shape_of condition)
          ~x_shape:(shape_of x) (operand condition) (operand x) out
    | Arange { Factory.Arange.params } ->
        let module C = Factory.Arange.Compute (S) in
        C.pixel params out
    | Zeros { Factory.Zeros.params } ->
        let module C = Factory.Zeros.Compute (S) in
        C.pixel params
    | New_ones { Factory.New_ones.params } ->
        let module C = Factory.New_ones.Compute (S) in
        C.pixel params
    | Where_self { Pointwise.Where_self.condition; x; y } ->
        let module C = Pointwise.Where_self.Compute (S) in
        C.pixel ~condition_shape:(shape_of condition) ~x_shape:(shape_of x)
          ~y_shape:(shape_of y) (operand condition) (operand x) (operand y) out
    | Discard _ ->
        invalid_arg
          "Eval_op.pixel: Discard produces no output, so it has no pixel"
end
