module Form = struct
  type t =
    | Flh
    | Narrow_v
    | Narrow_v_nan_fixup
    | Scalar_narrow
    | Scalar_widen
    | Widen_v
    | Widen_v_nan_canonical
    | Wmacc_vf
    | Wmacc_vv

  let all =
    [
      Flh;
      Narrow_v;
      Narrow_v_nan_fixup;
      Scalar_narrow;
      Scalar_widen;
      Widen_v;
      Widen_v_nan_canonical;
      Wmacc_vf;
      Wmacc_vv;
    ]

  let to_string = function
    | Flh -> "flh"
    | Narrow_v -> "narrow_v"
    | Narrow_v_nan_fixup -> "narrow_v_nan_fixup"
    | Scalar_narrow -> "scalar_narrow"
    | Scalar_widen -> "scalar_widen"
    | Widen_v -> "widen_v"
    | Widen_v_nan_canonical -> "widen_v_nan_canonical"
    | Wmacc_vf -> "wmacc_vf"
    | Wmacc_vv -> "wmacc_vv"

  let of_string s = List.find_opt (fun f -> String.equal (to_string f) s) all
  let pp ppf f = Fmt.string ppf (to_string f)

  let extension = function
    | Flh | Scalar_narrow | Scalar_widen -> "zfbfmin"
    | Narrow_v | Narrow_v_nan_fixup | Widen_v | Widen_v_nan_canonical ->
        "zvfbfmin"
    | Wmacc_vf | Wmacc_vv -> "zvfbfwma"
end

module Probe_class = struct
  type t =
    | Double_rounding
    | Exact
    | Infinity
    | Midpoint
    | Nan
    | Normal
    | Overflow
    | Signed_zero
    | Subnormal
    | Tie
    | Tie_neighbour
    | Underflow

  let all =
    [
      Double_rounding;
      Exact;
      Infinity;
      Midpoint;
      Nan;
      Normal;
      Overflow;
      Signed_zero;
      Subnormal;
      Tie;
      Tie_neighbour;
      Underflow;
    ]

  let to_string = function
    | Double_rounding -> "double_rounding"
    | Exact -> "exact"
    | Infinity -> "infinity"
    | Midpoint -> "midpoint"
    | Nan -> "nan"
    | Normal -> "normal"
    | Overflow -> "overflow"
    | Signed_zero -> "signed_zero"
    | Subnormal -> "subnormal"
    | Tie -> "tie"
    | Tie_neighbour -> "tie_neighbour"
    | Underflow -> "underflow"

  let of_string s = List.find_opt (fun c -> String.equal (to_string c) s) all
  let pp ppf c = Fmt.string ppf (to_string c)
end

module Identity = struct
  type t =
    | Coral of { configuration_id : string; artifact_sha256 : string }
    | Qemu of { executable_sha256 : string; version : string; cpu : string }

  let of_profile (p : Coral_profile.t) =
    Coral
      {
        configuration_id = p.configuration_id;
        artifact_sha256 = p.artifact_sha256;
      }

  let equal a b =
    match (a, b) with
    | Coral a, Coral b ->
        String.equal a.configuration_id b.configuration_id
        && String.equal a.artifact_sha256 b.artifact_sha256
    | Qemu a, Qemu b ->
        String.equal a.executable_sha256 b.executable_sha256
        && String.equal a.version b.version
        && String.equal a.cpu b.cpu
    | (Coral _ | Qemu _), _ -> false

  let pp ppf = function
    | Coral { configuration_id; artifact_sha256 } ->
        Fmt.pf ppf "coral %s sha256 %s" configuration_id artifact_sha256
    | Qemu { executable_sha256; version; cpu } ->
        Fmt.pf ppf "qemu sha256 %s %S -cpu %s" executable_sha256 version cpu
end

module Approval = struct
  type t = { form : Form.t; classes : Probe_class.t list }
end

module Row = struct
  type t = {
    executor : string;
    identity : Identity.t;
    approvals : Approval.t list;
  }
end

let required : Form.t -> Probe_class.t list = function
  | Flh | Scalar_widen | Widen_v ->
      [ Infinity; Nan; Normal; Signed_zero; Subnormal ]
  | Narrow_v | Scalar_narrow ->
      [
        Infinity;
        Nan;
        Normal;
        Overflow;
        Signed_zero;
        Subnormal;
        Tie;
        Tie_neighbour;
      ]
  | Narrow_v_nan_fixup ->
      [ Infinity; Normal; Overflow; Signed_zero; Subnormal; Tie; Tie_neighbour ]
  | Widen_v_nan_canonical -> [ Infinity; Normal; Signed_zero; Subnormal ]
  | Wmacc_vf | Wmacc_vv ->
      [
        Double_rounding;
        Exact;
        Infinity;
        Midpoint;
        Nan;
        Normal;
        Overflow;
        Signed_zero;
        Underflow;
      ]

let probed : Form.t -> Form.t = function
  | Narrow_v_nan_fixup -> Narrow_v
  | Widen_v_nan_canonical -> Widen_v
  | ( Flh | Narrow_v | Scalar_narrow | Scalar_widen | Widen_v | Wmacc_vf
    | Wmacc_vv ) as f ->
      f

let derive ~declared results =
  let passes form =
    List.mem (Form.extension form) declared
    &&
    match List.assoc_opt (probed form) results with
    | None -> false
    | Some classes ->
        List.for_all
          (fun c -> List.assoc_opt c classes = Some true)
          (required form)
  in
  List.filter_map
    (fun (form : Form.t) ->
      let ok =
        match form with
        | Narrow_v_nan_fixup -> passes form && not (passes Narrow_v)
        | Widen_v_nan_canonical -> passes form && not (passes Widen_v)
        | Flh | Narrow_v | Scalar_narrow | Scalar_widen | Widen_v | Wmacc_vf
        | Wmacc_vv ->
            passes form
      in
      if ok then Some { Approval.form; classes = required form } else None)
    Form.all

let declared_by_cpu cpu =
  List.filter_map
    (fun field ->
      match String.split_on_char '=' field with
      | [ name; "true" ] -> Some name
      | _ -> None)
    (String.split_on_char ',' cpu)

(* Each form with every class it {!required}, all of which its golden shows
   bitwise. *)
let passed forms =
  List.map (fun form -> { Approval.form; classes = required form }) forms

let coral executor configuration_id artifact_sha256 forms =
  {
    Row.executor;
    identity = Identity.Coral { configuration_id; artifact_sha256 };
    approvals = passed forms;
  }

(* The v0.0.12 archives' fast artifacts, the RTL cores' traced builds and the
   devcontainer's qemu, on both hosts. A traced build's golden is the fast
   build's bit for bit, so a traced run measures the code a fast one runs. The
   RTL cores and qemu give the same golden on aarch64 and x86-64, so each has a
   row per host's binary.
   MPACT computes with the host's floating point: its x86-64 build returns a
   negative NaN for an invalid operation, which the canonical contract refuses,
   so only its aarch64 builds are here. Widening is approved nowhere: every
   executor returns the canonical NaN where the expanded decode keeps a NaN's
   payload. MPACT does not declare Zfbfmin, so its scalar forms and [flh] are
   not approved though its rows are bitwise. [test/coralnpu_bf16_numerics]
   checks every row against the golden its [executor] names. *)
let table : Row.t list =
  [
    coral "mpact-m3" "coralnpu:mpact-m3:043ed1ae6a5fc6d6e269"
      "b16e6242fc130c6f2cf6e3799b3089362735b59dbf1e054bf17484a9219b26d5"
      [ Narrow_v; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv ];
    coral "mpact-m4" "coralnpu:mpact-m4:19a6b8e9637a2b16b4a0"
      "15d2e53b9b3d888d9567d8d249c9916bae6e62b6ecb4f1f71efe8327cc92d823"
      [ Narrow_v; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv ];
    coral "rvv-core-mini-highmem-axi"
      "coralnpu:rvv-core-mini-highmem-axi:69f5ad8da308950f2f83"
      "6dcb5864869127093bc1be750c6280d8a555740bb7477605d293274ab9eff416"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "rvv-core-mini-highmem-axi"
      "coralnpu:rvv-core-mini-highmem-axi:69f5ad8da308950f2f83"
      "eb4ba4de48597f64919fcf1b46f8848cc5e77c2d9bfb2b2660a8203f7511d7a6"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "rvv-core-mini-highmem-axi-traced"
      "coralnpu:rvv-core-mini-highmem-axi:69f5ad8da308950f2f83"
      "8c352aa7243b5a3817c8e6f131ec34bd11d4cc0f3ed045149b95b090fd75c251"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "rvv-core-mini-highmem-axi-traced"
      "coralnpu:rvv-core-mini-highmem-axi:69f5ad8da308950f2f83"
      "b763a32b1f8d9079b59495941d0e522e5418250f4f2869947f49178eaefb9f29"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "vme-core-mini-axi" "coralnpu:vme-core-mini-axi:c45b935a496a9fe4afd4"
      "569df19a14c525ae15735db56ed4ec9bc98069d99e32a2fb906092194372ad7a"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "vme-core-mini-axi" "coralnpu:vme-core-mini-axi:c45b935a496a9fe4afd4"
      "3f6ff37bf7baf7cbc17af4c333eb8c744e73f7efe4e89e040fdb722ea80b4ece"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "vme-core-mini-axi-traced"
      "coralnpu:vme-core-mini-axi:c45b935a496a9fe4afd4"
      "6b01bbd83c02b3c9c2e850d4ad28be2e69f1ee75939c7f8e50f9970d6fdba7a9"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    coral "vme-core-mini-axi-traced"
      "coralnpu:vme-core-mini-axi:c45b935a496a9fe4afd4"
      "51b1838a213636f8cbcde983d589bdcf72dcf3ea1e377e0abf1b493fcfd2747b"
      [
        Flh; Narrow_v; Scalar_narrow; Widen_v_nan_canonical; Wmacc_vf; Wmacc_vv;
      ];
    {
      Row.executor = "qemu";
      identity =
        Identity.Qemu
          {
            executable_sha256 =
              "802ee3648edd1e7b98790225a5bdf1551477a9ee12de56c05e86c3110d49e5d7";
            version =
              "qemu-riscv32 version 10.0.13 (Debian 1:10.0.13+ds-0+deb13u1)";
            cpu =
              "rv32,d=false,zve32f=true,vlen=128,elen=32,zfbfmin=true,zvfbfmin=true,zvfbfwma=true";
          };
      approvals =
        passed
          [
            Flh;
            Narrow_v;
            Scalar_narrow;
            Widen_v_nan_canonical;
            Wmacc_vf;
            Wmacc_vv;
          ];
    };
    {
      Row.executor = "qemu";
      identity =
        Identity.Qemu
          {
            executable_sha256 =
              "0aa7f21eae2ad26685d35ffde603165a843a795880c2e2db6fb70cef60007962";
            version =
              "qemu-riscv32 version 10.0.13 (Debian 1:10.0.13+ds-0+deb13u1)";
            cpu =
              "rv32,d=false,zve32f=true,vlen=128,elen=32,zfbfmin=true,zvfbfmin=true,zvfbfwma=true";
          };
      approvals =
        passed
          [
            Flh;
            Narrow_v;
            Scalar_narrow;
            Widen_v_nan_canonical;
            Wmacc_vf;
            Wmacc_vv;
          ];
    };
  ]

let approvals identity =
  match
    List.find_opt (fun (r : Row.t) -> Identity.equal r.identity identity) table
  with
  | Some r -> r.approvals
  | None -> []

let approved identity form =
  List.exists (fun (a : Approval.t) -> a.form = form) (approvals identity)
