(** Which bfloat16 instruction forms an executor may be given: per tested binary
    and form, from the raw-bit evidence of the bfloat16 numerics probe
    ([test/coralnpu_bf16_numerics], whose per-executor goldens this table is
    checked against). Declaring an extension is necessary, not sufficient: an
    executor whose identity is not here has no approved form, so it gets the
    expanded sequences and is never refused for lack of approval. *)

module Form : sig
  (* @alphabetical *)
  type t =
    | Flh  (** [flh] as a bfloat16 scalar source (NaN-boxed). *)
    | Narrow_v  (** [vfncvtbf16.f.f.w], bitwise on every class. *)
    | Narrow_v_nan_fixup
        (** [vfncvtbf16.f.f.w], bitwise on every class but NaN, which a fixup
            must rewrite to the canonical [0x7FC0]. *)
    | Scalar_narrow  (** [fcvt.bf16.s]. *)
    | Scalar_widen  (** [fcvt.s.bf16]. *)
    | Widen_v  (** [vfwcvtbf16.f.f.v], bitwise on every class. *)
    | Widen_v_nan_canonical
        (** [vfwcvtbf16.f.f.v], bitwise on every class but NaN, which it makes
            the canonical [0x7FC00000]: offered only under a policy that leaves
            NaN bits unspecified. *)
    | Wmacc_vf  (** [vfwmaccbf16.vf]. *)
    | Wmacc_vv  (** [vfwmaccbf16.vv]. *)

  val all : t list
  val to_string : t -> string
  val of_string : string -> t option
  val pp : t Fmt.t

  val extension : t -> string
  (** The extension that brings the form, as a manifest or qemu [-cpu] names it:
      [zfbfmin], [zvfbfmin] or [zvfbfwma]. *)
end

(** A class of probe rows: inputs that a definition treats alike. *)
module Probe_class : sig
  (* @alphabetical *)
  type t =
    | Double_rounding
        (** A widening multiply-add whose product rounded first gives another
            answer than one rounding. *)
    | Exact  (** Products and sums exact in binary32. *)
    | Infinity
    | Midpoint  (** A sum on, or next to, a binary32 midpoint. *)
    | Nan  (** A NaN of either sign or kind, with or without a payload. *)
    | Normal  (** Other finite normal values. *)
    | Overflow  (** At or past the largest finite value. *)
    | Signed_zero
    | Subnormal  (** A subnormal input or result. *)
    | Tie  (** Exactly halfway between two bfloat16 values. *)
    | Tie_neighbour  (** One binary32 step either side of a tie. *)
    | Underflow  (** A product below the normal range, to zero included. *)

  val all : t list
  val to_string : t -> string
  val of_string : string -> t option
  val pp : t Fmt.t
end

module Identity : sig
  (** The tested binary, not a name: configuration names repeat across releases,
      and one configuration ships a traced and a fast artifact. *)
  type t =
    | Coral of { configuration_id : string; artifact_sha256 : string }
        (** The manifest's configuration ID and the selected artifact's SHA-256,
            which {!Coral_profile.load} verified. *)
    | Qemu of { executable_sha256 : string; version : string; cpu : string }
        (** The resolved [qemu-riscv32]'s SHA-256, its [--version] line and the
            exact [-cpu] string. *)

  val of_profile : Coral_profile.t -> t
  val equal : t -> t -> bool
  val pp : t Fmt.t
end

module Approval : sig
  type t = { form : Form.t; classes : Probe_class.t list }
  (** The probe classes the form passed bitwise: every class {!required} names.
  *)
end

module Row : sig
  type t = {
    executor : string;
        (** The probe golden that is its evidence: a configuration name, or
            [qemu]. *)
    identity : Identity.t;
    approvals : Approval.t list;
  }
end

val required : Form.t -> Probe_class.t list
(** The classes the lowering can feed the form, all of which must be bitwise for
    it to be approved. [Narrow_v_nan_fixup] needs [Narrow_v]'s but NaN, and
    [Widen_v_nan_canonical] [Widen_v]'s. *)

val probed : Form.t -> Form.t
(** The form whose probe rows decide [form]: [Narrow_v] for
    [Narrow_v_nan_fixup], [Widen_v] for [Widen_v_nan_canonical], else itself. *)

val derive :
  declared:string list ->
  (Form.t * (Probe_class.t * bool) list) list ->
  Approval.t list
(** The approvals a probe's results give: each probed form's classes and whether
    every row of each was bitwise. A form is approved only if the executor
    [declared] its {!Form.extension} (a declaration is necessary, not
    sufficient) and every class it {!required} was bitwise; a form with no
    results (it trapped, or was not probed) is not. [Narrow_v_nan_fixup] only
    when [Narrow_v] itself is not, [Widen_v_nan_canonical] when [Widen_v] is
    not. In {!Form.all}'s order. *)

val declared_by_cpu : string -> string list
(** The extensions a qemu [-cpu] string switches on ([name=true]). *)

val table : Row.t list

val approvals : Identity.t -> Approval.t list
(** The identity's approvals; none for an identity not in {!table}. *)

val approved : Identity.t -> Form.t -> bool
