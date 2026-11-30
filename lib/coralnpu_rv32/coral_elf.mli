(** A bound Coral image as the ELF the simulators load.

    One PT_LOAD per memory region, holding that region's sections in address
    order: the layout packs DTCM, so its data segments and the HTIF block can
    share a page, which separate PT_LOADs could not. Every byte is explicit,
    zero-filled tails included, because the RTL testbench loads by copying the
    file's bytes. Zero sections ([.fill_head.<region>], [.fill.<region>])
    stretch each PT_LOAD to 128-byte bounds with at least 128 bytes of zeros
    past its end, within its region: the RTL simulators fill unloaded TCM
    differently on every run, and the core fetches past the last instruction. A
    segment outside a [loadable] region is refused before any ELF is built.

    The HTIF block is a [.htif] section of zeros at the layout's address, with
    the simulators' four symbols over it, plus [_start] at the entry. Every
    other export of the image is a global symbol too (a function in an
    executable segment, an object elsewhere), sized by its [.size] or else up to
    the next export of its segment, so a trace reader can name the code. The ABI
    is ILP32F on RV32IMF with Zicsr and Zifencei, with no compressed
    instructions. *)

val abi : Elf.Riscv.abi

module Unloadable : sig
  type t = { address : int64; name : string; size : int64 }
end

type error =
  [ `Elf of Elf.Exec.error | `No_entry | `Unloadable_segment of Unloadable.t ]

val pp_error : error Fmt.t

val write :
  ?contents:(string * int64 * string) list ->
  Coral_profile.t ->
  Coral_layout.t ->
  Rivet_image.t ->
  (string, [> error ]) Err.t
(** [contents] are further sections, [(name, address, bytes)], loaded with the
    image: the subsystem's slots, whose bytes no HTIF call can carry. Each goes
    into its region's PT_LOAD like the image's own; one outside every loadable
    region is refused. *)
