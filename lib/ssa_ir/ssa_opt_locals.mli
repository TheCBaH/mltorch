val pass : Ssa_program.t -> Ssa_program.t * bool
(** Deletes each scratch object nothing reads, with its writes, when every write
    is to a constant cell inside the object. Marks stay. *)
