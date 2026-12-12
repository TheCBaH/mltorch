module P = Ssa_numerics.Precision

type t = {
  numerics : Ssa_numerics.t;
  precision : P.t;
  program : Ssa_program.t;
  refusal : Ssa_numerics.Refusal.t option;
  vectorized : Ssa_vectorize.report;
  sums : Ssa_vector_sum.report;
  blocked : int;
  contracted : int;
}

let count_vector_loops report =
  List.length
    (List.filter
       (fun (d : Ssa_vectorize.Decision.t) ->
         d.Ssa_vectorize.Decision.outcome = Ssa_vectorize.Decision.Vectorized)
       report)

let scheduled report =
  List.exists
    (fun (d : Ssa_vector_sum.Decision.t) ->
      match d.Ssa_vector_sum.Decision.outcome with
      | Ssa_vector_sum.Decision.Scheduled _ -> true
      | Ssa_vector_sum.Decision.Kept_sequential _ -> false)
    report

let run ~alias passes p = fst (Ssa_opt.run ~alias ~passes p)

(* The passes every plan runs before it looks for vectors: what the vectorizer
   relies on (checks proved away, invariants hoisted). *)
let before ?target ~alias () =
  [ Ssa_opt.simplify; Ssa_opt.guards; Ssa_opt.simplify ]
  @ (match target with
    | Some _ -> [ Ssa_opt.convert_ifs; Ssa_opt.simplify ]
    | None -> [])
  @ [ Ssa_opt.hoist ~alias ]
  @ match target with Some _ -> [ Ssa_opt.collapse ] | None -> []

let after ~alias =
  [
    Ssa_opt.block ~alias ~group:Ssa_opt_block.Auto;
    Ssa_opt.hoist ~alias;
    Ssa_opt.share ~alias;
    Ssa_opt.simplify;
  ]

(* Each recognized matrix product as one [Contract], when asked: on the
   narrowed scalar form, before vectorization reshapes its loops. *)
let contract_with ?bf16 ?in_place numerics q =
  match numerics with
  | Some n ->
      fst (Ssa_contract.program ~numerics:n ?bf16 ?capability:in_place q)
  | None -> q

let vectorize_f32 ?(alias = Ssa_effects.Conservative) ?contract ?bf16 ?in_place
    ?elements ~target ~exact (p : Ssa_program.t) =
  let scalar = run ~alias (before ~target ~alias ()) p in
  Result.map
    (fun () ->
      Ssa_vectorize.program ~alias ?elements ~target:(Ssa_target.f32 target)
        (contract_with ?bf16 ?in_place contract
           (Ssa_precision.to_f32 ~exact scalar)))
    (Ssa_numerics.admit scalar)

(* The scalar binary32 form a plan starts from: the passes every plan runs
   first, then the exact narrowing. Where a matrix product is still one
   ordered sum inside its loops. *)
let binary32_scalar ?(alias = Ssa_effects.Conservative) (p : Ssa_program.t) =
  Ssa_precision.to_f32 ~exact:true (run ~alias (before ~alias ()) p)

(* Every kernel binary32 and nothing vectorized: the scalar program, its cells
   read and written as binary32. *)
let fp32_scalar ?contract ?bf16 ?in_place ~alias ~vectorized scalar =
  {
    numerics = Ssa_numerics.Fp32_ordered;
    precision = P.F32;
    program =
      run ~alias (after ~alias)
        (contract_with ?bf16 ?in_place contract
           (Ssa_precision.to_f32 ~exact:true scalar));
    refusal = None;
    vectorized;
    sums = [];
    blocked = 0;
    contracted = 0;
  }

(* A vectorized binary32 program's sums and contractions under [numerics]:
   contraction where the policy permits it and the target has a fused
   operation, then the sums reassociated where it permits that, then the sums
   still sequential in ordered chunks where the target reduces in order. *)
let scheduled_sums ~numerics ~(target : Ssa_target.t) q =
  (* Contraction first, so a scheduled sum's own accumulate, which a fused
     operation would change, is never a candidate: fusing it is a separate
     permission the default plan does not take. *)
  let q =
    if
      Ssa_numerics.contraction_permitted numerics
      && (target.Ssa_target.fma || target.Ssa_target.relaxed_madd)
    then
      (* a relaxed multiply-add is vector-only: no scalar form *)
      fst (Ssa_opt_contract.pass ~scalar:target.Ssa_target.fma q)
    else q
  in
  let q, sums =
    if Ssa_numerics.reassociation_permitted numerics then
      Ssa_vector_sum.program
        ~fuse:
          (Ssa_numerics.contraction_permitted numerics
          && target.Ssa_target.fma && target.Ssa_target.fuse_reductions)
        ~target q
    else (q, [])
  in
  (* a sum still sequential (too short to reassociate, or a policy that
     does not) in chunks where the target reduces in order: the same
     additions as the sequential fold. A backend that fuses a sum's
     products under a contracting policy (C on a target with a fused
     operation) now fuses only the tail's, which the policy permits too. *)
  let q, strict = Ssa_vector_sum.ordered_program ~target q in
  let sums =
    List.map
      (fun (d : Ssa_vector_sum.Decision.t) ->
        match d.Ssa_vector_sum.Decision.outcome with
        | Ssa_vector_sum.Decision.Scheduled _ -> d
        | Ssa_vector_sum.Decision.Kept_sequential _ -> (
            match
              List.find_opt
                (fun (o : Ssa_vector_sum.Decision.t) ->
                  Ssa_id.Region.equal o.Ssa_vector_sum.Decision.loop
                    d.Ssa_vector_sum.Decision.loop)
                strict
            with
            | Some o when scheduled [ o ] -> o
            | Some _ | None -> d))
      sums
  in
  (q, sums, strict)

let fp32_vector ?(alias = Ssa_effects.Conservative) ?contract ?bf16 ?in_place
    ?(ordered_sums = false) ?(relaxed = false) ~target (p : Ssa_program.t) =
  Result.map
    (fun (q, vectorized) ->
      (* the strict sums in chunks, where the target reduces in order: the
         same bits as the sequential fold; not under a contracting policy,
         whose dots the lowering fuses. Under [Fp32_relaxed], contraction and
         the relaxed sums as the [Simd_fp32_relaxed] plan takes them. *)
      let q, sums, strict =
        if relaxed then
          scheduled_sums ~numerics:Ssa_numerics.Fp32_relaxed
            ~target:(Ssa_target.f32 target) q
        else if ordered_sums && contract = None then
          let q, s =
            Ssa_vector_sum.ordered_program ~target:(Ssa_target.f32 target) q
          in
          (q, s, [])
        else (q, [], [])
      in
      if
        count_vector_loops vectorized = 0
        && (not (scheduled sums))
        && not (scheduled strict)
      then
        fp32_scalar ?contract ?bf16 ?in_place ~alias ~vectorized
          (run ~alias (before ~alias ()) p)
      else
        let q =
          fst
            (Ssa_opt_unroll.pass
               ~unroll:(Ssa_target.f32 target).Ssa_target.unroll ~alias q)
        in
        let q, blocked =
          Ssa_opt_rows.program ~tail:(Ssa_target.f32 target).Ssa_target.row_tail
            ~rows:(Ssa_target.f32 target).Ssa_target.row_block ~policy:alias q
        in
        let q = run ~alias (after ~alias) q in
        (match
           List.filter
             (fun ((v : Ssa_value.t), _) ->
               match v.Ssa_value.ty with
               | Ssa_type.Vec _ -> true
               | Ssa_type.Effect | Ssa_type.Local | Ssa_type.Mask _
               | Ssa_type.Scalar _ ->
                   false)
             (Ssa_numerics.wide_values q)
         with
        | [] -> ()
        | wide ->
            invalid_arg
              (Fmt.str "Ssa_plan: a binary32 vector plan holds %a"
                 Ssa_numerics.pp_wide wide));
        {
          numerics = Ssa_numerics.Fp32_ordered;
          precision = P.F32;
          program = q;
          refusal = None;
          vectorized;
          sums = (if relaxed then sums else sums @ strict);
          blocked;
          contracted = Ssa_opt_contract.contracted q;
        })
    (vectorize_f32 ~alias ?contract ?bf16 ?in_place ~elements:[ Ssa_type.F32 ]
       ~target ~exact:true p)

(* The binary64 plan: every kernel under [Reference_f64], or one an fp32 policy
   leaves binary64, with the target's binary64 vectors when there is one. *)
let reference ~alias ~numerics ~refusal ?target (p : Ssa_program.t) =
  let scalar = run ~alias (before ?target ~alias ()) p in
  match target with
  | None ->
      {
        numerics;
        precision = P.F64;
        program = run ~alias (after ~alias) scalar;
        refusal;
        vectorized = [];
        sums = [];
        blocked = 0;
        contracted = 0;
      }
  | Some target ->
      let q, vectorized = Ssa_vectorize.program ~alias ~target scalar in
      let q =
        fst (Ssa_opt_unroll.pass ~unroll:target.Ssa_target.unroll ~alias q)
      in
      let q, blocked =
        Ssa_opt_rows.program ~tail:target.Ssa_target.row_tail
          ~rows:target.Ssa_target.row_block ~policy:alias q
      in
      {
        numerics;
        precision = P.F64;
        program = run ~alias (after ~alias) q;
        refusal;
        vectorized;
        sums = [];
        blocked;
        contracted = 0;
      }

(* The [Simd_fp32_*] plan: the exact binary32 form vectorized, every element
   admitted (a kernel that does not vectorize is planned binary64, so its
   reads stay binary64 decodes); binary32 only when a loop
   vectorizes or a sum is scheduled, else the binary64 plan. *)
let simd_fp32 ~alias ~numerics ~target (p : Ssa_program.t) =
  let scalar = run ~alias (before ~target ~alias ()) p in
  match Ssa_numerics.admit scalar with
  | Error r -> reference ~alias ~numerics ~refusal:(Some r) ~target p
  | Ok () ->
      let f32_target = Ssa_target.f32 target in
      let narrowed = Ssa_precision.to_f32 ~exact:true scalar in
      let q, vectorized =
        Ssa_vectorize.program ~alias ~target:f32_target narrowed
      in
      let q, sums, strict = scheduled_sums ~numerics ~target:f32_target q in
      if count_vector_loops vectorized > 0 || scheduled sums || scheduled strict
      then
        let q =
          fst
            (Ssa_opt_unroll.pass ~unroll:f32_target.Ssa_target.unroll ~alias q)
        in
        let q, blocked =
          Ssa_opt_rows.program ~tail:f32_target.Ssa_target.row_tail
            ~rows:f32_target.Ssa_target.row_block ~policy:alias q
        in
        let q = run ~alias (after ~alias) q in
        {
          numerics;
          precision = P.F32;
          program = q;
          refusal = None;
          vectorized;
          sums;
          blocked;
          contracted = Ssa_opt_contract.contracted q;
        }
      else reference ~alias ~numerics ~refusal:None ~target p

let resolve ?target ?(alias = Ssa_effects.Conservative) ?(contractions = false)
    ?(bf16_pairs = false) ?in_place ~numerics (p : Ssa_program.t) =
  (* the requirement a recognized product carries under this policy *)
  let contract =
    if not contractions then None
    else
      match numerics with
      | Ssa_numerics.Fp32_contracted | Ssa_numerics.Fp32_relaxed ->
          Some Contraction.Numerics.Fused_sequential
      | Ssa_numerics.Fp32_ordered -> Some Contraction.Numerics.Ordered
      | Ssa_numerics.Reference_f64 | Ssa_numerics.Simd_fp32_ordered
      | Ssa_numerics.Simd_fp32_relaxed ->
          None
  in
  let bf16 =
    if bf16_pairs && contract <> None then Some Contraction.Numerics.Paired
    else None
  in
  match (numerics, target) with
  | Ssa_numerics.Reference_f64, _ ->
      reference ~alias ~numerics ~refusal:None ?target p
  | (Ssa_numerics.Simd_fp32_ordered | Ssa_numerics.Simd_fp32_relaxed), None ->
      reference ~alias ~numerics ~refusal:None p
  | ( (Ssa_numerics.Simd_fp32_ordered | Ssa_numerics.Simd_fp32_relaxed),
      Some target ) ->
      simd_fp32 ~alias ~numerics ~target p
  | ( ( Ssa_numerics.Fp32_contracted | Ssa_numerics.Fp32_ordered
      | Ssa_numerics.Fp32_relaxed ),
      None ) -> (
      (* every kernel binary32, nothing vectorized; a contracted plan is the
         ordered one, its sums fused only when the Machine IR lowering forms
         their accumulations *)
      let scalar = run ~alias (before ~alias ()) p in
      match Ssa_numerics.admit scalar with
      | Error r -> reference ~alias ~numerics ~refusal:(Some r) p
      | Ok () ->
          {
            (fp32_scalar ?contract ?bf16 ?in_place ~alias ~vectorized:[] scalar) with
            numerics;
          })
  | ( ( Ssa_numerics.Fp32_contracted | Ssa_numerics.Fp32_ordered
      | Ssa_numerics.Fp32_relaxed ),
      Some target ) -> (
      match
        fp32_vector ~alias ?contract ?bf16 ?in_place
          ~ordered_sums:(numerics = Ssa_numerics.Fp32_ordered)
          ~relaxed:(numerics = Ssa_numerics.Fp32_relaxed)
          ~target p
      with
      | Ok t -> { t with numerics }
      | Error r -> reference ~alias ~numerics ~refusal:(Some r) p)

let admitted t =
  match (t.numerics, t.refusal) with
  | ( ( Ssa_numerics.Fp32_contracted | Ssa_numerics.Fp32_ordered
      | Ssa_numerics.Fp32_relaxed ),
      Some r ) ->
      Error r
  | ( ( Ssa_numerics.Fp32_contracted | Ssa_numerics.Fp32_ordered
      | Ssa_numerics.Fp32_relaxed | Ssa_numerics.Reference_f64
      | Ssa_numerics.Simd_fp32_ordered | Ssa_numerics.Simd_fp32_relaxed ),
      (Some _ | None) ) ->
      Ok t

let oracle t = Ssa_vec_expand.program t.program
