(* The approval table against the probe's committed goldens, without a
   simulator: each row's executor golden must name the row's configuration (or
   qemu's version and [-cpu]), and the approvals derived from its class lines
   must be the row's, form for form and class for class. *)

module A = Coral_bf16_approval

module Golden = struct
  type t = {
    executor : string;
    configuration : string option;
    version : string option;
    cpu : string option;
    declared : string list;
    results : (A.Form.t * (A.Probe_class.t * bool) list) list;
  }
end

let words line = List.filter (( <> ) "") (String.split_on_char ' ' line)

let rest_after prefix line =
  let n = String.length prefix in
  if String.length line > n && String.sub line 0 n = prefix then
    Some (String.sub line n (String.length line - n))
  else None

(* [class NAME BITWISE/ROWS ...] under [form NAME]. *)
let parse executor text =
  let lines = String.split_on_char '\n' text in
  let start =
    {
      Golden.executor;
      configuration = None;
      version = None;
      cpu = None;
      declared = [];
      results = [];
    }
  in
  let g, _ =
    List.fold_left
      (fun ((g : Golden.t), form) line ->
        match (rest_after "configuration " line, words line) with
        | Some c, _ -> ({ g with configuration = Some c }, form)
        | None, "declared:" :: names -> ({ g with declared = names }, form)
        | None, "form" :: [ name ] -> (g, A.Form.of_string name)
        | None, "control" :: _ -> (g, None)
        | None, "class" :: name :: counts :: _ -> (
            match
              ( form,
                A.Probe_class.of_string name,
                String.split_on_char '/' counts )
            with
            | Some f, Some c, [ ok; rows ] ->
                let pass = String.equal ok rows in
                let mine =
                  Option.value ~default:[] (List.assoc_opt f g.results)
                in
                ( {
                    g with
                    results =
                      (f, mine @ [ (c, pass) ]) :: List.remove_assoc f g.results;
                  },
                  form )
            | _ -> (g, form))
        | None, _ -> (
            match (rest_after "version " line, rest_after "cpu " line) with
            | Some v, _ -> ({ g with version = Some v }, form)
            | _, Some c -> ({ g with cpu = Some c }, form)
            | None, None -> (g, form)))
      (start, None) lines
  in
  g

let goldens =
  Sys.readdir "golden" |> Array.to_list |> List.sort compare
  |> List.filter_map (fun f ->
      Option.map
        (fun executor ->
          parse executor
            (In_channel.with_open_bin
               (Filename.concat "golden" f)
               In_channel.input_all))
        (Filename.chop_suffix_opt ~suffix:".txt" f))

let pp_approvals =
  Fmt.(
    list ~sep:nop (fun ppf (a : A.Approval.t) -> pf ppf " %a" A.Form.pp a.form))

let%expect_test "what each golden approves" =
  List.iter
    (fun (g : Golden.t) ->
      Fmt.pr "%s:%a@." g.executor pp_approvals
        (A.derive ~declared:g.declared g.results))
    goldens;
  [%expect
    {|
    mpact-m3: narrow_v widen_v_nan_canonical wmacc_vf wmacc_vv
    mpact-m4: narrow_v widen_v_nan_canonical wmacc_vf wmacc_vv
    qemu: flh narrow_v scalar_narrow widen_v_nan_canonical wmacc_vf wmacc_vv
    rvv-core-mini-highmem-axi-traced: flh narrow_v scalar_narrow widen_v_nan_canonical wmacc_vf wmacc_vv
    rvv-core-mini-highmem-axi: flh narrow_v scalar_narrow widen_v_nan_canonical wmacc_vf wmacc_vv
    vme-core-mini-axi-traced: flh narrow_v scalar_narrow widen_v_nan_canonical wmacc_vf wmacc_vv
    vme-core-mini-axi: flh narrow_v scalar_narrow widen_v_nan_canonical wmacc_vf wmacc_vv |}]

let same_classes a b =
  List.sort compare (List.map A.Probe_class.to_string a)
  = List.sort compare (List.map A.Probe_class.to_string b)

let%expect_test "every table row is its golden's approvals" =
  List.iter
    (fun (r : A.Row.t) ->
      match
        List.find_opt (fun (g : Golden.t) -> g.executor = r.executor) goldens
      with
      | None -> Fmt.pr "%s: no golden@." r.executor
      | Some g ->
          let names =
            match r.identity with
            | A.Identity.Coral { configuration_id; _ } ->
                g.configuration = Some configuration_id
            | A.Identity.Qemu { version; cpu; _ } ->
                g.version = Some version && g.cpu = Some cpu
          in
          let derived = A.derive ~declared:g.declared g.results in
          let agrees =
            List.length derived = List.length r.approvals
            && List.for_all2
                 (fun (a : A.Approval.t) (b : A.Approval.t) ->
                   a.form = b.form && same_classes a.classes b.classes)
                 derived r.approvals
          in
          Fmt.pr "%s: %s, %s@." r.executor
            (if names then "identity named by its golden"
             else "IDENTITY NOT THE GOLDEN'S")
            (if agrees then "approvals agree"
             else
               Fmt.str "TABLE%a GOLDEN%a" pp_approvals r.approvals pp_approvals
                 derived))
    A.table;
  [%expect
    {|
    mpact-m3: identity named by its golden, approvals agree
    mpact-m4: identity named by its golden, approvals agree
    rvv-core-mini-highmem-axi: identity named by its golden, approvals agree
    rvv-core-mini-highmem-axi: identity named by its golden, approvals agree
    rvv-core-mini-highmem-axi-traced: identity named by its golden, approvals agree
    rvv-core-mini-highmem-axi-traced: identity named by its golden, approvals agree
    vme-core-mini-axi: identity named by its golden, approvals agree
    vme-core-mini-axi: identity named by its golden, approvals agree
    vme-core-mini-axi-traced: identity named by its golden, approvals agree
    vme-core-mini-axi-traced: identity named by its golden, approvals agree
    qemu: identity named by its golden, approvals agree
    qemu: identity named by its golden, approvals agree |}]

let%expect_test "an identity not in the table has no forms" =
  let row = List.hd A.table in
  let other =
    match row.identity with
    | A.Identity.Coral c ->
        A.Identity.Coral { c with artifact_sha256 = String.make 64 '0' }
    | A.Identity.Qemu q -> A.Identity.Qemu { q with cpu = q.cpu ^ ",vlen=256" }
  in
  Fmt.pr "table row: %d forms; same name, another binary: %d@."
    (List.length (A.approvals row.identity))
    (List.length (A.approvals other));
  [%expect {| table row: 4 forms; same name, another binary: 0 |}]
