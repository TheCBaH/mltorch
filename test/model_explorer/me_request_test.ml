(* [Me_request]: the worker request (the `.ai/` model explorer design).

   Four properties, none of them visible in a round trip that happens to
   succeed:

   - request identity is a GRAMMAR, so the strings the builder can issue and the
     strings the worker accepts are the same set — a length ceiling admits
     sequences no producer bounded by 2^32 can emit;
   - the sequence comparison never passes through [int], which wraps under node;
   - a stage list is NORMALISED, so two spellings of one request are one value;
   - the constructors REVALIDATE under the request's own profile, so a component
     valid alone can be invalid in the request that carries it. *)

module MR = Me_request
module L = Me_limits.Limits

let limits = L.untrusted

let wire =
  Err.or_raise ~pp_error:Me_limits.pp_error
    (Me_limits.Wire_limits.of_limits ~ceiling:L.untrusted L.untrusted)

let wire_small =
  Err.or_raise ~pp_error:Me_limits.pp_error
    (Me_limits.Wire_limits.of_limits ~ceiling:L.untrusted L.small)

let uuid = "0f8fad5b-d9cb-469f-a165-70867728950e"

let pp_id ppf r =
  Core.Pretty.err_result
    ~ok:(fun ppf i -> Fmt.pf ppf "ok epoch=%s" (MR.Request_id.epoch i))
    ~error:MR.Request.pp_error ppf r

(* --- request identity --- *)

let%expect_test "the grammar, exactly" =
  List.iter
    (fun s -> Format.printf "%-52s %a@." s pp_id (MR.Request_id.of_string s))
    [
      uuid ^ "-0";
      uuid ^ "-1";
      uuid ^ "-4294967295";
      (* one past the ceiling: ten digits, so a length rule admits it *)
      uuid ^ "-4294967296";
      (* the value a length-only rule was silently accepting *)
      uuid ^ "-9999999999";
      (* eleven digits *)
      uuid ^ "-42949672950";
      (* a leading zero is a second spelling of one sequence *)
      uuid ^ "-01";
      (* uppercase is a second spelling of one epoch *)
      String.uppercase_ascii uuid ^ "-1";
      (* no sequence at all *)
      uuid;
      uuid ^ "-";
      (* a UUID whose hyphens are misplaced *)
      "0f8fad5bd9cb-469f-a165-70867728950e0-1";
    ];
  [%expect
    {|
    0f8fad5b-d9cb-469f-a165-70867728950e-0               ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e
    0f8fad5b-d9cb-469f-a165-70867728950e-1               ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e
    0f8fad5b-d9cb-469f-a165-70867728950e-4294967295      ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e
    0f8fad5b-d9cb-469f-a165-70867728950e-4294967296      malformed request id
    0f8fad5b-d9cb-469f-a165-70867728950e-9999999999      malformed request id
    0f8fad5b-d9cb-469f-a165-70867728950e-42949672950     malformed request id
    0f8fad5b-d9cb-469f-a165-70867728950e-01              malformed request id
    0F8FAD5B-D9CB-469F-A165-70867728950E-1               malformed request id
    0f8fad5b-d9cb-469f-a165-70867728950e                 malformed request id
    0f8fad5b-d9cb-469f-a165-70867728950e-                malformed request id
    0f8fad5bd9cb-469f-a165-70867728950e0-1               malformed request id |}]

let%expect_test "the widest accepted id is within Hard's byte constant" =
  (* [Hard.max_request_id_bytes] is a CONSEQUENCE of the grammar, not a second
     rule. If they ever disagree, the byte constant is the one that is wrong. *)
  let widest = uuid ^ "-4294967295" in
  Printf.printf "widest=%d hard=%d epoch=%d/%d\n" (String.length widest)
    Me_limits.Hard.max_request_id_bytes (String.length uuid)
    Me_limits.Hard.max_epoch_bytes;
  [%expect {| widest=47 hard=47 epoch=36/36 |}]

(* --- options --- *)

module C = Me_session.Capability

let opts ?(stages = [ C.Canonical ]) ?(fold = false) () =
  MR.Options.create ~stages ~fold ~verify_symbolic:None
    ~namespace:MR.Options.Structural ()

let pp_opts ppf r =
  Core.Pretty.err_result
    ~ok:(fun ppf (o : MR.Options.t) ->
      Fmt.pf ppf "[%s]"
        (String.concat " " (List.map C.stage_name o.MR.Options.stages)))
    ~error:MR.Request.pp_error ppf r

let%expect_test "two spellings of one request are one value" =
  (* Normalised against [all_stages], which removes duplicates and imposes the
     constructor order in one pass -- so the list is bounded by that type's
     cardinality by construction, with no separate ceiling. *)
  List.iter
    (fun stages -> Format.printf "%a@." pp_opts (opts ~stages ()))
    [
      [ C.Canonical; C.Source ];
      [ C.Source; C.Canonical ];
      [ C.Canonical; C.Canonical; C.Source; C.Canonical ];
      [];
    ];
  [%expect
    {|
    [source canonical]
    [source canonical]
    [source canonical]
    a request must ask for at least one stage |}]

(* --- the source --- *)

let digest = String.make 64 'a'

let src ?(origin = MR.Source.Origin.Local) ?(name = "resnet18") ?(bytes = 1024L)
    ?(limits = limits) () =
  MR.Source.create ~limits ~origin ~name ~bytes ~format:`Model_json

let pp_src ppf r =
  Core.Pretty.err_result
    ~ok:(fun ppf (s : MR.Source.t) ->
      Fmt.pf ppf "ok digest=%a"
        (Core.Pretty.option_or ~none:"none" Fmt.string)
        (MR.Source.verified_sha256 s))
    ~error:MR.Request.pp_error ppf r

let%expect_test "a digest is only constructible where it is meaningful" =
  (* The digest lives INSIDE [Catalog], so a local source claiming a verified
     digest -- a false verification claim entering the deterministic session --
     is not a value anyone can build. *)
  Format.printf "local   %a@." pp_src (src ());
  Format.printf "catalog %a@." pp_src
    (src
       ~origin:
         (MR.Source.Origin.Catalog
            {
              MR.Source.Origin.Catalog.url = "https://example.test/m.pt2";
              ref_ = "v1";
              verified_sha256 = digest;
            })
       ());
  [%expect
    {|
    local   ok digest=none
    catalog ok digest=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa |}]

let%expect_test "every rejection row" =
  let catalog ?(url = "u") ?(ref_ = "r") ?(sha = digest) () =
    MR.Source.Origin.Catalog
      { MR.Source.Origin.Catalog.url; ref_; verified_sha256 = sha }
  in
  let long n = String.make n 'x' in
  List.iter
    (fun (label, r) -> Format.printf "%-14s %a@." label pp_src r)
    [
      ("negative", src ~bytes:(-1L) ());
      ("name", src ~name:(long (limits.L.max_label_bytes + 1)) ());
      ( "url",
        src ~origin:(catalog ~url:(long (limits.L.max_url_bytes + 1)) ()) () );
      ( "ref",
        src ~origin:(catalog ~ref_:(long (limits.L.max_url_bytes + 1)) ()) () );
      ("short digest", src ~origin:(catalog ~sha:"abc" ()) ());
      ("upper digest", src ~origin:(catalog ~sha:(String.make 64 'A') ()) ());
    ];
  [%expect
    {|
    negative       source byte count is negative
    name           source name is too long
    url            source url is too long
    ref            source ref is too long
    short digest   source digest is not 64 lowercase hex bytes
    upper digest   source digest is not 64 lowercase hex bytes |}]

(* --- the request itself --- *)

let id =
  Err.or_raise ~pp_error:MR.Request.pp_error
    (MR.Request_id.of_string (uuid ^ "-7"))

let options = Err.or_raise ~pp_error:MR.Request.pp_error (opts ())

let pp_req ppf r =
  Core.Pretty.err_result
    ~ok:(fun ppf (t : MR.Request.t) ->
      Fmt.pf ppf "ok epoch=%s key=%a" (MR.Request.epoch t)
        (Core.Pretty.option_or ~none:"none" (fun ppf k ->
             Fmt.string ppf (MR.Detail_key.id k)))
        (MR.Request.key t))
    ~error:MR.Request.pp_error ppf r

let%expect_test "a session request, and a detail request" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  Format.printf "session %a@." pp_req
    (MR.Request.build_session ~id ~source ~options ~limits:wire);
  let key =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Detail_key.create ~limits ~parent_graph:"g/native/001"
         ~value:(Graph_ir.Tensor_id.of_int 12))
  in
  Format.printf "detail  %a@." pp_req
    (MR.Request.build_detail ~id ~source ~options ~limits:wire ~key);
  Printf.printf "parent node %s\n" (MR.Detail_key.parent_node key);
  let operator =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Detail_key.create_operator ~limits ~parent_graph:"g/native/001"
         ~node:(Graph_ir.Node_id.of_int 17))
  in
  Printf.printf "operator %s %s\n"
    (MR.Detail_key.id operator)
    (MR.Detail_key.session_node operator);
  [%expect
    {|
    session ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e key=none
    detail  ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e key=expr/g/native/001/t12/t12
    parent node t12
    operator expr/g/native/001/n17 n17 |}]

let%expect_test "a component valid ALONE can be invalid in its request" =
  (* This is what revalidation buys, and it is the row a "were the components
     built under this profile" check could not express: a [Source.t] keeps no
     witness of the profile it was checked against, so only re-running the
     checks under the REQUEST's profile can answer. *)
  let name = String.make (L.small.L.max_label_bytes + 1) 'x' in
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ~name ()) in
  Format.printf "under untrusted %a@." pp_req
    (MR.Request.build_session ~id ~source ~options ~limits:wire);
  Format.printf "under small     %a@." pp_req
    (MR.Request.build_session ~id ~source ~options ~limits:wire_small);
  [%expect
    {|
    under untrusted ok epoch=0f8fad5b-d9cb-469f-a165-70867728950e key=none
    under small     source name is too long |}]

let%expect_test "and so can a detail key" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let parent_graph = String.make (L.small.L.max_id_bytes + 1) 'g' in
  let key =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Detail_key.create ~limits ~parent_graph
         ~value:(Graph_ir.Tensor_id.of_int 0))
  in
  Format.printf "under small %a@." pp_req
    (MR.Request.build_detail ~id ~source ~options ~limits:wire_small ~key);
  [%expect {| under small detail key parent graph is too long |}]

let%expect_test "the derived id is checked, not only its input" =
  (* A [parent_graph] inside the ceiling can still produce a rendered id past
     it, because the id is longer than the component it is built from. *)
  let parent_graph = String.make limits.L.max_id_bytes 'g' in
  Format.printf "%a@."
    (Core.Pretty.err_result ~ok:(Fmt.any "ok") ~error:MR.Request.pp_error)
    (MR.Detail_key.create ~limits ~parent_graph
       ~value:(Graph_ir.Tensor_id.of_int 0));
  [%expect {| derived detail id is too long |}]

(* --- the wire --- *)

let decode = Jsont_bytesrw.decode_string MR.Request.jsont
let encode = Jsont_bytesrw.encode_string MR.Request.jsont

(* Jsont appends the whole location context to an error. The first line is the
   message the check produced; the rest is where in the document it was, which
   a golden would re-promote on every unrelated fixture edit. *)
let first_line s =
  match String.index_opt s '\n' with None -> s | Some i -> String.sub s 0 i

let pp_wire ppf r =
  Core.Pretty.result ~ok:Fmt.string
    ~error:(fun ppf e -> Fmt.pf ppf "REJECTED %s" (first_line e))
    ppf r

let%expect_test "what a session request looks like on the wire" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let req =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Request.build_session ~id ~source ~options ~limits:wire)
  in
  Format.printf "%a@." pp_wire (encode req);
  [%expect
    {| {"id":"0f8fad5b-d9cb-469f-a165-70867728950e-7","limits":{},"options":{"fold":false,"namespace":"structural","stages":["canonical"]},"source":{"name":"resnet18","bytes":"1024","format":"model_json"}} |}]

(* Encode, decode, encode: equal bytes says the decoder lands in the encoder's
   own domain, which is what finishing through [build_session] buys. *)
let round_trip req =
  Result.bind (encode req) (fun text ->
      Result.bind (decode text) (fun back ->
          Result.map (fun again -> String.equal text again) (encode back)))

let%expect_test "the decoder lands in the encoder's domain" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let key =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Detail_key.create ~limits ~parent_graph:"g/native/001"
         ~value:(Graph_ir.Tensor_id.of_int 12))
  in
  List.iter
    (fun (label, req) ->
      Format.printf "%-8s %a@." label
        (Core.Pretty.result ~ok:Fmt.bool ~error:Fmt.string)
        (round_trip (Err.or_raise ~pp_error:MR.Request.pp_error req)))
    [
      ("session", MR.Request.build_session ~id ~source ~options ~limits:wire);
      ("detail", MR.Request.build_detail ~id ~source ~options ~limits:wire ~key);
      ( "lowering",
        MR.Request.build_lowering ~id ~source ~options ~limits:wire
          ~lowering:
            (Lowering_key.make
               (Graph_ir.Node_id.of_int 5)
               (Result.get_ok (Lowering_key.of_name "loop:raw"))) );
      ( "summary",
        MR.Request.build_lowering_summary ~id ~source ~options ~limits:wire
          ~summary:
            {
              MR.Summary_wire.dialect = Lowering_key.Dialect.Native4d;
              metric = Lowering_key.Metric.Scalar_loops;
            } );
    ];
  [%expect
    {|
    session  true
    detail   true
    lowering true
    summary  true |}]

(* No Astring here, and none is wanted for one substring check. *)
let contains ~affix s =
  let n = String.length affix and m = String.length s in
  let rec go i =
    i + n <= m && (String.equal (String.sub s i n) affix || go (i + 1))
  in
  go 0

(* Every effort the browser can request, through the codec rather than only
   through [Options.create]: the page now varies this field, and a verdict that
   encoded but did not decode would surface as a worker protocol failure with
   nothing naming the field. The optional member is ABSENT for [None], which is
   what makes "off" and "off by omission" the same request. *)
let%expect_test "every verification effort survives the wire" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  List.iter
    (fun effort ->
      let options =
        Err.or_raise ~pp_error:MR.Request.pp_error
          (MR.Options.create ~stages:[ C.Canonical ] ~fold:false
             ~verify_symbolic:effort ~namespace:MR.Options.Structural ())
      in
      let req =
        Err.or_raise ~pp_error:MR.Request.pp_error
          (MR.Request.build_session ~id ~source ~options ~limits:wire)
      in
      Format.printf "%-9s %a %a@."
        (match effort with
        | None -> "off"
        | Some e -> Map_verify.Effort.to_string e)
        (Core.Pretty.result ~ok:Fmt.bool ~error:Fmt.string)
        (round_trip req)
        (Core.Pretty.result ~ok:Fmt.bool ~error:Fmt.string)
        (Result.map
           (fun text -> contains ~affix:"verifySymbolic" text)
           (encode req)))
    (None :: List.map Option.some Map_verify.Effort.all);
  [%expect
    {|
    off       true false
    quick     true true
    standard  true true
    thorough  true true |}]

let%expect_test "the staged decoder rejects in its own order" =
  (* [Source.create ~limits] needs the DECODED limits, so the members cannot be
     validated independently. Each row below is refused by the step that owns
     it, and the profile row is refused before the source it would govern. *)
  let body ?(id = uuid ^ "-7") ?(limits = "{}")
      ?(source = {|{"name":"m","bytes":"1","format":"model_json"}|}) () =
    Printf.sprintf
      {|{"id":"%s","limits":%s,"options":{"stages":["canonical"],"fold":false,"namespace":"structural"},"source":%s}|}
      id limits source
  in
  List.iter
    (fun (label, text) ->
      Format.printf "%-32s %a@." label pp_wire
        (Result.map (fun _ -> "accepted") (decode text)))
    [
      ("ok", body ());
      ("bad id", body ~id:(uuid ^ "-9999999999") ());
      ("bad profile", body ~limits:{|{"max_views":"999999"}|} ());
      ( "bad source",
        body ~source:{|{"name":"m","bytes":"-1","format":"model_json"}|} () );
      ( "source under a tightened profile",
        body ~limits:{|{"max_label_bytes":"4"}|}
          ~source:
            {|{"name":"far too long a name","bytes":"1","format":"model_json"}|}
          () );
    ];
  [%expect
    {|
    ok                               accepted
    bad id                           REJECTED malformed request id
    bad profile                      REJECTED invalid limit max_views = 999999
    bad source                       REJECTED source byte count is negative
    source under a tightened profile REJECTED source name is too long |}]

(* A summary request names a dialect and a metric, each in its closed type's
   spelling; an unknown name is a decode failure, and a request naming a summary
   together with a lowering key is refused. *)
let%expect_test "a summary request on the wire, and its malformed forms" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let req =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Request.build_lowering_summary ~id ~source ~options ~limits:wire
         ~summary:
           {
             MR.Summary_wire.dialect = Lowering_key.Dialect.Native;
             metric = Lowering_key.Metric.Vector_loops;
           })
  in
  let text = Result.get_ok (encode req) in
  Format.printf "%a@." pp_wire (Ok text);
  let swap a b =
    let i =
      let rec find i =
        if String.equal (String.sub text i (String.length a)) a then i
        else find (i + 1)
      in
      find 0
    in
    String.sub text 0 i ^ b
    ^ String.sub text
        (i + String.length a)
        (String.length text - i - String.length a)
  in
  List.iter
    (fun t ->
      Format.printf "%a@." pp_wire (Result.map (fun _ -> "ok") (decode t)))
    [
      text;
      swap {|"metric":"vector_loops"|} {|"metric":"coral_cycles"|};
      swap {|"metric":"vector_loops"|} {|"metric":"vector_loop"|};
      swap {|"dialect":"native"|} {|"dialect":"cuda"|};
      swap {|"summary":|}
        {|"lowering":{"dialect":"native","node":0,"variant":"js"},"summary":|};
    ];
  [%expect
    {|
    {"id":"0f8fad5b-d9cb-469f-a165-70867728950e-7","limits":{},"options":{"fold":false,"namespace":"structural","stages":["canonical"]},"source":{"name":"resnet18","bytes":"1024","format":"model_json"},"summary":{"dialect":"native","metric":"vector_loops"}}
    ok
    ok
    REJECTED Unexpected loweringMetric enum string value: vector_loop.
    REJECTED Unexpected loweringDialect enum string value: cuda. Must be native or
    REJECTED a request names one of a detail key, a lowering key, a node-info key and a summary key |}]

(* A node-info request names a stage node by the session's own ids. Its ids are
   bounded under the request's own profile, and it names one key, never two. *)
let%expect_test "a node-info request on the wire, and its malformed forms" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let req =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Request.build_node_info ~id ~source ~options ~limits:wire
         ~node_info:{ MR.Node_info_key.graph = "g/native/001"; node = "n3" })
  in
  let text = Result.get_ok (encode req) in
  Format.printf "%a@." pp_wire (Ok text);
  let swap a b =
    let rec find i =
      if String.equal (String.sub text i (String.length a)) a then i
      else find (i + 1)
    in
    let i = find 0 in
    String.sub text 0 i ^ b
    ^ String.sub text
        (i + String.length a)
        (String.length text - i - String.length a)
  in
  List.iter
    (fun t ->
      Format.printf "%a@." pp_wire (Result.map (fun _ -> "ok") (decode t)))
    [
      text;
      swap {|"node":"n3"|}
        (Printf.sprintf {|"node":"%s"|} (String.make 2000 'n'));
      swap {|"nodeInfo":|}
        {|"summary":{"dialect":"native","metric":"vector_loops"},"nodeInfo":|};
    ];
  [%expect
    {|
    {"id":"0f8fad5b-d9cb-469f-a165-70867728950e-7","limits":{},"nodeInfo":{"graph":"g/native/001","node":"n3"},"options":{"fold":false,"namespace":"structural","stages":["canonical"]},"source":{"name":"resnet18","bytes":"1024","format":"model_json"}}
    ok
    REJECTED node-info key is too long
    REJECTED a request names one of a detail key, a lowering key, a node-info key and a summary key |}]

(* A lowering request names its key as three members, the variant in
   [Lowering_key]'s one spelling. Everything malformed is a decode failure at
   the codec, and a node the model lacks is not one: that is the lowering's
   answer, not the grammar's. *)
let%expect_test "a lowering request on the wire, and its malformed forms" =
  let source = Err.or_raise ~pp_error:MR.Request.pp_error (src ()) in
  let lowering =
    Lowering_key.make
      (Graph_ir.Node_id.of_int 5)
      (Result.get_ok (Lowering_key.of_name "js:ssa/exact"))
  in
  let req =
    Err.or_raise ~pp_error:MR.Request.pp_error
      (MR.Request.build_lowering ~id ~source ~options ~limits:wire ~lowering)
  in
  let text = Result.get_ok (encode req) in
  Format.printf "%a@." pp_wire (Ok text);
  let with_lowering l =
    (* swap the lowering member for [l], keeping every other member *)
    let marker = {|"lowering":|} in
    let i =
      let rec find i =
        if String.equal (String.sub text i (String.length marker)) marker then i
        else find (i + 1)
      in
      find 0
    in
    let j = String.index_from text i '}' in
    String.sub text 0 i ^ marker ^ l
    ^ String.sub text (j + 1) (String.length text - j - 1)
  in
  List.iter
    (fun l ->
      Format.printf "%a@." pp_wire
        (Result.map (fun _ -> "ok") (decode (with_lowering l))))
    [
      {|{"dialect":"native","node":5,"variant":"js:ssa/exact"}|};
      {|{"dialect":"native4d","node":0,"variant":"asm:riscv32"}|};
      {|{"dialect":"cuda","node":5,"variant":"js"}|};
      {|{"dialect":"native","node":5,"variant":"js:fast"}|};
      {|{"dialect":"native","node":5,"variant":"fortran"}|};
    ];
  [%expect
    {|
    {"id":"0f8fad5b-d9cb-469f-a165-70867728950e-7","limits":{},"lowering":{"dialect":"native","node":5,"variant":"js:ssa/exact"},"options":{"fold":false,"namespace":"structural","stages":["canonical"]},"source":{"name":"resnet18","bytes":"1024","format":"model_json"}}
    ok
    ok
    REJECTED unknown lowering dialect "cuda"
    REJECTED js: unknown segment "fast"
    REJECTED unknown family "fortran" |}]
