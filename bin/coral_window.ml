(* Usage: coral_window.exe --symbols NM [--function REGEX] [COMMITS]

   Per-call cycles and instruction counts of a Coral RTL run, from
   `coralview commits --format=jsonl` (COMMITS, or standard input) and the
   ELF's symbol table as printed by `nm -S` (NM). One row per call, in call
   order and indented by depth, then one row per function summed over its
   calls. `--function` keeps the rows of the functions whose name matches.

   Conventions:
   - Retirements are ordered by (retired cycle, lane). Each retirement is one
     instruction; several in one cycle each count, and share the cycle.
   - A call is a retired `jal`/`jalr` whose `rd` is `ra`. The callee's
     activation starts at that instruction's retirement cycle; the function
     is the one whose range holds the next retirement's PC (its address when
     no symbol covers it). The call instruction counts to the caller.
   - A return is a retired `jalr` with `rd = x0` and `rs1 = ra`. It ends the
     innermost activation at its retirement cycle and counts to the callee.
     Calls nest: a helper's return ends the helper, not its caller. A return
     with no activation open (the trace began inside a function) is ignored.
   - Inclusive cycles are end - start; exclusive cycles subtract the direct
     children's inclusive cycles. Instructions are counted the same two ways.
   - Repeated calls are separate rows. The per-function sums add the rows, so
     a recursive function's inclusive sum counts its inner calls twice.
   - An activation still open at the end of the trace ends at the last
     retirement and is marked `open`.
   Only 32-bit instruction words are decoded: the Coral cores have no
   compressed extension. *)

module Retirement = struct
  type t = { lane : int; pc : int; retired : int; word : int }

  let compare a b =
    match Int.compare a.retired b.retired with
    | 0 -> Int.compare a.lane b.lane
    | c -> c

  let rd t = (t.word lsr 7) land 0x1f
  let rs1 t = (t.word lsr 15) land 0x1f
  let opcode t = t.word land 0x7f
  let ra = 1
  let is_call t = (opcode t = 0x6f || opcode t = 0x67) && rd t = ra
  let is_return t = opcode t = 0x67 && rd t = 0 && rs1 t = ra
end

module Symbol = struct
  type t = { name : string; start : int; size : int }

  let contains t pc = pc >= t.start && pc < t.start + t.size
end

module Line_error = struct
  type t = { line : int; message : string }

  let pp ppf t = Fmt.pf ppf "line %d: %s" t.line t.message
end

type error = [ `Commits of Line_error.t | `Symbols of Line_error.t ]

let pp_error ppf : error -> unit = function
  | `Commits e -> Fmt.pf ppf "commits: %a" Line_error.pp e
  | `Symbols e -> Fmt.pf ppf "symbols: %a" Line_error.pp e

(* `nm -S`: "ADDR SIZE TYPE NAME". Code symbols with a size are functions;
   lines without a size (absolute or undefined symbols) are skipped. *)
let symbols_of_nm text : (Symbol.t list, [> error ]) Err.t =
  let parse (n, line) =
    match String.split_on_char ' ' (String.trim line) with
    | [ addr; size; kind; name ] -> (
        match
          ( int_of_string_opt ("0x" ^ addr),
            int_of_string_opt ("0x" ^ size),
            kind )
        with
        | Some start, Some size, ("T" | "t" | "W" | "w") when size > 0 ->
            Ok (Some { Symbol.name; start; size })
        | Some _, Some _, _ -> Ok None
        | _ ->
            Err.fail ~pos:__POS__
              (`Symbols
                 { Line_error.line = n; message = "not ADDR SIZE TYPE NAME" }))
    | [ "" ] | [ _; _; _ ] | [ _; _ ] -> Ok None
    | _ ->
        Err.fail ~pos:__POS__
          (`Symbols { Line_error.line = n; message = "not ADDR SIZE TYPE NAME" })
  in
  String.split_on_char '\n' text
  |> List.mapi (fun i l -> (i + 1, l))
  |> Err.List.filter_map parse

let instance =
  Jsont.Object.map ~kind:"instance" (fun pc word retired -> (pc, word, retired))
  |> Jsont.Object.mem "pc" Jsont.int
  |> Jsont.Object.mem "word" Jsont.int
  |> Jsont.Object.mem "retired" Jsont.int
  |> Jsont.Object.skip_unknown |> Jsont.Object.finish

let row =
  Jsont.Object.map ~kind:"row" (fun kind lane instance ->
      (kind, lane, instance))
  |> Jsont.Object.mem "type" Jsont.string
  |> Jsont.Object.opt_mem "lane" Jsont.int
  |> Jsont.Object.opt_mem "instance" instance
  |> Jsont.Object.skip_unknown |> Jsont.Object.finish

(* Only `commits.commit` rows are retirements; the header, diagnostics and
   summary are skipped. *)
let retirements_of_jsonl text : (Retirement.t list, [> error ]) Err.t =
  let parse (n, line) =
    if String.trim line = "" then Ok None
    else
      let fail message =
        Err.fail ~pos:__POS__ (`Commits { Line_error.line = n; message })
      in
      match Jsont_bytesrw.decode_string row line with
      | Error message -> fail message
      | Ok ("commits.commit", Some lane, Some (pc, word, retired)) ->
          Ok (Some { Retirement.lane; pc; retired; word })
      | Ok ("commits.commit", _, _) -> fail "commit without lane or instance"
      | Ok _ -> Ok None
  in
  String.split_on_char '\n' text
  |> List.mapi (fun i l -> (i + 1, l))
  |> Err.List.filter_map parse
  |> Result.map (List.stable_sort Retirement.compare)

module Call = struct
  type t = {
    child_cycles : int;
    child_instrs : int;
    depth : int;
    end_ : int;
    name : string;
    open_ : bool;
    own_instrs : int;
    seq : int;
    start : int;
  }

  let cycles t = t.end_ - t.start
  let instrs t = t.own_instrs + t.child_instrs
end

(* An activation being executed: a call without its end. *)
module Frame = struct
  type t = {
    child_cycles : int;
    child_instrs : int;
    name : string;
    own_instrs : int;
    seq : int;
    start : int;
  }

  let close ~depth ~open_ ~end_ (f : t) =
    {
      Call.child_cycles = f.child_cycles;
      child_instrs = f.child_instrs;
      depth;
      end_;
      name = f.name;
      open_;
      own_instrs = f.own_instrs;
      seq = f.seq;
      start = f.start;
    }
end

module State = struct
  type t = {
    calls : Call.t list;
    last : int;
    pending : int option;  (** a call retired at this cycle, callee unknown *)
    seq : int;
    stack : Frame.t list;
  }

  let empty = { calls = []; last = 0; pending = None; seq = 0; stack = [] }
end

let name_of symbols pc =
  match List.find_opt (fun s -> Symbol.contains s pc) symbols with
  | Some s -> s.Symbol.name
  | None -> Printf.sprintf "0x%x" pc

(* Ends the innermost activation and charges it to its parent. *)
let pop ~open_ ~end_ (st : State.t) =
  match st.stack with
  | [] -> st
  | f :: rest ->
      let call = Frame.close ~depth:(List.length rest) ~open_ ~end_ f in
      let stack =
        match rest with
        | [] -> []
        | p :: rest ->
            {
              p with
              Frame.child_cycles = p.Frame.child_cycles + Call.cycles call;
              child_instrs = p.child_instrs + Call.instrs call;
            }
            :: rest
      in
      { st with calls = call :: st.calls; stack }

let step symbols (st : State.t) (r : Retirement.t) =
  let st =
    match st.pending with
    | None -> st
    | Some start ->
        let frame =
          {
            Frame.child_cycles = 0;
            child_instrs = 0;
            name = name_of symbols r.pc;
            own_instrs = 0;
            seq = st.seq;
            start;
          }
        in
        { st with pending = None; seq = st.seq + 1; stack = frame :: st.stack }
  in
  let stack =
    match st.stack with
    | f :: rest -> { f with Frame.own_instrs = f.Frame.own_instrs + 1 } :: rest
    | [] -> []
  in
  let st = { st with stack; last = r.retired } in
  if Retirement.is_call r then { st with pending = Some r.retired }
  else if Retirement.is_return r then pop ~open_:false ~end_:r.retired st
  else st

let calls symbols retirements =
  let st = List.fold_left (step symbols) State.empty retirements in
  let rec drain (st : State.t) =
    match st.stack with
    | [] -> st.calls
    | _ -> drain (pop ~open_:true ~end_:st.last st)
  in
  drain st |> List.sort (fun a b -> Int.compare a.Call.seq b.Call.seq)

let print ~keep calls =
  let calls = List.filter (fun c -> keep c.Call.name) calls in
  (* indented from the shallowest row printed *)
  let base =
    List.fold_left (fun acc (c : Call.t) -> min acc c.depth) max_int calls
  in
  Fmt.pr "%5s  %-40s %10s %10s %9s %9s %8s %8s@." "call" "function" "start"
    "end" "cycles" "self" "instrs" "self";
  List.iteri
    (fun i (c : Call.t) ->
      Fmt.pr "%5d  %-40s %10d %10d %9d %9d %8d %8d%s@." (i + 1)
        (String.make (2 * (c.depth - base)) ' ' ^ c.name)
        c.start c.end_ (Call.cycles c)
        (Call.cycles c - c.child_cycles)
        (Call.instrs c) c.own_instrs
        (if c.open_ then "  open" else ""))
    calls;
  let names =
    List.fold_left
      (fun acc (c : Call.t) ->
        if List.mem c.name acc then acc else c.name :: acc)
      [] calls
    |> List.rev
  in
  Fmt.pr "%-42s %5s %10s %10s %9s %9s@." "function" "calls" "cycles" "self"
    "instrs" "self";
  List.iter
    (fun name ->
      let mine = List.filter (fun c -> c.Call.name = name) calls in
      let sum f = List.fold_left (fun acc c -> acc + f c) 0 mine in
      Fmt.pr "%-42s %5d %10d %10d %9d %9d@." name (List.length mine)
        (sum Call.cycles)
        (sum (fun c -> Call.cycles c - c.Call.child_cycles))
        (sum Call.instrs)
        (sum (fun c -> c.Call.own_instrs)))
    names

let read_file path = In_channel.with_open_bin path In_channel.input_all

let run ~symbols ~only commits =
  let open Err.Syntax in
  let* symbols = symbols_of_nm (read_file symbols) in
  let text =
    match commits with
    | None -> In_channel.input_all stdin
    | Some path -> read_file path
  in
  let+ retirements = retirements_of_jsonl text in
  let keep =
    match only with
    | None -> fun _ -> true
    | Some re ->
        let re = Re.Perl.compile_pat re in
        Re.execp re
  in
  print ~keep (calls symbols retirements)

let () =
  let open Cmdliner in
  let symbols =
    Arg.(
      required
      & opt (some file) None
      & info [ "symbols" ] ~docv:"NM" ~doc:"The ELF's `nm -S` output.")
  in
  let only =
    Arg.(
      value
      & opt (some string) None
      & info [ "function" ] ~docv:"REGEX"
          ~doc:"Print only the functions whose name matches $(docv).")
  in
  let commits =
    Arg.(
      value
      & pos 0 (some file) None
      & info [] ~docv:"COMMITS"
          ~doc:"coralview commits JSONL (standard input when absent).")
  in
  let main symbols only commits =
    match Err.payload (run ~symbols ~only commits) with
    | Ok () -> 0
    | Error e ->
        Fmt.epr "coral_window: %a@." pp_error e;
        1
  in
  let doc = "Per-call cycles and instructions of a Coral RTL run." in
  exit
    (Cmd.eval'
       (Cmd.v
          (Cmd.info "coral_window" ~doc)
          Term.(const main $ symbols $ only $ commits)))
