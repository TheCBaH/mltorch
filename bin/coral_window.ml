(* Usage: coral_window.exe --symbols NM [--function REGEX] [--pc-range NAME]...
   [COMMITS]

   Per-call cycles and instruction counts of a Coral RTL run, from
   `coralview commits --format=jsonl` (COMMITS, or standard input) and the
   ELF's symbol table as printed by `nm -S` (NM). One row per call, in call
   order and indented by depth, then one row per function summed over its
   calls. `--function` keeps the rows of the functions whose name matches.
   `--pc-range NAME` (repeatable) also times the code between the symbols
   `NAME_begin` and `NAME_end`, which need no size: one row per dynamic
   window, then the windows summed per call of the function holding
   `NAME_begin`, against that call's inclusive cycles.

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
   - A dynamic window of a range [begin, end) starts at a retirement whose PC
     is in it after one whose PC is not; its start is that previous
     retirement's cycle (as a call's is). It ends at the last retirement in
     the range before the next one outside it, so cycles with no retirement
     in between count inside, and a dual retirement is two instructions, as
     for a call. A window still open at the end of the trace ends at the last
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

(* A range whose end marker is not past its begin marker. *)
module Inverted = struct
  type t = { name : string; lo : int; hi : int }
end

type error =
  [ `Commits of Line_error.t
  | `Marker_missing of string
  | `Range_inverted of Inverted.t
  | `Symbols of Line_error.t ]

let pp_error ppf : error -> unit = function
  | `Commits e -> Fmt.pf ppf "commits: %a" Line_error.pp e
  | `Marker_missing name -> Fmt.pf ppf "symbols: no %s" name
  | `Range_inverted { Inverted.name; lo; hi } ->
      Fmt.pf ppf "symbols: range %s ends at 0x%x, not past its begin 0x%x" name
        hi lo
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

module Range = struct
  type t = { name : string; lo : int; hi : int }

  let contains t pc = pc >= t.lo && pc < t.hi
end

(* The address of the symbol [name] in `nm -S` text, sized or not. *)
let address_of_nm text name =
  String.split_on_char '\n' text
  |> List.find_map (fun line ->
      match String.split_on_char ' ' (String.trim line) with
      | ([ addr; _; _; n ] | [ addr; _; n ]) when String.equal n name ->
          int_of_string_opt ("0x" ^ addr)
      | _ -> None)
  |> Err.of_option (`Marker_missing name)

(* [NAME_begin] and [NAME_end] as a range. *)
let range_of_nm text name : (Range.t, [> error ]) Err.t =
  let open Err.Syntax in
  let* lo = address_of_nm text (name ^ "_begin") in
  let* hi = address_of_nm text (name ^ "_end") in
  if hi <= lo then
    Err.fail ~pos:__POS__ (`Range_inverted { Inverted.name; lo; hi })
  else Ok { Range.name; lo; hi }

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

module Window = struct
  type t = { end_ : int; instrs : int; open_ : bool; start : int }

  let cycles t = t.end_ - t.start
end

(* The dynamic windows of [range], in trace order. *)
let windows (range : Range.t) retirements =
  let close = function None -> [] | Some (w : Window.t) -> [ w ] in
  let step (prev, current, done_) (r : Retirement.t) =
    if Range.contains range r.pc then
      let w =
        match current with
        | Some (w : Window.t) ->
            { w with Window.end_ = r.retired; instrs = w.instrs + 1 }
        | None ->
            let start =
              match prev with
              | Some (p : Retirement.t) -> p.retired
              | None -> r.retired
            in
            { Window.start; end_ = r.retired; instrs = 1; open_ = false }
      in
      (Some r, Some w, done_)
    else (Some r, None, close current @ done_)
  in
  let _, current, done_ = List.fold_left step (None, None, []) retirements in
  List.rev
    (List.map
       (fun (w : Window.t) -> { w with Window.open_ = true })
       (close current)
    @ done_)

(* The windows of [range], each with the innermost call of the function
   holding the range's start that spans it. *)
let window_rows symbols calls (range : Range.t) retirements =
  let holder = name_of symbols range.lo in
  List.map
    (fun (w : Window.t) ->
      let call =
        List.fold_left
          (fun acc (c : Call.t) ->
            if
              String.equal c.name holder && c.start <= w.start
              && w.end_ <= c.end_
            then
              match acc with
              | Some (a : Call.t) when a.depth >= c.depth -> acc
              | _ -> Some c
            else acc)
          None calls
      in
      (w, call))
    (windows range retirements)

let print_ranges symbols calls retirements ranges =
  Fmt.pr "%6s  %-24s %10s %10s %9s %8s@." "window" "range" "start" "end"
    "cycles" "instrs";
  let rows =
    List.map (fun r -> (r, window_rows symbols calls r retirements)) ranges
  in
  let _ =
    List.fold_left
      (fun n ((r : Range.t), ws) ->
        List.fold_left
          (fun n ((w : Window.t), _) ->
            Fmt.pr "%6d  %-24s %10d %10d %9d %8d%s@." n r.name w.start w.end_
              (Window.cycles w) w.instrs
              (if w.open_ then "  open" else "");
            n + 1)
          n ws)
      1 rows
  in
  Fmt.pr "%-24s %-28s %10s %7s %9s %8s %9s %7s@." "range" "call" "start"
    "windows" "cycles" "instrs" "of" "share";
  List.iter
    (fun ((r : Range.t), ws) ->
      let row name start mine of_ =
        let sum f = List.fold_left (fun acc (w, _) -> acc + f w) 0 mine in
        let cycles = sum Window.cycles in
        Fmt.pr "%-24s %-28s %10s %7d %9d %8d %9s %7s@." r.name name start
          (List.length mine) cycles
          (sum (fun (w : Window.t) -> w.instrs))
          (match of_ with Some n -> string_of_int n | None -> "-")
          (match of_ with
          | Some n when n > 0 ->
              Fmt.str "%.1f%%" (100. *. float_of_int cycles /. float_of_int n)
          | _ -> "-")
      in
      (* one row per spanning call, in call order, then the windows no call
         spans *)
      List.iter
        (fun (c : Call.t) ->
          match
            List.filter
              (fun (_, d) ->
                match d with
                | Some (d : Call.t) -> d.seq = c.seq
                | None -> false)
              ws
          with
          | [] -> ()
          | mine ->
              row c.name (string_of_int c.start) mine (Some (Call.cycles c)))
        calls;
      match List.filter (fun (_, c) -> Option.is_none c) ws with
      | [] -> ()
      | outside -> row "-" "-" outside None)
    rows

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

let run ~symbols ~only ~ranges commits =
  let open Err.Syntax in
  let nm = read_file symbols in
  let* symbols = symbols_of_nm nm in
  let* ranges = Err.List.map (range_of_nm nm) ranges in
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
  let calls = calls symbols retirements in
  print ~keep calls;
  if ranges <> [] then print_ranges symbols calls retirements ranges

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
  let ranges =
    Arg.(
      value & opt_all string []
      & info [ "pc-range" ] ~docv:"NAME"
          ~doc:
            "Also time the code from the symbol $(docv)_begin to $(docv)_end \
             (repeatable).")
  in
  let commits =
    Arg.(
      value
      & pos 0 (some file) None
      & info [] ~docv:"COMMITS"
          ~doc:"coralview commits JSONL (standard input when absent).")
  in
  let main symbols only ranges commits =
    match Err.payload (run ~symbols ~only ~ranges commits) with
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
          Term.(const main $ symbols $ only $ ranges $ commits)))
