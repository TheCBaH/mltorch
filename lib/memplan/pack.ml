open Units

module Rect = struct
  type t = {
    buffer : Buffer_id.t;
    life : Order.Life.t;
    offset : Offset.t;
    size : Size.t;
  }

  let end_ r = Offset.add r.offset r.size

  let conflict a b =
    Order.Life.overlaps a.life b.life
    && Offset.compare a.offset (end_ b) < 0
    && Offset.compare b.offset (end_ a) < 0
end

module Item = struct
  type t = {
    buffer : Buffer_id.t;
    life : Order.Life.t;
    size : Size.t;
    limit : Offset.t option;
  }
end

let fits_below limit end_ =
  match limit with None -> true | Some l -> Offset.compare end_ l <= 0

let find_offset ~alignment placed (item : Item.t) =
  if Size.equal item.size Size.zero then
    if fits_below item.limit Offset.zero then Some Offset.zero else None
  else
    let conflicts =
      List.filter
        (fun (r : Rect.t) ->
          Order.Life.overlaps r.life item.life
          && Size.compare r.size Size.zero > 0)
        placed
      |> List.sort (fun (a : Rect.t) (b : Rect.t) ->
          Offset.compare a.offset b.offset)
    in
    (* Gaps as (bottom, top); [None] for the open space above everything. *)
    let cursor, gaps =
      List.fold_left
        (fun (cursor, gaps) (r : Rect.t) ->
          let gaps =
            if Offset.compare r.offset cursor > 0 then
              (cursor, Some r.offset) :: gaps
            else gaps
          in
          (Offset.max cursor (Rect.end_ r), gaps))
        (Offset.zero, []) conflicts
    in
    let gaps = List.rev ((cursor, None) :: gaps) in
    let candidate (bottom, top) =
      let start = Offset.align_up ~alignment bottom in
      let end_ = Offset.add start item.size in
      let inside =
        match top with None -> true | Some t -> Offset.compare end_ t <= 0
      in
      if inside && fits_below item.limit end_ then
        let room =
          Option.map
            (fun t -> Offset.to_size (Offset.sub t (Offset.to_size start)))
            top
        in
        Some (start, room)
      else None
    in
    let better (_, ra) (_, rb) =
      match (ra, rb) with
      | Some a, Some b -> Size.compare a b < 0
      | Some _, None -> true
      | None, (Some _ | None) -> false
    in
    List.fold_left
      (fun best gap ->
        match (candidate gap, best) with
        | None, _ -> best
        | Some c, None -> Some c
        | Some c, Some b -> if better c b then Some c else best)
      None gaps
    |> Option.map fst

let pack ~alignment placed items =
  let placed, rejected =
    List.fold_left
      (fun (placed, rejected) (item : Item.t) ->
        match find_offset ~alignment placed item with
        | Some offset ->
            ( {
                Rect.buffer = item.buffer;
                life = item.life;
                offset;
                size = item.size;
              }
              :: placed,
              rejected )
        | None -> (placed, item.buffer :: rejected))
      (placed, []) items
  in
  (placed, List.rev rejected)

let footprint rects =
  List.fold_left
    (fun acc r -> Size.max acc (Offset.to_size (Rect.end_ r)))
    Size.zero rects

let pack_slow ~alignment items =
  let items = List.map (fun (i : Item.t) -> { i with limit = None }) items in
  let length (i : Item.t) =
    Step.to_int i.life.last - Step.to_int i.life.first + 1
  in
  let area (i : Item.t) = Size.to_float i.size *. float_of_int (length i) in
  let by key (a : Item.t) (b : Item.t) =
    match key b a with 0 -> Buffer_id.compare a.buffer b.buffer | c -> c
  in
  let orders =
    [
      by (fun (a : Item.t) (b : Item.t) -> Size.compare a.size b.size);
      by (fun a b -> Int.compare (length a) (length b));
      by (fun a b -> Float.compare (area a) (area b));
    ]
  in
  List.fold_left
    (fun best order ->
      (* Unbounded: nothing is ever rejected. *)
      let rects, _ = pack ~alignment [] (List.sort order items) in
      match best with
      | Some b when Size.compare (footprint b) (footprint rects) <= 0 -> best
      | _ -> Some rects)
    None orders
  |> Option.value ~default:[]
