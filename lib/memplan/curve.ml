type t = (Units.Size.t * float) array

let of_samples samples =
  let rec go best acc = function
    | [] -> Array.of_list (List.rev acc)
    | ((_, cost) as corner) :: rest ->
        if cost < best then go cost (corner :: acc) rest else go best acc rest
  in
  go infinity [] samples

let corners = Array.to_list
let is_empty c = Array.length c = 0

let cost_at c budget =
  Array.fold_left
    (fun acc (b, cost) ->
      if Units.Size.compare b budget <= 0 then cost else acc)
    infinity c

let best ~fits ~price c =
  Array.fold_left
    (fun acc ((b, cost) as corner) ->
      if not (fits b) then acc
      else
        let score = cost +. (price *. Units.Size.to_float b) in
        match acc with
        | Some (_, best) when best <= score -> acc
        | _ -> Some (corner, score))
    None c
  |> Option.map fst
