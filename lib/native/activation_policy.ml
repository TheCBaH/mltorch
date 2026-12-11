type t = Approximate | Coarse | Reference

let all = [ Approximate; Coarse; Reference ]

let name = function
  | Approximate -> "approx"
  | Coarse -> "coarse"
  | Reference -> "reference"

let of_name s = List.find_opt (fun a -> String.equal (name a) s) all
