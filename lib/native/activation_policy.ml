type t = Approximate | Reference

let all = [ Approximate; Reference ]
let name = function Approximate -> "approx" | Reference -> "reference"
let of_name s = List.find_opt (fun a -> String.equal (name a) s) all
