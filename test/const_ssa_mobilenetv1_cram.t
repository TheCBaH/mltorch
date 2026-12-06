Payload-free MobileNetV1-class conversion through Const-SSA.

The source is a committed `model.json`, not a `.pt2` archive: this invocation
has no parameter bytes to preload. Canonicalization must still fold the weight
relayouts and inference batch norms symbolically, then Native4D must carry the
same Const-SSA exports. `quick` verification is allowed to be inconclusive on
large activation clusters, but it must report no refutation.

The small profile admits the session by leaving out the operator expression
graphs its byte ceiling has no room for, and says so.

  $ ../bin/native_graph.exe visualize --model mobilenetv1_100_model.json --limits small --verify-symbolic quick --output session.json
  $ ./cram_probe.exe diagnostics session.json | grep over_limit
  over_limit | 56 of 57 operator expression graphs were not installed | pt2/root | truncated False
  $ rm session.json

A session over that ceiling with no expression graph installed is refused
without writing a partial file.

  $ ../bin/native_graph.exe visualize --model mobilenetv2_050_model.json --limits small --output session.json
  native_graph: the encoded document is over the ceiling
  [123]
  $ test ! -e session.json

The default profile admits it and checks the intended conversion and verdicts.

  $ ../bin/native_graph.exe visualize --model mobilenetv1_100_model.json --verify-symbolic quick --output session.json
  $ ./cram_probe.exe mobilenetv1 session.json
  native4d: available
  verification: available
  g/native/001 nodes=115 batch_norm=0 add=0 sqrt=0
  g/native4d/000 nodes=115 batch_norm=0 add=0 sqrt=0
  refuted: False
