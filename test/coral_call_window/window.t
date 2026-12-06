The fixture: _start calls kernel; kernel calls mlt_helper, resumes, calls it
again (by jal), then calls leaf (by jalr) and returns. Cycle 17 retires two
helper instructions. The parent ends at its own return (cycle 40), not at the
helper's; exclusive cycles subtract the three children (6 + 7 + 4).

  $ ../../bin/coral_window.exe --symbols symbols.nm commits.jsonl
   call  function                                      start        end    cycles      self   instrs     self
      1  kernel                                           11         40        29        12       21       10
      2    mlt_helper                                     14         20         6         6        4        4
      3    mlt_helper                                     23         30         7         7        4        4
      4    leaf                                           32         36         4         4        3        3
  function                                   calls     cycles       self    instrs      self
  kernel                                         1         29         12        21        10
  mlt_helper                                     2         13         13         8         8
  leaf                                           1          4          4         3         3

Standard input, and only the helper's rows:

  $ ../../bin/coral_window.exe --symbols symbols.nm --function '^mlt_' < commits.jsonl
   call  function                                      start        end    cycles      self   instrs     self
      1  mlt_helper                                       14         20         6         6        4        4
      2  mlt_helper                                       23         30         7         7        4        4
  function                                   calls     cycles       self    instrs      self
  mlt_helper                                     2         13         13         8         8

A trace cut inside the second helper call: both open activations end at the
last retirement and are marked.

  $ head -16 commits.jsonl | ../../bin/coral_window.exe --symbols symbols.nm
   call  function                                      start        end    cycles      self   instrs     self
      1  kernel                                           11         27        16         6       13        6  open
      2    mlt_helper                                     14         20         6         6        4        4
      3    mlt_helper                                     23         27         4         4        3        3  open
  function                                   calls     cycles       self    instrs      self
  kernel                                         1         16          6        13         6
  mlt_helper                                     2         10         10         7         7

Malformed input is reported with its line:

  $ echo '{"type":"commits.commit","lane":0}' | ../../bin/coral_window.exe --symbols symbols.nm
  coral_window: commits: line 1: commit without lane or instance
  [1]
