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

PC ranges between marker symbols (zero-size locals, as `nm -S` prints them
without a size). mlt_mark_0 covers kernel's 0x104..0x110, entered twice in one
call: from 256's retirement (12) to 264's (14), then from the helper's return
(20) to 268's (21). mlt_mark_1 covers the helper's 0x204..0x20c, once a call;
its first window holds the dual retirement of cycle 17.

  $ ../../bin/coral_window.exe --symbols symbols.nm --function '^kernel$' --pc-range mlt_mark_0 --pc-range mlt_mark_1 commits.jsonl
   call  function                                      start        end    cycles      self   instrs     self
      1  kernel                                           11         40        29        12       21       10
  function                                   calls     cycles       self    instrs      self
  kernel                                         1         29         12        21        10
  window  range                         start        end    cycles   instrs
       1  mlt_mark_0                       12         14         2        2
       2  mlt_mark_0                       20         21         1        1
       3  mlt_mark_1                       16         17         1        2
       4  mlt_mark_1                       25         27         2        2
  range                    call                              start windows    cycles   instrs        of   share
  mlt_mark_0               kernel                               11       2         3        3        29   10.3%
  mlt_mark_1               mlt_helper                           14       1         1        2         6   16.7%
  mlt_mark_1               mlt_helper                           23       1         2        2         7   28.6%

A trace cut inside a window: it ends at the last retirement, marked open.

  $ head -8 commits.jsonl | ../../bin/coral_window.exe --symbols symbols.nm --function '^$' --pc-range mlt_mark_1
   call  function                                      start        end    cycles      self   instrs     self
  function                                   calls     cycles       self    instrs      self
  window  range                         start        end    cycles   instrs
       1  mlt_mark_1                       16         17         1        1  open
  range                    call                              start windows    cycles   instrs        of   share
  mlt_mark_1               mlt_helper                           14       1         1        1         3   33.3%

A range without both markers is refused:

  $ ../../bin/coral_window.exe --symbols symbols.nm --pc-range mlt_mark_2 commits.jsonl
  coral_window: symbols: no mlt_mark_2_begin
  [1]
