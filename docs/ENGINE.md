# How Luminex works

This page explains how the engine evaluates a position, searches and spends its
time. It also lists the options, commands, build settings and source files. To
download and play, start with the [README](../README.md).

- [Evaluation](#evaluation)
- [Search](#search)
- [Time management](#time-management)
- [Networks](#networks)
- [UCI options](#uci-options)
- [Commands](#commands)
- [Printed scores](#printed-scores)
- [Build](#build)
- [Testing](#testing)
- [Source layout](#source-layout)
- [Credits](#credits)

## Evaluation

A neural network (NNUE) scores each position. The current one is gen1024w, and
[NNUE.md](NNUE.md#v8-gen1024w) specifies it in full.

### What the network reads

Each side has 1,024 numbers, called lanes, that describe the board as that side
sees it. Five kinds of features fill them:

| Features | Rows | What one row stands for |
|---|---|---|
| Piece squares | 3 x 24,576 | A piece on a square, for one of 32 king squares |
| Relations | 55,960 | A piece that attacks another, or two pawns in contact |
| Pawn shapes | 39,117 | Every pawn on three neighbouring files, exactly as they stand |
| Balance | 16,279 | The pieces both sides have left and how their pawns are spread |
| Passed pawns | 10,368 | A passed pawn near the end of its way, with what decides whether it queens |

The piece squares (HalfKAv2_hm, mirrored horizontally) have three tables: one
for 26 men or more, one for 13 to 25 and one for 12 or fewer. The other four
kinds add to 256 of the 1,024 lanes. Shapes and balances that training met
often have a row of their own, and the rest share coarser ones.

### From lanes to a score

The lanes of both sides go through SCReLU and then through one of eight small
int8 networks, chosen by the number of men. Each has layers of 2,048, 8, 32
and 1.

### How it stays fast

- A move only records what it changes. The lanes catch up when a position is
  evaluated, since many nodes end at the hash table before that.
- A king move, or a capture that leads to another of the three tables, rebuilds
  the lanes from a cache.
- A thread keeps the shapes and balances it has looked up, since a search meets
  the same pawns again and again. Passed pawns are looked at only when a
  position is evaluated.
- The kernels are written once and compiled for AVX-512 VNNI, AVX-512,
  AVX-VNNI, AVX2, SSE and NEON. Every level gives the same evaluation.

### Endings scored by rules

In some endings the material settles the result and the network's score is
nearly flat, which shows the search no way forward. Rules score these instead:
a bare king on one side, and a queen against a single rook, bishop or knight.

### Without a network

With `UseNNUE` off, or when no network is found, the hand-crafted evaluation
plays. It scores material, piece squares, mobility, pawn structure, passed
pawns, king safety and known endgames.

## Search

The search is a principal variation search with iterative deepening, aspiration
windows and a hash table. This section follows a node from its entry to its
last move. It gives no margins, because tuning moves them. They are in
[`src/params.h`](../src/params.h) and beside each rule in
[`src/search.cpp`](../src/search.cpp).

### Ending a node early

A node can end before it searches a move. These rules are tried in this order:

| Rule | The node ends when |
|---|---|
| Mate distance | A mate already found is shorter than any from here |
| Hash table | It holds a deep enough bound |
| Endgame tables | They know the result, right after a capture or a pawn move |
| Reverse futility | The static eval beats beta by a margin that grows with the depth |
| Razoring | Near the leaves the eval is far below alpha, and a quiescence search agrees |
| Null move | At an expected cut node passing still beats beta, and the side to move has a piece besides pawns |
| ProbCut | A capture beats beta by a margin in a shallower search |
| Small ProbCut | The hash table holds a bound far above beta from up to four plies less |

On the principal variation only mate distance and the endgame tables apply. The
four rules from reverse futility to ProbCut need a static eval, so a node in
check skips them. Reverse futility and razoring read the value of the hash table
in its place where the bound says more than the static eval.

Reverse futility asks for less where the position has no hash entry yet, which
is Stockfish's rule. It also asks for less at the last ply of an expected cut
node, and the less sure the eval's correction is, the sooner it cuts. Those two
are ours. The null move asks for less when others have cut beside the node, as in
Stockfish.

A node that beats beta says and stores a value drawn toward beta, the more the
shallower it is, as Stockfish does. Its hash entry loses a ply of depth with
every new search.

### Skipping a move

Once one move is searched and does not lose, others may be skipped. A move is
judged at the depth its rank leaves it, which is the node's depth less what late
moves are reduced by. Promotions are never skipped.

- No further quiet move is searched after a number of legal moves that grows
  with the depth. The number is a quarter larger at depths 1 and 2 and a quarter
  smaller below, and a quiet move that is skipped by exchange does not count.
  Both are ours.
- A quiet move is skipped when its tables give it too small a chance to beat
  alpha for the depth.
- A quiet move or a capture is skipped when the static eval and a margin cannot
  reach alpha.
- A move is skipped when it loses too much material by exchange.

The quiet moves come in the order of that chance. So the first one that is
skipped for its chance or for the static eval ends them.

### Reductions

Late moves are searched to a smaller depth first, and again deeper when they
beat alpha. One sum sets the reduction. It reads the move's rank, the node type,
the hash entry, the size of the eval's correction, how often the child's ply has
cut, the move's history and how far the eval lies below alpha. One term is our
own: a move whose last search ended far from the static eval of its position is
reduced less, since a ply changes much there. The sum can also search a move
deeper.

A reduced search can miss a move that would have beaten alpha. We measured that
by searching reduced moves again in full, and weighed the terms so that every
kind of move costs about the same number of misses for the nodes it saves.

A node without a hash move is searched a ply shallower. A node whose move was
reduced a lot gets a ply back when the opponent stands no worse than before, and
one where the last two evals add up to much loses a ply. The hash table is asked
for the depth that is left after these. A reduced move that gains more static
eval than every reduced move before it gets a ply back as well, as in Stockfish.
On the principal variation a shallower search finds a hash move first, a hash
move from a deeper entry keeps its last ply (Stockfish's too), and once a move
has raised alpha there, the other moves are searched shallower. The root reduces
its late moves by their rank.

### Extensions

From depth 5 on the singular test searches a node again without its hash move.
Its result stands in a hash entry of its own, so the next test of the position
starts from it:

- When no other move comes close, the hash move is extended by one to three
  plies, and the other moves by one.
- When another move beats beta as well, the node ends at once (multi-cut).
- When others only come close and the node was expected to cut, the hash move is
  searched shallower.

A check that wins material by exchange, a long run of checks and a recapture on
the principal variation go one ply deeper.

### Move order

Moves come in four stages. A stage is generated only when the one before it
brought no cutoff.

1. The hash move
2. Captures and promotions, by what they take and by their history
3. Quiet moves
4. Captures that lose material

What a capture may lose by exchange before it counts as losing follows the piece
it takes and its history, and quiet moves with a very small chance come after
the losing captures. Both are known from Stockfish.

A quiet move's score is its chance to beat alpha, as the tables below see it.
Leaving the attack of a lesser piece and giving check add to it, and entering
such an attack takes the same off. Away from the leaves it also counts how much
the move changes the static eval. The child's eval comes from its hash entry or
from the cache of evals, and at greater depth a child without one is evaluated.

### What the search remembers of moves

Nine tables tell how likely a quiet move is to beat alpha. They set the order
of the quiet moves and which of them are skipped.

| Tables | Told apart by |
|---|---|
| Squares | The squares the move leaves and enters |
| Replies, five tables | The moves played one, two, three, four and six plies before |
| Pawn structure | The pawns on the board |
| Low ply | The first three plies of the search |
| Own pieces | Where the king and pieces of the side to move stand |

The last one is ours. Their entries are log odds and add up. Five small tables
add what the node itself says: its type and depth, the moves already searched,
the static eval against beta, the hash entry, the last move and the piece that
moves. The sum stands for a chance, and all of them learn from one error:

- After a move's search each entry moves by its share of the outcome less that
  chance. A surprise teaches a lot, and what was expected teaches next to
  nothing.
- The change a move makes to the static eval teaches the nine tables in the
  same way, before the search does.
- A reduced move that beats alpha teaches before it is searched again, and so
  does a quiet hash move whose entry ends the node. Both are Stockfish's.

The reductions read older histories, by the squares and by the replies one and
two plies before. The quiescence search orders its quiet evasions by the same
three, and the root its quiet moves by the first. In these histories the move
that cut gains, and more where it beat beta clearly, the moves tried before it
lose, and where every move failed low the opponent's move that led there gains.
Captures have a history of their own, by piece, square and what they take.

Replies to a move that answered a check, or that captured, are kept apart. The
tables take about 35 MB a thread. They keep what they know from one search to
the next, all but the low ply table.

### Correction history

The correction history shifts the static eval by what similar positions taught
about its error. Its tables look at the pawns, the other pieces, the minor
pieces, the major pieces, and the kings with the pawns, each for the side to
move. Every entry also knows how unsure it is, and the tables share an error by
that: a new entry learns at once, one that has seen much hardly moves. A cut
teaches more than a node that failed low, and a cut by a capture the least. And
since the searched values an entry learns from carry corrections themselves, each
lesson takes a part of the entry back, so that nothing grows by listening to
itself.

### Quiescence search

At the end of a line only captures are searched, filtered by exchange. Besides
promotions, checks and recaptures at most two are, and none whose victim and a
margin do not lift the eval to alpha. The first two plies then add the quiet
checks that lose nothing by exchange. In check, every evasion is searched. When
the static eval already reaches beta, the node returns the value halfway between
the two. The value of the hash table takes the place of the static eval here
where its bound says more.

### Endgame tables

Luminex reads the Syzygy tables. A node right after a capture or a pawn move
asks the WDL tables. When the root itself is in the tables, the DTZ tables
rank its moves, and only those that keep the best result within the 50-move rule
are played.

### Threads

The threads share the hash table (Lazy SMP). Every helper runs the main thread's
own root iteration, at its depth or a ply ahead, so the main thread finds the
helpers' results in the table.

## Time management

The time management is measured and then solved, not hand-picked. We recorded
searches of positions from SPRT games, and Stockfish 19 scored every move
proposed along the way. That gives the gain from doubling the thinking time, by
game phase from 1,500 positions and by how stable the best move is from 6,000.

| Part | Option | How it is set | Gain in Elo |
|---|---|---|---|
| Schedule | `TimeSchedule` | A dynamic program over move number and clock, on the lengths of 16,732 games | [+72.22 +- 16.84](https://bench.luminexchess.com/test/51/) at 10+0.1 |
| Stop rule | `TimeStability` | The measured value of more time at each stability of the best move | [+8.32 +- 5.29](https://bench.luminexchess.com/test/52/) at 10+0.1 |
| No increment | `TimeZeroInc` | The clock over the value-weighted number of moves left | [+5.60 +- 4.17](https://bench.luminexchess.com/test/56/) at 10+0 |
| Moves to go | `TimeMovesToGo` | The same, up to the next time control | [+11.01 +- 6.21](https://bench.luminexchess.com/test/57/) at 40 moves in 10 s |

The stop rule sets a soft limit. It is 2.4 times the ideal time just after the
best move changes and falls to 0.5 times once the move has held for six
iterations. A hard limit of at most twice the ideal time cuts the top of that
range.

Time spent pondering counts as thinking time on the move, so a ponder hit
continues the budget instead of starting a new one.

## Networks

The networks are trained with
[Luminex-NNUE](https://github.com/changcheng967/Luminex-NNUE). It holds the GPU
trainer, quantization-aware training, the data converters, network forensics and
a [development log](https://github.com/changcheng967/Luminex-NNUE/blob/main/docs/DEVLOG.md)
of every run.

The current network learned from Leela Chess Zero data: test91's games (standard
and Chess960) and test80 games from the BT4 training corpus. In its last run 3
percent of the positions came from inside Stockfish's search, sampled during its
self-play ([sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4)
by xushawn, at the share of Stockfish's own recipe). Every position carries the
value of Leela's BT4 network.

A network's name gives its architecture and run. In
`luminex_gen1024w_02q_i8.nnue`, `gen1024w` is the architecture, `02` the run, `q`
quantization-aware training and `i8` the int8 format. The built-in network is
pinned in [`.github/scripts/ci.sh`](../.github/scripts/ci.sh) (`pin_url`,
`pin_sha256`), and CMake reads its name there.

## UCI options

### For playing

| Option | Default | Values | What it does |
|---|---|---|---|
| `Hash` | 256 | 1 to 1,048,576 | Hash table in MB |
| `Threads` | 1 | 1 to 64 | Search threads |
| `MultiPV` | 1 | 1 to 256 | Lines reported |
| `Ponder` | false | true, false | Lets the GUI offer pondering |
| `UCI_ShowWDL` | false | true, false | Adds win, draw and loss per mille to the info lines |
| `Move Overhead` | 30 | 0 to 5000 | Milliseconds kept back on each move |
| `Contempt` | 0 | -1000 to 1000 | Avoids draws, in internal units |
| `BookFile` | empty | a file | Polyglot opening book |
| `SyzygyPath` | empty | folders | Syzygy endgame tables |
| `SyzygyProbeDepth` | 1 | 1 to 100 | Least depth at which the largest tables are asked |
| `SyzygyProbeLimit` | 7 | 0 to 7 | Most men on the board when the tables are asked |
| `Clear Hash` | none | button | Empties the hash table |

- The hash table is allocated at the first `isready` or search.
- `go ponder` and `ponderhit` work whatever the value of `Ponder`.
- For the engine a draw scores minus half of the value of `Contempt`.
- `SyzygyPath` separates folders by `;` on Windows and by `:` elsewhere.

### For the network

| Option | Default | Values | What it does |
|---|---|---|---|
| `UseNNUE` | true | true, false | Evaluates with the network, or without it by hand-crafted rules |
| `NNUEFile` | the built-in network | a file | Loads another network |
| `SimdLevel` | auto | a kernel level | Forces `avx512vnni`, `avx512`, `avxvnni`, `avx2` or `base`, or on ARM `dotprod` or `base` |

- A network file is looked for as given, then next to the binary.
- Only the x86-64 and Linux ARM release binaries have `SimdLevel`, for testing.

### For testing

| Option | Default | Values | What it does |
|---|---|---|---|
| `TimeSchedule` | 2 | 0 to 2 | Schedule with an increment |
| `TimeStability` | 1 | 0 or 1 | Stop rule |
| `TimeZeroInc` | 1 | 0 or 1 | Schedule without an increment |
| `TimeMovesToGo` | 1 | 0 or 1 | Schedule with moves to go |
| `TimeLag` | 1 | 0 or 1 | Without an increment, pays for the lag the clock shows |
| `SearchDepth` | 0 | 0 to 30 | Above 0, a fixed depth instead of the clock |
| `NodesPerMove` | 0 | 0 to 100,000,000 | Above 0, a fixed number of nodes a move |

- The time options select the old formula at 0 and the solved one at the
  default. `TimeSchedule` 1 is an earlier solution that values early moves less.
- The search constants that SPSA tunes are options too (`SPSAParams` in
  [`src/params.h`](../src/params.h)).

### Rules for every option

- A number outside its range is clamped into it.
- An unknown option is ignored with an `info string` reply.
- There is no strength limit, so `UCI_LimitStrength`, `UCI_Elo` and
  `Skill Level` are not declared.

## Commands

| Command | What it does |
|---|---|
| `luminex bench [DEPTH]` | Searches 44 fixed positions, then prints the nodes and the speed. OpenBench runs it too |
| `luminex nnuecheck [NETFILE]` | Evaluates a fixed set of games at every kernel level the CPU supports, and fails on any difference |
| `go perft DEPTH` | Counts the positions behind each move, 1 to 8 plies deep |
| `eval` | Prints the static evaluation in internal units, for the side to move |
| `tbprobe` | Prints the WDL and DTZ values from the endgame tables |
| `d` | Prints the position as a FEN |

The first two run from the command line and the others inside the engine.

## Printed scores

A score of +1.00 means that the side to move wins half of its games. Stockfish
prints its scores by the same convention, from a model of its own.

Our model is an ordered logit fitted to 179,375 scored moves of our own games at
40+0.4 (OpenBench test 873, network gen1024w_02q). For an internal score $x$ the
side to move wins and loses with these chances:

```math
P(\text{win}) = \frac{1}{1 + e^{(a - x) / b}}
\qquad
P(\text{loss}) = \frac{1}{1 + e^{(a + x) / b}}
```

Here $a$ and $b$ depend on the men on the board through $u = \ln(\text{men} / 32)$:

```math
\begin{aligned}
a &= 239.54 - 92.38\,u + 1.79\,u^2 - 77.84\,u^3 \\
b &= 91.57 + 117.47\,u + 157.39\,u^2 + 38.23\,u^3
\end{aligned}
```

The score prints as $100 x / a$. That is about $x / 2.4$ with every man on the
board and $x / 4.7$ with ten.

- Known wins and sure results from the endgame tables print in internal units.
- A table result that the 50-move rule may still turn counts as half a pawn
  inside the engine and prints on the fitted scale.
- The model is fitted again when the network changes.

## Build

You need C++23, CMake 3.20 or newer and clang 23.

```bash
bash .github/scripts/ci.sh fetch-net
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-23 -DLUMINEX_EMBED_PINNED=ON
cmake --build build --config Release -j
```

This builds for your own CPU with the network inside. Without the first line and
`-DLUMINEX_EMBED_PINNED=ON` the binary has no network and loads
`luminex_gen1024w_02q_i8.nnue` from the working directory or its own.

Clang 23 builds main, every release from v6.7.0 and every OpenBench worker, and
CI checks it. With lld and without PIE, which `CMakeLists.txt` sets on Linux, it
is the fastest build we have measured.

### CMake options

| Option | What it does |
|---|---|
| `LUMINEX_EMBED_PINNED=ON` | Builds the pinned network in |
| `LUMINEX_EMBED_NET=<file>` | Builds another network in |
| `LUMINEX_MARCH=x86-64-v3` | Builds for one fixed CPU level instead of your own CPU |
| `LUMINEX_DISPATCH=ON` | Builds one binary for every x86-64 CPU, or on ARM Linux for every 64-bit ARM CPU |
| `LUMINEX_STATIC=ON` | Links a static binary, on ARM Linux with musl and libc++ |
| `LUMINEX_PGO=generate` | Builds an instrumented binary, the first step of a profile-guided build |
| `LUMINEX_PGO=<file>.profdata` | Builds from that profile, the second step |

### Release builds

The x86-64 and Linux ARM releases use `LUMINEX_DISPATCH`. The engine is built for
x86-64-v2, or for Armv8-A on ARM, and the network's kernels once per level, and
the best level is chosen at startup.

The Linux ARM release uses `LUMINEX_STATIC` too. It needs nothing from the
system, so it also runs on Android. CI builds it in an Alpine container
(`ci.sh musl`).

Development builds, and every release after v6.7.0, are profile-guided. The
instrumented binary is trained by `ci.sh pgo-train` on `bench` and 14 positions
of our own games at every kernel level.

On Skylake-SP and Skylake-X CPUs (AVX-512 without VNNI) a build of your own may
be faster than the release. These are the first Xeon Scalable generation and the
Core i7 and i9 X-series 7000 and 9000 models.

### Other builds

- On Windows the releases build with clang++ 23 and Ninja in the environment of
  Visual Studio's `vcvars64.bat` (`-G Ninja -DCMAKE_CXX_COMPILER=clang++`).
  lld-link links them with link-time optimization and the static C runtime.
- OpenBench builds with the `Makefile`, by `make -j EXE=luminex`.

## Testing

Changes are tested on [OpenBench](https://bench.luminexchess.com), on the
`luminex` branch of [our fork](https://github.com/changcheng967/OpenBench). A
change to the play must pass an SPRT:

| Change | Bounds in normalized Elo |
|---|---|
| Made to gain strength | [0, 5] |
| Kept for its cost or its design | [-5, 0] |

Games are played at 10+0.1 with one thread and 16 MB of hash, from the book
UHO_Lichess_4852_v1. Values that change pruning or reductions are confirmed at
40+0.4 or 60+0.6.

Every pull request and merge commit ends with `Bench: <nodes>`, the count that
`bench` prints. It identifies the search.

## Source layout

```text
src/
  main.cpp            startup, bench, perft
  uci.h/.cpp          the UCI protocol and options
  thread.h/.cpp       the search threads
  luminex.h           the name and version, and every header in one

  types.h             squares, pieces, values, moves
  bitboard.h          bitboards and the attacks of every piece
  position.h/.cpp     the position: moves, keys, exchange, legality, draws
  movegen.h/.cpp      move generation

  search.h/.cpp       the search and the time management
  params.h            the search constants
  tt.h/.cpp           the hash table
  largepages.h        large pages for the hash table, network and histories
  tbprobe.cpp         the Syzygy reader
  book.h/.cpp         the Polyglot book

  nnue.h/.cpp         the network: loading, lanes, relations, kernel levels
  nnue_kernels.h      its SIMD kernels, written once for every level
  evaluate.h          the hand-crafted evaluation's features and values
  evaluation.cpp      the hand-crafted evaluation and the endings by rules
  kpk.cpp             the bitbase for king and pawn against king

docs/ENGINE.md        this page
docs/NNUE.md          the network specifications, V1 to V8
.github/              CI and releases: workflows/build.yml, scripts/ci.sh
Makefile              OpenBench's build
```

## Credits

The [README](../README.md#credits-and-license) names the code that derives from
other engines. This section lists the ideas.

### From Stockfish

- The HalfKAv2_hm features, and a tail chosen by the number of men
- How moves are skipped and reduced
- What the histories are told apart by, and what is added to order quiet moves
- The singular test and its hash entry, null moves at expected cut nodes and
  their verification, ProbCut with what it leaves in the hash table, and
  razoring
- Which captures the quiescence search tries
- The choice of the hash entry that a new one replaces
- The value returned between beta and the eval
- The ranking of root moves by the endgame tables
- Stopping by node effort and by a falling score

The authors of the search rules are named in
[`src/search.cpp`](../src/search.cpp) beside each rule. The constants of the move
loop and the histories started as Stockfish's in our units. Others come from
measurements of our own trees, and SPSA on OpenBench tunes the rest.

### From Stash

- The correction history, its tables and what they look at
- Stopping by the stability of the best move
- The features of the hand-crafted evaluation

### From elsewhere

- NNUE is Yu Nasu's, made for computer shogi.
- The correction history learns by a Kalman filter (1960), simplified. That each
  lesson takes a part of an entry back is known from Stockfish's histories.
- Piece-square tables by the number of men were published by the Triumviratus
  engine. Stockfish's K32H3 and nettest #531's K32Q2P4 are related work.
- Relations between pieces are threat inputs, which other engines had first:
  Stockfish's Full_Threats (crediting Monty, Yukari and PlentyChess),
  PlentyChess, Viridithas, Stormphrax, Berserk, Caissa, Integral and
  Triumviratus.
- Relations between pawns follow Stockfish's PP_3Wide, which is from Pawnocchio.
- One row for a whole local pattern is Michael Buro's idea, from his Othello
  program Logistello.
- Above beta the singular test follows the fail-high singular moves of
  Anantharaman, Campbell and Hsu (1988).
- Quiet checks at the end of a line, recapture extensions, the exchange test
  with a threshold and the lines of sliding pieces by subtraction (hyperbola
  quintessence) are in the chessprogramming wiki.
- The endgame tables are Ronald de Man's Syzygy tables. We learned the format
  from Niklas Fiekas' python-chess. The way from a table's entry to a position's
  value and to its distance follows python-chess and Ronald de Man's own probing
  code step by step.
- Stockfish 2.0 kept the eval changes of quiet moves by piece and square. Here
  each move's own change counts.
- Tables that add up and learn from the error of their sum predict branches in
  processors (Daniel Jimenez and Calvin Lin, Andre Seznec, Pierre Michaud).
  Learning a move's chance inside a search is known from Go (Christopher Rosin,
  Tobias Graf and Marco Platzner, Tristan Cazenave).
- Realization probability search (Yoshimasa Tsuruoka, Daisaku Yokoyama and
  Takashi Chikayama, 2002) also sets a move's depth from what earlier searches
  showed, by how likely the move is to be played. Here the misses are weighed
  against the nodes.
- The first quiet move that is skipped ends the quiet moves, as in Ethereal
  (Andrew Grant).

### Made for Luminex

- The set of relations and how 256 lanes carry them
- The network's rows for pawn shapes, the balance and passed pawns
- The correction table of kings and pawns
- The chance of a quiet move from the move's tables and the node's together, and
  how fast each of them learns
- The weights of the reductions, set by the moves they miss
- The clock's schedule, its closed form and the stop rule's values
- The budget that counts pondering as thinking time
- The index tables of the Syzygy reader
- The model behind the printed scores
