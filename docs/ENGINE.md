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

A neural network (NNUE) scores each position. The current one is gen1024y, and
[NNUE.md](NNUE.md#v9-gen1024y) specifies it in full.

### What the network reads

Each side has 1,024 numbers, called lanes, that describe the board as that side
sees it. Six kinds of features fill them:

| Features | Rows | What one row stands for |
|---|---|---|
| Piece squares | 3 x 24,576 | A piece on a square, for one of 32 king squares |
| Attacks | 54,472 | A piece that attacks or protects another |
| Touching pawns | 1,575 | The exact pawns on two by two squares where one attacks or protects another |
| Pawn shapes | 39,117 | Every pawn on three neighbouring files, exactly as they stand |
| Balance | 16,279 | The pieces both sides have left and how their pawns are spread |
| Passed pawns | 10,368 | A passed pawn near the end of its way, with what decides whether it queens |

The piece squares (HalfKAv2_hm, mirrored horizontally) have three tables: one
for 26 men or more, one for 13 to 25 and one for 12 or fewer. The other five
kinds add to 256 of the 1,024 lanes. Shapes and balances that training met
often have a row of their own, and the rest share coarser ones.

### Lanes in bytes

A lane is a sum of up to 32 numbers of the piece squares, and in the first 256
lanes there is a second sum of the other rows. Each is kept in 8 bits, so a sum
that leaves them comes round. That does no harm as long as it lies in a window of
256 steps, one for the piece squares and one for the other rows, whose places the
network file names. The network learned from its first step on to stay there: a sum
that strays is pulled back. A register holds twice as many such lanes as lanes of
16 bits, and the piece squares' tables are half as large.

### From lanes to a score

The lanes of both sides go through SCReLU and then through one of eight small
int8 networks, chosen by the number of men. Each has layers of 2,048, 8, 32
and 1.

### How it stays fast

- A move only records what it changes. The lanes catch up when a position is
  evaluated, since many nodes end at the hash table before that.
- A king move, or a capture that leads to another of the three tables, rebuilds
  the lanes from a cache.
- A thread keeps the rows it has found for pawns and balances, since a search
  meets the same pawns again and again. Passed pawns are looked at only when a
  position is evaluated.
- The kernels are written once and compiled for AVX-512 VNNI, AVX-512,
  AVX-VNNI, AVX2, SSE and NEON. Every level gives the same evaluation.

### Endings scored by rules

In some endings the material settles the result and the network's score is
nearly flat, which shows the search no way forward. Rules score these instead:
a bare king on one side, and a queen against a single rook, bishop or knight.

### Without a network

The engine does not play without a network. When it finds none, `go` prints an
error and ends the program. Only `bench` searches without one, by a count of the
men, each worth a little more near the middle of the board. So its node count
tells one search from another and stays the same when the network changes.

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
in its place where the bound says more than the static eval. A hash entry loses
a ply of depth with every new search.

A node where every move failed low returns a value drawn toward alpha, the more
the shallower it is. This is ours.

### Skipping a move

Once one move is searched and does not lose, others may be skipped. A promotion to
a queen never is.

- No further quiet move is searched after a number of legal moves that grows
  with the depth. The number is a quarter larger at depths 1 and 2 and a quarter
  smaller below, which is ours.
- A quiet move or a capture is skipped when the static eval and a margin cannot
  reach alpha. The margin grows with the depth that the move's rank leaves it,
  which is the node's depth less what late moves are reduced by. The chance that
  its tables give a quiet move to beat alpha counts as more or less depth there.
- A move is skipped when it loses too much material by exchange. What a quiet
  move may lose follows from its chance to beat alpha, since each pawn that it
  loses makes that chance smaller by the same factor. It may lose more the
  deeper the node, and most where the node is expected to fail low, since nobody
  looks again at what is skipped there. This is ours.

### Reductions

Late moves are searched to a smaller depth first, and again deeper when they
beat alpha. One sum sets the reduction. It reads the move's rank, the node type,
the hash entry, the size of the eval's correction, how often the child's ply has
cut, the move's history and how far the eval lies below alpha. The sum can also
search a move deeper. A PV node gives its late moves one ply on top of what the
sum says.

A reduced search can miss a move that would have beaten alpha. We measured that
by searching reduced moves again in full, and weighed the terms so that every
kind of move costs about the same number of misses for the nodes it saves.

A node without a hash move is searched a ply shallower. A node whose move was
reduced a lot gets a ply back when the opponent stands no worse than before, and
one where the last two evals add up to much loses a ply. The hash table is asked
for the depth that is left after these, from depth 9 on for a ply more, and by
the singular test below for a ply less. Once a move has raised alpha on the
principal variation, the other moves there are searched shallower. The root
reduces its late moves by their rank and by how far they fell short of the best
one last time. The gap is ours.

### Extensions

The singular test searches a node again without its hash move. Its result stands
in a hash entry of its own, so the next test of the position starts from it:

- When no other move comes close, the hash move is extended by one to three
  plies, and the other moves by one.
- When another move beats beta as well, the node ends at once (multi-cut).
- When others only come close and the node was expected to cut, the hash move is
  searched shallower.

On the principal variation the test is made only with much depth left, and all it
does there is to give a singular hash move one ply more.

A check that wins material by exchange, a long run of checks and a recapture on
the principal variation go one ply deeper.

### Decided games

From depth 8 on a game counts as decided when the last iteration's score lies 4.1
or more from zero with all men on the board, or 1.6 with eight, until an attempt
at the next iteration takes that back. With ten men or more the better side wins
over 99 of 100 such games. Then only the mate is left to find, and the search
changes its habits. This is ours. Below the root the sum of a late move's
reduction grows by a ply and no longer makes a move go deeper, since depth finds
the mate. And the static eval no longer teaches the tables that order the moves,
since with its lessons the search needs more nodes to the mate.

### Move order

Moves come in four stages. A stage is generated only when the one before it
brought no cutoff.

1. The hash move
2. Captures and promotions, by what they take and by their history
3. Quiet moves
4. Captures that lose material

A quiet move's score is its chance to beat alpha, as the tables below see it.
Leaving the attack of a lesser piece and giving check add to it, and entering
such an attack takes the same off. Away from the leaves it also counts how much
the move changes the static eval, where the child's eval stands in its hash entry
or in the cache of evals.

### What the search remembers of moves

Eight tables tell how likely a quiet move is to beat alpha. They set the order
of the quiet moves and which of them are skipped.

| Tables | Told apart by |
|---|---|
| Squares | The squares the move leaves and enters |
| Replies, four tables | The moves played one, two, three and four plies before |
| Own pieces | Where the king and pieces of the side to move stand, which is ours |
| The square | Who fights for the square that the move enters, which is ours too |
| Low ply | The first three plies of the search |

In the other tables than the first a move finds its entry by the type of its
piece and the square it enters. The table of the fight knows no squares, only
the type of the piece and three facts: whether a lesser piece of the opponent
attacks the square, whether any does, and whether one more of its own side
guards it. The engine learns what such a fight is worth.

Their entries are log odds and add up. Five small tables add what the node
itself says: its type and depth, the moves already searched, the static eval
against beta, the hash entry, the last move and the piece that moves. The sum
stands for a chance, and all of them learn from one error:

- After a move's search each entry moves by its share of the outcome less that
  chance. A surprise teaches a lot, and what was expected teaches next to
  nothing.
- The change a move makes to the static eval teaches the tables in the same way,
  before the search does. For the move of the hash table these are seven, since
  the fight is only looked at when the other quiet moves are listed.

The reductions read older histories, by the squares and by the replies one and
two plies before. The quiescence search orders its quiet evasions by the same
three, and the root its quiet moves by the first. In these histories the move
that cut gains, the moves tried before it lose, and where every move failed low
the opponent's move that led there gains. Captures have a history of their own,
by piece, square and what they take.

Replies to a move that answered a check, or that captured, are kept apart. The
tables take about 23 MB a thread. They keep what they know from one search to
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
margin do not lift the eval to alpha. The second ply then adds the quiet checks
that lose nothing by exchange. In check, every evasion is searched. When
the static eval already reaches beta, the node returns the value halfway between
the two. The value of the hash table takes the place of the static eval here
where its bound says more. A bound that is enough for the window ends the node
first, known wins and mates too, so an iteration builds on what the last one
proved.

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

| Part | How it is set | Gain in Elo |
|---|---|---|
| Schedule | A dynamic program over move number and clock, on the lengths of 16,732 games | [+72.22 +- 16.84](https://bench.luminexchess.com/test/51/) at 10+0.1 |
| Stop rule | The measured value of more time at each stability of the best move | [+8.32 +- 5.29](https://bench.luminexchess.com/test/52/) at 10+0.1 |
| After a fall of the score | The measured value of more time by what the printed score has lost since the engine's own last move | [+9.95 +- 5.15](https://bench.luminexchess.com/test/1378/) at 10+0.1 |
| Reserve with an increment | Half a second, one increment or ten lags, whichever is the most | [+4.20 +- 2.99](https://bench.luminexchess.com/test/1315/) at 10+0.1 |
| No increment | The clock over the value-weighted number of moves left | [+5.60 +- 4.17](https://bench.luminexchess.com/test/56/) at 10+0 |
| Moves to go | The same, up to the next time control | [+11.01 +- 6.21](https://bench.luminexchess.com/test/57/) at 40 moves in 10 s |

The stop rule sets a soft limit. It is 2.4 times the ideal time just after the
best move changes and falls to 0.5 times once the move has held for six
iterations. Then it looks at what the printed score has lost since the engine's
own last move, because more time gains three to seven times as much after a fall
as it does where the score stands still. A score that stands still takes 0.75 of
that limit, a fall of 0.25 takes 2.35 times, a larger one up to 4.5 times and a
rise as little as 0.3. A hard limit cuts the top of the range: six times the
ideal time, or half of the clock above the reserve where that is less. The engine
also measures what the clock loses on each move beyond its own thinking and pays
for it, first out of the increment.

Time spent pondering counts as thinking time on the move, so a ponder hit
continues the budget instead of starting a new one.

## Networks

The networks are trained with
[Luminex-NNUE](https://github.com/changcheng967/Luminex-NNUE). It holds the
trainer, quantization-aware training, the data converters, network forensics and
a [development log](https://github.com/changcheng967/Luminex-NNUE/blob/main/docs/DEVLOG.md)
of every run.

The current network began with random weights and learned for 2.4 million steps,
the last 800,000 of them at a falling rate. It learned from Leela Chess Zero data:
test91's games (standard and Chess960), test80 games from the BT4 training corpus
and Leela's games of 2021 to 2023. 3 percent of the weight lay on positions from
inside a search, half of them sampled in Luminex's own and half in Stockfish's
during its self-play
([sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4)
by xushawn). 6 percent lay on positions one random quiet move away from a game and
on those behind the best answer to it. They come from Leela's games
([t80-randmove](https://huggingface.co/datasets/xushawn/t80-randmove), also by
xushawn) and from Luminex's test games. A search meets such positions all the time
and good games never show them. Every position carries the value of Leela's BT4
network. Those out of Luminex's games and searches are public as
[luminex-training-data](https://huggingface.co/datasets/changcheng967/luminex-training-data).
For 290,000 steps in the middle older networks of this project taught beside Leela:
the value to learn lay three quarters of the way from hers to theirs.

A network's name gives its architecture and run. In
`luminex_gen1024y_01q_i8.nnue`, `gen1024y` is the architecture, `01` the run, `q`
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
| `NNUEFile` | the built-in network | a file | Loads another network |
| `SimdLevel` | auto | a kernel level | Forces `avx512vnni`, `avx512`, `avxvnni`, `avx2` or `base`, or on ARM `dotprod` or `base` |

- A network file is looked for as given, then next to the binary.
- Only the x86-64 and Linux ARM release binaries have `SimdLevel`, for testing.

### For testing

| Option | Default | Values | What it does |
|---|---|---|---|
| `SearchDepth` | 0 | 0 to 30 | Above 0, a fixed depth instead of the clock |
| `NodesPerMove` | 0 | 0 to 100,000,000 | Above 0, a fixed number of nodes a move |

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
| `luminex nnuecheck [NETFILE]` | Evaluates a fixed set of games at every kernel level the CPU supports, and fails on any difference or when the file does not load |
| `go perft DEPTH` | Counts the positions behind each move, 1 to 8 plies deep |
| `eval` | Prints the static evaluation in internal units, for the side to move |
| `tbprobe` | Prints the WDL and DTZ values from the endgame tables |
| `d` | Prints the position as a FEN |

The first two run from the command line and the others inside the engine.

## Printed scores

A score of +1.00 means that the side to move wins half of its games. Stockfish
prints its scores by the same convention, from a model of its own.

Our model is an ordered logit fitted to 257,775 scored moves of our own games at
40+0.4 (OpenBench test 1397, network gen1024y_01q). For an internal score $x$ the
side to move wins and loses with these chances:

```math
P(\text{win}) = \frac{1}{1 + e^{(a - x) / b}}
\qquad
P(\text{loss}) = \frac{1}{1 + e^{(a + x) / b}}
```

Here $a$ and $b$ depend on the men on the board through $u = \ln(\text{men} / 32)$:

```math
\begin{aligned}
a &= 245.29 + 19.87\,u + 146.95\,u^2 - 52.74\,u^3 \\
b &= 80.69 + 121.78\,u + 170.20\,u^2 + 43.72\,u^3
\end{aligned}
```

The score prints as $100 x / a$. That is about $x / 2.5$ with every man on the
board and $x / 5.0$ with ten.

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
`luminex_gen1024y_01q_i8.nnue` from the working directory or its own.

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

  nnue.h/.cpp         the network: loading, lanes, relations, kernel levels
  nnue_kernels.h      its SIMD kernels, written once for every level
  evaluate.h          what the search asks of the evaluation
  evaluation.cpp      the endings by rules, and the count without a network
  kpk.cpp             king and pawn against king, solved at the first question

docs/ENGINE.md        this page
docs/NNUE.md          the network specifications, V1 to V8
.github/              CI and releases: workflows/build.yml, scripts/ci.sh
Makefile              OpenBench's build
```

## Credits

The [README](../README.md#credits-and-license) names the code that derives from
other engines. This section lists the ideas.

### From Stockfish

- The HalfKAv2_hm features, and a tail chosen by the number of men (Tomasz
  Sobczyk, 2021)
- The activation of the network's layers, a number cut off at 0 and 1 and
  multiplied by itself (proposed by Joost VandeVondele, 2022). The square as an
  activation is from David So and others (2021)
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

### From other chess engines

Most of these came to us by way of Stockfish or Stash.

- The correction history began in Caissa (Michal Witanowski, 2023). The keys by
  the minor and by the major pieces are from Sirius, those by the pieces of one
  side from Starzix.
- The cached sums of each king square are known as Finny tables and began in
  Koivisto (Finn Eggers). So did stopping by node effort, and its threat history
  is a part of how threats order the quiet moves.
- That ProbCut tries a capture in the captures search first is from Ethereal
  (Andrew Grant).
- Piece-square tables by the number of men were published by the Triumviratus
  engine. Stockfish's K32H3 and nettest #531's K32Q2P4 are related work.
- Relations between pieces are threat inputs, which other engines had first:
  Stockfish's Full_Threats (crediting Monty, Yukari and PlentyChess),
  PlentyChess, Viridithas, Stormphrax, Berserk, Caissa, Integral and
  Triumviratus. Their weights in bytes began in Monty too and came to PlentyChess
  next.

### From elsewhere

- NNUE is Yu Nasu's, made for computer shogi.
- Networks whose sums come round were trained by Renkun Ni and others (WrapNet,
  2021), who pushed the sums that left the range back into it. Ian Colbert and
  others (A2Q, 2023) keep the weights small enough that no sum leaves it, and
  Karlis Freivalds and Renars Liepins (2017) made a unit beyond its limits cost
  something.
- Finished networks as teachers of a new one are from Geoffrey Hinton and others
  (2015) and Simon Schmitt and others (2018), and several that take turns, a batch
  each, from Takashi Fukuda and others (2017).
- The correction history learns by a Kalman filter (1960), simplified. That each
  lesson takes a part of an entry back is known from Stockfish's histories.
- One row for a whole local pattern is Michael Buro's idea, from his Othello
  program Logistello. ProbCut is his too (1995), with trial searches that grow
  deeper (1997).
- To learn apart for each stage of a game, told by the number of men, is known
  from Othello. Bill (Kai-Fu Lee and Sanjoy Mahajan, 1990) learned its weights for
  60 stages and Logistello (Michael Buro, 1994) a set of tables for each of 13.
  The piece-square tables by the number of men follow that idea.
- Morph (Robert Levinson and Richard Snyder, 1991) learned chess from patterns of
  what attacks and defends what, each with a weight of its own. The relations
  between pieces follow that idea.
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

### Made for Luminex

- Lanes in bytes: the two windows that a network file places for its sums, and
  networks that grow up in them from nothing
- The set of attacks and how 256 lanes carry them
- The network's rows for touching pawns, pawn shapes, the balance and passed pawns
- The correction table of kings and pawns
- The chance of a quiet move from the move's tables and the node's together, and
  how fast each of them learns
- The tables of quiet moves by where the own pieces stand and by who fights for
  the square. The second has relatives: Ethereal (Andrew Grant), Berserk, Halogen
  and Viridithas tell a history apart by whether the move's squares are attacked
- The weights of the reductions, set by the moves they miss
- The habits of the search in a decided game
- The clock's schedule, its closed form and the stop rule's values
- The budget that counts pondering as thinking time
- The index tables of the Syzygy reader
- The model behind the printed scores
