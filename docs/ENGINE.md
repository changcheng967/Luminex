# How Luminex works

The detail behind the [README](../README.md): the evaluation, the search, the
time management, the networks, every UCI option, the build and the source
layout. Ideas taken from other engines are credited where they are described.

## Evaluation

The network is V6, gen768u ([spec](NNUE.md#v6-gen768u)).

- The feature layer, HalfKAv2_hm (32 king buckets, mirrored horizontally,
  times 768 piece-squares), feeds 768 int16 lanes for each side from one of
  three tables chosen by the men on the board, 26 or more, 13 to 25, or 12 or
  fewer. Splitting the table by piece count is an idea the Triumviratus
  engine published, and Stockfish's K32H3 and nettest #531's K32Q2P4 are
  related work. Beside it, 55,960 relation features add int8 rows to 256 of
  those lanes for which piece attacks which and for pawn pairs in contact.
  These are threat inputs, which other engines had first, among them
  Stockfish's Full_Threats (crediting Monty, Yukari and PlentyChess),
  PlentyChess, Viridithas, Stormphrax, Berserk, Caissa, Integral and
  Triumviratus, with Stockfish's PP_3Wide (from Pawnocchio) for the pawn
  pairs. The relation set, its encoding into 256 lanes and the measurements
  are ours.
- The tail applies SCReLU, then one of eight int8 tails chosen by the number
  of men on the board, with layers of 1,536, 16, 32 and 1 and one scale per
  row.
- A move only records what it changes, and the accumulator catches up when a
  position is evaluated, since many nodes end at the hash table first. King
  moves, and captures that move the men into another table, rebuild from a
  refresh cache.
- The kernels are written once for AVX-512 VNNI, AVX-512, AVX-VNNI, AVX2, SSE
  and NEON. Every level gives the same evaluation.
- Endings against a bare king are scored before the network, which has hardly
  ever seen one.

Without a network, or with `UseNNUE` off, the hand-crafted evaluation plays.
It scores material, piece-square tables, mobility, pawn structure with
passed-pawn paths, king safety and known endgames.

## Search

- The core is a principal-variation search with iterative deepening,
  aspiration windows and a hash table. A move prefetches its child's hash
  entry.
- A node is pruned by reverse futility, razoring, null move and ProbCut. A
  null move needs a margin over beta at shallow depth and a piece besides
  pawns.
- The move loop prunes as Stockfish's does. No quiet move is searched past a
  count of legal moves that grows with the depth, and a move is judged at the
  depth its rank leaves it: a quiet one by its record after the last two moves
  and in this pawn structure, by futility and by exchange, its whole history
  moving that depth, a capture by futility and by exchange.
- One sum sets a move's reduction, in Stockfish's shape: its rank, the node
  type, the hash entry, the size of the correction, how often the child's ply
  has cut, the move's history and how far the eval lies below alpha. It can
  search a move deeper too, and the first move of a non-PV node reads it. Once
  a move raised alpha at a PV node of depth 4 to 11, the others are searched
  two plies shallower.
- Singular extensions run from one to three plies, with negative extensions
  and multi-cut, and a node whose hash move is singular searches its other
  moves a ply deeper too, as Stockfish's does. Where the hash value is above
  beta the singular bound is measured from beta, as for the fail-high singular
  moves of Anantharaman, Campbell and Hsu (1988). There are check extensions,
  recapture extensions at PV nodes and internal iterative reductions.
- The hash move is searched first, then the captures by what they take and by
  their history, then the quiet moves, and last the captures that lose
  material. A quiet move is ordered by its histories, by whether it leaves or
  enters the attack of a lesser piece and by whether it gives check, as in
  Stockfish, and from depth 7 by its change of the static eval too. The
  child's eval is read from its hash entry, and from depth 10 a child without
  one is evaluated. Stockfish 2.0 kept a table of such gains per piece and
  square, while here each move's own change counts.
- A quiet move has a history by the squares it leaves and enters, one by the
  pawn structure it is played in, and one after each of the moves made one,
  two, three, four and six plies before it. What followed a move that answered
  a check, or that captured, is kept apart. The tables are Stockfish's, and
  they take about 19 MiB a thread.
- The histories learn at Stockfish's rates, turned into our units: from a
  cutoff the move that cut and the moves that failed before it, the quiet ones
  only where a quiet move cut, from the change of the static eval the quiet
  move that made it, and where every move failed low the opponent's move that
  led there.
- The correction history corrects the static evaluation with pawn, non-pawn,
  minor-piece, major-piece and king-pawn tables, keyed by side to move. They
  learn by least squares on their sum, so each table moves by its share of
  the error the sum still leaves.
- The quiescence search filters captures by SEE. At its first two plies it
  then searches the quiet checks that lose nothing by exchange, generated from
  the enemy king's square. These are the chessprogramming wiki's checks in
  quiescence, which Stockfish searched until 2024. A stand pat at or above
  beta returns halfway from beta to the eval, as Stockfish 18's does.
- Endgame tables are read by our own Syzygy reader. A node right after a
  capture or pawn move probes the WDL tables, and a root in the tables ranks
  its moves with the DTZ tables and plays only those that keep its best result
  within the 50-move rule.
- Threads use Lazy SMP. Every helper runs the main thread's own root
  iteration, so the helpers search its tree and fill its hash table.
- The constants of the move loop and the histories are Stockfish's in our
  units. Some of the others come from measurements of our own trees, and SPSA
  tunes the rest on OpenBench.

## Time management

The time management is measured and then solved, not hand-picked.

1. We measured the value of time. We recorded searches of positions from SPRT
   games, and Stockfish 19 scored every move proposed along the way. That
   gives the gain from doubling the thinking time, by game phase from 1,500
   positions (the schedule's values) and by how stable the best move is from
   6,000 (the stop rule's).
2. The schedule (`TimeSchedule 2`) is a dynamic program over move number and
   clock, on the lengths of 16,732 games, that spends the clock where time is
   worth most ([+72.22 +- 16.84](https://bench.luminexchess.com/test/51/) at
   10+0.1).
3. The stop rule (`TimeStability 1`) sets the soft limit from the measured
   value of more time at each stability of the best move, from 2.4 times the
   ideal time just after it changes to 0.5 times once it has held for six
   iterations. The hard limit, at most twice the ideal time, cuts the top of
   that range ([+8.32 +- 5.29](https://bench.luminexchess.com/test/52/)).
   Scaling the soft limit by the best move's stability is Stash's shape, and
   the adjustments for node effort and a falling score are Stockfish's ideas.
   The values here are measured.
4. Games without an increment or with moves to go (`TimeZeroInc 1`,
   `TimeMovesToGo 1`) use the same program in closed form, the clock above a
   small reserve divided by the value-weighted number of moves left. It scored
   [+5.60 +- 4.17](https://bench.luminexchess.com/test/56/) at 10+0 and
   [+11.01 +- 6.21](https://bench.luminexchess.com/test/57/) at 40 moves in
   10 s.
5. Time spent pondering counts as thinking time on the move, so a ponder hit
   continues the budget instead of starting a new one.

## Networks

The networks are trained with
[Luminex-NNUE](https://github.com/changcheng967/Luminex-NNUE). It holds the
GPU trainer, quantization-aware training, the data converters and network
forensics, and its
[development log](https://github.com/changcheng967/Luminex-NNUE/blob/main/docs/DEVLOG.md)
records every run. The current network learned only from Leela Chess Zero
data, every position relabelled by its BT4 network: test91's games
(standard and Chess960) and test80 games from the BT4 training corpus.
[`NNUE.md`](NNUE.md) specifies every architecture, V1 to V6.

A network's name gives its architecture and run. For example,
`luminex_gen768u_01q_i8.nnue` is gen768u's first run, finished with
quantization-aware training (`q`) and quantized to int8 (`_i8`). The built-in
network is pinned in [`.github/scripts/ci.sh`](../.github/scripts/ci.sh)
(`pin_url`, `pin_sha256`), and CMake reads its name there.

## UCI options

`luminex bench` searches a fixed set of positions and prints the nodes and
the speed. It is the bench OpenBench runs.

| Option | Default | Description |
|---|---|---|
| `Hash` | 256 | Hash table in MB, allocated at the first `isready` or search |
| `Threads` | 1 | Search threads, 1 to 64 |
| `MultiPV` | 1 | Principal variations reported |
| `Ponder` | false | Declared so GUIs offer pondering. `go ponder` and `ponderhit` work whatever its value |
| `UCI_ShowWDL` | false | Add `wdl` (win, draw and loss per mille, from the model below) to the info lines |
| `UseNNUE` | true | Evaluate with the network. False uses the hand-crafted evaluation |
| `NNUEFile` | `luminex_gen768u_01q_i8.nnue` | The network. The default name selects the built-in network, and any other file is looked for as given, then next to the binary |
| `SimdLevel` | auto | x86-64 release binaries: the kernels' level (`avx512vnni`, `avx512`, `avxvnni`, `avx2`, `base`), for testing |
| `Contempt` | 0 | Draw avoidance in internal units, not the printed scale: a draw scores minus half of it for the engine |
| `Move Overhead` | 30 | Milliseconds kept back on each move for the GUI and the connection |
| `TimeSchedule` | 2 | Schedule with an increment: 0 is the old formula, 1 and 2 are solved by dynamic programming (2 values early moves more) |
| `TimeStability` | 1 | When to stop: 0 uses the old stability factors, 1 the measured ones |
| `TimeZeroInc` | 1 | Schedule without an increment: 0 is the old formula, 1 the value-weighted horizon |
| `TimeMovesToGo` | 1 | Schedule with moves to go: 0 is the old formula, 1 the value-weighted horizon to the next control |
| `TimeLag` | 1 | Without an increment: 1 also pays for the lag the clock shows on each move, 0 does not |
| `BookFile` | empty | Polyglot opening book |
| `SyzygyPath` | empty | Syzygy endgame tables: directories, separated by `;` on Windows and `:` elsewhere |
| `SyzygyProbeDepth` | 1 | The least depth at which a node with as many men as the largest table probes it |
| `SyzygyProbeLimit` | 7 | Nodes with more men never probe the tables |
| `SearchDepth` | 0 | Above 0: a fixed depth (up to 30) instead of the clock |
| `NodesPerMove` | 0 | Above 0: a fixed node budget per move |
| `Clear Hash` | button | Empty the hash table |

For tuning, the search constants SPSA tunes (`SPSAParams` in
[`src/params.h`](../src/params.h)) are options too. A spin option's value is
clamped into its declared range. There is no strength limit, so the engine
declares no `UCI_LimitStrength`, `UCI_Elo` or `Skill Level`. An option it
does not declare gets an `info string` reply and is ignored. With tables
open, `tbprobe` prints the current position's WDL and DTZ.

Printed scores are on a fitted scale where +1.00 means the side to move wins
half its games. The model is an ordered logit fitted to 747,998 scored moves of
our own 40+0.4 games (OpenBench test 554, network gen768u_01q). With
`u = ln(men / 32)`, the side to move wins at an internal score `x` with chance
`1 / (1 + exp((a - x) / b))` and loses with `1 / (1 + exp((a + x) / b))`, where
`a = 232.26 - 227.36 u - 229.04 u^2 - 141.59 u^3` and
`b = 100.95 + 91.09 u + 70.73 u^2 + 12.02 u^3`. A score `x` prints as
`100 x / a`, about `x / 2.3` with every man on the board and `x / 4.1` with
ten. Known wins and sure table wins and losses print in internal units, and
`eval` always does. At the root, a table win or loss the 50-move rule may
still turn counts as half a pawn inside the engine, so it prints on the
fitted scale. The model is refitted when the network changes. Stockfish
prints its scores on the same convention from a model of its own.

## Build

You need C++23, CMake 3.20 or newer, and clang 23. Clang 23 builds main,
every release from v6.7.0 and every OpenBench worker, and CI checks it. With
lld and without PIE it is the fastest build measured, and CMakeLists.txt sets
both for clang on Linux.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-23
cmake --build build --config Release -j
```

That binary has no network inside. It loads `luminex_gen768u_01q_i8.nnue`
from the working directory or its own. To build the network in, as the
releases do:

```bash
bash .github/scripts/ci.sh fetch-net
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-23 -DLUMINEX_EMBED_PINNED=ON
cmake --build build --config Release -j
```

- By default a build targets its own machine. `-DLUMINEX_DISPATCH=ON` makes
  the releases' one binary for every x86-64 CPU, with the engine for
  x86-64-v2, the kernels once per level, and the best level chosen at startup.
  `-DLUMINEX_MARCH=x86-64-v3` builds one fixed level.
- The development build's binaries, and every release's after v6.7.0, are
  profile-guided. They are built twice, first instrumented
  (`-DLUMINEX_PGO=generate`) and trained by `ci.sh pgo-train` on `bench` and
  14 positions of our own games at every kernel level, then again from that
  profile (`-DLUMINEX_PGO=<file>.profdata`), inlining hot call sites no more
  than an inline hint. On Skylake-SP and Skylake-X CPUs (AVX-512 without VNNI,
  the first Xeon Scalable generation and the Core i7 and i9 X-series 7000 and
  9000 models), the build above, made for your own CPU, may be faster than the
  release binary.
- On Windows the releases build with clang++ 23 and Ninja in the environment
  of Visual Studio's `vcvars64.bat` (`-G Ninja -DCMAKE_CXX_COMPILER=clang++`).
  lld-link links them with link-time optimization and the static C runtime.
- The `Makefile` is OpenBench's build, `make -j EXE=luminex`.
- `luminex nnuecheck [NETFILE]` evaluates a fixed set of games at every level
  the CPU supports and fails on any difference.

## Testing

Changes are tested on [OpenBench](https://bench.luminexchess.com), on our
fork ([changcheng967/OpenBench](https://github.com/changcheng967/OpenBench),
branch `luminex`). A gain must pass an SPRT on bounds [0, 5] in normalized
Elo, and a change kept for its cost or its design one on [-5, 0], at 10+0.1,
one thread and 16 MB hash, from UHO_Lichess_4852_v1. Values that change pruning
or reductions are confirmed at 40+0.4 or 60+0.6. Every pull request and merge
commit ends with `Bench: <nodes>`, the count `bench` prints, which identifies
the search.

## Source layout

```
src/
  luminex.h          the name and version, and every header below in one
  types.h            types, squares, pieces, values, moves
  bitboard.h/.cpp    bitboards and the magic attack tables
  position.h/.cpp    the position: make and unmake, keys, SEE, legality, draws
  movegen.h/.cpp     move generation
  largepages.h       large-page memory for the hash table, the network and the
                     histories
  tt.h/.cpp          the hash table
  evaluate.h         the hand-crafted evaluation's interface, feature space and fitted values
  evaluation.cpp     the hand-crafted evaluation
  kpk.cpp            the KPK bitbase
  nnue.h/.cpp        the network: loading, the lazy accumulator, the relation inputs,
                     the kernel levels, the built-in network
  nnue_kernels.h     the network's SIMD kernels, written once for every level
  search.h/.cpp      search, time management
  params.h           the SPSA-tunable search constants
  thread.h/.cpp      the search threads
  tbprobe.cpp        our Syzygy endgame-table reader
  uci.h/.cpp         the UCI protocol and options
  book.h/.cpp        the Polyglot opening book
  main.cpp           startup, bench, perft
docs/ENGINE.md       this page
docs/NNUE.md         the network specs, V1 to V6
.github/             CI and releases: workflows/build.yml, scripts/ci.sh
Makefile             OpenBench's build
```
