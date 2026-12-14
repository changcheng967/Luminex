<p align="center"><img src="luminex.jpg" alt="Luminex" width="240"></p>

<h1 align="center">Luminex</h1>

<p align="center">
A UCI chess engine in C++23 with an NNUE evaluation. Every change to its search is tested on OpenBench.
</p>

<p align="center">
  <a href="https://luminexchess.com"><b>Homepage</b></a> |
  <a href="https://github.com/changcheng967/Luminex/releases"><b>Download</b></a> |
  <a href="https://bench.luminexchess.com"><b>OpenBench</b></a> |
  <a href="https://computerchess.org.uk/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=Luminex%206.7.0%2064-bit#Luminex_6_7_0_64-bit"><b>CCRL 40/15</b></a> |
  <a href="https://github.com/computer-chess-index/cci/blob/main/engines/Luminex.json"><b>CCI ratings</b></a> |
  <a href="https://github.com/changcheng967/Luminex-NNUE"><b>Trainer</b></a>
</p>

<p align="center">
  <a href="https://github.com/changcheng967/Luminex/releases/latest"><img src="https://img.shields.io/github/v/release/changcheng967/Luminex?label=release" alt="Latest release"></a>
  <a href="https://github.com/changcheng967/Luminex/actions/workflows/build.yml"><img src="https://github.com/changcheng967/Luminex/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
</p>

Luminex is a command-line engine. To play against it or analyse with it, add
it to a UCI chess GUI such as Cute Chess, En Croissant, Nibbler, Arena or
Banksia, and it also runs under lichess-bot. v6.7.0 is the latest release,
and a development build follows every change to `main`.

Some of its foundational code derives from Stockfish, and some search and
evaluation code from Stash. Its networks are trained with our own trainer on
Leela Chess Zero data. [Credits and license](#credits-and-license) has the
details.

## Strength

| Build | Measured by | Result | When |
|---|---|---|---|
| v6.7.0 | [CCRL 40/15](https://computerchess.org.uk/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=Luminex%206.7.0%2064-bit#Luminex_6_7_0_64-bit), 30 games so far | 3569 +- 78 | list of 11 Dec 2026 |
| v6.7.0 | [CCI](https://github.com/computer-chess-index/cci/blob/main/engines/Luminex.json), E-core list: STC / LTC / VLTC | 3235 / 3460 / 3563 | list of 10 Dec 2026 |
| v6.7.0 | CCI, P-core list: STC / LTC / VLTC | 3313 / 3490 / 3582 | list of 10 Dec 2026 |
| v6.7.0 | Our [gauntlet 8](https://bench.luminexchess.com/gauntlet/8/) of 11 CCRL-rated engines, 8,876 games | 3662 +- 8, fitted to their CCRL Blitz ratings | 27 Nov 2026 |
| `main` at ddf4d73 | Our [gauntlet 10](https://bench.luminexchess.com/gauntlet/10/) of the same 11 and Stockfish 19, 9,694 games | 3695 +- 7, fitted to their CCRL Blitz ratings | 9 Dec 2026 |

CCRL 40/15 plays one thread with pondering off, 40 moves in 15 minutes on an
i7-4770K or its equal, from a general book of up to 12 moves with the 3-4-5-man
tables, and rates with BayesElo. CCI plays one thread with pondering off, from
8moves_v3, at 8+0.08, 60+0.6 and 2m24+1.12, and rates with BayesElo stretched
by 1.35 and anchored at a random mover, so its numbers are on its own scale,
not CCRL's. A gauntlet is our own measurement, not a rating list's. It gives
the rating at which Luminex's score against the opponents matches their list
ratings. Ours are played on OpenBench at 10+0.1 scaled to each worker's speed,
with one thread and 16 MB hash, from 2moves_v1. On CCRL 40/15's ratings the
same games give 3544 +- 11 and 3567 +- 9, and CCRL's own first 30 games of
v6.7.0 put it at 3569 +- 78. Each release's gain over the one before is in its
[release notes](https://github.com/changcheng967/Luminex/releases).

## Download

Both kinds of build are on
[Releases](https://github.com/changcheng967/Luminex/releases): **v6.7.0**, the
latest release, and the **development build**, the pre-release
`luminex-dev-<date>-<commit>`, rebuilt from every push to `main`.

| Platform | Binary | CPU | Needs |
|---|---|---|---|
| Linux | `luminex-linux-x86-64` | x86-64-v2 (SSE4.2, POPCNT) | glibc 2.35 or newer (Ubuntu 22.04) |
| Windows | `luminex-windows-x86-64.exe` | x86-64 with POPCNT | nothing to install |
| macOS | `luminex-macos-arm64` | Apple silicon | macOS 13.3 or newer |

There is one binary per platform. The x86-64 ones carry the network kernels for
every instruction-set level (AVX-512 VNNI, AVX-512, AVX-VNNI, AVX2 and a
baseline) and use the best the CPU supports. Every level evaluates alike, bit
for bit. The network is built in, so the binary alone plays at full strength,
and it is also attached as a file for builds without one inside.

The development build is profile-guided, and so will be the releases after
v6.7.0. On Skylake-SP and Skylake-X CPUs (AVX-512 without VNNI), a build of
your own may be faster: [docs/ENGINE.md](docs/ENGINE.md#build) has the
commands.

To check a download, run it with the argument `bench`. v6.7.0 searches
2,857,784 nodes, the number in its commit.

## Usage

Luminex speaks UCI. In a GUI, add the binary as a UCI engine. From a terminal:

```
uci
isready
position startpos moves e2e4
go wtime 60000 btime 60000 winc 600 binc 600
```

| Option | Default | Range | What it does |
|---|---|---|---|
| `Hash` | 256 | 1 to 1,048,576 | Hash table in MB |
| `Threads` | 1 | 1 to 64 | Search threads |
| `MultiPV` | 1 | 1 to 256 | Lines reported |
| `Ponder` | false | | Lets GUIs offer pondering, and `go ponder` works whatever its value |
| `UCI_ShowWDL` | false | | Adds win, draw and loss per mille to the info lines |
| `Move Overhead` | 30 | 0 to 5000 | Milliseconds kept back on each move for the GUI and the connection |
| `Contempt` | 0 | -1000 to 1000 | Draw avoidance, in centipawns |
| `SyzygyPath` | empty | | Syzygy tables: directories separated by `;` on Windows, `:` elsewhere |
| `BookFile` | empty | | A Polyglot book. Without one the engine plays every move itself |
| `Clear Hash` | button | | Empties the hash table |

Every option, the testing ones included, is in
[docs/ENGINE.md](docs/ENGINE.md#uci-options). An option the engine does not
declare gets an `info string` reply and is ignored.

Three problems have simple fixes.

- If it stops at once with an illegal instruction, the CPU is older than the
  download table allows.
- If no network is loaded, leave `NNUEFile` at its default, which selects the
  built-in network. A GUI that resets every option to its default keeps it.
- If it loses on time, raise `Move Overhead`.

## For rating-list testers

- The release tag and `id name` agree (`Luminex 6.7.0`). A development build
  names itself `Luminex dev-<date>-<commit>`.
- By default it uses one thread and 256 MB of hash, no book unless `BookFile`
  is set, and pondering only on `go ponder`. The network is built in and
  selected by `NNUEFile`'s default.
- Please report problems in an
  [issue](https://github.com/changcheng967/Luminex/issues).

## Designs of our own

- The clock is solved from data, not tuned by hand. A dynamic program over
  move number and clock, fed by what a doubling of thinking time was worth in
  1,500 recorded searches, decides where the time goes
  ([+72.22 +- 16.84](https://bench.luminexchess.com/test/51/) at 10+0.1).
  The same program in closed form plays games without an increment
  ([+5.60 +- 4.17](https://bench.luminexchess.com/test/56/)) and with moves to
  go ([+11.01 +- 6.21](https://bench.luminexchess.com/test/57/)).
- The corrections are fitted by least squares. The correction tables learn
  their shares of the error together, and the history-pruning thresholds are
  fitted to how often such moves raise alpha
  ([+6.20 +- 4.64](https://bench.luminexchess.com/test/357/) on bounds [-5, 0]).
- Quiet moves are ordered by the network's view of the child. A quiet move's
  change of the static eval, read from the child's hash entry from depth 7,
  joins its history ([+4.40 +- 3.21](https://bench.luminexchess.com/test/414/),
  [+4.71 +- 3.35](https://bench.luminexchess.com/test/421/)). Stockfish 2.0
  kept a table of such gains per piece and square.
- Our own Syzygy reader was checked against python-chess on 732,500 positions
  without an error.

How every part works, with its credits: [docs/ENGINE.md](docs/ENGINE.md).

## Build

You need C++23, CMake 3.20 or newer and clang 23. CI checks that every build
is clang 23.

```bash
bash .github/scripts/ci.sh fetch-net
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-23 -DLUMINEX_EMBED_PINNED=ON
cmake --build build --config Release -j
```

That builds for your own CPU with the network inside. Without the first line
and `-DLUMINEX_EMBED_PINNED=ON`, the binary loads `luminex_gen768u_01q_i8.nnue`
from its working directory or its own. Windows, the releases' universal
binary, profile-guided builds and the network check are in
[docs/ENGINE.md](docs/ENGINE.md#build).

## Testing and development

Every change to the search is measured on
[OpenBench](https://bench.luminexchess.com), Andrew Grant's testing framework,
on our fork ([changcheng967/OpenBench](https://github.com/changcheng967/OpenBench),
branch `luminex`). A gain must pass an SPRT on bounds [0, 5] in normalized Elo,
and a change kept for its cost or its design one on [-5, 0], at 10+0.1, one
thread and 16 MB hash, from UHO_Lichess_4852_v1. Values that change pruning or
reductions are confirmed at 40+0.4 or 60+0.6. SPSA tunes the search constants,
and gauntlets against CCRL-rated engines measure the whole. Every pull request
and merge commit carries its test's numbers and ends with `Bench: <nodes>`, the
count `bench` prints, which identifies the search.

The networks are trained with
[Luminex-NNUE](https://github.com/changcheng967/Luminex-NNUE): the trainer,
the data tools and a
[development log](https://github.com/changcheng967/Luminex-NNUE/blob/main/docs/DEVLOG.md)
of every run.

## Credits and license

Luminex is free software under the [GNU General Public License v3.0](LICENSE):
you may use, change and share it, and whoever distributes it, changed or not,
must pass on the license and the full source.

Its networks (the `.nnue` files the releases attach, and the network built
into every binary) are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): you may use,
change and share them if you give credit, and changed versions you share must
carry the same license.

- Some foundational code derives from
  [Stockfish](https://github.com/official-stockfish/Stockfish) (copyright the
  Stockfish developers), and some search and evaluation code from
  [Stash](https://github.com/mhouppin/stash-bot) by Morgan Houppin, namely the
  correction history, the history-pruning rule, several search constants and
  the hand-crafted evaluation's feature set. Both are GPL-3.0.
- Ideas from other engines are credited where
  [docs/ENGINE.md](docs/ENGINE.md) describes them.
- The networks contain information from Leela Chess Zero's training data,
  which is made available
  ([license](https://storage.lczero.org/files/training_data/LICENSE.txt)) under
  the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/),
  its contents under the Database Contents License.
- The endgame tables are Ronald de Man's
  [Syzygy](https://github.com/syzygy1/tb) tables. We learned their format from
  the reader in [python-chess](https://github.com/niklasf/python-chess) by
  Niklas Fiekas, and the root ranking and in-search probes follow Stockfish's.
- Testing runs on [OpenBench](https://github.com/AndyGrant/OpenBench) by Andrew
  Grant.
