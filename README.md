<p align="center"><img src="luminex.jpg" alt="Luminex" width="240"></p>

<h1 align="center">Luminex</h1>

<p align="center">
A UCI chess engine in C++23 with an NNUE evaluation.
</p>

<p align="center">
  <a href="https://luminexchess.com"><b>Homepage</b></a> |
  <a href="https://github.com/changcheng967/Luminex/releases"><b>Download</b></a> |
  <a href="https://bench.luminexchess.com"><b>OpenBench</b></a> |
  <a href="https://github.com/changcheng967/Luminex-NNUE"><b>Trainer</b></a>
</p>

<p align="center">
  <a href="https://github.com/changcheng967/Luminex/releases/latest"><img src="https://img.shields.io/github/v/release/changcheng967/Luminex?label=release" alt="Latest release"></a>
  <a href="https://github.com/changcheng967/Luminex/actions/workflows/build.yml"><img src="https://github.com/changcheng967/Luminex/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
</p>

Luminex runs in any UCI chess GUI, such as Cute Chess, En Croissant, Nibbler
or Arena. Parts of its code come from Stockfish and Stash, and its networks learn
the values of Leela Chess Zero. The [NOTICE](NOTICE) file and
[Credits and license](#credits-and-license) say what comes from whom.

## Strength

| Build | Measured by | Result | When |
|---|---|---|---|
| v6.7.0 | [CCRL 40/15](https://computerchess.org.uk/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=Luminex%206.7.0%2064-bit#Luminex_6_7_0_64-bit), 144 games so far | 3571 +- 35 | list of 24 Dec 2026 |
| v6.7.0 | [CCI](https://computer-chess-index.github.io/cci/EngineDetails.html?engine=Luminex), E-core: STC / LTC / VLTC | 3217 / 3445 / 3538 | page of 28 Dec 2026 |
| `main` at acb0bda | Our [gauntlet 15](https://bench.luminexchess.com/gauntlet/15/) of 11 CCRL-rated engines and Stockfish 19, 9,718 games | 3781 +- 8, fitted to their CCRL Blitz ratings | 28 Dec 2026 |

A gauntlet is our own measurement on OpenBench at 10+0.1, not a rating list's,
and CCI's ratings are on its own scale, not CCRL's.

## Download

[Releases](https://github.com/changcheng967/Luminex/releases) has the latest
release, v6.7.0, and a development build of every change to `main`.

| Platform | Binary | CPU | Needs |
|---|---|---|---|
| Linux | `luminex-linux-x86-64` | x86-64-v2 (SSE4.2, POPCNT) | glibc 2.35 or newer (Ubuntu 22.04) |
| Windows | `luminex-windows-x86-64.exe` | x86-64-v2 (SSE4.2, POPCNT) | nothing to install |
| macOS | `luminex-macos-arm64` | Apple silicon | macOS 13.3 or newer |
| Linux on ARM, Android | `luminex-linux-arm64` | any 64-bit ARM (Armv8-A) | nothing to install |

The network is built in, and the x86-64 and Linux ARM binaries use the fastest
kernels the CPU supports. The Linux ARM binary comes with the development builds
and with every release after v6.7.0. Development builds are profile-guided,
which may make them slower on Skylake-SP and Skylake-X CPUs (AVX-512 without
VNNI), where a [build of your own](docs/ENGINE.md#build) may be faster.

## UCI options

| Option | Default | Range | What it does |
|---|---|---|---|
| `Hash` | 256 | 1 to 1,048,576 | Hash table in MB |
| `Threads` | 1 | 1 to 64 | Search threads |
| `MultiPV` | 1 | 1 to 256 | Lines reported |
| `Ponder` | false | | Lets the GUI offer pondering on the opponent's time |
| `UCI_ShowWDL` | false | | Adds win, draw and loss per mille to the info lines |
| `Move Overhead` | 30 | 0 to 5000 | Milliseconds kept back on each move for the GUI and the connection |
| `Contempt` | 0 | -1000 to 1000 | Draw avoidance in internal units, not the printed scale |
| `SyzygyPath` | empty | | Syzygy tables: directories separated by `;` on Windows, `:` elsewhere |
| `Clear Hash` | button | | Empties the hash table |

The full list, testing options included, is in
[docs/ENGINE.md](docs/ENGINE.md#uci-options).

## Build

You need C++23, CMake 3.20 or newer and clang 23.

```bash
bash .github/scripts/ci.sh fetch-net
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-23 -DLUMINEX_EMBED_PINNED=ON
cmake --build build --config Release -j
```

That builds for your own CPU with the network inside. Windows, the releases'
universal binary and profile-guided builds are in
[docs/ENGINE.md](docs/ENGINE.md#build).

## Development

How the engine works is described in [docs/ENGINE.md](docs/ENGINE.md), and how
changes are tested in its [Testing](docs/ENGINE.md#testing) section. The
networks are trained with
[Luminex-NNUE](https://github.com/changcheng967/Luminex-NNUE): the trainer,
the data tools and a
[development log](https://github.com/changcheng967/Luminex-NNUE/blob/main/docs/DEVLOG.md)
of every run.

## Credits and license

Luminex is copyright (C) 2025-2027 Cheng Chang and licensed under the
[GNU General Public License v3.0](LICENSE). Its networks (the `.nnue` files
attached to releases and the one built into every binary) are under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). All copyright
notices are in [NOTICE](NOTICE), so keep that file with any copy you pass on.

- Some foundational code derives from
  [Stockfish](https://github.com/official-stockfish/Stockfish) (copyright the
  Stockfish developers), and some search code from
  [Stash](https://github.com/mhouppin/stash-bot) by Morgan Houppin, namely the
  correction history and several search constants. Both are GPL-3.0.
- Ideas from other engines are credited in
  [docs/ENGINE.md](docs/ENGINE.md#credits).
- The networks contain information from Leela Chess Zero's training data,
  which is made available
  ([license](https://storage.lczero.org/files/training_data/LICENSE.txt)) under
  the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/),
  its contents under the Database Contents License.
- The networks also learn from two sets by xushawn, valued by Leela's BT4 network
  and made available under the Open Database License:
  [sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4),
  positions from inside Stockfish's search, whose share of 3 percent is that of
  Stockfish's own training recipe, and
  [t80-randmove](https://huggingface.co/datasets/xushawn/t80-randmove), positions
  one random move away from Leela's games. Positions out of Luminex's own games and
  searches join them, valued by the same network and public under the same license
  as [luminex-training-data](https://huggingface.co/datasets/changcheng967/luminex-training-data).
- The endgame tables are Ronald de Man's
  [Syzygy](https://github.com/syzygy1/tb) tables. We learned their format from
  the reader in [python-chess](https://github.com/niklasf/python-chess) by
  Niklas Fiekas. The way from a table's entry to a position's value follows that
  reader and Ronald de Man's own probing code, and the root ranking and in-search
  probes follow Stockfish's.
- Testing runs on [OpenBench](https://github.com/AndyGrant/OpenBench) by Andrew
  Grant.
