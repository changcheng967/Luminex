#!/usr/bin/env bash
# Luminex's CI tools, one subcommand each (the workflows call them as
# bash .github/scripts/ci.sh SUBCOMMAND ARGS):
#   clang install | clang check DIR   clang 23 for this runner, and fail unless CMake found it
#   musl start | musl COMMAND ARGS    clang 23 with musl in an Alpine container, and a command run there
#   fetch-net [DIR]                   the pinned network, downloaded into DIR (net) and its sha256 checked
#   isa BINARY LEVEL                  the binary's own code needs no more than LEVEL
#   name BINARY NAME                  the binary reports itself as Luminex NAME (a build's id, or a version)
#   net [--no-embed] BINARY           the built-in network loads and is the pinned one
#   simd BINARY [--net FILE] [CPU "LEVELS"]   every kernel level evaluates alike
#   android BINARY                    the static ARM64 binary runs from the start Android's emulators give it
#   sde                               fetch Intel SDE, print the launcher's path
#   pgo-train BINARY OUTFILE          an instrumented build's training runs, merged into OUTFILE (.profdata)
#   dev-release DIST                  publish the rolling luminex-dev pre-release
#   deps BINARY ASSET                 the binary needs no more from the system than its notes say
#   bench-line SHA BENCH              the commit's last Bench: line is the node count the builds measured
# Below them come the network pin, which CMake reads too, and, before deps,
# the format of a release's notes.

# ----- the network pin
# The network the release binaries carry. fetch-net downloads it and checks
# its sha256, so every build embeds exactly the shipped file. The pin is
# gen1024w_02q (luminex_gen1024w_02q_i8.nnue on the engine-archives
# pre-release). Shipping a new network means attaching it to a release and
# moving pin_url, pin_sha256 and pin_about here. The url's file name is the
# network's real name and its only source: fetch-net saves the file under it,
# CMake (from the pin_url line) makes it the engine's default network
# (DEFAULT_NET) and the name the built-in network reports, and releases attach
# the file under it (net fails a build that names another network).
# pin_about, the network's name and a line on how it was made, goes into the
# development build's notes (dev-release).
pin_url=https://github.com/changcheng967/Luminex/releases/download/engine-archives/luminex_gen1024w_02q_i8.nnue
pin_sha256=f1a2ec1d80676988938382e289589e70d247cff8c63b046e90ce33b4b5f73cec
pin_about="gen1024w_02q: V8 (gen1024w, docs/NNUE.md), gen768u widened from 768 to 1,024 lanes, with eight readouts in place of sixteen and three more kinds of inputs: the pawns of three neighbouring files as they stand, the whole balance of material, and passed pawns with what stands before them. The file is LNT8 with 73,728 piece-square rows and 121,724 relation rows. It is gen768u_01's float network, given the new inputs and trained for 50,000 steps, widened and trained for 450,000, then for 1,350,000 more, on Leela data relabelled by BT4 (eleven months of test91 games, and test80 games of July 2023 to June 2024), with 3 percent of every batch from positions sampled inside Stockfish's search during its self-play and valued by BT4 (the set sf-searchtree-bt4 by xushawn, at the share of Stockfish's own recipe). Its readouts alone then learned the engine's rounding for 20,000 steps. Its output is scaled by 0.97 to keep the scale of the network before it"

# ----- fetch-net
# Download the pinned network and check its sha256. Prints the file's path and
# which network it holds: the file is always saved under the network's real
# name, so the path alone says.
#
#   ci.sh fetch-net [DIR]   (default: net)
cmd_fetch_net() {
set -euo pipefail
dir=${1:-net}
out=$dir/${pin_url##*/}
mkdir -p "$dir"
[ -f "$out" ] || curl -fsSL --retry 3 -o "$out" "$pin_url"
if command -v sha256sum > /dev/null; then
  got=$(sha256sum "$out" | cut -d' ' -f1)
else
  got=$(shasum -a 256 "$out" | cut -d' ' -f1)
fi
if [ "$got" != "$pin_sha256" ]; then
  echo "$out: sha256 $got, expected $pin_sha256" >&2
  rm -f "$out"
  exit 1
fi
echo "$out (OpenBench id $(printf '%s' "${pin_sha256:0:8}" | tr a-f A-F)), sha256 checked"
}

# ----- clang
# clang 23, the compiler of every build: clang 23 + lld + no PIE is the fastest
# build measured, +25% game speed and +16-22% bench over gcc 14 on the molab
# SPRT workers (2026-11-17).
#
#   ci.sh clang install     install clang 23 on this GitHub runner (by its OS)
#   ci.sh clang check DIR   fail unless the compiler CMake found for DIR is clang 23
#
# install, per runner OS, and what it writes to $GITHUB_ENV:
#   Linux    clang 23, lld 23, libc++ 23 and LLVM 23's tools (llvm-profdata,
#            for pgo-train) from apt.llvm.org (Ubuntu 22.04's libstdc++ has no
#            <format>, and no gcc is installed): CC, CXX
#   Windows  LLVM's own Windows tarball (LLVM 23 ships no installer) unpacked
#            into C:\LLVM23: CXX (its clang++, which builds for the MSVC ABI
#            through Ninja and links with lld-link, so the build gets link-time
#            optimization, which clang-cl under MSBuild ignores) and the
#            environment of Visual Studio's x64 developer prompt (the MSVC
#            headers and libraries, the Windows SDK, Ninja). Needs GH_TOKEN.
#   macOS    Homebrew's llvm and lld (ld64.lld links clang 23's LTO, while
#            Apple's linker reads only Apple clang's bitcode): CXX and
#            LUMINEX_SDK, the SDK whose libc++ the build compiles against so
#            macOS 13.3 holds. lld's folder goes to $GITHUB_PATH
# Each one also checks for llvm-profdata, which merges the release builds'
# profile (pgo-train).
# Each install ends by running the compiler: apt takes a name it has no
# package for as a pattern, and a half-loaded index once made "g++-13" install
# clang-13 and its kin with exit code 0 (2026-11-17).
V=23

install_linux() {
    sudo apt-get update -q && sudo apt-get install -y -q ninja-build lsb-release wget gnupg software-properties-common || return 1
    for i in 1 2 3; do
        if curl -fsSL --retry 3 --max-time 60 https://apt.llvm.org/llvm.sh -o /tmp/llvm.sh \
            && sudo bash /tmp/llvm.sh "$V" \
            && apt-cache pkgnames "libc++-$V-dev" | grep -xF "libc++-$V-dev" > /dev/null \
            && sudo apt-get install -y -q "clang-$V" "lld-$V" "llvm-$V" "libc++-$V-dev" "libc++abi-$V-dev" \
            && "clang++-$V" --version | sed -n 1p | grep -E "clang version $V\." \
            && "ld.lld-$V" --version | sed -n 1p \
            && "llvm-profdata-$V" --version | grep -E "LLVM version $V\."; then
            echo "CC=clang-$V" >> "$GITHUB_ENV"
            echo "CXX=clang++-$V" >> "$GITHUB_ENV"
            return 0
        fi
        echo "::warning::apt.llvm.org: attempt $i of 3 failed"
        [ "$i" -lt 3 ] && sleep $((i * 30))
    done
    return 1
}

install_windows() {
    local tag ver asset found=
    # The newest llvmorg-$V release whose x86_64 Windows build is attached. LLVM publishes a release first and
    # uploads each platform's build over the hours after, so the newest tag can lack this one for a while
    for tag in $(gh release list -R llvm/llvm-project --limit 100 --json tagName -q '.[].tagName' \
                 | grep -E "^llvmorg-$V\.[0-9]+\.[0-9]+$" | sort -t. -k2,2nr -k3,3nr); do
        ver=${tag#llvmorg-}
        asset="clang+llvm-$ver-x86_64-pc-windows-msvc.tar.xz"
        if gh release view "$tag" -R llvm/llvm-project --json assets -q '.assets[].name' | grep -qxF "$asset"; then
            found=1
            break
        fi
        echo "::warning::$tag has no $asset yet"
    done
    [ -n "$found" ] || { echo "::error::no llvmorg-$V.x.y release with its x86_64 Windows build"; return 1; }
    echo "LLVM $ver ($asset)"
    for i in 1 2 3; do
        gh release download "$tag" -R llvm/llvm-project -p "$asset" -D "$RUNNER_TEMP" --clobber && break
        [ "$i" -lt 3 ] && sleep $((i * 20))
    done
    mkdir -p /c/LLVM23
    # a POSIX path: GNU tar reads "D:\a\..." as a remote host D
    tar -xJf "$(cygpath -u "$RUNNER_TEMP")/$asset" -C /c/LLVM23 --strip-components=1 || return 1
    /c/LLVM23/bin/clang++.exe --version | sed -n 1p | grep -E "clang version $V\." || return 1
    /c/LLVM23/bin/llvm-profdata.exe --version | grep -E "LLVM version $V\." || return 1
    ls /c/LLVM23/bin/lld-link.exe "/c/LLVM23/lib/clang/$V" > /dev/null || return 1
    echo "CXX=C:/LLVM23/bin/clang++.exe" >> "$GITHUB_ENV"
    # vcvars64.bat's environment, run through cmd (Python's shell)
    python - << 'EOF' || return 1
import os
import subprocess
vswhere = os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe")
vs = subprocess.run([vswhere, "-latest", "-property", "installationPath"], stdout=subprocess.PIPE, text=True,
                    check=True).stdout.strip()
bat = os.path.join(vs, r"VC\Auxiliary\Build\vcvars64.bat")
out = subprocess.run('call "%s" > nul && set' % bat, shell=True, stdout=subprocess.PIPE, text=True, check=True).stdout
keep = {"INCLUDE", "LIB", "LIBPATH", "PATH", "VSINSTALLDIR", "VCINSTALLDIR", "VCTOOLSINSTALLDIR", "VCTOOLSVERSION",
        "WINDOWSSDKDIR", "WINDOWSSDKVERSION", "UCRTVERSION", "UNIVERSALCRTSDKDIR"}
env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
with open(os.environ["GITHUB_ENV"], "a") as f:
    for k, v in env.items():
        if k.upper() in keep:
            f.write("%s=%s\n" % (k, v))
print("Visual Studio's x64 environment from %s" % bat)
EOF
}

install_macos() {
    local llvm lld f
    # only what the runner lacks: brew warns of a formula already installed
    for f in ninja llvm lld; do
        brew list --formula "$f" > /dev/null 2>&1 || brew install "$f" || return 1
    done
    llvm=$(brew --prefix llvm)
    if ! "$llvm/bin/clang++" --version | sed -n 1p | grep -qE "clang version $V\."; then
        brew install "llvm@$V" || return 1   # Homebrew's llvm has moved past 23
        llvm=$(brew --prefix "llvm@$V")
    fi
    "$llvm/bin/clang++" --version | sed -n 1p | grep -E "clang version $V\." || return 1
    "$llvm/bin/llvm-profdata" --version | grep -E "LLVM version $V\." || return 1
    lld=$(brew --prefix lld)/bin
    "$lld/ld64.lld" --version | sed -n 1p || return 1
    echo "$lld" >> "$GITHUB_PATH"
    echo "CXX=$llvm/bin/clang++" >> "$GITHUB_ENV"
    echo "LUMINEX_SDK=$(xcrun --show-sdk-path)" >> "$GITHUB_ENV"
}

clang_check() {
    local f id ver
    f=$(ls "$1"/CMakeFiles/*/CMakeCXXCompiler.cmake 2>/dev/null | head -n 1)
    [ -n "$f" ] || { echo "::error::no CMakeCXXCompiler.cmake under $1/CMakeFiles"; return 1; }
    id=$(sed -n 's/^set(CMAKE_CXX_COMPILER_ID "\(.*\)")$/\1/p' "$f")
    ver=$(sed -n 's/^set(CMAKE_CXX_COMPILER_VERSION "\(.*\)")$/\1/p' "$f")
    echo "C++ compiler: $id $ver"
    [ "$id" = Clang ] && [ "${ver%%.*}" = "$V" ] || { echo "::error::the build must be clang $V, CMake found $id $ver"; return 1; }
}

cmd_clang() {
    set -uo pipefail
    case "${1:-}" in
        install)
            case "${RUNNER_OS:-}" in
                Linux) install_linux ;;
                Windows) install_windows ;;
                macOS) install_macos ;;
                *) echo "::error::unknown runner OS '${RUNNER_OS:-}'"; false ;;
            esac || { echo "::error::no clang $V on this runner"; exit 1; } ;;
        check)
            clang_check "${2:?usage: ci.sh clang check BUILD_DIR}" || exit 1 ;;
        *)
            echo "usage: ci.sh clang install | ci.sh clang check BUILD_DIR" >&2; exit 2 ;;
    esac
}

# ----- musl
# The container the static ARM64 Linux build compiles in: Alpine, whose C
# library is musl. A program linked statically with musl needs nothing from the
# system, so one binary runs on every 64-bit ARM Linux and on Android, which has
# no glibc. clang 23, lld 23, LLVM's tools, compiler-rt, libunwind and a static
# libc++ are Alpine's own packages, all of one LLVM release. GitHub runs no
# actions inside an Alpine container on ARM, so the job runs on the runner and
# only its build commands go through here.
#
#   ci.sh musl start          start the container with this folder in it, the toolchain installed
#   ci.sh musl COMMAND ARGS   run a command there, in this folder, as the runner's user
#
# Alpine's edge has the newest clang 23 as long as LLVM 23 is Alpine's own
# LLVM. Once edge has moved on, its compiler-rt and libc++ are the next
# LLVM's, and 3.25, which stays on LLVM 23, takes its place.
cmd_musl() {
set -euo pipefail
if [ "${1:-}" != start ]; then
  docker exec -u "$(id -u):$(id -g)" musl "$@"
  return
fi
for image in alpine:edge alpine:3.25; do
  docker rm -f musl > /dev/null 2>&1 || true
  docker run -d --name musl -v "$PWD:$PWD" -w "$PWD" -e HOME=/tmp "$image" sleep infinity > /dev/null
  for i in 1 2 3; do
    docker exec musl apk add --no-cache bash cmake samurai python3 "clang$V" "lld$V" "llvm$V" compiler-rt \
      libc++-dev libc++-static llvm-libunwind-static && break
    [ "$i" -lt 3 ] && sleep $((i * 20))
  done
  if docker exec musl sh -c "clang++-$V --version && ld.lld --version && ls /usr/lib/llvm$V/bin/llvm-profdata \
       /usr/lib/llvm$V/lib/clang/$V/lib/*/libclang_rt.profile-*.a" | tee /tmp/musl.txt \
     && grep -qE "clang version $V\." /tmp/musl.txt; then
    echo "the build container is $image"
    return 0
  fi
  echo "::warning::$image has no complete LLVM $V"
done
echo "::error::no Alpine image with clang $V and its runtimes"
exit 1
}

# ----- isa
# Check that an engine binary has the network kernels for the instruction set
# its name promises, so a mislabelled build fails CI instead of shipping. In
# v6.3.0 the Windows modern build had no AVX2 kernels, both compatibility
# builds needed AVX2, and the macOS build had no NEON dot-product kernels.
#
#   ci.sh isa BINARY universal|universal-arm|avx2|baseline|dotprod
#
# universal is the x86-64 release build (CMake LUMINEX_DISPATCH), which must
# carry every level's kernels, and universal-arm the ARM64 Linux one, which
# must carry both of ARM's. avx2 and baseline are single-level x86 builds, and
# dotprod is the Apple silicon one. The markers come from the network kernels,
# each level's own instructions:
#   avx512vnni  vpdpbusd on zmm registers (the dense layers)
#   avx512      vpaddw or vpsubw on zmm (the accumulator's wrapping adds)
#   avxvnni     vpdpbusd in its VEX form, which objdump prints as {vex}
#   avx2        vpmaddubsw on ymm (the dense layers)
#   base        paddw or psubw without the VEX v prefix (the SSE2 accumulator)
# The accumulator wraps instead of saturating since PR #106. In the universal
# build (gcc 16) every zmm vpaddw/vpsubw comes from the two AVX-512 kernel
# files and every legacy paddw/psubw from nnue_k_base.
#   dotprod     sdot (NEON), and ARM's base level adds its products by sadalp
# Counting all ymm use would not work on Windows, where the C++ runtime links
# in its own CPU-dispatched AVX2 string routines.
cmd_isa() {
set -eu
bin=$1
want=$2
dis=$(command -v llvm-objdump || command -v objdump)
asm=$("$dis" -d --no-show-raw-insn "$bin")
count() { printf '%s\n' "$asm" | grep -cE "$1" || true; }
check() {   # what, marker, expected: present or absent
  n=$(count "$2")
  echo "$bin: $n $1 ($2), expected $3"
  if [ "$3" = present ]; then test "$n" -gt 0; else test "$n" -eq 0; fi
}
case $want in
  universal)
    check 'AVX512-VNNI kernel instructions' 'vpdpbusd.*zmm' present
    check 'AVX-512 kernel instructions' 'vp(add|sub)w.*zmm' present
    check 'AVX-VNNI kernel instructions' '\{vex\}[[:space:]]*vpdpbusd' present
    check 'AVX2 kernel instructions' 'vpmaddubsw.*ymm' present
    check 'SSE2 kernel instructions' '[[:space:]]p(add|sub)w[[:space:]]' present ;;
  universal-arm)
    check 'NEON dot-product instructions' 'sdot' present
    check 'NEON instructions of the base level' 'sadalp' present ;;
  avx2) check 'AVX2 network instructions' 'vpmaddubsw.*ymm' present ;;
  baseline) check 'AVX2 network instructions' 'vpmaddubsw.*ymm' absent ;;
  dotprod) check 'NEON dot-product instructions' 'sdot' present ;;
  *) echo "unknown level: $want" >&2; exit 2 ;;
esac
}

# ----- name
# Print an engine binary's UCI name and, given a development build id, check
# that the binary reports it ("id name Luminex dev-20261112-d4774f1a"), as the
# luminex-dev pre-release binaries do.
#
#   ci.sh name BINARY [BUILD_ID]
cmd_name() {
set -euo pipefail
bin=$1
want=${2:-}
out=$(printf 'uci\nquit\n' | "$bin" 2>&1)
out=${out//$'\r'/}
name=$(grep -m1 '^id name' <<< "$out" || true)
echo "$name"
if [ -n "$want" ] && [ "$name" != "id name Luminex $want" ]; then
  echo "$bin: expected 'id name Luminex $want'" >&2
  exit 1
fi
}

# ----- net
# Run an engine binary by itself, copied into an empty directory, and check
# that it evaluates with its built-in network, and names that network by its
# real name. v6.3.0 to v6.5.0 shipped the network only as a separate file, so
# a tester who ran the binary alone got the hand-crafted evaluation. v6.6.0's
# first binaries called gen768r_06q by the default file name of v6.3.0's
# network.
#
#   ci.sh net BINARY              a build with the network inside
#   ci.sh net --no-embed BINARY   a build without one (the Makefile's, as
#                                    OpenBench builds): only NNUEFile's default
#
# The real name is the file name of the pinned network (pin_url, above). The
# binary must offer it as NNUEFile's default and, with the network inside,
# report its built-in network under it, or the check fails.
cmd_net() {
set -euo pipefail
embed=1
if [ "${1:-}" = --no-embed ]; then embed=0; shift; fi
bin=$1
want=${pin_url##*/}
dir=$(mktemp -d)
cp "$bin" "$dir/"
out=$(cd "$dir" && printf 'uci\nisready\nposition startpos\neval\nquit\n' | "./$(basename "$bin")" 2>&1 | tr -d '\r')
# Windows can keep the copied binary locked for a moment after it exits, so
# the cleanup retries and never fails the check.
for _ in 1 2 3 4 5; do rm -rf "$dir" 2> /dev/null && break; sleep 1; done
printf '%s\n' "$out" | grep -E '^(id name|info string|eval|option name NNUEFile)' || true
if ! printf '%s\n' "$out" | grep -qxF "option name NNUEFile type string default $want"; then
  echo "$bin: NNUEFile's default is not $want, the pinned network" >&2
  exit 1
fi
if [ "$embed" = 1 ]; then
  if ! printf '%s\n' "$out" | grep -q 'NNUE evaluation using built-in'; then
    echo "$bin: the built-in network did not load" >&2
    exit 1
  fi
  if ! printf '%s\n' "$out" | grep -qF "NNUE evaluation using built-in $want ("; then
    echo "$bin: the built-in network does not report itself as $want, the pinned network" >&2
    exit 1
  fi
fi
if ! printf '%s\n' "$out" | grep -q '^eval cp'; then
  echo "$bin: no eval" >&2
  exit 1
fi
}

# ----- simd
# Check that every SIMD kernel level of an engine binary evaluates alike. The
# binary's nnuecheck (luminex nnuecheck [NETFILE]) plays a fixed set of games
# under every level the CPU supports, fails on any difference, and prints a
# digest of the evaluations, which every universal build and OpenBench's build
# of the same network must share (build.yml compares them).
#
#   ci.sh simd BINARY [--net FILE] [CPU "LEVELS"]
#
# Without CPU it runs on this one. With CPU it runs as another: under Intel SDE
# (the launcher's path in $SDE, from ci.sh sde) as the CPU of that SDE chip
# option (spr, icx, skx, arl, hsw, snb, nhm, ...), or under QEMU's user mode
# ($QEMU, an ARM binary) as that CPU of QEMU's (cortex-a53, cortex-a76, ...).
# LEVELS must be exactly the levels the binary finds there, best first, and
# SDE's chip check, or QEMU itself, stops the binary if it executes an
# instruction that CPU lacks. $DIGEST, if set, is the digest the run must print
# (another run's). With $GITHUB_OUTPUT set, the digest is also written there as
# digest=...
cmd_simd() {
set -euo pipefail
bin=$1
shift
net=
if [ "${1:-}" = --net ]; then net=$2; shift 2; fi
chip=${1:-}
want=${2:-}
if [ -n "$chip" ] && [ -n "${QEMU:-}" ]; then
  run=("$QEMU" -cpu "$chip" "$bin" nnuecheck)
  where="on $chip (QEMU)"
elif [ -n "$chip" ]; then
  : "${SDE:?SDE must name the sde launcher (ci.sh sde), or QEMU the user-mode emulator}"
  run=("$SDE" "-$chip" -chip-check-exe-only -- "$bin" nnuecheck)
  where="on $chip (SDE)"
else
  run=("$bin" nnuecheck)
  where="on this CPU"
fi
[ -z "$net" ] || run+=("$net")
status=0
out=$("${run[@]}" 2>&1 | tr -d '\r') || status=$?
printf '%s\n' "$out" | grep -vE '^(id |option )' || true
if [ "$status" != 0 ] || ! printf '%s\n' "$out" | grep -qx 'nnuecheck ok'; then
  echo "$bin: nnuecheck failed $where (exit status $status)" >&2
  exit 1
fi
levels=$(printf '%s\n' "$out" | sed -n 's/^nnuecheck: levels \(.*\) (in use: .*)$/\1/p')
if [ -n "$want" ] && [ "$levels" != "$want" ]; then
  echo "$bin $where: levels '$levels', expected '$want'" >&2
  exit 1
fi
digest=$(printf '%s\n' "$out" | sed -n 's/^nnuecheck: .* digest \([0-9a-f]*\)$/\1/p')
if [ -z "$digest" ]; then
  echo "$bin $where: nnuecheck printed no digest" >&2
  exit 1
fi
if [ -n "${DIGEST:-}" ] && [ "$digest" != "$DIGEST" ]; then
  echo "$bin $where: digest $digest, expected $DIGEST" >&2
  exit 1
fi
echo "$bin $where: levels $levels agree, digest $digest"
[ -z "${GITHUB_OUTPUT:-}" ] || echo "digest=$digest" >> "$GITHUB_OUTPUT"
}

# ----- android
# Run the static ARM64 binary's nnuecheck from the start that the ARM
# translator in Android's emulators gives a program: without AT_PHENT, the size
# of a program header, among the facts on its stack. Every real kernel gives it,
# and luminex_start (src/main.cpp) fills it in where it is missing. Here the
# entry is struck out under ptrace before the program's first instruction.
#
#   ci.sh android BINARY
cmd_android() {
python3 - "$1" <<'PY'
import ctypes
import os
import struct
import sys

PTRACE_TRACEME, PTRACE_DETACH, PTRACE_GETREGSET, NT_PRSTATUS = 0, 17, 0x4204, 1
AT_IGNORE, AT_PHENT = 1, 4
ptrace = ctypes.CDLL(None, use_errno=True).ptrace
ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
ptrace.restype = ctypes.c_long

pid = os.fork()
if pid == 0:
    ptrace(PTRACE_TRACEME, 0, None, None)
    os.execv(sys.argv[1], [sys.argv[1], "nnuecheck"])
os.waitpid(pid, 0)   # stopped before its first instruction
regs = (ctypes.c_uint64 * 34)()   # x0 to x30, sp, pc, pstate
iov = (ctypes.c_uint64 * 2)(ctypes.addressof(regs), ctypes.sizeof(regs))
if ptrace(PTRACE_GETREGSET, pid, NT_PRSTATUS, iov) != 0:
    sys.exit("ptrace: " + os.strerror(ctypes.get_errno()))
struck = 0
with open("/proc/%d/mem" % pid, "r+b", buffering=0) as mem:
    def word(at):
        mem.seek(at)
        return struct.unpack("<Q", mem.read(8))[0]

    at = regs[31] + 8 * (word(regs[31]) + 2)   # past argc, argv and its null
    while word(at):   # the environment
        at += 8
    at += 8
    while word(at):
        if word(at) == AT_PHENT:
            mem.seek(at)
            mem.write(struct.pack("<Q", AT_IGNORE))
            struck += 1
        at += 16
ptrace(PTRACE_DETACH, pid, None, None)
status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
print("started without %d AT_PHENT entry: exit status %d" % (struck, status), flush=True)
sys.exit(0 if struck == 1 and status == 0 else 1)
PY
}

# ----- sde
# Download Intel's Software Development Emulator, which runs a binary as on
# another Intel CPU (its cpuid, and with "chip check" only that CPU's
# instructions), so CI can check the universal build's AVX-512 and AVX-VNNI
# kernels on GitHub's runners, which have neither. The version and the
# sha256 of each package are Intel's, from its download page
# (https://www.intel.com/content/www/us/en/download/684897/intel-software-development-emulator.html).
# Prints the path of the sde launcher.
#
#   ci.sh sde [DIR]   (default: $RUNNER_TEMP/sde, or ./sde)
cmd_sde() {
set -euo pipefail
version=10.13.1-2026-07-28
mirror=https://downloadmirror.intel.com/924984
case "$(uname -s)" in
  Linux*)
    os=lin; exe=sde64
    sha256=94e97d623fec54385686e1e7ba65ebc9941748c05ee451423948334892bf2b50 ;;
  MINGW*|MSYS*|CYGWIN*)
    os=win; exe=sde.exe
    sha256=74e626ede09b0baa5011fc9e51b58627ea92c3fc0bae5fd7db34b490f335f651 ;;
  *) echo "no SDE package for $(uname -s)" >&2; exit 1 ;;
esac
dir=${1:-${RUNNER_TEMP:-.}/sde}
# Windows runners give RUNNER_TEMP as a Windows path, but Git Bash takes POSIX ones.
if command -v cygpath > /dev/null; then dir=$(cygpath -u "$dir"); fi
pkg=sde-external-$version-$os
mkdir -p "$dir"
if [ ! -f "$dir/$pkg/$exe" ]; then
  curl -fsSL --retry 3 -o "$dir/$pkg.tar.xz" "$mirror/$pkg.tar.xz"
  got=$(sha256sum "$dir/$pkg.tar.xz" | cut -d' ' -f1)
  if [ "$got" != "$sha256" ]; then
    echo "$mirror/$pkg.tar.xz: sha256 $got, expected $sha256" >&2
    rm -f "$dir/$pkg.tar.xz"
    exit 1
  fi
  tar -xf "$dir/$pkg.tar.xz" -C "$dir"
  rm -f "$dir/$pkg.tar.xz"
fi
echo "$dir/$pkg/$exe"
}

# ----- pgo-train
# Train the profile the release binaries are built with (CMake LUMINEX_PGO).
# An instrumented build (LUMINEX_PGO=generate) runs the workload OpenBench's
# fork trains its builds on, and what every run executed is merged into
# OUTFILE, the .profdata the release build is configured with. The workload is
# the bench, then the positions below (pgo_search), each from a new game and
# searched to 300,000 nodes on one thread with 16 MB of hash, at each of the
# build's kernel levels (SimdLevel). A universal x86-64 build searches them
# under Intel SDE as Sapphire Rapids, which has every level, in processes side
# by side: every level's kernels are trained as deeply as on a CPU that has
# the level, whatever CPU the runner has. Trained natively, a level the runner
# lacks would have no counts and be compiled as cold code for the CPUs that
# run it. Trained to 30,000 nodes, four levels' kernels compiled to other
# code. The ARM builds search natively: Apple silicon's has one level, and
# GitHub's ARM Linux runners have both of the ARM64 Linux build's.
#
#   ci.sh pgo-train BINARY OUTFILE
cmd_pgo_train() {
set -euo pipefail
bin=$1
out=$2
py=python3
profdata=llvm-profdata-$V
case "${RUNNER_OS:-}" in
  Windows) py=python; profdata=/c/LLVM23/bin/llvm-profdata.exe ;;
  macOS) profdata=$(dirname "$CXX")/llvm-profdata ;;
  "") profdata=/usr/lib/llvm$V/bin/llvm-profdata ;;   # inside the build container (ci.sh musl)
esac
# Every run writes its own profile: a pid in the name (%p) can repeat
raw=$(mktemp -d)
start=$SECONDS
log=$(LLVM_PROFILE_FILE="$raw/bench.profraw" "$bin" bench 2>&1) || { printf '%s\n' "$log" | tail -n 20; exit 1; }
echo "bench: $(printf '%s\n' "$log" | tr -d '\r' | sed -n 's/^Nodes searched //p') nodes in $((SECONDS - start)) s"
# A universal build's kernel levels, best first: SimdLevel's values
levels=$(printf 'uci\nquit\n' | LLVM_PROFILE_FILE="$raw/uci.profraw" "$bin" | tr -d '\r' \
         | sed -n 's/^option name SimdLevel type combo default auto var auto//p')
levels=${levels// var / }
sde=
case "$(uname -m)" in
  aarch64|arm64) ;;
  *) [ -z "$levels" ] || sde=$(cmd_sde) ;;
esac
pgo_search "$bin" "$raw" "$sde" $levels
"$profdata" merge -o "$out" "$raw"/*.profraw
rm -rf "$raw"
echo "$out:"
"$profdata" show "$out"
}

# The positions OpenBench's fork trains on (its Client/utils.py), from
# Luminex's own games, middlegame to endgame, each searched by one engine
# process as described above, under SDE or, where SDE is empty, natively.
#   pgo_search BINARY RAW_DIR SDE [LEVEL...]
pgo_search() {
"$py" - "$@" <<'PY'
import concurrent.futures
import os
import subprocess
import sys
import time

FENS = [
    "r2n1rk1/ppq1ppbp/6p1/1PP2n2/Q1Pp3P/5B2/PB1NPP2/R3K2R w KQ - 1 15",
    "r2qkb1r/1pp1pppp/p1n2n2/3p1b2/P2P4/2P2N2/1P2PPPP/RNBQKB1R w KQkq - 1 6",
    "r3k2r/pp1nqp2/2pbpnpp/3p4/2PP4/N2QP3/PP1N1PPP/R1B2RK1 w kq - 4 12",
    "r3k1nr/pp1n1pp1/1qp1b3/2b1p2p/2B5/P3PN2/1PQN1PPP/R1B1K2R b KQkq - 3 10",
    "rnbqkb1r/p4ppp/2p1pn2/1p1p4/2P5/1P3NP1/P2PPPBP/RNBQK2R w KQkq - 0 6",
    "3r1r2/2qbb2k/1pp1p2p/p1n1Ppp1/2PN1P2/4QBPP/P3P3/B1R2RK1 b - - 0 24",
    "rnb1k2r/pp2bpp1/2pp1nqp/4p3/4P3/1BNP1Q2/PPP1NPPP/R1B1K2R b KQkq - 4 9",
    "r1bqkb1r/p3pppp/n1p2n2/3p4/P7/2P2N2/1P1NPPPP/R1BQKB1R w KQkq - 0 8",
    "8/2b1k3/p1p2p2/n1Pp1p1p/P2P3P/2RNrNP1/r4PK1/1R6 w - - 4 45",
    "1k1r3r/1p3pp1/p2n4/3pN2p/P2PpP2/1Pq1P2P/6P1/R2Q1RK1 w - - 1 21",
    "r4rk1/1ppn2bp/p3q1p1/P3pp2/4P3/2P1B3/1PQN1PPP/R4RK1 w - - 0 17",
    "8/pp4k1/2p2np1/q2p3p/3P1QbP/2P2NP1/PP3P2/6K1 w - - 0 37",
    "4r1k1/p5p1/7p/1bP1Bp2/5P2/8/6PP/4R1K1 b - - 0 39",
    "8/1p3k2/4p1p1/3p4/p2B2PP/P4PK1/1P6/3b4 w - - 18 62",
]
binary, raw, sde, levels = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]


def search(name, cmd, level, nodes, fens):
    """One engine process: each of `fens` from a new game, searched to `nodes` at the kernel level `level` (None: the
    build's only one). Returns the level the engine ran."""
    profile = os.path.join(raw, name + ".profraw")
    start = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, env=dict(os.environ, LLVM_PROFILE_FILE=profile))

    def send(line):
        p.stdin.write(line + "\n")
        p.stdin.flush()

    def until(prefix):   # the engine's lines up to the first that starts with prefix
        lines = []
        for line in p.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        sys.exit("%s: %s stopped before '%s'; its last lines:\n%s" % (name, " ".join(cmd), prefix, "\n".join(lines[-20:])))

    send("uci")
    until("uciok")
    ran = level
    if level:
        send("setoption name SimdLevel value " + level)
        ran = until("info string SIMD level ")[-1][len("info string SIMD level "):]
    send("setoption name Threads value 1")
    send("setoption name Hash value 16")
    for fen in fens:
        send("ucinewgame")
        send("position fen " + fen)
        send("go nodes %d" % nodes)
        until("bestmove")
    send("quit")
    p.stdin.close()
    p.stdout.read()
    if p.wait() != 0 or not os.path.isfile(profile) or os.path.getsize(profile) == 0:
        sys.exit("%s: exit status %d, profile %s" % (name, p.returncode, profile))
    print("%s: %d positions to %d nodes at %s in %.0f s" % (name, len(fens), nodes, ran or "its level",
                                                            time.time() - start), flush=True)
    return ran


if not levels:
    search("native", [binary], None, 300000, FENS)
else:
    # Each level's positions in two processes (every other one), so that the runner's CPUs share the levels SDE
    # emulates, which take longest (a runner without AVX-512 took 7.5 minutes with a process a level). The best levels,
    # those a runner lacks, start first
    where, emulator = ("sde", [sde, "-spr", "--"]) if sde else ("native", [])
    work = [(level, part) for level in levels for part in (0, 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        runs = [pool.submit(search, "%s-%s-%d" % (where, level, part), emulator + [binary], level, 300000,
                            FENS[part::2]) for level, part in work]
        for (level, part), run in zip(work, runs):
            if run.result() != level:
                sys.exit("%s did not run the %s kernels" % ("SDE as Sapphire Rapids" if sde else "this CPU", level))
PY
}

# ----- dev-release
# Publish the rolling development build. The binaries in DIR, built and tested
# by build.yml's jobs, become the pre-release luminex-$BUILD_ID. Then every
# older luminex-dev release and tag is deleted, so one development build stands
# next to the stable releases. Only tags of the exact form
# luminex-dev-YYYYMMDD-<8 hex digits> are deleted: the v* releases and
# engine-archives (OpenBench's store of old builds and networks) never match.
# DRY_RUN=1, the default, prints the notes, the assets and the deletions
# without making them.
#
#   GH_TOKEN=... BUILD_ID=dev-20261112-d4774f1a [DRY_RUN=0] ci.sh dev-release DIR
cmd_dev_release() {
set -euo pipefail
dir=$1
: "${BUILD_ID:?}"
dry=${DRY_RUN:-1}
repo=${GITHUB_REPOSITORY:-changcheng967/Luminex}
url=https://github.com/$repo
sha=$(git rev-parse HEAD)
tag=luminex-$BUILD_ID
pattern='^luminex-dev-[0-9]{8}-[0-9a-f]{8}$'
[[ $tag =~ $pattern ]] || { echo "$tag is not a development build tag" >&2; exit 1; }
[[ $BUILD_ID == *-"${sha:0:8}" ]] || { echo "$BUILD_ID does not name commit $sha" >&2; exit 1; }

# The network the binaries carry, as the pin above names it: its file name on
# engine-archives, its OpenBench id (the first 8 hex digits of its sha256) and
# its about line. fetch-net saved it under its own name, the name it is
# attached under, so the notes and the file say which network it is.
here=$(dirname "$0")
net_name=${pin_url##*/}
net_about=$pin_about
net_id=$(sha256sum "$dir/$net_name" | cut -c1-8 | tr a-f A-F)
if [ -n "$net_about" ]; then
  net_line="the network ${net_about%%: *} (OpenBench id \`$net_id\`): ${net_about#*: }."
else
  net_line="the network \`$net_name\` (OpenBench id \`$net_id\`)."
fi

# Every build job's binary, and the network on its own
assets=(luminex-linux-x86-64 luminex-windows-x86-64.exe luminex-macos-arm64 luminex-linux-arm64 "$net_name")
files=()
for a in "${assets[@]}"; do
  [ -f "$dir/$a" ] || { echo "missing $dir/$a" >&2; exit 1; }
  files+=("$dir/$a")
done
chmod +x "$dir/luminex-linux-x86-64"
bash "$here/ci.sh" name "$dir/luminex-linux-x86-64" "$BUILD_ID"
size=$(( ($(stat -c %s "$dir/luminex-linux-x86-64") + 500000) / 1000000 ))   # MB, the network nearly all of it

# The notes cover everything since the latest stable release, since each push
# to main replaces the previous development build. Commits are split into
# those that change the engine binary (its sources, or the network it carries)
# and those that do not (training, tools, CI, docs), each linked to its pull
# request.
stable=$(gh release view --repo "$repo" --json tagName --jq .tagName)
mapfile -t dev_tags < <(gh release list --repo "$repo" --limit 100 --json tagName --jq '.[].tagName' \
                        | grep -E "$pattern" | grep -vx "$tag" || true)
base=$(git rev-parse "refs/tags/$stable^{commit}")
# The data tools' file, and for older commits its parts before they shared it.
tool_only='^src/(tools\.cpp|eval_trace\.cpp|featurize\.cpp|frame_merge\.cpp|lc0pack\.cpp|lc0_move_table\.h|verify_frames\.c)$'
engine_lines=()
other_lines=()
while read -r h; do
  subject=$(git show -s --format=%s "$h")
  pr=$(gh api "repos/$repo/commits/$h/pulls" --jq '[.[] | select(.merged_at != null)][0].number // empty' 2> /dev/null || true)
  # A squash merge's subject already ends in " (#N)", which GitHub links by
  # itself: the pull request's link replaces it, so the number shows once
  [ -z "$pr" ] || subject="${subject%" (#$pr)"} ([#$pr]($url/pull/$pr))"
  line="* [\`${h:0:8}\`]($url/commit/$h) $subject"
  engine=$(git show --name-only --format= "$h" | grep -E '^src/' | grep -vE "$tool_only" || true)
  # A move of the network pin counts (pin_sha256 here, sha256 in fetch-net.sh
  # before the pin moved into this file), not the files' other edits
  [ -n "$engine" ] || engine=$(git show --format= "$h" -- .github/scripts/ci.sh .github/scripts/fetch-net.sh \
                               | grep -E '^[-+](pin_)?sha256=' || true)
  if [ -n "$engine" ]; then engine_lines+=("$line"); else other_lines+=("$line"); fi
done < <(git rev-list --no-merges "$base..$sha")
count=$(( ${#engine_lines[@]} + ${#other_lines[@]} ))
[ "$count" = 1 ] && commits="1 commit" || commits="$count commits"
when=$(TZ=UTC git show -s --format=%cd --date=format-local:'%d %B %Y' "$sha")
when=${when#0}
# The stable release's network: its pin in ci.sh, or in fetch-net.sh before the pin moved here
stable_net=$( { git show "$stable:.github/scripts/ci.sh" 2> /dev/null | sed -n 's/^pin_sha256=\([0-9a-f]\{8\}\).*/\1/p'
                git show "$stable:.github/scripts/fetch-net.sh" 2> /dev/null | sed -n 's/^sha256=\([0-9a-f]\{8\}\).*/\1/p'; } \
             | head -n 1 | tr a-f A-F || true)
if [ -z "$stable_net" ]; then
  net_since=""
elif [ "$stable_net" = "$net_id" ]; then
  net_since=" It is also the network in $stable."
else
  net_since=" It replaces \`$stable_net\`, the network in $stable."
fi
{
  echo "**Luminex \`$BUILD_ID\`**: the engine as it stands on \`main\` on $when, $commits after [$stable]($url/releases/tag/$stable). CI built every binary below from commit [\`${sha:0:8}\`]($url/commit/$sha) and checked that each one runs, evaluates with its built-in network and names itself after this build."
  echo
  echo "A development build has no version number yet: it is what the next release is being made from. Every push to \`main\` publishes a new one and removes the old, so there is only ever one. For a numbered release, take [$stable]($url/releases/tag/$stable)."
  echo
  echo "## Network"
  echo
  echo "Every binary carries $net_line$net_since The same file is attached on its own as \`$net_name\`, for builds without a network inside: load it with the \`NNUEFile\` option."
  echo
  echo "The network is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the engine under GPL-3.0. It was trained on data from the [Leela Chess Zero](https://lczero.org/) project ([training data](https://storage.lczero.org/files/training_data/)), which is made available under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/) (ODbL 1.0), and on [sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4) by xushawn, positions from inside Stockfish's search valued by Leela's BT4 network, under the same license. The copyright notices are in [NOTICE]($url/blob/$sha/NOTICE)."
  echo
  echo "## Changes since $stable"
  echo
  echo "### In the engine (${#engine_lines[@]})"
  echo
  echo "These change how Luminex searches, evaluates or reports, or the network it plays with."
  echo
  if [ ${#engine_lines[@]} -gt 0 ]; then printf '%s\n' "${engine_lines[@]}"; else echo "None yet."; fi
  echo
  echo "### Training, tools and CI (${#other_lines[@]})"
  echo
  echo "These leave the engine's play unchanged."
  echo
  if [ ${#other_lines[@]} -gt 0 ]; then printf '%s\n' "${other_lines[@]}"; else echo "None yet."; fi
  echo
  echo "[Every change since $stable, file by file]($url/compare/$stable...$sha)"
  echo
  echo "## Which binary"
  echo
  echo "| Platform | Binary | CPU | Needs |"
  echo "|---|---|---|---|"
  echo "| Linux | \`luminex-linux-x86-64\` | any x86-64 with SSE4.2 and POPCNT (x86-64-v2) | Ubuntu 22.04 or newer (glibc 2.35) |"
  echo "| Windows | \`luminex-windows-x86-64.exe\` | any x86-64 with SSE4.2 and POPCNT (x86-64-v2) | nothing to install |"
  echo "| macOS | \`luminex-macos-arm64\` | Apple silicon | macOS 13.3 or newer |"
  echo "| Linux on ARM, Android | \`luminex-linux-arm64\` | any 64-bit ARM (Armv8-A) | nothing to install |"
  echo
  echo "One binary per platform: the x86-64 ones carry the network kernels for every instruction-set level (AVX-512 with VNNI, AVX-512, AVX-VNNI, AVX2 and a baseline), the Linux ARM one those for CPUs with and without the dot product, and each runs the best the CPU supports. The \`info string\` that reports the network names it. Each binary is about $size MB, the network included."
  echo
  echo "The binaries are profile-guided: compiled with a profile of their own search, taken at every kernel level. On Skylake-SP and Skylake-X CPUs (AVX-512 without VNNI: the first Xeon Scalable generation, and the Core i7 and i9 X-series 7000 and 9000 models), a build of your own may be faster: [Download]($url#download) in the README has the three commands."
  echo
  echo "## Reporting a result or a bug"
  echo
  echo "The engine names itself \`Luminex $BUILD_ID\` (UCI \`id name\`). Quote that name with any game, rating or bug report, so it can be traced to this exact commit. Search and evaluation changes are measured on [OpenBench](https://bench.luminexchess.com/) before they merge, and [luminexchess.com](https://luminexchess.com/) has the project's games and ratings."
} > notes.md

mapfile -t stale_releases < <(printf '%s\n' "${dev_tags[@]}" | grep -E "$pattern" || true)
mapfile -t stale_tags < <(gh api "repos/$repo/git/matching-refs/tags/luminex-dev-" --jq '.[].ref' \
                          | sed 's#^refs/tags/##' | grep -E "$pattern" | grep -vx "$tag" || true)

if [ "$dry" != 0 ]; then
  echo "DRY RUN: would publish $tag at $sha with ${#files[@]} assets:"
  printf '  %s\n' "${files[@]}"
  echo "DRY RUN: would delete the releases ${stale_releases[*]:-none} and the tags ${stale_tags[*]:-none}"
  echo "----- notes -----"
  cat notes.md
  exit 0
fi

# Only main's tip publishes: a run that ends after a newer push must not
# replace the newer build (runs of this job queue one at a time)
tip=$(gh api "repos/$repo/commits/main" --jq .sha)
if [ "$tip" != "$sha" ]; then
  echo "main has moved on to ${tip:0:8}: ${sha:0:8} is not published"
  exit 0
fi

if gh release view "$tag" --repo "$repo" > /dev/null 2>&1; then
  # A re-run of the same commit refreshes its release
  gh release upload "$tag" "${files[@]}" --repo "$repo" --clobber
  gh release edit "$tag" --repo "$repo" --prerelease --notes-file notes.md
else
  gh release create "$tag" "${files[@]}" --repo "$repo" --target "$sha" --prerelease --latest=false \
    --title "Luminex $BUILD_ID" --notes-file notes.md
fi
echo "published $url/releases/tag/$tag"

# The new build is up, so the older ones go, then any tag a cut-short deletion left
for old in "${stale_releases[@]}"; do
  gh release delete "$old" --repo "$repo" --cleanup-tag --yes
  echo "deleted the release $old and its tag"
done
for old in "${stale_tags[@]}"; do
  if gh api "repos/$repo/git/refs/tags/$old" > /dev/null 2>&1; then
    gh api -X DELETE "repos/$repo/git/refs/tags/$old"
    echo "deleted the tag $old"
  fi
done
}

# ----- release notes
# The format of a v* release's notes. The release job in build.yml creates the
# release, and its notes are written by hand, in this shape.
#
# > **Bold one line:** the Elo over the previous release and the rating-list
# > estimate. Under it, one plain sentence on what the release brings.
#
# ## What's new
#
# One bold line per area (network, time management, search, speed, ...) with
# its PR links, then short plain bullets: what changed, a sentence each. No
# figures: the release's own Elo is in Strength, and each change's is on its
# PR and test page.
#
# ## Strength
#
# | Match | Games | W-D-L | Result |
# |---|---:|---:|---|
# | vX vs the previous release (test N) | N | W-D-L | **Elo +- 95%** |
# | The gauntlet (gauntlet N) | N | W-D-L | **rating +-** per list |
#
# One line of conditions (threads, hash, time control, openings), then any
# caveat. The results against each opponent go in a collapsed `<details>` table.
# Quote each Elo as its OpenBench test page shows it, with the 95% interval,
# and link the page: commit messages keep the figure of their day, which drifts
# when OpenBench's error model changes (v6.6.0's first notes quoted several
# that had).
#
# No table of each change's SPRT. It was the longest part of the notes and
# few read it (v6.6.0's was removed). The PRs and their test pages keep them.
#
# ## Downloads
#
# | Platform | Binary | CPU | Needs |
# |---|---|---|---|
# | Linux | `luminex-linux-x86-64` | any x86-64 with SSE4.2 and POPCNT (x86-64-v2) | Ubuntu 22.04 or newer (glibc 2.35) |
# | Windows | `luminex-windows-x86-64.exe` | any x86-64 with SSE4.2 and POPCNT (x86-64-v2) | nothing to install |
# | macOS | `luminex-macos-arm64` | Apple silicon | macOS 13.3 or newer |
# | Linux on ARM, Android | `luminex-linux-arm64` | any 64-bit ARM (Armv8-A) | nothing to install |
#
# One binary per platform: the x86-64 ones carry the network kernels of every
# instruction-set level (AVX-512 with VNNI, AVX-512, AVX-VNNI, AVX2, a
# baseline) and the Linux ARM one those for CPUs with and without the dot
# product. Each uses the best the CPU supports and names it at the end of the
# `info string` that reports the network. Every level evaluates alike
# (nnuecheck in CI).
#
# Under the table, every release says the binaries are profile-guided and
# names the one CPU family where profile guidance is known to cost:
#
# > The binaries are profile-guided: compiled with a profile of their own
# > search, taken at every kernel level. On Skylake-SP and Skylake-X CPUs
# > (AVX-512 without VNNI: the first Xeon Scalable generation, and the Core i7
# > and i9 X-series 7000 and 9000 models), a build of your own may be faster:
# > [Download](https://github.com/changcheng967/Luminex#download) in the README
# > has the three commands.
#
# The first release with these binaries says, under Downloads, that the old
# x86-64 assets are gone, since the README told users with fast CPUs to take
# `-modern`:
#
# > **One x86-64 download per OS now.** The `-modern`, `-glibc235` and
# > `-glibc235-modern` binaries are retired. If you used `-modern`, take
# > `luminex-linux-x86-64` or `luminex-windows-x86-64.exe`: it picks the
# > AVX2 or AVX-512 kernels `-modern` had by itself, and AVX-VNNI on CPUs
# > such as Arrow Lake.
#
# Needs is what the binary needs from the system: glibc and libstdc++ on Linux
# (nothing on ARM, where it is static), any runtime to install on Windows, the
# oldest macOS. ci.sh deps reads it
# from every binary's headers in CI and fails a build that needs more than its
# row says, so a changed limit changes the row.
#
# Every asset carries its real name: the network is attached as
# `luminex_<architecture>_<NN>_i8.nnue`, the name the binaries report, never
# under a past network's name or a neutral one. ci.sh net fails a build that
# reports any other.
#
# ## Options
#
# | To play with | Set |
# |---|---|
#
# The UCI options a user may need.
#
# ## Credits
#
# Training data, testing and attribution, then the license line. It names
# both licenses, points to the copyright notices and carries the notice the
# Open Database License asks of anything made from Leela's data and from the
# set of searched positions. TAG is the release's own tag:
#
# > Luminex is licensed under GPL-3.0, and its networks under
# > [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
# > networks were trained on data from the [Leela Chess Zero](https://lczero.org/)
# > project ([training data](https://storage.lczero.org/files/training_data/)),
# > which is made available under the
# > [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/)
# > (ODbL 1.0), and on
# > [sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4)
# > by xushawn, positions from inside Stockfish's search valued by Leela's BT4
# > network, under the same license. The copyright notices are in
# > [NOTICE](https://github.com/changcheng967/Luminex/blob/TAG/NOTICE).

# ----- bench-line
# The commit's last "Bench: N" line must be BENCH, the node count every build
# measured: OpenBench takes a test's bench from that line, and a worker whose
# build counts another number refuses the test. A commit without the line (a
# merge of main into a branch) gets a warning. The message is read through the
# API, so the job needs only this script.
cmd_bench_line() {
    local sha=${1:-} bench=${2:-} msg line n
    [ -n "$sha" ] && [ -n "$bench" ] || { echo "usage: ci.sh bench-line SHA BENCH" >&2; exit 2; }
    msg=$(gh api "repos/$GITHUB_REPOSITORY/commits/$sha" --jq .commit.message) || { echo "cannot read commit $sha" >&2; exit 1; }
    line=$(printf '%s\n' "$msg" | tr -d '\r' | grep -E '^Bench: [0-9]+ *$' | tail -n 1 || true)
    if [ -z "$line" ]; then
        echo "::warning::commit ${sha:0:8} has no 'Bench: N' line, and the builds count $bench"
        return 0
    fi
    n=${line#Bench: }
    n=${n%% *}
    echo "commit ${sha:0:8}: Bench: $n, and the builds count $bench"
    if [ "$n" != "$bench" ]; then
        echo "::error::commit ${sha:0:8} says Bench: $n, but the builds count $bench (the last Bench line is the one read)"
        exit 1
    fi
}

# ----- deps (Python: reads the ELF, PE or Mach-O headers)
cmd_deps() {
    local py=python3
    [ "${RUNNER_OS:-}" = Windows ] && py=python
    "$py" - "$@" <<'PY'
# Check what a release binary needs from the system, read from its headers,
# against what the release notes promise for it: the System column of the
# Binaries table (the release notes' format, in ci.sh).
#
#   ci.sh deps BINARY ASSET
#
# ASSET is the binary's release name: luminex-linux-x86-64, luminex-linux-arm64,
# luminex-windows-x86-64.exe or luminex-macos-arm64. A binary that needs more
# than its row says fails the build. v6.6.0's first binaries needed macOS 26,
# as clang builds for the runner's macOS without a deployment target, and on
# Windows the Visual C++ Redistributable, for the DLL runtime, and their notes
# said neither. A limit here and its row in the notes change together.
import struct
import sys

# Linux: the newest symbol version each library may be asked for. The Linux
# binary is built on Ubuntu 22.04 by clang 23 with LLVM's libc++ and libc++abi
# and libgcc linked in, so it needs glibc 2.35, Ubuntu 22.04's, and none of
# the C++ runtime libraries (libstdc++ too, for a build that took it).
LINUX = {"GLIBC": (2, 35)}
LINUX_NO_LIBS = ("libstdc++.so.6", "libgcc_s.so.1", "libc++.so.1", "libc++abi.so.1", "libunwind.so.1")
# Linux on ARM: static, so no loader and no library, and it runs on Android
# too. A kernel refuses a program whose segments are aligned to less than its
# memory page, which is 16 KB on newer Android phones and 64 KB on some servers.
ARM_ALIGN = 65536
# macOS 13.3, CMakeLists.txt's deployment target: the first with std::to_chars
# for floating point, which std::format needs.
MACOS_MIN = (13, 3, 0)
# Windows: no DLL runtime, so nothing to install.
WINDOWS_NO_DLLS = ("msvcp", "vcruntime", "concrt", "ucrtbase", "api-ms-win-crt-")


class Binary:
    def __init__(self, path):
        self.f = open(path, "rb")

    def read(self, off, n):
        self.f.seek(off)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(f"short read at {off}")
        return b

    def cstr(self, off):
        out = b""
        while True:
            self.f.seek(off)
            chunk = self.f.read(256)
            if not chunk:
                raise ValueError(f"unterminated string at {off}")
            j = chunk.find(b"\0")
            if j >= 0:
                return (out + chunk[:j]).decode()
            out += chunk
            off += len(chunk)


def version(s):
    """'GLIBC_2.38' -> ('GLIBC', (2, 38)); None for names like GLIBC_PRIVATE."""
    prefix, _, num = s.rpartition("_")
    parts = num.split(".")
    if not prefix or not all(p.isdigit() for p in parts):
        return None
    return prefix, tuple(int(p) for p in parts)


def elf_needs(b):
    h = b.read(0, 64)
    if h[4] != 2 or h[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF")
    phoff, = struct.unpack_from("<Q", h, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", h, 0x36)
    loads, dyn = [], None
    for i in range(phnum):
        ptype, _, off, vaddr, _, filesz, _, _ = struct.unpack(
            "<IIQQQQQQ", b.read(phoff + i * phentsize, 56))
        if ptype == 1:
            loads.append((vaddr, off, filesz))
        elif ptype == 2:
            dyn = (off, filesz)
    if dyn is None:
        return [], {}

    def to_off(v):
        for vaddr, off, filesz in loads:
            if vaddr <= v < vaddr + filesz:
                return v - vaddr + off
        raise ValueError(f"address {v:#x} outside the file")

    tags, needed = {}, []
    raw = b.read(*dyn)
    for k in range(0, len(raw), 16):
        tag, val = struct.unpack_from("<qQ", raw, k)
        if tag == 0:
            break
        if tag == 1:
            needed.append(val)
        else:
            tags[tag] = val
    strtab = to_off(tags[5])
    libs = [b.cstr(strtab + n) for n in needed]
    versions = {}
    if 0x6FFFFFFE in tags:
        vn = to_off(tags[0x6FFFFFFE])
        for _ in range(tags.get(0x6FFFFFFF, 0)):
            _, cnt, file, aux, nxt = struct.unpack("<HHIII", b.read(vn, 16))
            lib = b.cstr(strtab + file)
            a = vn + aux
            for _ in range(cnt):
                _, _, _, name, anext = struct.unpack("<IHHII", b.read(a, 16))
                versions.setdefault(lib, set()).add(b.cstr(strtab + name))
                a += anext
            if nxt == 0:
                break
            vn += nxt
    return libs, versions


def check_linux(b):
    libs, versions = elf_needs(b)
    limits = LINUX
    errors, newest = [], {}
    for lib, names in versions.items():
        for name in names:
            v = version(name)
            if v is None:
                continue
            prefix, num = v
            if num > newest.get(prefix, ()):
                newest[prefix] = num
            if prefix in limits and num > limits[prefix]:
                errors.append(f"{lib} {name}, newer than {prefix}_{'.'.join(map(str, limits[prefix]))}")
    errors += [f"links {lib}, which this build carries inside" for lib in libs if lib in LINUX_NO_LIBS]
    summary = ", ".join(f"{p}_{'.'.join(map(str, n))}" for p, n in sorted(newest.items()))
    return f"libraries {', '.join(libs)}; newest versions {summary}", errors


def check_linux_arm(b):
    h = b.read(0, 64)
    if h[4] != 2 or h[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF")
    machine, = struct.unpack_from("<H", h, 18)
    phoff, = struct.unpack_from("<Q", h, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", h, 0x36)
    errors, aligns = [], []
    if machine != 183:   # EM_AARCH64
        errors.append(f"is built for ELF machine {machine}, not for 64-bit ARM")
    for i in range(phnum):
        ptype, _, _, _, _, _, _, align = struct.unpack("<IIQQQQQQ", b.read(phoff + i * phentsize, 56))
        if ptype == 1:
            aligns.append(align)
        elif ptype == 2:
            errors.append("has a dynamic section, so it is not static")
        elif ptype == 3:
            errors.append("asks for a program loader, so it is not static")
    if not aligns or min(aligns) < ARM_ALIGN:
        errors.append(f"has segments aligned to {min(aligns, default=0)} bytes, less than {ARM_ALIGN}")
    return f"static, segments aligned to {min(aligns, default=0)} bytes", errors


def check_macos(b):
    magic, = struct.unpack("<I", b.read(0, 4))
    if magic != 0xFEEDFACF:
        raise ValueError(f"not a thin 64-bit Mach-O (magic {magic:#x})")
    ncmds, sizeofcmds = struct.unpack("<II", b.read(16, 8))
    lc = b.read(32, sizeofcmds)
    off, minos, dylibs = 0, None, []
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", lc, off)
        if cmd == 0x32:  # LC_BUILD_VERSION
            v, = struct.unpack_from("<I", lc, off + 12)
            minos = (v >> 16, (v >> 8) & 0xFF, v & 0xFF)
        elif cmd == 0x24:  # LC_VERSION_MIN_MACOSX
            v, = struct.unpack_from("<I", lc, off + 8)
            minos = (v >> 16, (v >> 8) & 0xFF, v & 0xFF)
        elif cmd in (0xC, 0x80000018):  # LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB
            noff, = struct.unpack_from("<I", lc, off + 8)
            dylibs.append(lc[off + noff:off + size].split(b"\0")[0].decode())
        off += size
    if minos is None:
        return "no minimum macOS version in the load commands", ["no LC_BUILD_VERSION"]
    shown = ".".join(map(str, minos))
    errors = []
    if minos > MACOS_MIN:
        errors.append(f"needs macOS {shown}, newer than {'.'.join(map(str, MACOS_MIN))}")
    return f"macOS {shown} or newer; dylibs {', '.join(dylibs)}", errors


def check_windows(b):
    lfanew, = struct.unpack("<I", b.read(0x3C, 4))
    coff = b.read(lfanew, 24)
    if coff[:4] != b"PE\0\0":
        raise ValueError("not a PE file")
    nsec, = struct.unpack_from("<H", coff, 6)
    optsize, = struct.unpack_from("<H", coff, 20)
    opt = b.read(lfanew + 24, optsize)
    if struct.unpack_from("<H", opt, 0)[0] != 0x20B:
        raise ValueError("not PE32+")
    dirs = {i: struct.unpack_from("<II", opt, 112 + 8 * i) for i in (1, 13)}
    table = b.read(lfanew + 24 + optsize, 40 * nsec)
    sections = [struct.unpack_from("<8sIIII", table, 40 * i)[1:] for i in range(nsec)]

    def to_off(rva):
        for vsize, va, rawsize, rawptr in sections:
            if va <= rva < va + max(vsize, rawsize):
                return rva - va + rawptr
        raise ValueError(f"RVA {rva:#x} outside the sections")

    dlls = []
    for index, size, name_at in ((1, 20, 12), (13, 32, 4)):  # imports, delay imports
        rva = dirs[index][0]
        if not rva:
            continue
        d = to_off(rva)
        while True:
            entry = b.read(d, size)
            if entry == b"\0" * size:
                break
            name_rva, = struct.unpack_from("<I", entry, name_at)
            dlls.append(b.cstr(to_off(name_rva)))
            d += size
    errors = [f"imports {dll}, the DLL runtime (install the Visual C++ Redistributable)"
              for dll in dlls if dll.lower().startswith(WINDOWS_NO_DLLS)]
    return f"imports {', '.join(dlls)}", errors


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: ci.sh deps BINARY ASSET")
    path, asset = sys.argv[1], sys.argv[2]
    b = Binary(path)
    if asset == "luminex-linux-arm64":
        summary, errors = check_linux_arm(b)
    elif asset.startswith("luminex-linux-"):
        summary, errors = check_linux(b)
    elif asset.startswith("luminex-macos-"):
        summary, errors = check_macos(b)
    elif asset.startswith("luminex-windows-"):
        summary, errors = check_windows(b)
    else:
        sys.exit(f"{asset}: not a release binary's name")
    print(f"{asset}: {summary}")
    for e in errors:
        print(f"{asset}: {e}", file=sys.stderr)
    if errors:
        sys.exit(f"{asset} needs more from the system than the release notes promise")


if __name__ == "__main__":
    main()
PY
}

cmd=${1:-}
shift || true
case "$cmd" in
    clang|musl|fetch-net|pgo-train|isa|name|net|simd|android|sde|dev-release|deps|bench-line) "cmd_${cmd//-/_}" "$@" ;;
    *) sed -n '2,18p' "$0" >&2; exit 2 ;;
esac
