"""CPU lab (measurement branch cpu-lab, not for main; 2026-12-10, the main session).

On whatever CPU a GitHub runner has, build this commit several ways and time the builds against the release build in
alternating pairs, with the pinned network built in. The searches are identical (node counts are checked a pair), so
every ratio is speed only. x86-64 variants:
  univ          the release build (LUMINEX_DISPATCH: the engine for x86-64-v2, kernels per level, libc++)
  univ_jcc      + -mbranches-within-32B-boundaries (Intel's JCC-erratum mitigation; compile and LTO link)
  univ_pgo      + PGO trained here (bench + the 14 positions OpenBench's fork trains on, every native kernel level)
  univ_pgo_jcc  both
  univ_pgo_lite PGO with hot call sites inlined no more than an inline hint (-hot-callsite-threshold=325, not 3000):
                the profile's layout and branch weights without its code growth (Skylake's 1.5K-uop cache read x0.93)
  univ_pgo_mfs  PGO with cold blocks split out of hot functions (machine function splitting; Linux only)
  native        -march=native without dispatch (the engine and kernels for this CPU)
  v3, v3_chunk  x86-64-v3 builds: the AVX2 kernels' L2 in #127's pairs v in 32-input chunks
x86: Linux runners (libc++ linked in, as CI); macx86: the Intel macOS runner (the SDK's libc++, as the macOS release).
aarch64 variants: base (armv8.2-a+dotprod), pgo, native.
usage: cpu_lab.py x86|macx86|arm   (results to stdout and $GITHUB_STEP_SUMMARY)"""
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time

ARCH = sys.argv[1]
CXX = os.environ.get("CXX", "clang++")
PROFDATA = (shutil.which("llvm-profdata-23") or shutil.which("llvm-profdata")
            or os.path.join(os.path.dirname(CXX), "llvm-profdata"))   # Homebrew's LLVM sits beside its clang
ROOT = os.getcwd()
PGO_NODES = 300000
PGO_FENS = [  # OpenBench's fork (Client/utils.py): positions of Luminex's own games, middlegame to endgame
    'r2n1rk1/ppq1ppbp/6p1/1PP2n2/Q1Pp3P/5B2/PB1NPP2/R3K2R w KQ - 1 15',
    'r2qkb1r/1pp1pppp/p1n2n2/3p1b2/P2P4/2P2N2/1P2PPPP/RNBQKB1R w KQkq - 1 6',
    'r3k2r/pp1nqp2/2pbpnpp/3p4/2PP4/N2QP3/PP1N1PPP/R1B2RK1 w kq - 4 12',
    'r3k1nr/pp1n1pp1/1qp1b3/2b1p2p/2B5/P3PN2/1PQN1PPP/R1B1K2R b KQkq - 3 10',
    'rnbqkb1r/p4ppp/2p1pn2/1p1p4/2P5/1P3NP1/P2PPPBP/RNBQK2R w KQkq - 0 6',
    '3r1r2/2qbb2k/1pp1p2p/p1n1Ppp1/2PN1P2/4QBPP/P3P3/B1R2RK1 b - - 0 24',
    'rnb1k2r/pp2bpp1/2pp1nqp/4p3/4P3/1BNP1Q2/PPP1NPPP/R1B1K2R b KQkq - 4 9',
    'r1bqkb1r/p3pppp/n1p2n2/3p4/P7/2P2N2/1P1NPPPP/R1BQKB1R w KQkq - 0 8',
    '8/2b1k3/p1p2p2/n1Pp1p1p/P2P3P/2RNrNP1/r4PK1/1R6 w - - 4 45',
    '1k1r3r/1p3pp1/p2n4/3pN2p/P2PpP2/1Pq1P2P/6P1/R2Q1RK1 w - - 1 21',
    'r4rk1/1ppn2bp/p3q1p1/P3pp2/4P3/2P1B3/1PQN1PPP/R4RK1 w - - 0 17',
    '8/pp4k1/2p2np1/q2p3p/3P1QbP/2P2NP1/PP3P2/6K1 w - - 0 37',
    '4r1k1/p5p1/7p/1bP1Bp2/5P2/8/6PP/4R1K1 b - - 0 39',
    '8/1p3k2/4p1p1/3p4/p2B2PP/P4PK1/1P6/3b4 w - - 18 62',
]
TIME_FENS = [  # other positions for the timing
    'r1b2rk1/2p1qpp1/2pp1n1p/p7/Pb2PB2/2NB4/1PP2PPP/R2Q1RK1 w - - 0 13',
    'r1bqkb1r/p1p3pp/2n2p2/2p5/3pP3/BP1P1NP1/P4P1P/RN1QK2R w KQkq - 3 11',
    'r2qkbr1/1p1n1p2/4pp2/pPp2b1p/N1B5/P3PN2/3P1PPP/R2Q1RK1 w q - 4 13',
    '2kr1b1r/pppqp1pp/2n2p1n/3p1b2/3P1N2/1PN2PP1/P1P1P1BP/R1BQ1RK1 w - - 0 10',
    'r1b4r/1pp1k1pp/3b1n2/pP3p2/PnPNp3/4P3/1B1NBPPP/R3K2R w KQ - 1 15',
    'rnb1kbnr/ppp3p1/8/4ppNp/4P3/2P2P2/PP4PP/RNB1KB1R b KQ - 0 8',
    '2r1k2r/p1qp1p2/4p2p/1P2P1p1/Pb5P/2p1BR2/2Q2PP1/3R2K1 w k - 1 27',
    'r1b3k1/3n1p1p/2p1p1p1/P2pP3/3P4/1N4PP/1r2B1P1/1R2R1K1 b - - 3 28',
]
TIME_NODES = 150000
ROUNDS = 10


def log(msg):
    print(msg, flush=True)


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE,
                              text=True).stdout.strip()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name") or line.startswith("Model") or line.startswith("CPU part"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def build(name, cxxflags="", ldflags="", extra=()):
    d = os.path.join(ROOT, "lab-" + name)
    common = ["cmake", "-S", ROOT, "-B", d, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=" + CXX,
              "-DLUMINEX_EMBED_PINNED=ON"]
    if ARCH == "x86":   # libc++ everywhere, as CI (Ubuntu 22.04's libstdc++ has no C++23 <format>)
        cxx = "-stdlib=libc++ " + cxxflags
        ld = "-stdlib=libc++ -static-libstdc++ -static-libgcc -Wl,-Bstatic -lc++abi -Wl,-Bdynamic " + ldflags
        args = common + ["-DCMAKE_CXX_FLAGS=" + cxx, "-DCMAKE_EXE_LINKER_FLAGS=" + ld]
        if name.startswith("univ"):
            args += ["-DCI=ON", "-DLUMINEX_DISPATCH=ON"]
    elif ARCH == "macx86":   # the macOS release's toolchain: the SDK's libc++, ld64.lld
        cxx = "-nostdinc++ -isystem %s/usr/include/c++/v1 %s" % (os.environ["LUMINEX_SDK"], cxxflags)
        args = common + ["-DCMAKE_CXX_FLAGS=" + cxx, "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld " + ldflags]
        if name.startswith("univ"):
            args += ["-DCI=ON", "-DLUMINEX_DISPATCH=ON"]
    else:
        args = common + ["-DCMAKE_CXX_FLAGS=" + cxxflags, "-DCMAKE_EXE_LINKER_FLAGS=" + ldflags]
    args += list(extra)
    t = time.time()
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", d, "--target", "luminex"], check=True, stdout=subprocess.DEVNULL)
    log("built %-13s in %3.0f s" % (name, time.time() - t))
    return os.path.join(d, "luminex")


def uci_run(binary, fens, nodes, env=None, level=None):
    """One engine process: each position searched to `nodes`; returns (total nodes, CPU seconds)."""
    p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         bufsize=1, env=env)

    def send(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()

    send("uci")
    for line in p.stdout:
        if line.startswith("uciok"):
            break
    if level:
        send("setoption name SimdLevel value " + level)
    send("setoption name Threads value 1")
    send("setoption name Hash value 16")
    total = 0
    for fen in fens:
        send("ucinewgame")
        send("position fen " + fen)
        send("go nodes %d" % nodes)
        last = 0
        for line in p.stdout:
            t = line.split()
            if "nodes" in t:
                last = int(t[t.index("nodes") + 1])
            if line.startswith("bestmove"):
                break
        total += last
    send("quit")
    p.stdin.close()
    p.stdout.read()
    _, _, ru = os.wait4(p.pid, 0)
    return total, ru.ru_utime + ru.ru_stime


def levels_of(binary):
    out = subprocess.run([binary, "nnuecheck"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    m = re.search(r"^nnuecheck: levels (.*) \(in use: (\S+)\)$", out, re.M)
    return (m.group(1).split(), m.group(2)) if m else ([], "?")


def pgo(name, cxxflags="", ldflags="", extra=()):
    gen = build(name + "_gen", cxxflags + " -fprofile-instr-generate", ldflags + " -fprofile-instr-generate", extra)
    pdir = os.path.join(ROOT, "lab-prof-" + name)
    shutil.rmtree(pdir, ignore_errors=True)
    os.makedirs(pdir)
    env = dict(os.environ, LLVM_PROFILE_FILE=os.path.join(pdir, "%p.profraw"))
    subprocess.run([gen, "bench"], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    levels = levels_of(gen)[0] if ARCH in ("x86", "macx86") else [None]
    for level in levels:   # every kernel level this CPU runs, so none is cold in the profile
        uci_run(gen, PGO_FENS, PGO_NODES, env=env, level=level)
    prof = os.path.join(ROOT, "lab-%s.profdata" % name)
    subprocess.run([PROFDATA, "merge", "-o", prof] + [os.path.join(pdir, f) for f in os.listdir(pdir)], check=True)
    use = "-fprofile-instr-use=%s -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date" % prof
    log("trained %s on levels %s" % (name, " ".join(l for l in levels if l) or "native"))
    return use, "-fprofile-instr-use=%s" % prof


def main():
    cpu = cpu_name()
    log("CPU: %s (%s, %d logical CPUs)" % (cpu, platform.machine(), os.cpu_count()))
    bins = {}

    def try_build(name, *a, **k):   # an experimental variant that does not build is skipped, not fatal
        try:
            bins[name] = build(name, *a, **k)
        except subprocess.CalledProcessError as e:
            log("variant %s did not build (%s): skipped" % (name, e.cmd[-1] if e.cmd else "?"))

    if ARCH in ("x86", "macx86"):
        # the LTO code generation runs in lld, which takes the options as -mllvm (CMake's compiler check links
        # before CMakeLists.txt picks lld, so the variants name lld themselves)
        jcc_c = "-mbranches-within-32B-boundaries"
        jcc_l = "-fuse-ld=lld -Wl,-mllvm,-x86-branches-within-32B-boundaries"
        lite_c, lite_l = "-mllvm -hot-callsite-threshold=325", "-fuse-ld=lld -Wl,-mllvm,-hot-callsite-threshold=325"
        mfs_c = "-fsplit-machine-functions"
        mfs_l = "-fuse-ld=lld -Wl,-mllvm,-enable-split-machine-functions -Wl,-z,keep-text-section-prefix"
        bins["univ"] = build("univ")
        try_build("univ_jcc", jcc_c, jcc_l)
        use_c, use_l = pgo("univ")
        try_build("univ_pgo", use_c, use_l)
        try_build("univ_pgo_jcc", use_c + " " + jcc_c, use_l + " " + jcc_l)
        try_build("univ_pgo_lite", use_c + " " + lite_c, use_l + " " + lite_l)
        if ARCH == "x86":   # ELF only
            try_build("univ_pgo_mfs", use_c + " " + mfs_c, use_l + " " + mfs_l)
        try_build("native", extra=["-DLUMINEX_MARCH=native"])
        # the AVX2 kernels on this core: L2 in pairs (#127, made for Zen 2's one multiply pipe) v in 32-input chunks
        try_build("v3", extra=["-DLUMINEX_MARCH=x86-64-v3"])
        try_build("v3_chunk", "-DLUMINEX_NO_L2_PAIRS", extra=["-DLUMINEX_MARCH=x86-64-v3"])
        # PGO on the x86-64-v3 build (the fleet's recipe), trained on its own instrumented build: on Skylake-SP it read
        # x1.025 where the universal build's read x0.930
        v3 = ["-DLUMINEX_MARCH=x86-64-v3"]
        v3_c, v3_l = pgo("v3", extra=v3)
        try_build("v3_pgo", v3_c, v3_l, extra=v3)
        pairs = [("univ", n) for n in ("univ_jcc", "univ_pgo", "univ_pgo_jcc", "univ_pgo_lite", "univ_pgo_mfs",
                                       "native", "v3", "v3_pgo")] + [("v3", "v3_chunk"), ("v3", "v3_pgo")]
        pairs = [(a, b) for a, b in pairs if a in bins and b in bins]
        levels, in_use = levels_of(bins["univ"])
        log("kernel levels %s, in use %s" % (" ".join(levels), in_use))
    else:
        march = ["-DLUMINEX_MARCH=armv8.2-a+dotprod"]
        bins["base"] = build("base", extra=march)
        use_c, use_l = pgo("base", extra=march)
        bins["pgo"] = build("pgo", use_c, use_l, extra=march)
        bins["native"] = build("native", extra=["-DLUMINEX_MARCH=native"])
        pairs = [("base", "pgo"), ("base", "native")]
    rows = []
    for ref, name in pairs:
        logs, bad = [], 0
        for r in range(ROUNDS):
            order = (ref, name) if r % 2 == 0 else (name, ref)
            res = {k: uci_run(bins[k], TIME_FENS, TIME_NODES) for k in order}
            bad += res[ref][0] != res[name][0]
            logs.append(math.log(res[ref][1] / res[name][1]))
        m = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - m) ** 2 for x in logs) / (len(logs) - 1))
        ci = 1.96 * sd / math.sqrt(len(logs))
        rows.append((name, ref, math.exp(m), math.exp(m - ci), math.exp(m + ci), 100 * sd, bad))
        log("%-13s / %s: x%.4f (95%% %.4f .. %.4f), pair sd %.2f%%, %d pairs with other node counts" % (
            name, ref, math.exp(m), math.exp(m - ci), math.exp(m + ci), 100 * sd, bad))
    summary = ["### %s" % cpu, "", "| build | over | speed | 95% | pair sd | node mismatches |", "|---|---|---|---|---|---|"]
    summary += ["| %s | %s | x%.4f | %.4f .. %.4f | %.2f%% | %d |" % r for r in rows]
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("\n".join(summary) + "\n")


main()
