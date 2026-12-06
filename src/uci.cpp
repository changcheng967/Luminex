#ifdef _MSC_VER
#pragma warning(disable: 4459) // variable shadowing - intentional for pos parameter
#endif
#include "luminex.h"
#include "book.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <chrono>
#include <expected>
#include <optional>
#include <format>
#include <iterator>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <atomic>
#include <memory>
#include <mutex>
#include <cstdio>
#include <fstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX   // no min and max macros: they would break std::min and std::max
#endif
#include <windows.h>
#include <process.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace luminex {

// The GUI's stop request - defined in search.cpp
extern std::atomic<bool> g_stop_requested;

// Per-root-move perft counts; defined at the end of this file (used by "go perft")
uint64_t perft_divide(Position& pos, Depth depth);

// Position for UCI
static Position pos;
static constexpr const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
int g_search_depth = 0;
int g_nodes_per_move = 0;  // NodesPerMove: >0 = fixed-node search (SPSA tuning, no clock forfeits)

// Search thread management: one search thread at a time, on a large stack (SearchThread, luminex.h)
static SearchThread search_thread;
static std::mutex io_mutex;

// NNUE network selection. The net loads lazily at isready/go so that a GUI's
// NNUEFile setoption (sent between uci and isready) wins over the default.
static std::string g_net_option;      // NNUEFile value; empty = DEFAULT_NET
static bool g_net_attempted = false;  // load already tried for this setting
static bool g_use_nnue = true;

// Directory of the running binary (with trailing separator), or "" if unknown.
static std::string executable_dir() {
    std::string path;
#if defined(_WIN32)
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) path.assign(buf, n);
#elif defined(__APPLE__)
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) path = buf;
#elif defined(__linux__)
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) path.assign(buf, size_t(n));
#endif
    size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? std::string() : path.substr(0, cut + 1);
}

static bool file_readable(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

// A net name resolves as given (relative to the working directory), then
// next to the engine binary. Returns "" if neither exists.
static std::string resolve_net_path(const std::string& name) {
    if (name.empty()) return {};
    if (file_readable(name)) return name;
    bool absolute = name[0] == '/' || name[0] == '\\' || (name.size() > 1 && name[1] == ':');
    if (!absolute) {
        std::string dir = executable_dir();
        if (!dir.empty() && file_readable(dir + name)) return dir + name;
    }
    return {};
}

// Check for stop command - simply check the atomic flag
bool check_for_stop_command() {
    return stop.load(std::memory_order_seq_cst);
}

// Thread-safe output
static void safe_output(const std::string& msg) {
    std::lock_guard<std::mutex> lock(io_mutex);
    std::cout << msg << std::flush;
}

// Thread-safe output for search.cpp (exports the mutex functionality)
void uci_safe_output(const std::string& msg) {
    safe_output(msg);
}

// Forward declaration
static void search_worker(Position pos_copy, SearchBudget request);

// Wait for search thread to finish
static void wait_for_search_thread() {
    if (search_thread.joinable()) search_thread.join();
}

// End the search, if one runs, and wait for it. Both stop flags are set: the
// search reads stop alone, and g_stop_requested releases a reply that waits
// for ponderhit or stop (hold_reply), for a GUI that sends position without
// stop.
static void end_search() {
    stop.store(true, std::memory_order_seq_cst);
    g_stop_requested = true;
    wait_for_search_thread();
    g_stop_requested = false;
    stop.store(false, std::memory_order_seq_cst);
}

// Launch the search on its own thread with a large stack, on every platform: the
// default for secondary threads (1 MiB on Windows, 512 KiB on macOS) is too small
static void launch_search_thread(const Position& pos, const SearchBudget& request) {
    wait_for_search_thread();
    // The copy of the position (~230 KB) is made on the heap, not on this thread's
    // stack, which may be as small as a default secondary thread's
    auto copy = std::make_shared<Position>(pos);
    search_thread = SearchThread([copy, request] { search_worker(*copy, request); });
}

// The legal move a coordinate move names (from, to, the promotion piece or
// PT_NONE), or MOVE_NONE. Castling may also be written as the king taking its
// own rook (e1h1, e8a8), as Polyglot books always write it: the rook's corner
// is one file past g, two before c. The position command and the opening book
// both read moves through this.
static Move find_legal_move(Position& pos, Square from, Square to, PieceType promo_pt) {
    ScoredMove legal_moves[MAX_MOVES];
    ScoredMove* legal_end = generate<MOVES_LEGAL>(pos, legal_moves);
    for (ScoredMove* it = legal_moves; it != legal_end; ++it) {
        const bool rook_square_castle = it->move.is_castling()
            && to == Square(it->move.to() + (file_of(it->move.to()) == 6 ? 1 : -2));
        if (it->move.from() != from || (it->move.to() != to && !rook_square_castle)) continue;
        if (promo_pt != PT_NONE ? it->move.is_promotion() && it->move.promotion_type() == promo_pt
                                : !it->move.is_promotion())
            return it->move;
    }
    return MOVE_NONE;
}

// Worker function that runs search in a separate thread
static void search_worker(Position pos_copy, SearchBudget request) {
    // The search runs in its own thread → its thread-local NNUE accumulator is empty.
    // Seed it here (the main thread's Position::set refreshed only the main thread's).
    if (nnue::loaded()) nnue::refresh(pos_copy);

    // The book answers a search whose move is to be played. An infinite search
    // is an analysis, which must show its search; searchmoves limits the moves
    // the book does not know about, and a mate search asks for a proof. A
    // ponder search keeps the book: its move is played at the ponderhit, and
    // until then no info lines appear.
    const bool book_answers = !request.infinite && request.search_moves.empty() && !request.mate;
    const std::string book_move_str = book_answers ? g_book.probe(pos_copy) : std::string();
    Move best_move = MOVE_NONE;

    if (!book_move_str.empty()) {
        // Convert UCI string to Move
        Square from = Square((book_move_str[1] - '1') * 8 + (book_move_str[0] - 'a'));
        Square to = Square((book_move_str[3] - '1') * 8 + (book_move_str[2] - 'a'));
        PieceType promo_pt = PT_NONE;
        if (book_move_str.length() > 4) {
            switch (book_move_str[4]) {
                case 'q': promo_pt = QUEEN; break;
                case 'r': promo_pt = ROOK; break;
                case 'b': promo_pt = BISHOP; break;
                case 'n': promo_pt = KNIGHT; break;
            }
        }
        best_move = find_legal_move(pos_copy, from, to, promo_pt);
    }

    const bool from_book = best_move != MOVE_NONE;
    if (!from_book)
        best_move = search(pos_copy, request);

    // A ponder or infinite search replies only on ponderhit or stop, however
    // early its move was ready (a book move, a forced mate, the depth limit)
    hold_reply(request);
    if (!from_book)
        report_after_hit(pos_copy);
    finish_clock(request);

    // Extract ponder move from TT (opponent's expected response)
    Move ponder_move = MOVE_NONE;
    if (best_move != MOVE_NONE) {
        if (pos_copy.do_move(best_move)) {
            bool found;
            TTEntry* tte = TT.probe(pos_copy.key(), found);
            if (found && tte->move() != MOVE_NONE) {
                // The TT move may come from a colliding position: print it only
                // if it is a legal reply here.
                Move pm = tte->move();
                ScoredMove replies[MAX_MOVES];
                ScoredMove* replies_end = generate<MOVES_LEGAL>(pos_copy, replies);
                for (ScoredMove* it = replies; it != replies_end; ++it)
                    if (it->move == pm) { ponder_move = pm; break; }
            }
        }
    }

    // Output best move directly from search thread (thread-safe)
    std::string line;
    if (best_move != MOVE_NONE) {
        line = std::format("bestmove {}", best_move);  // uses std::formatter<luminex::Move>
        if (ponder_move != MOVE_NONE) {
            std::format_to(std::back_inserter(line), " ponder {}", ponder_move);
        }
        line += "\n";
    } else {
        line = "bestmove 0000\n";
    }
    safe_output(line);

    ponder_mode.store(false, std::memory_order_relaxed);
}

// Load the network file `name` (resolved as resolve_net_path does), saying
// why when it cannot.
static bool load_net_file(const std::string& name) {
    std::string path = resolve_net_path(name);
    if (path.empty()) {
        safe_output("info string NNUEFile " + name + " not found\n");
        return false;
    }
    if (!nnue::load(path)) {
        safe_output("info string NNUE network " + path + " failed to load\n");
        return false;
    }
    return true;
}

// The default network: the one built into the binary, or for a build without
// one, the DEFAULT_NET file in the working directory or next to the binary.
static bool load_default_net() {
    if (nnue::has_embedded()) {
        if (nnue::load_embedded()) return true;
        safe_output("info string the built-in NNUE network failed to load\n");
    }
    std::string path = resolve_net_path(nnue::DEFAULT_NET);
    if (path.empty()) return false;
    if (!nnue::load(path)) {
        safe_output("info string NNUE network " + path + " failed to load\n");
        return false;
    }
    return true;
}

// Load the configured net unless that was already tried for the current
// setting; force reloads even when a net is loaded (a new NNUEFile value).
// Whether a load is due is whether the setting was tried, not whether some
// net is loaded: a file named while UseNNUE is off is loaded when it is
// switched on. NNUEFile empty or at its default name selects the default
// network; any other value names a file. A file that will not load leaves the
// net in use in place, or the default when there is none yet. Search state
// learned under the previous eval is cleared on every successful load.
static void ensure_net_loaded(bool force = false) {
    if (!g_use_nnue) return;
    if (!force && g_net_attempted) return;
    g_net_attempted = true;

    const bool wants_default = g_net_option.empty() || g_net_option == nnue::DEFAULT_NET;
    bool ok = !wants_default && load_net_file(g_net_option);
    if (!ok && (wants_default || !nnue::loaded())) ok = load_default_net();
    if (ok) {
        TT.clear();
        TT.new_search();
        clear_correction_history();
        clear_search_history();
        nnue::refresh(pos);  // pos was set before this net existed
        return;
    }
    if (!nnue::loaded())
        safe_output("info string no NNUE network loaded, using the classical evaluation\n");
}

// The net's load report, printed by the commands that use the net (go, eval,
// nnuecheck, ...) rather than at the load: see nnue::take_report
static void print_net_report() {
    if (const std::string report = nnue::take_report(); !report.empty())
        safe_output(report);
}

// luminex nnuecheck [NETFILE]: the nnuecheck command from the command line,
// with NETFILE or the default network (the built-in one, or the file of its
// name) loaded as NNUEFile would load it. True when every level agrees.
bool run_nnuecheck(const std::string& net_file) {
    g_net_option = net_file;
    g_net_attempted = false;
    ensure_net_loaded(true);
    print_net_report();
    std::string report;
    const bool ok = nnue::check_simd(report);
    safe_output(report + "\n");
    return ok;
}

// The engine's spin options: name, default, range, and what setting one does.
// This table is the one place they are declared: "uci" prints it, and
// "setoption" clamps a value into the declared range before applying it, so
// the range a GUI is shown is the range that takes effect. (The search
// constants exposed for SPSA tuning have their own table, SPSA_OPTIONS.)
struct SpinOption {
    const char* name;
    int def, min, max;
    void (*apply)(int value);
};

// Hash: a size the machine will not give leaves the table resize could keep
// (the old one, or none), and the GUI is told which
static void set_hash(int mb) {
    const size_t in_use = TT.resize(size_t(mb));
    if (in_use != size_t(mb))
        safe_output(in_use ? std::format("info string Hash {} MB cannot be allocated; the table stays at {} MB\n", mb, in_use)
                           : std::format("info string Hash {} MB cannot be allocated\n", mb));
}

static const SpinOption SPIN_OPTIONS[] = {
    {"Hash",          int(TranspositionTable::DEFAULT_MB), 1, 1048576, [](int v) { set_hash(v); }},
    {"Threads",       1, 1, 64,                               [](int v) { num_threads = v; }},
    {"MultiPV",       SearchParams{}.multi_pv, 1, 256,        [](int v) { params.multi_pv = v; }},
    {"Contempt",      SearchParams{}.contempt, -1000, 1000,   [](int v) { params.contempt = v; }},
    {"Move Overhead", SearchParams{}.move_overhead_ms, 0, 5000, [](int v) { params.move_overhead_ms = v; }},
    {"TimeSchedule",  SearchParams{}.time_schedule, 0, 2,     [](int v) { params.time_schedule = v; }},
    {"TimeStability", SearchParams{}.time_stability, 0, 1,    [](int v) { params.time_stability = v; }},
    {"TimeZeroInc",   SearchParams{}.time_zero_inc, 0, 1,     [](int v) { params.time_zero_inc = v; }},
    {"TimeMovesToGo", SearchParams{}.time_moves_to_go, 0, 1,  [](int v) { params.time_moves_to_go = v; }},
    {"TimeLag",       SearchParams{}.time_lag, 0, 1,          [](int v) { params.time_lag = v; }},
    {"SyzygyProbeDepth", SearchParams{}.tb_probe_depth, 1, 100, [](int v) { params.tb_probe_depth = v; }},
    {"SyzygyProbeLimit", SearchParams{}.tb_probe_limit, 0, 7,   [](int v) { params.tb_probe_limit = v; }},
    {"SearchDepth",   0, 0, 30,                               [](int v) { g_search_depth = v; }},
    {"NodesPerMove",  0, 0, 100000000,                        [](int v) { g_nodes_per_move = v; }},
};

// Option names, and the values of check options, are not case sensitive (UCI)
static bool iequals(std::string_view a, std::string_view b) {
    return std::ranges::equal(a, b, [](unsigned char x, unsigned char y) { return std::tolower(x) == std::tolower(y); });
}

// The option of table (SPIN_OPTIONS or SPSA_OPTIONS) called name, or null
template <class Option, size_t N>
static const Option* find_option(const Option (&table)[N], const std::string& name) {
    for (const Option& o : table)
        if (iequals(name, o.name)) return &o;
    return nullptr;
}

void handle_uci() {
    init_evaluation();
    // Development builds report their build id (CMake's LUMINEX_BUILD_ID,
    // e.g. dev-20261112-d4774f1a) in place of the version
#ifdef LUMINEX_BUILD_ID
    safe_output("id name " + std::string(ENGINE_NAME) + " " + LUMINEX_BUILD_ID + "\n");
#else
    safe_output("id name " + std::string(ENGINE_NAME) + " " + ENGINE_VERSION + "\n");
#endif
    safe_output("id author " + std::string(ENGINE_AUTHOR) + "\n");
    for (const SpinOption& o : SPIN_OPTIONS)
        safe_output(std::format("option name {} type spin default {} min {} max {}\n", o.name, o.def, o.min, o.max));
    safe_output("option name Ponder type check default false\n");
    safe_output("option name UCI_ShowWDL type check default false\n");
    safe_output("option name Clear Hash type button\n");
    safe_output("option name BookFile type string default <empty>\n");
    safe_output("option name SyzygyPath type string default <empty>\n");
    // Search constants (SPSAParams, luminex.h), exposed for OpenBench SPSA tuning
    {
        const SPSAParams& sp = SPSAParams::get();
        for (const SPSAOption& o : SPSA_OPTIONS)
            safe_output(std::format("option name {} type spin default {} min {} max {}\n",
                                    o.name, sp.*o.field, o.min, o.max));
    }
    // UCI_Chess960 is deliberately not advertised: castling is implemented
    // for standard chess only.
    // NNUE evaluation; without a loadable net the engine uses the HCE and says so.
    safe_output("option name UseNNUE type check default true\n");
    safe_output(std::string("option name NNUEFile type string default ") + nnue::DEFAULT_NET + "\n");
    // The universal x86-64 build picks its network kernels for the CPU; this
    // forces a lower level, for testing (one the CPU lacks gives the best below it).
    if (nnue::simd_dispatch()) {
        std::string opt = "option name SimdLevel type combo default auto var auto";
        for (const std::string& level : nnue::simd_levels()) opt += " var " + level;
        safe_output(opt + "\n");
    }
    safe_output("uciok\n");
}

void handle_ucinewgame() {
    TT.clear();
    TT.new_search();
    clear_correction_history();
    clear_search_history();
    clear_clock_lag();
    pos.set(START_FEN);
}

// "position (startpos | fen <FEN>) [moves <move>...]". A FEN the position
// refuses (Position::set) leaves the position as it was, and so do the moves
// after it.
void handle_position(Position& pos, const std::string& cmd) {
    std::istringstream ss(cmd);
    std::string token, kind, fen;
    ss >> token >> kind;   // "position", then startpos or fen
    while (ss >> token && token != "moves")
        fen += (fen.empty() ? "" : " ") + token;
    if (kind == "startpos" && fen.empty()) {
        fen = START_FEN;
    } else if (kind != "fen" || fen.empty()) {
        safe_output("info string position needs startpos or fen <FEN>; the position is unchanged\n");
        return;
    }

    std::string why;
    if (!pos.set(fen, &why)) {
        safe_output("info string invalid FEN (" + why + "); the position is unchanged\n");
        return;
    }

    // The moves, after "moves" (the stream has failed when there is none). A
    // game of any length fits: compact_history drops what no later position reads.
    std::string move_str;
    while (ss >> move_str) {
        pos.compact_history();
        Move matched = MOVE_NONE;
        if (move_str.length() >= 4) {
            Square from = Square((move_str[1] - '1') * 8 + (move_str[0] - 'a'));
            Square to = Square((move_str[3] - '1') * 8 + (move_str[2] - 'a'));

            PieceType promo_pt = PT_NONE;
            if (move_str.length() > 4) {
                switch (std::tolower(static_cast<unsigned char>(move_str[4]))) {
                    case 'q': promo_pt = QUEEN; break;
                    case 'r': promo_pt = ROOK; break;
                    case 'b': promo_pt = BISHOP; break;
                    case 'n': promo_pt = KNIGHT; break;
                }
            }
            matched = find_legal_move(pos, from, to, promo_pt);
        }

        // Stop at the first unplayable move and keep the position reached;
        // resetting to the start position would search a different game.
        if (matched == MOVE_NONE || !pos.do_move(matched)) {
            safe_output("info string illegal move " + move_str +
                        " in position command; it and later moves were ignored\n");
            return;
        }
    }
}

// The number after a "go" token. It is read as text, so a malformed value
// (taken as 0) cannot stop the tokens after it from being read, and one out of
// range saturates instead of failing the stream.
static long long go_number(std::istringstream& ss) {
    std::string text;
    ss >> text;
    char* end = nullptr;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    return end == text.c_str() ? 0 : v;
}

static int go_int(std::istringstream& ss) {
    return int(std::clamp<long long>(go_number(ss), INT_MIN, INT_MAX));
}

// A token after "searchmoves": nullopt when it is not written as a move
// (four or five characters: from, to, a promotion piece), which ends the
// list; MOVE_NONE when it is written as one but no legal move here matches;
// else the move
static std::optional<Move> go_move(Position& pos, const std::string& token) {
    if (token.size() != 4 && token.size() != 5) return std::nullopt;
    for (int i : {0, 2})
        if (token[i] < 'a' || token[i] > 'h' || token[i + 1] < '1' || token[i + 1] > '8') return std::nullopt;
    PieceType promo_pt = PT_NONE;
    if (token.size() == 5) {
        switch (std::tolower(static_cast<unsigned char>(token[4]))) {
            case 'q': promo_pt = QUEEN; break;
            case 'r': promo_pt = ROOK; break;
            case 'b': promo_pt = BISHOP; break;
            case 'n': promo_pt = KNIGHT; break;
            default: return std::nullopt;
        }
    }
    return find_legal_move(pos, Square((token[1] - '1') * 8 + (token[0] - 'a')),
                           Square((token[3] - '1') * 8 + (token[2] - 'a')), promo_pt);
}

void handle_go(Position& pos, const std::string& cmd) {
    // A "go" while a search runs (outside the protocol, but tools send it) ends
    // that search first: waiting for it to end by itself would block this reader
    // for ever behind a "go infinite", so no "stop" could be read.
    stop.store(true, std::memory_order_seq_cst);
    g_stop_requested = true;
    wait_for_search_thread();
    // The stop flags are cleared here, before the search thread starts, not by
    // the search itself: a "stop" read between the launch and the search's first
    // line would otherwise be erased, and a "go infinite" would never end.
    g_stop_requested = false;
    stop.store(false, std::memory_order_seq_cst);

    // "go perft <depth>": per-root-move node counts, then the total. No
    // search state is touched, so no TT reset and no search thread.
    {
        std::istringstream ps(cmd);
        std::string t;
        ps >> t;  // "go"
        if (ps >> t && t == "perft") {
            int d = 0;
            ps >> d;
            if (d >= 1 && d <= 8) {
                uint64_t total = perft_divide(pos, Depth(d));
                safe_output("total " + std::to_string(total) + "\n");
            } else {
                safe_output("info string go perft needs a depth 1-8\n");
            }
            return;
        }
    }

    // A GUI may send go without isready; the net must be in place either way.
    ensure_net_loaded();
    print_net_report();

    TT.new_search();

    // The go tokens. Only the side to move's clock is kept: the search never
    // needs the opponent's.
    std::istringstream ss(cmd);
    std::string token;
    SearchBudget request;
    int wtime = 0, btime = 0, winc = 0, binc = 0;
    bool in_searchmoves = false;   // "searchmoves" takes the moves after it, up to the next keyword
    while (ss >> token) {
        if (in_searchmoves) {
            if (const std::optional<Move> m = go_move(pos, token)) {
                if (*m == MOVE_NONE)
                    safe_output("info string searchmoves: " + token + " is not a legal move here; ignored\n");
                else if (std::find(request.search_moves.begin(), request.search_moves.end(), *m)
                         == request.search_moves.end())
                    request.search_moves.push_back(*m);
                continue;
            }
            in_searchmoves = false;
        }
        if (token == "depth") request.max_depth = go_int(ss);
        else if (token == "nodes") request.max_nodes = uint64_t(std::max(0LL, go_number(ss)));
        else if (token == "movetime") request.move_time_ms = go_int(ss);
        else if (token == "infinite") request.infinite = true;
        else if (token == "ponder") request.ponder = true;
        else if (token == "wtime") wtime = go_int(ss);
        else if (token == "btime") btime = go_int(ss);
        else if (token == "winc") winc = go_int(ss);
        else if (token == "binc") binc = go_int(ss);
        else if (token == "movestogo") request.moves_to_go = go_int(ss);
        else if (token == "mate") request.mate = std::max(0, go_int(ss));
        else if (token == "searchmoves") in_searchmoves = true;
    }
    const bool white = pos.side_to_move() == WHITE;
    request.clock_ms = white ? wtime : btime;
    request.increment_ms = white ? winc : binc;

    // SearchDepth / NodesPerMove (options): a fixed depth or node count in
    // place of the clock, move time and "infinite" the GUI sent. A fixed depth
    // gives truly equal-depth matches (no speed advantage); a fixed node count
    // tunes without clock forfeits under CPU contention.
    if (g_search_depth > 0 || g_nodes_per_move > 0) {
        if (g_search_depth > 0) request.max_depth = g_search_depth;
        if (g_nodes_per_move > 0) request.max_nodes = uint64_t(g_nodes_per_move);
        request.clock_ms = request.increment_ms = 0;
        request.move_time_ms = 0;
        request.infinite = false;
    }

    // A go with no limit and neither side's clock searches until "stop"
    if (!request.max_depth && !request.max_nodes && !request.move_time_ms && !request.mate && !request.infinite &&
        wtime == 0 && btime == 0)
        request.infinite = true;

    // Set ponder mode if go ponder. A ponderhit read while no search ran (one
    // that crossed an early reply) must not count for this search.
    ponderhit_received.store(false, std::memory_order_relaxed);
    ponder_mode.store(request.ponder, std::memory_order_relaxed);

    // The search runs on its own thread (SearchThread: a large stack)
    launch_search_thread(pos, request);
}

// A spin option's value as std::stoi reads it (leading blanks, a sign, digits;
// anything after them ignored), or why it is not one.
static std::expected<int, std::string> parse_spin(const std::string& value) {
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (end == value.c_str() || errno == ERANGE || parsed > INT_MAX || parsed < INT_MIN)
        return std::unexpected("'" + value + "' is not an integer");
    return int(parsed);
}

// "setoption name <name> [value <value>]". The name is the words between name
// and value, matched without regard to case; the value is the rest of the line,
// its inner blanks kept (a path may hold several). A spin option's value is
// clamped into its declared range; one that is not an integer is reported and
// the option left as it was. A name the engine does not declare is reported
// and ignored. Every option but Ponder sets something a search reads (the
// table, the network, the book, the search's parameters) or starts from (the
// limits go applies), so a search still running is ended before the option is
// applied, as position ends it.
void handle_setoption(const std::string& cmd) {
    std::istringstream ss(cmd);
    std::string token, name, value;
    ss >> token >> token;   // "setoption", "name"
    while (ss >> token && token != "value")
        name += (name.empty() ? "" : " ") + token;
    if (ss) {   // stopped at "value"
        std::getline(ss, value);
        const size_t first = value.find_first_not_of(" \t");
        value = first == std::string::npos ? std::string()
                                           : value.substr(first, value.find_last_not_of(" \t") - first + 1);
    }

    // A spin option's value clamped into [min, max], or none (reported)
    const auto spin_value = [&](int min, int max) -> std::optional<int> {
        const std::expected<int, std::string> spin = parse_spin(value);
        if (!spin) {
            safe_output("info string option " + name + ": " + spin.error() + "; left unchanged\n");
            return std::nullopt;
        }
        return std::clamp(*spin, min, max);
    };

    if (const SpinOption* o = find_option(SPIN_OPTIONS, name)) {
        if (const std::optional<int> v = spin_value(o->min, o->max)) {
            end_search();
            o->apply(*v);
        }
    } else if (const SPSAOption* o = find_option(SPSA_OPTIONS, name)) {
        if (const std::optional<int> v = spin_value(o->min, o->max)) {
            end_search();
            SPSAParams::get().*o->field = *v;
            if (o->field == &SPSAParams::lmr_scale_quiet)
                init_search_params();  // the reduction table is derived from it
        }
    } else if (iequals(name, "Ponder")) {
        // The GUI's permission to ponder: it starts each ponder search (go ponder)
    } else if (iequals(name, "UCI_ShowWDL")) {
        end_search();
        params.show_wdl = iequals(value, "true");
    } else if (iequals(name, "Clear Hash")) {
        end_search();
        TT.clear();
    } else if (iequals(name, "BookFile")) {
        end_search();
        g_book_path = value;
        if (value.empty() || value == "<empty>")
            g_book.close();
        else if (!g_book.open(value.c_str()))
            safe_output("info string BookFile " + value + " is not a Polyglot book that can be opened; no book\n");
    } else if (iequals(name, "UseNNUE")) {
        const bool on = iequals(value, "true");
        if (on != g_use_nnue) {
            // The hash table keeps every node's raw eval, and the search reads
            // it back as that node's static eval and its children's: evals of
            // the other evaluator would steer the search after the switch.
            // Clear what was learned under it, as a network load does.
            end_search();
            TT.clear();
            TT.new_search();
            clear_correction_history();
            clear_search_history();
            g_use_nnue = on;
            nnue::set_enabled(on);
            ensure_net_loaded();   // a network named while UseNNUE was off loads now
        }
    } else if (iequals(name, "NNUEFile")) {
        // Every value loads now (once UseNNUE is on), the empty one too: it
        // selects the default network, which must replace a file loaded under
        // an earlier value.
        end_search();
        g_net_option = (value == "<empty>") ? std::string() : value;
        g_net_attempted = false;
        ensure_net_loaded(true);
    } else if (iequals(name, "SimdLevel")) {
        // The network's dense layers are rearranged for the new kernels, so
        // no search may be reading them.
        end_search();
        std::string level = value;
        std::transform(level.begin(), level.end(), level.begin(),
                       [](unsigned char ch) { return char(std::tolower(ch)); });
        safe_output("info string " + nnue::set_simd_level(level) + "\n");
    } else if (iequals(name, "SyzygyPath")) {
        end_search();
        const int files = tb::init(value);
        safe_output(std::format("info string {} endgame table files, up to {} men\n", files, tb::max_men()));
    } else {
        safe_output("info string no option named " + name + "; ignored\n");
    }
}

void uci_loop() {
    std::string line;

    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;

        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            handle_uci();
        } else if (cmd == "isready") {
            // While a search thread exists (running, or done and not yet
            // joined), the network and the table are its: go loaded the
            // network before starting it, and the search allocates the table
            // when it starts. Setting either up from here too would race with it.
            if (!search_thread.joinable()) {
                ensure_net_loaded();
                TT.ensure_allocated();
            }
            safe_output("readyok\n");
        } else if (cmd == "ucinewgame") {
            end_search();
            handle_ucinewgame();
        } else if (cmd == "position") {
            end_search();
            handle_position(pos, line);
        } else if (cmd == "go") {
            handle_go(pos, line);
        } else if (cmd == "setoption") {
            handle_setoption(line);
        } else if (cmd == "stop") {
            // Not joined here: the search thread sees the flags, ends and
            // replies by itself.
            stop.store(true, std::memory_order_seq_cst);
            g_stop_requested = true;
        } else if (cmd == "ponderhit") {
            // Opponent played the expected move - switch from ponder to normal mode
            ponderhit_received.store(true, std::memory_order_relaxed);
        } else if (cmd == "quit") {
            stop.store(true, std::memory_order_seq_cst);
            g_stop_requested = true;
            wait_for_search_thread();
            if (nnue::loaded()) nnue::print_stats();
            break;
        } else if (cmd == "d") {
            safe_output(pos.fen() + "\n");
        } else if (cmd == "tbprobe") {
            // The endgame tables' WDL and DTZ of the current position (the reader's tests)
            end_search();
            std::string out = "tbprobe none";
            if (popcount(pos.pieces()) <= tb::max_men() && !pos.castling_rights()) {
                bool wdl_ok = false, dtz_ok = false;
                const int wdl = tb::probe_wdl(pos, wdl_ok);
                const int dtz = wdl_ok ? tb::probe_dtz(pos, dtz_ok) : 0;
                if (wdl_ok)
                    out = std::format("tbprobe wdl {} dtz {}", wdl, dtz_ok ? std::to_string(dtz) : std::string("none"));
            }
            safe_output(out + "\n");
        } else if (cmd == "nnuecheck") {
            // Every kernel level the CPU supports must evaluate a fixed set of
            // games alike (nnue::check_simd); not during a search.
            end_search();
            ensure_net_loaded();
            print_net_report();
            std::string report;
            nnue::check_simd(report);
            safe_output(report + "\n");
        } else if (cmd == "eval") {
            // Static eval of the current position (NNUE if enabled, else HCE),
            // side-to-move-relative cp. Used to validate the NNUE inference
            // against the Python trainer's eval.
            ensure_net_loaded();
            print_net_report();
            Value v = evaluate(pos, false);
            std::string out = "eval cp " + std::to_string(int(v));
            safe_output(out + "\n");
        } else if (cmd == "relrows") {
            // relrows [0|1]: gen768t's relation rows of the current position (debugging; 1 = all pawn pairs)
            int ppm = 0;
            ss >> ppm;
            safe_output(nnue::relation_rows(pos, ppm));
        } else if (cmd == "lanes") {
            // the feature-layer lanes the forward pass reads for the current position (debugging)
            ensure_net_loaded();
            print_net_report();
            safe_output(nnue::lane_dump(pos));
        } else if (cmd == "evalbench") {
            // evalbench [N]: N raw evaluate() calls on the current position, a
            // million when N is not given (roofline probe — measures the eval
            // kernel ceiling, no search).
            ensure_net_loaded();
            print_net_report();
            long long n = 0;
            ss >> n;
            if (n <= 0) n = 1000000;
            auto t0 = std::chrono::steady_clock::now();
            uint32_t sink = 0;   // every call's value goes in, so none is dropped; XOR cannot overflow
            for (long long i = 0; i < n; ++i) sink ^= uint32_t(evaluate(pos, false));
            // Timed at the clock's resolution, not in whole milliseconds: a
            // short run takes less than one
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char buf[128];
            std::snprintf(buf, sizeof buf, "evalbench %lld in %.3f ms = %.0f evals/s (sink %u)\n",
                          n, s * 1000.0, s > 0 ? double(n) / s : 0.0, unsigned(sink & 1));
            safe_output(buf);
        }
    }

    // End of input: a search still running (go infinite) is stopped, not waited for
    stop.store(true, std::memory_order_seq_cst);
    g_stop_requested = true;
    wait_for_search_thread();
}

} // namespace luminex
