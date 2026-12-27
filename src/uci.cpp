#include "luminex.h"
#include "book.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <format>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <atomic>
#include <memory>
#include <mutex>
#include <fstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX   // no min and max macros: they would break std::min and std::max
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace luminex {

// The GUI's word to end the search, defined in search.cpp
extern std::atomic<bool> g_stop_requested;

// Per-root-move perft counts, defined in main.cpp (used by "go perft")
uint64_t perft_divide(Position& pos, Depth depth);

static Position pos;
static std::vector<Move> game;   // the moves that led to pos from the position that the GUI named
int g_search_depth = 0;
int g_nodes_per_move = 0;  // NodesPerMove: >0 = fixed-node search (SPSA tuning, no clock forfeits)

// The thread of every search, one after another (SearchThread, thread.h)
static SearchThread search_thread;
static std::mutex io_mutex;

// NNUE network selection. The net loads lazily at isready/go so that a GUI's
// NNUEFile setoption (sent between uci and isready) wins over the default.
static std::string g_net_option;      // NNUEFile value (empty = DEFAULT_NET)
static bool g_net_attempted = false;  // load already tried for this setting
static bool g_use_nnue = true;

// The file that the network in use came from, without a path for the built-in
// one. A match runner may send every option again before each game, and a load
// takes half a second, so a file that has not changed is not loaded twice.
struct NetFile {
    std::string path;
    std::uintmax_t size = 0;
    std::filesystem::file_time_type written{};
    bool operator==(const NetFile&) const = default;
};
static NetFile g_net_file;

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

void safe_output(const std::string& msg) {
    std::lock_guard<std::mutex> lock(io_mutex);
    std::cout << msg << std::flush;
}

// Tells the search to end. Both stop flags are set: a reply that waits for
// ponderhit or stop (hold_reply) is released too, for a GUI that sends
// position without stop.
static void request_stop() {
    g_stop_requested = true;
    stop = true;
}

// Ends the search, if one runs, and waits for it
static void end_search() {
    request_stop();
    search_thread.wait();
    stop = false;
    g_stop_requested = false;
}

// The legal move that text names in coordinates (e2e4, e7e8q), or MOVE_NONE.
// Castling may also be written as the king taking its own rook (e1h1, e8a8), as
// Polyglot books always write it: the rook's corner is one file past g, two
// before c.
static Move find_legal_move(const Position& pos, std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    ScoredMove moves[MAX_MOVES];
    const ScoredMove* const end = generate<MOVES_LEGAL>(pos, moves);
    for (const ScoredMove* it = moves; it != end; ++it) {
        const Move m = it->move;
        const Square corner = Square(m.to() + (file_of(m.to()) == FILE_G ? 1 : -2));
        if (to_uci_string(m) == text || (m.is_castling() && to_uci_string(Move(m.from(), corner)) == text)) return m;
    }
    return MOVE_NONE;
}

static void search_worker(Position& pos_copy, const std::vector<Move>& last_moves, SearchBudget request) {
    // The search's thread has an NNUE accumulator of its own, which holds the last search's
    // positions. Seed it here (the main thread's Position::set refreshed only the main thread's).
    if (nnue::loaded()) nnue::refresh(pos_copy);
    request.played = play_to_root(pos_copy, last_moves);

    // No book move when the GUI restricted the moves (searchmoves) or asked for a mate
    Move best_move = MOVE_NONE;
    if (request.search_moves.empty() && !request.mate) best_move = find_legal_move(pos_copy, g_book.probe(pos_copy));

    const bool from_book = best_move != MOVE_NONE;
    if (!from_book)
        best_move = search(pos_copy, request);

    // A ponder or infinite search replies only on ponderhit or stop, however
    // early its move was ready (a book move, a forced mate, the depth limit)
    hold_reply(request);
    if (!from_book)
        report_after_hit(pos_copy);
    finish_clock(request);

    // The reply expected of the opponent, from the hash table. The entry may be a
    // colliding position's, so its move is printed only if it is legal here
    std::string line = std::format("bestmove {}", best_move);   // 0000 for none
    if (best_move && pos_copy.do_move(best_move)) {
        bool found;
        const Move reply = TT.probe(pos_copy.key(), found)->move();
        if (found && pos_copy.legal(reply)) line += std::format(" ponder {}", reply);
    }
    safe_output(line + "\n");

    ponder_mode.store(false, std::memory_order_relaxed);
}

static NetFile net_file_at(const std::string& path) {
    std::error_code error;   // the size and time of a file that cannot be asked say so by their values
    return {path, std::filesystem::file_size(path, error), std::filesystem::last_write_time(path, error)};
}

// Load the network file at `path` and note it as the one in use, or say that
// it does not load.
static bool load_net_at(const std::string& path) {
    const NetFile file = net_file_at(path);   // before the load, so that a change during it is seen the next time
    if (!nnue::load(path)) {
        safe_output("info string NNUE network " + path + " failed to load\n");
        return false;
    }
    g_net_file = file;
    return true;
}

// Load the network file `name` (resolved as resolve_net_path does), saying
// why when it cannot.
static bool load_net_file(const std::string& name) {
    const std::string path = resolve_net_path(name);
    if (path.empty()) {
        safe_output("info string NNUEFile " + name + " not found\n");
        return false;
    }
    return load_net_at(path);
}

// The default network: the one built into the binary, or for a build without
// one, the DEFAULT_NET file in the working directory or next to the binary.
static bool load_default_net() {
    if (nnue::has_embedded()) {
        if (nnue::load_embedded()) {
            g_net_file = {};
            return true;
        }
        safe_output("info string the built-in NNUE network failed to load\n");
    }
    const std::string path = resolve_net_path(nnue::DEFAULT_NET);
    return !path.empty() && load_net_at(path);
}

// Whether a value of NNUEFile names the network in use, and its file is still
// the one that was loaded.
static bool names_net_in_use(const std::string& name) {
    if (!nnue::loaded()) return false;
    const bool wants_default = name.empty() || name == nnue::DEFAULT_NET;
    if (wants_default && nnue::has_embedded()) return g_net_file.path.empty();
    const std::string path = resolve_net_path(wants_default ? nnue::DEFAULT_NET : name);
    return !path.empty() && net_file_at(path) == g_net_file;
}

// Load the configured net unless that was already tried for the current
// setting, but force reloads even when a net is loaded (a new NNUEFile value).
// NNUEFile empty or at its default name selects the default network. Any
// other value names a file. A file that will not load leaves the net in use
// in place, or the default when there is none yet. Search state learned
// under the previous eval is cleared whenever the eval changes: after a load,
// and where a damaged file took the net in use with it and left none.
static void ensure_net_loaded(bool force = false) {
    if (!g_use_nnue) return;
    if (!force && (g_net_attempted || nnue::loaded())) return;
    g_net_attempted = true;

    const bool had_net = nnue::loaded();
    const bool wants_default = g_net_option.empty() || g_net_option == nnue::DEFAULT_NET;
    bool ok = !wants_default && load_net_file(g_net_option);
    if (!ok && (wants_default || !nnue::loaded())) ok = load_default_net();
    if (ok || (had_net && !nnue::loaded())) clear_learned();
    if (ok) {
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
// name) loaded as NNUEFile would load it. True when every level agrees, unless
// NETFILE did not load and the default network was looked at in its place.
bool run_nnuecheck(const std::string& net_file) {
    g_net_option = net_file;
    ensure_net_loaded(true);
    print_net_report();
    std::string report;
    const bool ok = nnue::check_simd(report);
    safe_output(report + "\n");
    return ok && names_net_in_use(net_file);
}

// The engine's spin options. "uci" prints this table and "setoption" clamps a
// value into its range, so the range a GUI is shown is the one that takes
// effect. The SPSA tuning constants have their own table, SPSA_OPTIONS.
struct SpinOption {
    const char* name;
    int def, min, max;
    void (*apply)(int value);
};

static const SpinOption SPIN_OPTIONS[] = {
    {"Hash",          int(TranspositionTable::DEFAULT_MB), 1, 1048576, [](int v) { TT.resize(size_t(v)); }},
    {"Threads",       1, 1, 64,                               [](int v) { num_threads = v; }},
    {"MultiPV",       SearchParams{}.multi_pv, 1, 256,        [](int v) { params.multi_pv = v; }},
    {"Contempt",      SearchParams{}.contempt, -1000, 1000,   [](int v) { params.contempt = v; }},
    {"Move Overhead", SearchParams{}.move_overhead_ms, 0, 5000, [](int v) { params.move_overhead_ms = v; }},
    {"SyzygyProbeDepth", SearchParams{}.tb_probe_depth, 1, 100, [](int v) { params.tb_probe_depth = v; }},
    {"SyzygyProbeLimit", SearchParams{}.tb_probe_limit, 0, 7,   [](int v) { params.tb_probe_limit = v; }},
    {"SearchDepth",   0, 0, 30,                               [](int v) { g_search_depth = v; }},
    {"NodesPerMove",  0, 0, 100000000,                        [](int v) { g_nodes_per_move = v; }},
};

static const SpinOption* find_spin_option(const std::string& name) {
    for (const SpinOption& o : SPIN_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}

static void handle_uci() {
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
    // Search constants (SPSAParams, params.h), exposed for OpenBench SPSA tuning
    for (const SPSAOption& o : SPSA_OPTIONS)
        safe_output(std::format("option name {} type spin default {} min {} max {}\n",
                                o.name, SPSAParams::get().*o.field, o.min, o.max));
    // UCI_Chess960 is deliberately not advertised: castling is implemented
    // for standard chess only.
    // NNUE evaluation. Without a loadable net the engine uses the HCE and says so.
    safe_output("option name UseNNUE type check default true\n");
    safe_output(std::string("option name NNUEFile type string default ") + nnue::DEFAULT_NET + "\n");
    // The universal builds pick their network kernels for the CPU. This
    // forces a lower level, for testing (one the CPU lacks gives the best below it).
    if (nnue::simd_dispatch()) {
        std::string opt = "option name SimdLevel type combo default auto var auto";
        for (const std::string& level : nnue::simd_levels()) opt += " var " + level;
        safe_output(opt + "\n");
    }
    safe_output("uciok\n");
}

static void handle_ucinewgame() {
    clear_learned();
    clear_clock_lag();
    pos.set(START_FEN);
    game.clear();
}

// position startpos|fen <FEN> [moves <move> ...]
static void handle_position(const std::string& cmd) {
    std::istringstream ss(cmd);
    std::string token, fen;
    ss >> token;   // "position"
    while (ss >> token && token != "moves")
        if (token != "fen") fen += token + ' ';
    if (fen.empty() || fen == "startpos ") fen = START_FEN;

    // A FEN without both kings is illegal and would crash king-centric code
    // (set_check_info, NNUE features), so reject instead of dying.
    const std::string board = fen.substr(0, fen.find(' '));
    const auto wk = std::count(board.begin(), board.end(), 'K'), bk = std::count(board.begin(), board.end(), 'k');
    if (wk != 1 || bk != 1) {
        safe_output(std::format("info string invalid FEN (kings {}/{}) - position unchanged\n", wk, bk));
        return;
    }
    pos.set(fen);
    game.clear();

    // The first unplayable move ends the list, and the position reached stays.
    // Resetting to the start position would search a different game.
    while (ss >> token) {
        const Move m = find_legal_move(pos, token);
        if (!m || !pos.do_move(m)) {
            safe_output("info string illegal move " + token + " in position command; it and later moves were ignored\n");
            return;
        }
        game.push_back(m);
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

// A token after "searchmoves". nullopt when it is not written as a move (four
// or five characters: from, to, a promotion piece), which ends the list.
// MOVE_NONE when it is written as one but no legal move here matches. Else
// the move.
static std::optional<Move> go_move(const std::string& token) {
    if (token.size() != 4 && token.size() != 5) return std::nullopt;
    for (int i : {0, 2})
        if (token[i] < 'a' || token[i] > 'h' || token[i + 1] < '1' || token[i + 1] > '8') return std::nullopt;
    if (token.size() == 5 && std::string_view("nbrqNBRQ").find(token[4]) == std::string_view::npos) return std::nullopt;
    return find_legal_move(pos, token);
}

static void handle_go(const std::string& cmd) {
    // A "go" while a search runs (outside the protocol, but tools send it) ends
    // that search first: waiting for it to end by itself would block this reader
    // for ever behind a "go infinite", so no "stop" could be read.
    // The stop flags are cleared here, before the search thread starts, not by
    // the search itself: a "stop" read between the launch and the search's first
    // line would otherwise be erased, and a "go infinite" would never end.
    end_search();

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

    // A GUI may send go without isready. The net must be in place either way.
    ensure_net_loaded();
    print_net_report();

    // The go tokens. Only the side to move's clock is kept: the search never
    // needs the opponent's.
    std::istringstream ss(cmd);
    std::string token;
    SearchBudget request;
    int wtime = 0, btime = 0, winc = 0, binc = 0;
    bool in_searchmoves = false;   // "searchmoves" takes the moves after it, up to the next keyword
    while (ss >> token) {
        if (in_searchmoves) {
            if (const std::optional<Move> m = go_move(token)) {
                if (*m == MOVE_NONE)
                    safe_output("info string searchmoves: " + token + " is not a legal move here, ignored\n");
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
    // gives truly equal-depth matches (no speed advantage). A fixed node count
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

    // A ponderhit read while no search ran (one that crossed an early reply)
    // must not count for this search.
    ponderhit_received.store(false, std::memory_order_relaxed);
    ponder_mode.store(request.ponder, std::memory_order_relaxed);

    // The search's own copy of the position, on the heap for as long as the search runs. It is taken before the game's last
    // moves, which the search plays itself (play_to_root)
    const std::vector<Move> last_moves(game.end() - std::min<std::ptrdiff_t>(PLAYED_MOVES, std::ssize(game)), game.end());
    const auto copy = std::make_shared<Position>();
    for (auto it = last_moves.rbegin(); it != last_moves.rend(); ++it) pos.undo_move(*it);
    copy->set_from(pos);
    for (const Move m : last_moves) pos.do_move(m);
    search_thread.run([copy, last_moves, request] { search_worker(*copy, last_moves, request); });
}

// "setoption name <name> [value <value>]". A spin option's value is clamped
// into its declared range. One that is not an integer is reported and the
// option left as it was. A name the engine does not declare is reported and
// ignored.
static void handle_setoption(const std::string& cmd) {
    std::istringstream ss(cmd);
    std::string token;
    ss >> token;
    ss >> token;

    std::string name;
    std::string value;

    while (ss >> token && token != "value") {
        if (!name.empty()) name += " ";
        name += token;
    }

    while (ss >> token) {
        if (!value.empty()) value += " ";
        value += token;
    }

    // A spin option's value as std::stoi reads it (leading blanks, a sign, digits, with anything after them
    // ignored), clamped into [min, max], or none (reported)
    const auto spin_value = [&](int min, int max) -> std::optional<int> {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(value.c_str(), &end, 10);
        if (end == value.c_str() || errno == ERANGE || parsed > INT_MAX || parsed < INT_MIN) {
            safe_output("info string option " + name + ": '" + value + "' is not an integer; left unchanged\n");
            return std::nullopt;
        }
        return std::clamp(int(parsed), min, max);
    };

    if (const SpinOption* o = find_spin_option(name)) {
        if (const std::optional<int> v = spin_value(o->min, o->max))
            o->apply(*v);
    } else if (const SPSAOption* o = find_spsa_option(name)) {
        if (const std::optional<int> v = spin_value(o->min, o->max))
            SPSAParams::get().*o->field = *v;
    } else if (name == "Ponder") {
        // The GUI's permission to ponder: it starts each ponder search (go ponder)
    } else if (name == "UCI_ShowWDL") {
        params.show_wdl = (value == "true");
    } else if (name == "Clear Hash") {
        TT.clear();
    } else if (name == "BookFile") {
        if (value.empty() || value == "<empty>" || !g_book.open(value.c_str())) g_book.close();
    } else if (name == "UseNNUE") {
        const bool on = (value == "true");
        if (on != g_use_nnue) {
            // The hash table holds the other evaluator's raw evals, which would
            // steer the search after the switch. Clear what was learned under
            // it, as a network load does.
            end_search();
            clear_learned();
        }
        g_use_nnue = on;
        nnue::set_enabled(g_use_nnue);
    } else if (name == "NNUEFile") {
        // The load writes over the network, so no search may be reading it.
        end_search();
        // Every value that names another network loads now, the empty one too:
        // it selects the default network, which must replace a file loaded
        // under an earlier value.
        g_net_option = (value == "<empty>") ? std::string() : value;
        if (!names_net_in_use(g_net_option)) {
            g_net_attempted = false;
            ensure_net_loaded(true);
        }
    } else if (name == "SimdLevel") {
        // The network's dense layers are rearranged for the new kernels, so
        // no search may be reading them.
        end_search();
        std::string level = value;
        std::transform(level.begin(), level.end(), level.begin(),
                       [](unsigned char ch) { return char(std::tolower(ch)); });
        safe_output("info string " + nnue::set_simd_level(level) + "\n");
    } else if (name == "SyzygyPath") {
        end_search();
        const int files = tb::init(value);
        safe_output(std::format("info string {} endgame table files, up to {} men\n", files, tb::max_men()));
    } else {
        safe_output("info string no option named " + name + "; ignored\n");
    }
}

void uci_loop() {
    pos.set(START_FEN);   // until the GUI sends another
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
            ensure_net_loaded();
            TT.ensure_allocated();
            safe_output("readyok\n");
        } else if (cmd == "ucinewgame") {
            end_search();
            handle_ucinewgame();
        } else if (cmd == "position") {
            end_search();
            handle_position(line);
        } else if (cmd == "go") {
            handle_go(line);
        } else if (cmd == "setoption") {
            handle_setoption(line);
        } else if (cmd == "stop") {
            request_stop();   // the search thread sees the flag and ends by itself
        } else if (cmd == "ponderhit") {
            // Opponent played the expected move, so switch from ponder to normal mode
            ponderhit_received.store(true, std::memory_order_relaxed);
        } else if (cmd == "quit") {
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
            // games alike (nnue::check_simd), not during a search.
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
            // relrows [0|1]: gen768t's relation rows of the current position (debugging, 1 = all pawn pairs)
            int ppm = 0;
            ss >> ppm;
            safe_output(nnue::relation_rows(pos, ppm));
        } else if (cmd == "lanes") {
            // the feature-layer lanes the forward pass reads for the current position (debugging)
            ensure_net_loaded();
            print_net_report();
            safe_output(nnue::lane_dump(pos));
        }
    }

    // At "quit" and at the end of the input a search still running (go infinite) is stopped
    end_search();
}

} // namespace luminex
