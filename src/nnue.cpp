// nnue.cpp: NNUE evaluation with an incremental accumulator.
//
// The accumulator lives in a per-thread stack indexed by Position::state_ply()
// (nnue_acc_stack), not in StateInfo, whose state stack would then overflow the
// thread's stack. do_move records each move's feature changes and evaluate()
// brings its ply up to date first (Lazy updates below). The debug self-check
// compares it with a full refresh.
//
// The HalfKAv2_hm feature index matches Luminex-NNUE's trainer exactly.
//
// The loops over lanes and the forward pass are the kernels of
// nnue_kernels.h. Built as usual they are compiled into this file for the
// instruction-set level the compiler targets and called directly. The
// universal builds (CMake LUMINEX_DISPATCH) carry one set per level, each
// compiled on its own, and this file calls the best set the CPU supports (see
// "Kernel levels" below).
#include "luminex.h"
#include "nnue_kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <istream>
#include <memory>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>   // _mm_prefetch needs xmmintrin even without AVX2 (Debug builds)
#endif
#if defined(LUMINEX_NNUE_DISPATCH) && defined(__aarch64__)
#include <sys/auxv.h>    // getauxval and HWCAP_ASIMDDP, the CPU's features (Kernel levels)
#endif

// =====================================================================================================================
// The network built into the binary (CMake LUMINEX_EMBED_NET, with the code at the end of this file)
// =====================================================================================================================

#include <cstddef>

namespace luminex {

// The bytes of the network file built into this binary, or {nullptr, 0} when
// the build carries none (the CMake default, and OpenBench's Makefile build).
struct EmbeddedNet {
    const unsigned char* data;
    std::size_t size;
};

EmbeddedNet embedded_net();

} // namespace luminex

// =====================================================================================================================
// gen768t's relation inputs (the code is after the network's)
// =====================================================================================================================

// Attack relations and pawn pairs (docs/NNUE.md, V5-GEN768T section 2). Which rows a position has, and which
// rows a move adds and removes, for one perspective or both. The rules and the index layout (LAYOUT = 1) are
// below. The network code sums the rows into the relation lanes.
// These are threat inputs, which other engines had first: Stockfish's Full_Threats (crediting Monty, Yukari and
// PlentyChess), PlentyChess, Viridithas, Stormphrax, Berserk, Caissa, Integral and Triumviratus, and Stockfish's
// PP_3Wide (from Pawnocchio) for the pawn pairs. This relation set and its encoding into the lanes are our own.
//
// Frame. Squares are a1 = 0 ... h8 = 63. For perspective P with its own king on k:
// - o(s) = s XOR (56 if P is Black) XOR (7 if k is on files a-d), group 1's orientation.
// - a piece's side is own (colour P) or their.
// - own pawns capture toward rank 8 of the oriented board, their pawns toward rank 1.
//
// Group 2: which attacks are features. A relation from (a on x) to (v on y) holds when a attacks square y and v stands
// on it: a pawn attacks its two capture squares, a knight or king its jumps, a bishop, rook or queen each of its
// lines up to and including the first occupied square. a and v may be of one colour. A relation is not a feature
// when another input always carries it:
// 1. v is a king.
// 2. a is the perspective's own king (group 1's king bucket and v's piece-square carry it exactly).
// 3. a and v are both pawns (group 3).
// 4. Mutual attacks are told once:
//    - a and v of one type among N, B, R, Q: on one side, one feature per unordered pair. Across sides, the feature
//      whose attacker is the own piece.
//    - Q to B along a diagonal (the feature is B to Q), and Q to R along a rank or file (the feature is R to Q).
//    - B to P or Q to P when that pawn attacks the bishop's or queen's square (the feature is P to B or P to Q).
//
// Group 2: index. Attacker class a = (side, type), victim class v = (side, type), oriented squares x' = o(x), y' =
// o(y). Before indexing, a pair of one type on one side is ordered x' < y', and a pair of one type with a their
// attacker and an own victim swaps roles.
//
// E(a)[x'] is the set of squares class a attacks from x' on an empty board (pawns stand on ranks 2-7 only).
// G(a->v)[x'] is E(a)[x'] restricted as follows:
// - v a pawn: ranks 2-7 only.
// - Q to B: rank and file lines only. Q to R: diagonals only.
// - B to P and Q to P: without the squares from which that pawn attacks x' (an own pawn: the two squares diagonally
//   below x', their pawn: the two diagonally above).
// - one type, one side: only y' > x'.
//
// index = base(a->v) + off(a->v)[x'] + popcount( G(a->v)[x'] & (bit(y') - 1) )
// off(a->v)[x'] = sum of |G(a->v)[u]| over u < x'
// base(a->v)    = sum of the sizes of all earlier blocks
//
// Block order: attacker side (own, their), attacker type (P, N, B, R, Q, K), victim side (own, their), victim type
// (P, N, B, R, Q). A block with no feature is skipped. Block sizes (rows):
//
//   attacker \ victim  own P  own N  own B  own R  own Q  their P  their N  their B  their R  their Q    rows
//   own P                  -     84     84     84     84        -       84       84       84       84     672
//   own N                284    168    336    336    336      284      336      336      336      336   3,088
//   own B                364    560    280    560    560      364      560      560      560      560   4,928
//   own R                672    896    896    448    896      672      896      896      896      896   8,064
//   own Q              1,036  1,456    896    560    728    1,036    1,456      896      560    1,456  10,080
//   their P                -     84     84     84     84        -       84       84       84       84     672
//   their N              284      -    336    336    336      284      168      336      336      336   2,752
//   their B              364    560      -    560    560      364      560      280      560      560   4,368
//   their R              672    896    896      -    896      672      896      896      448      896   7,168
//   their Q            1,036  1,456    896    560      -    1,036    1,456      896      560      728   8,624
//   their K              348    420    420    420    420      348      420      420      420      420   4,056
//
// Total 54,472. Every row is reached by exactly one (class pair, x', y').
//
// Group 3: pawn pairs. A pawn's id is 48 * side + o(s) - 8 (0-95). A pair is two pawns on different squares whose
// files differ by at most one: 480 same-file and 1,008 adjacent-file rows.
//
// index = 54472 + rank of (lower id, higher id) among all valid pairs in lexicographic order
//
// - PPM = 0: a pair is active only when one pawn attacks the other's square: an own pawn defending an own pawn (70
//   rows), their pawn defending their pawn (70), an own and their pawn attacking each other (70).
// - PPM = 1: every pair on the board is active.
//
// What a move changes. Three steps on single squares. Each emits removals (-) and additions (+) of physical
// features, and each perspective maps them to its own indices (a relation that is not a feature in that perspective
// is skipped).
//
// remove(z):     - every relation the piece on z attacks in, - every relation it is the victim of,
//                - its pawn pairs. Empty z.
//                + (s to w) for every slider s whose line reaches z, w the first piece beyond z
// add(z, p):     - (s to w) for every slider s whose line reaches z, w the first piece beyond z.
//                Put p on z.
//                + every relation p attacks in, + every relation it is the victim of, + its pawn pairs
// replace(z, p): - the old piece's relations and pawn pairs. Put p on z. + the new piece's
//                (the occupancy is unchanged, so no line changes)
//
// A slider's line reaches z when z is on one of its lines with only empty squares between. Every + and - applies
// the rules above (kings as victims, mutual attacks told once, pawn on pawn as a pair).
//
//   Move                            Steps, in order
//   Quiet                           remove(from), add(to, piece)
//   Capture                         remove(from), replace(to, piece)
//   En passant                      remove(from), remove(captured pawn's square), add(to, pawn)
//   Promotion                       remove(from), then add(to, promoted piece) or replace(to, promoted piece)
//   Castling                        remove(king from), remove(rook from), add(king to, king), add(rook to, rook)
//   Null move                       nothing
//   Own king crosses the d/e files  the mover's perspective: every index changes, groups 2 and 3 are
//                                   rebuilt from the board. The other perspective: the steps above
//
// A feature a move both adds and removes may be cancelled or applied twice: the sums are exact either way.
//
// Conformance. White's view, then Black's: active features of groups 2 and 3, and the sum of their indices.
//
//   active features / sum of indices: PPM = 0 White, Black and PPM = 1 White, Black
//   start position:
//       33 / 923,020, 33 / 923,020 and 69 / 2,897,986, 69 / 2,897,986
//   r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -:
//       47 / 1,268,017, 47 / 1,275,960 and 77 / 2,913,373, 77 / 2,925,714
//   2kr3r/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1N2/PPPB1PPP/2KR1B1R b - - (both kings mirrored):
//       34 / 762,273, 35 / 866,598 and 63 / 2,353,560, 64 / 2,457,869
//   8/5pk1/6p1/8/3R4/6P1/r4PK1/8 w - -:
//       5 / 250,781, 5 / 229,138 and 9 / 469,911, 9 / 448,268
//
// Single features, in the third position unless named:
//
//   Feature                                             View   Oriented    Block               base + off + rank
//   Ne5 attacks pawn d7 (second position)               White  e5 to d7    own N to their P    2132 + 168 + 6 = 2306
//   the same                                            Black  e4 to d2    their N to own P    27504 + 116 + 0 = 27620
//   Bc5 attacks pawn f2                                 White  f5 to c2    their B to own P    30256 + 228 + 0 = 30484
//   the same                                            Black  f4 to c7    own B to their P    6084 + 152 + 6 = 6242
//   Rd1 defends Bd2                                     White  e1 to e2    own R to own B      10256 + 56 + 7 = 10319
//   rooks d8 and h8 see each other                      Black  a1, e1      own R to own R      11152 + 0 + 3 = 11155
//   the same                                            White  a8, e8      their R to their R  40448 + 420 + 3 = 40871
//   pawns e4 and d5 attack each other (after 1. e4 d5)  White  ids 20, 75  pawn pair           54472 + 577 = 55049
//   the same                                            Black  ids 19, 76  pawn pair           54472 + 552 = 55024
#include <cstdint>

namespace luminex::v5rel {

// A board as the finder reads it: the mailbox (a Piece per square: 0-5 White P N B R Q K, 6-11 Black, 12 empty)
// and a bitboard per piece, with the occupancy.
struct Bd {
    uint8_t pc[64];
    uint64_t by[13];
    uint64_t occ;
    uint64_t pawns;   // the hash key of both sides' pawns, which the finder does not read
};

constexpr int MAX_ROWS = 96;     // room for the rows of one move and perspective, about twice what a move can change
constexpr int MAX_ACTIVE = 256;  // rows a position can have (the spec's bound is 248)
constexpr int MORE_ROWS = 8;     // room behind either for a network's rows of other families

// The rows a move takes away and adds, by perspective. A row is the place it has in memory (n_places).
struct RowLists {
    struct List { int n[2]; uint32_t row[2][MAX_ROWS + MORE_ROWS]; } sub, add;
};

void init();             // builds the tables (once, later calls return at once)
int n_rows();            // the file's rows, 55,960: the 54,472 relation rows, then the 1,488 pawn-pair rows
int n_places();          // the places the rows have in memory, where the finder needs no index table to find one
int file_row(int place); // the file's row that stands at a place, or -1. A few rows stand at two places

// The rows the move m adds and removes for each perspective p with need[p], from the board before it.
// ppm: 0 = pawn pairs in contact, 1 = every pawn pair on the same or adjacent files.
void find(const Bd& before, Move m, int ppm, const bool need[2], RowLists& out);

// Every active row of one perspective on a board, in the order they are found. Returns their number.
int enumerate(const Bd& b, int persp, int ppm, uint32_t* out);

}  // namespace luminex::v5rel

namespace luminex::nnue {

// ---- profiling counters (NNUE_PROFILE) ----
namespace { struct Stat { long long n = 0, cyc = 0; }; }

static Stat st_eval, st_update, st_refresh, st_king_refresh, st_incremental;
static Stat st_catchup;   // make_current: bringing a ply up to date before an evaluation
static Stat st_rel_find, st_rel_apply, st_rel_rebuild;   // gen768t: rows found, rows applied, lanes rebuilt
static long long g_rel_rows = 0, g_rel_plies = 0, g_rel_checks = 0, g_psq_checked = 0, g_psq_mismatch = 0;
static long long g_act_nz = 0, g_act_tot = 0;   // activation sparsity (non-zero L1 outputs after SCReLU)
static long long g_sat_events = 0;              // exact accumulator leaving int16 range (self-check only)
static bool g_profile = false;
static bool g_profile_inited = false;
static inline bool profile_on() {
    if (!g_profile_inited) { g_profile = (std::getenv("NNUE_PROFILE") != nullptr); g_profile_inited = true; }
    return g_profile;
}
static inline long long rdtsc() {
#if defined(__x86_64__) || defined(__i386__)
    unsigned a, d; __asm__ __volatile__("rdtsc" : "=a"(a), "=d"(d));
    return ((long long)d << 32) | a;
#else
    return 0;
#endif
}
void print_stats() {
    if (!profile_on()) return;
    std::fprintf(stderr, "NNUE profile: evals=%lld (%.1fM cyc, %.0f cyc/eval) | updates=%lld (%.1fM cyc, %.0f cyc/upd) | king-refreshes=%lld (%.0f cyc/kr) | incrementals=%lld (%.0f cyc/inc) | refreshes=%lld (%.1fM cyc) | L1-act density=%.1f%% | sat_events=%lld | catch-ups=%lld (%.1fM cyc)\n",
                 st_eval.n, st_eval.cyc/1000000.0, st_eval.n ? double(st_eval.cyc)/st_eval.n : 0.0,
                 st_update.n, st_update.cyc/1000000.0, st_update.n ? double(st_update.cyc)/st_update.n : 0.0,
                 st_king_refresh.n, st_king_refresh.n ? double(st_king_refresh.cyc)/st_king_refresh.n : 0.0,
                 st_incremental.n, st_incremental.n ? double(st_incremental.cyc)/st_incremental.n : 0.0,
                 st_refresh.n, st_refresh.cyc/1000000.0,
                 g_act_tot ? 100.0*g_act_nz/g_act_tot : 0.0,
                 g_sat_events,
                 st_catchup.n, st_catchup.cyc/1000000.0);
    if (g_rel_plies || st_rel_rebuild.n || g_rel_checks)
        std::fprintf(stderr, "NNUE relation lanes: rows found for %lld plies (%.0f cyc/ply) | applied in %lld walks (%.0f cyc/walk): "
                     "%lld perspective-plies, %.2f rows each | rebuilds=%lld (%.0f cyc) | checks=%lld | piece-square lanes checked=%lld, "
                     "not exact=%lld\n",
                     st_rel_find.n, st_rel_find.n ? double(st_rel_find.cyc)/st_rel_find.n : 0.0,
                     st_rel_apply.n, st_rel_apply.n ? double(st_rel_apply.cyc)/st_rel_apply.n : 0.0, g_rel_plies,
                     g_rel_plies ? double(g_rel_rows)/g_rel_plies : 0.0, st_rel_rebuild.n,
                     st_rel_rebuild.n ? double(st_rel_rebuild.cyc)/st_rel_rebuild.n : 0.0, g_rel_checks,
                     g_psq_checked, g_psq_mismatch);
}

constexpr int NUM_SQ = 64;
constexpr int NUM_PLANES = 768;              // 64 sq * 12 piece types
constexpr int NUM_INPUTS = NUM_PLANES * 32;  // 24576 per half (32 king buckets)
constexpr int OUT_SCALE = 300;               // matches trainer's output *300
constexpr int NNUE_MAX_PLY = 2048;           // MUST match Position::MAX_STATES (luminex.h)

// PB3 (V6): the feature table once per game phase. A PB3 net's header says
// NI = 3 x NUM_INPUTS, and feature = block x NUM_INPUTS + the HalfKAv2_hm
// index, the same block for both sides: block 0 at 26 or more men (every
// piece, kings and pawns included), 1 at 13 to 25, 2 at 12 or fewer, the
// trainer's count. Every other net has one block. Input buckets by piece
// count are an idea the Triumviratus engine published. Stockfish's K32H3 and
// nettest #531's K32Q2P4 are related work.
constexpr int PHASE_BLOCKS_MAX = 3;
static int g_blocks = 1;
static inline int phase_block(int men) {
    return g_blocks == 1 ? 0 : (men >= 26 ? 0 : men >= 13 ? 1 : 2);
}

static const int KingBuckets[NUM_SQ] = {
    -1, -1, -1, -1, 31, 30, 29, 28,
    -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,
    -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,
    -1, -1, -1, -1, 11, 10,  9,  8,
    -1, -1, -1, -1,  7,  6,  5,  4,
    -1, -1, -1, -1,  3,  2,  1,  0,
};

static inline int orient(bool white_pov, int sq, int ksq) {
    int kfile = ksq & 7;
    return ((kfile < 4) ? 7 : 0) ^ (white_pov ? 0 : 56) ^ sq;
}

static inline int halfka_idx(bool white_pov, int king_sq, int sq, Piece p) {
    int pt = static_cast<int>(piece_type_of(p));               // 0..5 (PAWN..KING)
    bool is_white_piece = (color_of_piece(p) == WHITE);
    int p_idx = pt * 2 + (is_white_piece != white_pov ? 1 : 0);
    int o_ksq = orient(white_pov, king_sq, king_sq);
    return orient(white_pov, sq, king_sq) + p_idx * NUM_SQ + KingBuckets[o_ksq] * NUM_PLANES;
}

static int g_L1 = 0, g_L2 = 0, g_L3 = 0;
// FT weights as int16 on the feature grid, half the memory traffic of float.
static constexpr float FT_WSCALE = NNUE_FT_SCALE;
[[maybe_unused]] static constexpr float FT_WINV = 1.0f / FT_WSCALE;   // the debug self-check's (the kernels have their own)
// In 2 MiB pages where the system allows (LargeArray): the updates read its
// rows at random.
static LargeArray<int16_t> ft_w;
static std::vector<int32_t> ft_b_i32;   // integer-domain FT bias (b*FT_WSCALE)

static std::vector<float> ft_b;   // (L1,)
static std::vector<float> l2_w, l3_w, out_w;   // float dense weights (LNN1 nets)
static bool g_int8 = false;
static bool g_loaded = false;
// The last load's report, until take_report() hands it to the UCI layer
static std::string g_report;
// gen768t (LNT8 nets, docs/NNUE.md, V5-GEN768T): attack-relation and pawn-pair rows, int8 in steps of
// 2^g_rel_rs on the feature grid, summed into int16 relation lanes of their own and added into the first
// g_rel_T lanes of the feature layer at evaluation (RelLanes). g_rel_T = 0 for every other format.
static int g_rel_T = 0, g_rel_rs = 0, g_rel_ppm = 0;
static LargeArray<int8_t> g_rel_w;   // [rows][T], one row per relation or pawn-pair feature
static int g_rel_block = 0;          // the form its rows are in now (Kernels::rel_block, 0 as the file has them)
// gen768w and gen1024w (LNT8 nets of LAYOUT 2, called gen768w below): more families of rows stand in the same table
// after v5rel's.
// The passed pawns' (passed_rows), found at an evaluation and added to its lanes there: the first row, 0 for a net
// without them.
static int g_pass_base = 0;
constexpr int PASS_ROWS = 2 * 3 * 4 * 4 * 2 * 6 * 3 * 3;   // 10,368: the parts are passed_rows()'s
// The pawns' shapes and the balance (OwnRows), kept move by move with the relation rows. Their rows are counted from
// v5rel::n_rows(), so that 16 bits hold them.
constexpr int SHAPE_WINDOWS = 6, SHAPE_COARSE = SHAPE_WINDOWS * 6 * 6 * 6;
static bool g_shapes = false, g_balance = false;   // whether the net has them
static bool g_own_rows = false;                    // whether it has rows of any of the three families
static int g_shape_first = 0, g_shape_exact = 0;   // the first shape row, and how many exact shapes come before the coarse ones
static int g_balance_first = 0, g_balance_keys = 0;   // the first balance row, and how many keys come before the last row
// A network's vocabulary of such rows, open-addressed: key << 16 | row + 1, 0 for an empty slot
struct RowSlots {
    std::vector<uint64_t> slots;
    size_t at(uint64_t key) const { return size_t(key * 0x9E3779B97F4A7C15ULL >> 32) & (slots.size() - 1); }
    void reset(size_t keys) { slots.assign(std::bit_ceil(keys * 2 + 2), 0); }
    void add(uint64_t key, size_t row) {
        size_t s = at(key);
        while (slots[s]) s = (s + 1) & (slots.size() - 1);
        slots[s] = key << 16 | (row + 1);
    }
    int find(uint64_t key) const {   // -1 for a key the network does not have
        for (size_t s = at(key); slots[s]; s = (s + 1) & (slots.size() - 1))
            if (slots[s] >> 16 == key) return int(slots[s] & 0xFFFF) - 1;
        return -1;
    }
};
static RowSlots g_shape_rows, g_balance_rows;
// A shape's key as a network has it, each side's 18 places rank by rank, with them file by file as shape_row() reads them
static uint64_t shape_key_by_file(uint64_t key) {
    uint64_t v = key >> 36 << 36;
    for (int side = 0; side < 36; side += 18)
        for (int r = 0; r < 6; ++r)
            for (int f = 0; f < 3; ++f) v |= (key >> (side + 3 * r + f) & 1) << (side + 6 * f + r);
    return v;
}
// LUMINEX_REL_CHECK (read at load): 1 = every evaluation rebuilds the relation lanes from the board and
// aborts on a difference. 2 = also compares every piece-square lane with its exact int32 sum and counts the
// differences (print_stats). 3 = also evaluates through the spec's formula for the relation term in plain
// integers and aborts unless the output equals the kernel's. A test, not a timing.
static int g_rel_check = 0;

// The dense tail after the feature transformer: L2/L3/out biases, and for int8
// nets the int8 weights with their scales (the FT stays float on disk). LNN1
// and LNI8 nets have one tail. LNB8 and LNR8 nets have one per output bucket,
// chosen by the number of pieces on the board (bucket_of). LNI8 and LNB8 hold
// one weight scale per layer, LNR8 one per row (output neuron) of L2 and L3.
// The dense weights start on cache lines (LargeArray): the kernels read them
// 32 or 64 bytes at a time.
using WeightBytes = std::vector<int8_t, CacheAligned<int8_t>>;
struct DenseTail {
    std::vector<int8_t> l2_w_file, l3_w_file;   // L2 and L3 as the file stores them (output-major)
    WeightBytes l2_w_i8, l3_w_i8;       // the same, arranged for the kernels in use (arrange_tails)
    WeightBytes out_w_i8;
    std::vector<uint8_t> l2_slot;   // L2Layout::Pairs: each input chunk's slot (pair_chunks)
    int l2_pairs = 0;
    std::vector<float> l2_b, l3_b;
    // A dot of int8 weights (w x s) with uint8 activations (a x 127) becomes
    // the float sum when multiplied by 1 / (s x 127): one factor per output.
    std::vector<float> ics2, ics3;
    float icso = 1.0f;
    std::vector<float> s2, s3;   // LAB: the scales as the file has them (mix_lessons)
    float so = 1.0f;
    float out_b = 0.0f;
    TailView view;   // what the kernels read: the vectors above, and the layouts they got
};
constexpr int MAX_BUCKETS = 16;
static std::vector<DenseTail> g_tails(1);
static int g_buckets = 1;

// Output bucket: (pieces on the board, kings included, minus 1) x buckets / 32,
// so 8 buckets split 2-4, 5-8, ..., 29-32 pieces. The trainer uses the same rule.
static inline int bucket_of(const Position& pos) {
    if (g_buckets == 1) return 0;
    int b = (popcount(pos.pieces()) - 1) * g_buckets / 32;
    return b < 0 ? 0 : (b >= g_buckets ? g_buckets - 1 : b);
}

static bool g_enabled = true;
static uint32_t g_net_id = 0;   // incremented by every successful load() and keys the refresh cache

// Per-thread accumulator stack, indexed by Position::state_ply(). v[perspective][neuron].
// Cache-line aligned for clean loads during the SCReLU/quant8 pass.
// int16 accumulator: exact integer sums as long as every lane's sum stays inside
// int16, up to 16.0 window units in magnitude on the x2048 grid (FT_WSCALE).
// The updates wrap, so a partial sum that leaves int16 within one update cannot
// change the result. The grid, not the SCReLU clip, is what keeps the lanes exact.
// Padded so consecutive plies' entries sit 7,168 bytes apart (3,072 past a 4 KB
// multiple): a child built from its parent then never stores to an address whose
// low 12 bits match a parent load just ahead, which store-to-load forwarding
// treats as a possible dependence on AMD Zen 2 (Software Optimization Guide 56305
// section 2.12). The padding is zeroed, so copying a whole Accumulator never
// reads indeterminate bytes, but nothing should copy one (its 3 KB of padding
// would move too). Every use is a reference, and the null move copies the lanes only.
struct alignas(64) Accumulator { int16_t v[2][NNUE_L1_MAX]; int32_t lin[2]; char pad_[7168 - 2 * NNUE_L1_MAX * 2 - 8] = {}; };
static_assert(sizeof(Accumulator) % 4096 == 3072, "accumulator stride: see above");

// Heap-allocated per thread, not a thread_local array, which would reserve its
// whole size of static TLS for every thread and overflow the stack at creation.
// Only the vector object is TLS, and its buffer is freed when the thread exits.
static inline Accumulator* nnue_acc_stack() {
    thread_local std::vector<Accumulator> store(NNUE_MAX_PLY);
    return store.data();
}

// Lazy updates. do_move only records what its move changes, and evaluate() brings
// its own ply up to date first (make_current), so plies whose subtree never
// evaluates are never computed. One record per state ply, beside the
// accumulator stack. Every do_move rewrites its own ply's record, so walking
// back from the current ply only ever reads the current line's moves.
struct PlyDelta {
    Move move;
    Piece moved = NO_PIECE;        // the moving piece before the move (a pawn for promotions)
    PieceType captured = PT_NONE;
    uint8_t ksq[2] = {0, 0};       // both kings' squares after the move
    uint8_t block = 0;             // the phase block after the move (PB3, 0 for every other net)
    // What is special about the ply, then what of it is computed (eight bytes, which one_step reads as two words)
    uint8_t rebuild = 0;           // bit p: side p is rebuilt here, not updated (its own king moved, or a
                                   // capture changed the phase block: both sides)
    bool null_move = false;
    bool relflip[2] = {false, false};   // gen768t: this side's own king crossed the d/e files here
    bool current[2] = {false, false};
    bool relc[2] = {false, false};      // gen768t: this ply's relation lanes are computed, per side
    bool own = false;                   // gen768w: this ply's own_stack() record is its board's
};
static_assert(offsetof(PlyDelta, relc) == offsetof(PlyDelta, rebuild) + 6);
// The board after a king move, which the deferred rebuild of the mover's side reads.
struct KingBoard { Bitboard pieces[2][6]; };

static inline PlyDelta* nnue_deltas() {
    thread_local std::vector<PlyDelta> store(NNUE_MAX_PLY);
    return store.data();
}
static inline KingBoard* nnue_king_boards() {
    thread_local std::vector<KingBoard> store(NNUE_MAX_PLY);
    return store.data();
}

// gen768t: per ply, both sides' relation lanes (T int16 each) and the board after the ply's move (a move's rows
// are found from the board before it). Allocated on a thread's first use, for the loaded net's T.
constexpr int REL_WALK = 16;   // plies whose rows one catch-up finds ahead of the piece-square work
static inline int16_t* rel_lane_stack() {
    thread_local std::vector<int16_t> store;
    const size_t need = size_t(NNUE_MAX_PLY) * 2 * size_t(g_rel_T);
    if (store.size() < need) store.assign(need, 0);
    return store.data();
}
static inline int16_t* rel_side(int16_t* stack, int ply, int p) { return stack + (size_t(ply) * 2 + size_t(p)) * size_t(g_rel_T); }
static inline v5rel::Bd* rel_boards() {
    thread_local std::vector<v5rel::Bd> store(NNUE_MAX_PLY);
    return store.data();
}
static inline v5rel::RowLists* rel_buf() {
    thread_local std::vector<v5rel::RowLists> store(REL_WALK);
    return store.data();
}

bool loaded() { return g_loaded; }
bool enabled() { return g_loaded && g_enabled; }
void set_enabled(bool on) { g_enabled = on; }
int l1() { return g_L1; }

// ---- Kernel levels ----
// The kernel set in use (g_k). A build without LUMINEX_DISPATCH has one, for
// the level its compiler targets, and calls it directly. The universal builds
// (x86-64, and 64-bit ARM Linux) have every level's, best first, and use the
// best one the CPU and its OS support, or the best at or below the one the
// SimdLevel option asks for. The choice is made once, before the first network
// is arranged for it, and again only when SimdLevel changes.
#if defined(LUMINEX_NNUE_DISPATCH)
#if !defined(__GNUC__) && !defined(__clang__)
#error "LUMINEX_DISPATCH needs GCC or Clang (clang-cl included): cpuid and xgetbv below are GNU inline assembly"
#endif
static const Kernels* const LEVELS[] = {
#if defined(__aarch64__)
    &k_dotprod::kernels, &k_base::kernels,
#else
    &k_avx512vnni::kernels, &k_avx512::kernels, &k_avxvnni::kernels, &k_avx2::kernels, &k_base::kernels,
#endif
};
static const Kernels* g_k = &k_base::kernels;
static bool g_k_chosen = false;
#define NNUE_K(fn) (g_k->fn)
#else
static const Kernels* const LEVELS[] = { &k_native::kernels };
static const Kernels* const g_k = &k_native::kernels;
#define NNUE_K(fn) (k_native::fn)
#endif
constexpr int NUM_LEVELS = int(sizeof(LEVELS) / sizeof(LEVELS[0]));

#if defined(LUMINEX_NNUE_DISPATCH)
static int g_request = -1;   // SimdLevel: an index into LEVELS, -1 for auto
namespace {
#if defined(__aarch64__)
// Which LEVELS this CPU can run, as Linux tells every program (AT_HWCAP, on a
// phone what all its cores have). dotprod's file is compiled for Armv8-A and
// the dot product, so it needs that alone.
void detect_levels(bool (&ok)[NUM_LEVELS]) {
    ok[0] = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;   // dotprod
    ok[1] = true;                                         // base: no more than the rest of the engine needs
}
#else
// cpuid(leaf, subleaf) gives eax, ebx, ecx, edx
void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
    __asm__ __volatile__("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}
// XCR0: the register state the OS saves on a context switch.
uint64_t xcr0() {
    uint32_t lo, hi;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t(hi) << 32) | lo;
}

// Which LEVELS this CPU and its OS can run. A level's file is compiled for a
// whole -march level, and the compiler may use any instruction of it there,
// so a level needs every feature of its x86-64 level, not only the ones the
// kernels name.
void detect_levels(bool (&ok)[NUM_LEVELS]) {
    uint32_t r[4];
    cpuid(0, 0, r);
    const uint32_t max_leaf = r[0];
    cpuid(0x80000000u, 0, r);
    const uint32_t max_ext = r[0];
    uint32_t l1[4] = {}, l7[4] = {}, l71[4] = {}, e1[4] = {};
    if (max_leaf >= 1) cpuid(1, 0, l1);
    if (max_leaf >= 7) {
        cpuid(7, 0, l7);
        if (l7[0] >= 1) cpuid(7, 1, l71);   // eax of subleaf 0: the last subleaf
    }
    if (max_ext >= 0x80000001u) cpuid(0x80000001u, 0, e1);
    auto bit = [](uint32_t reg, int b) { return ((reg >> b) & 1u) != 0; };
    // The YMM and ZMM registers work only where the OS saves them: XCR0 bits
    // 1-2 (SSE, AVX) and 5-7 (opmask, ZMM_Hi256, Hi16_ZMM). xgetbv exists
    // when OSXSAVE (leaf 1 ecx bit 27) says so.
    const uint64_t xcr = bit(l1[2], 27) ? xcr0() : 0;
    const bool ymm = (xcr & 0x6) == 0x6;
    const bool zmm = ymm && (xcr & 0xE0) == 0xE0;
    // x86-64-v2, -v3 and -v4 as the x86-64 psABI defines them.
    const bool v2 = bit(l1[2], 0) && bit(l1[2], 9) && bit(l1[2], 13) && bit(l1[2], 19)   // SSE3 SSSE3 CX16 SSE4.1
                 && bit(l1[2], 20) && bit(l1[2], 23) && bit(e1[2], 0);                 // SSE4.2 POPCNT LAHF
    const bool v3 = v2 && ymm && bit(l1[2], 12) && bit(l1[2], 22) && bit(l1[2], 28)    // FMA MOVBE AVX
                 && bit(l1[2], 29) && bit(l7[1], 3) && bit(l7[1], 5) && bit(l7[1], 8) // F16C BMI1 AVX2 BMI2
                 && bit(e1[2], 5);                                                     // LZCNT
    const bool v4 = v3 && zmm && bit(l7[1], 16) && bit(l7[1], 17) && bit(l7[1], 28)    // AVX512 F DQ CD
                 && bit(l7[1], 30) && bit(l7[1], 31);                                  // AVX512 BW VL
    ok[0] = v4 && bit(l7[2], 11);    // avx512vnni: + AVX512_VNNI (leaf 7 ecx bit 11)
    ok[1] = v4;                      // avx512
    ok[2] = v3 && bit(l71[0], 4);    // avxvnni: + AVX-VNNI (leaf 7 subleaf 1 eax bit 4)
    ok[3] = v3;                      // avx2
    ok[4] = true;                    // base: no more than the rest of the engine needs
}
#endif
} // namespace
#endif

// Which LEVELS the CPU supports (all of them in a build with one level).
static const bool* levels_supported() {
    static bool ok[NUM_LEVELS];
    static bool known = false;
    if (!known) {
#if defined(LUMINEX_NNUE_DISPATCH)
        detect_levels(ok);
#else
        for (bool& b : ok) b = true;
#endif
        known = true;
    }
    return ok;
}

// The best supported level at or below the requested one (-1: the best).
static int best_level(int request) {
    const bool* ok = levels_supported();
    for (int i = request < 0 ? 0 : request; i < NUM_LEVELS; ++i)
        if (ok[i]) return i;
    return NUM_LEVELS - 1;
}

static void choose_kernels() {
#if defined(LUMINEX_NNUE_DISPATCH)
    if (!g_k_chosen) {
        g_k = LEVELS[best_level(g_request)];
        g_k_chosen = true;
    }
#endif
}

static void arrange_weights();

bool simd_dispatch() {
#if defined(LUMINEX_NNUE_DISPATCH)
    return true;
#else
    return false;
#endif
}

const char* simd_level() {
    choose_kernels();
    return g_k->name;
}

std::vector<std::string> simd_levels() {
    std::vector<std::string> names;
    for (const Kernels* k : LEVELS) names.push_back(k->name);
    return names;
}

std::string set_simd_level(const std::string& request) {
    int want = -1;
    if (request != "auto") {
        want = -2;
        for (int i = 0; i < NUM_LEVELS; ++i)
            if (request == LEVELS[i]->name) want = i;
        if (want == -2) return "SimdLevel " + request + " is not a level of this build; SIMD level " + simd_level();
    }
    const int got = best_level(want);
#if defined(LUMINEX_NNUE_DISPATCH)
    g_request = want;
    g_k = LEVELS[got];
    g_k_chosen = true;
#endif
    if (g_loaded) arrange_weights();   // the network, in the new kernels' layout
    std::string msg = std::string("SIMD level ") + g_k->name;
    if (want >= 0 && got != want) msg += " (this CPU cannot run " + request + ")";
    return msg;
}

// Pair L2's 32-input chunks for L2Layout::Pairs. Chunk c's int16 lane j holds inputs 32c + 2j and 32c + 2j + 1:
// two products of an activation in [0, NNUE_ACT_MAX] and an int8 weight. Two chunks may share an int16 sum when,
// for every output and lane, NNUE_ACT_MAX times the four weights' |w| summed fits int16: then the sum is exact
// whatever the activations. The pairs are a matching in the graph of such chunk pairs: the free chunk with the
// fewest free partners pairs first, with its partner of fewest. Then two chunks left over take the halves of a
// pair that suit them, until none do. A chunk left single is still exact (the kernel adds it alone), only
// slower. Returns the pair count, and order gets the chunks slot by slot, the pairs first, single chunks after.
static int pair_chunks(const std::vector<int8_t>& w, int L2, int total_in, std::vector<uint8_t>& order) {
    const int n = total_in / 32, lim = 32767 / NNUE_ACT_MAX;
    const size_t m = size_t(L2) * 16;
    std::vector<int> s(size_t(n) * m);   // s[c * m + o * 16 + j]: chunk c's lane j |w| sum for output o
    for (int o = 0; o < L2; ++o)
        for (int c = 0; c < n; ++c)
            for (int j = 0; j < 16; ++j) {
                const int8_t* p = &w[size_t(o) * total_in + 32 * c + 2 * j];
                s[c * m + size_t(o) * 16 + j] = std::abs(int(p[0])) + std::abs(int(p[1]));
            }
    std::vector<char> ok(size_t(n) * n, 0);
    for (int c = 0; c < n; ++c)
        for (int d = c + 1; d < n; ++d) {
            bool fits = true;
            for (size_t i = 0; i < m && fits; ++i) fits = s[c * m + i] + s[d * m + i] <= lim;
            ok[size_t(c) * n + d] = ok[size_t(d) * n + c] = fits;
        }
    std::vector<int> mate(n, -1);
    auto partners = [&](int c) {
        int k = 0;
        for (int d = 0; d < n; ++d) k += (d != c && mate[d] < 0 && ok[size_t(c) * n + d]);
        return k;
    };
    for (;;) {
        int u = -1, ku = 0;
        for (int c = 0; c < n; ++c)
            if (mate[c] < 0)
                if (const int k = partners(c); k > 0 && (u < 0 || k < ku)) { u = c; ku = k; }
        if (u < 0) break;
        int v = -1, kv = 0;
        for (int d = 0; d < n; ++d)
            if (d != u && mate[d] < 0 && ok[size_t(u) * n + d])
                if (const int k = partners(d); v < 0 || k < kv) { v = d; kv = k; }
        mate[u] = v; mate[v] = u;
    }
    for (bool more = true; more;) {
        more = false;
        for (int u = 0; u < n && !more; ++u)
            for (int v = u + 1; v < n && !more && mate[u] < 0; ++v)
                for (int a = 0; a < n && !more && mate[v] < 0; ++a) {
                    const int b = mate[a];
                    if (b < 0 || !ok[size_t(u) * n + a] || !ok[size_t(v) * n + b]) continue;
                    mate[u] = a; mate[a] = u; mate[v] = b; mate[b] = v;
                    more = true;
                }
    }
    order.clear();
    for (int c = 0; c < n; ++c)
        if (mate[c] > c) { order.push_back(uint8_t(c)); order.push_back(uint8_t(mate[c])); }
    const int pairs = int(order.size()) / 2;
    for (int c = 0; c < n; ++c)
        if (mate[c] < 0) order.push_back(uint8_t(c));
    return pairs;
}

// Arrange every tail's L2 and L3 weights the way the kernels in use read them,
// from the file's output-major order, and point the kernels' view at them.
static void arrange_tails() {
    const Kernels& k = *g_k;
    const int L1 = g_L1, L2 = g_L2, L3 = g_L3;
    const int total_in = 2 * L1;
    for (DenseTail& t : g_tails) {
        TailView v;
        if (g_int8) {
            t.l2_slot.clear();
            t.l2_pairs = 0;
            const bool by_input = k.l2_layout == L2Layout::ByInput4 && L2 == 16;
            const bool batched = k.l3_batched && L2 == 16 && L3 % 4 == 0;
            if (batched) {
                // Batched-L3 layout: dpbusd lane (o*4+j) accumulates h2-slice j against
                // l3_w[o] slice j, one interleaved 64-byte row and one dpbusd per 4 outputs.
                t.l3_w_i8.assign(t.l3_w_file.size(), 0);
                for (int o = 0; o < L3; ++o)
                    for (int j = 0; j < 4; ++j)
                        std::memcpy(&t.l3_w_i8[(static_cast<size_t>(o) * 4 + j) * 4], &t.l3_w_file[static_cast<size_t>(o) * L2 + j * 4], 4);
            } else {
                t.l3_w_i8.assign(t.l3_w_file.begin(), t.l3_w_file.end());
            }
            if (by_input) {
                // Input-chunk L2 layout: block c (64 bytes) holds, for each of the 16
                // outputs, its 4 weights for inputs 4c..4c+3, so one VPDPBUSD of a
                // broadcast 4-byte input chunk updates all 16 output sums at once.
                t.l2_w_i8.assign(t.l2_w_file.size(), 0);
                for (int c = 0; c < total_in / 4; ++c)
                    for (int o = 0; o < L2; ++o)
                        std::memcpy(&t.l2_w_i8[(static_cast<size_t>(c) * L2 + o) * 4],
                                    &t.l2_w_file[static_cast<size_t>(o) * total_in + c * 4], 4);
            } else if (k.l2_layout == L2Layout::Pairs) {
                // Paired chunks (pair_chunks), four outputs a pass: for each pass, pair k's 4 x 2 rows of 32
                // weights (output by output, its two chunks in slot order), then each single chunk's 4 rows.
                const int nslot = total_in / 32;
                std::vector<uint8_t> order;
                t.l2_pairs = pair_chunks(t.l2_w_file, L2, total_in, order);
                t.l2_slot.assign(nslot, 0);
                for (int s = 0; s < nslot; ++s) t.l2_slot[order[s]] = uint8_t(s);
                t.l2_w_i8.assign(t.l2_w_file.size(), 0);
                // Within a chunk the bytes go in vpacksswb's order, the middle two quarters swapped: the kernel
                // stores its activations as packed (the lanes pair_chunks bounds stay whole)
                size_t at = 0;
                auto put = [&](int o, int c) {
                    const int8_t* row = &t.l2_w_file[static_cast<size_t>(o) * total_in + 32 * c];
                    for (const int quarter : {0, 2, 1, 3}) {
                        std::memcpy(&t.l2_w_i8[at], row + 8 * quarter, 8);
                        at += 8;
                    }
                };
                for (int q = 0; q < L2; q += 4) {
                    for (int p = 0; p < t.l2_pairs; ++p)
                        for (int o = q; o < q + 4; ++o) { put(o, order[2 * p]); put(o, order[2 * p + 1]); }
                    for (int s = 2 * t.l2_pairs; s < nslot; ++s)
                        for (int o = q; o < q + 4; ++o) put(o, order[s]);
                }
            } else if (k.l2_layout == L2Layout::Chunk32) {
                // AVX2 SF-style chunk access: the file's [output][chunk] order becomes
                // [chunk][output], each chunk's L2 weight rows contiguous
                t.l2_w_i8.assign(t.l2_w_file.size(), 0);
                for (int c = 0; c < total_in / 32; ++c)
                    for (int o = 0; o < L2; ++o)
                        std::memcpy(&t.l2_w_i8[(static_cast<size_t>(c) * L2 + o) * 32],
                                    &t.l2_w_file[static_cast<size_t>(o) * total_in + c * 32], 32);
            } else {
                t.l2_w_i8.assign(t.l2_w_file.begin(), t.l2_w_file.end());
            }
            v.l2_w = t.l2_w_i8.data();
            v.l3_w = t.l3_w_i8.data();
            v.out_w = t.out_w_i8.data();
            v.l2_by_input = by_input;
            v.l3_batched = batched;
            v.l2_slot = t.l2_slot.empty() ? nullptr : t.l2_slot.data();
            v.l2_pairs = t.l2_pairs;
        } else {
            v.l2_wf = l2_w.data();
            v.l3_wf = l3_w.data();
            v.out_wf = out_w.data();
        }
        v.l2_b = t.l2_b.data();
        v.l3_b = t.l3_b.data();
        v.ics2 = t.ics2.data(); v.ics3 = t.ics3.data(); v.icso = t.icso;
        v.out_b = t.out_b;
        t.view = v;
    }
}

// Put the relation table's rows in the form the kernels in use read (Kernels::rel_block), in place: first back to
// the file's order where another level's kernels had arranged them.
static void arrange_relations() {
    const int want = g_rel_T ? g_k->rel_block : 0;
    if (want == g_rel_block) return;
    const size_t T = size_t(g_rel_T), rows = T ? g_rel_w.size() / T : 0;
    std::vector<uint8_t> old(T);
    for (size_t r = 0; r < rows; ++r) {
        uint8_t* const row = reinterpret_cast<uint8_t*>(g_rel_w.data()) + r * T;
        if (const size_t B = size_t(g_rel_block)) {
            std::memcpy(old.data(), row, T);
            for (size_t l = 0; l < T; l += B)
                for (size_t j = 0; j < B / 2; ++j) {
                    row[l + j] = uint8_t(old[l + 2 * j] ^ 0x80);
                    row[l + B / 2 + j] = uint8_t(old[l + 2 * j + 1] ^ 0x80);
                }
        }
        if (const size_t B = size_t(want)) {
            std::memcpy(old.data(), row, T);
            for (size_t l = 0; l < T; l += B)
                for (size_t j = 0; j < B / 2; ++j) {
                    row[l + 2 * j] = uint8_t(old[l + j] ^ 0x80);   // plus 128, as an unsigned byte
                    row[l + 2 * j + 1] = uint8_t(old[l + B / 2 + j] ^ 0x80);
                }
        }
    }
    g_rel_block = want;
}

// The whole network in the layout of the kernels in use
static void arrange_weights() {
    arrange_tails();
    arrange_relations();
}

static bool read_tensor(std::istream& f, std::vector<float>& v, int expected) {
    int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    if (n != expected) { std::fprintf(stderr, "nnue: size mismatch %d != %d\n", n, expected); return false; }
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), sizeof(float) * n);
    return f.good();
}

// LAB: rows of the relation table that belong to one part of the network (mix_amount), counted as the file has them
struct RowSpan { int first, rows, part; };

int mix_amount[MIX_LESSONS][MIX_PARTS] = {};
static std::string g_mix_path;   // the file being loaded, empty for the built-in network

// LAB: add the lessons at the end of a network's file to the network just read from it, each by its amounts.
// The section: "LMIX", int32 lessons, SP, SR. Then for each lesson int8 psq[NI][L1] in steps of 2^-SP of the grid, int32
// bias[L1] in the same steps, int8 rel[rows][T] in steps of 2^-SR of a relation step, and for each output bucket the
// changes of its real weights in float: L2[L2][2 L1], its biases, L3[L3][L2], its biases, out[L3] and its bias.
// The parts: the piece-square tables from 26 men on, from 13 on and below (0 to 2, the bias with their mean), the attack
// and pawn-pair rows (3), the pawns' shapes (4), the balance (5), the passed pawns (6), the readouts up to 12 men, up to
// 24 and above (7 to 9). The tables are added in integers and rounded once, so that a script can write the same network.
static bool mix_lessons(long at, int NI, int rows, size_t T, const std::vector<RowSpan>& spans) {
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(g_mix_path.c_str(), "rb"), std::fclose);
    std::FILE* const f = file.get();
    char tag[4] = {};
    int32_t h[3] = {};
    if (!f || std::fseek(f, at, SEEK_SET) || std::fread(tag, 1, 4, f) != 4 || std::memcmp(tag, "LMIX", 4) != 0) return true;
    bool ok = std::fread(h, 4, 3, f) == 3 && h[0] >= 1 && h[0] <= MIX_LESSONS && h[1] >= 0 && h[1] <= 8 && h[2] >= 0 && h[2] <= 8;
    if (!ok) return false;
    const int SP = 10 + h[1], SR = 10 + h[2];   // the shifts that take the amounts' 1024 and the steps out again
    const size_t L1 = size_t(g_L1), L2 = size_t(g_L2), L3 = size_t(g_L3);
    const size_t psq = size_t(NI) * L1, rel = size_t(rows) * T, tail = 2 * L1 * L2 + L2 + L2 * L3 + L3 + L3 + 1;
    const size_t lesson = psq + 4 * L1 + rel + 4 * tail * size_t(g_buckets);
    const auto get = [&](int k, size_t off, void* to, size_t bytes) {
        if (std::fseek(f, long(size_t(at) + 16 + lesson * size_t(k) + off), SEEK_SET) || std::fread(to, 1, bytes, f) != bytes) ok = false;
    };
    // The lessons' bytes at one place of theirs, each times its amount for a part, summed. False when nothing is added
    std::vector<int32_t> sum;
    std::vector<int8_t> d;
    const auto gather = [&](size_t off, size_t n, int part) {
        bool any = false;
        sum.assign(n, 0);
        d.resize(n);
        for (int k = 0; k < h[0]; ++k)
            if (const int a = mix_amount[k][part]) {
                get(k, off, d.data(), n);
                for (size_t i = 0; i < n; ++i) sum[i] += a * d[i];
                any = true;
            }
        return any;
    };
    const auto rounded = [](auto s, int shift) { return (s + (decltype(s)(1) << (shift - 1))) >> shift; };
    for (size_t p = 0; p < 3; ++p)
        for (size_t i = psq / 3 * p, end = psq / 3 * (p + 1), n = 0; i < end; i += n) {
            n = std::min(size_t(1) << 16, end - i);
            if (!gather(i, n, int(p))) continue;
            int16_t* const w = ft_w.data() + i;
            for (size_t j = 0; j < n; ++j) w[j] = int16_t(std::clamp(w[j] + rounded(sum[j], SP), -32767, 32767));
        }
    std::vector<int64_t> bias(L1, 0);
    std::vector<int32_t> b(L1);
    for (int k = 0; k < h[0]; ++k)
        if (const int a = (mix_amount[k][0] + mix_amount[k][1] + mix_amount[k][2]) / 3) {
            get(k, psq, b.data(), 4 * L1);
            for (size_t l = 0; l < L1; ++l) bias[l] += int64_t(a) * b[l];
        }
    for (size_t l = 0; l < L1; ++l) {
        ft_b_i32[l] += int32_t(rounded(bias[l], SP));
        ft_b[l] = float(ft_b_i32[l]) / FT_WSCALE;
    }
    const int places = v5rel::n_places(), attacks = v5rel::n_rows();
    std::vector<std::pair<int, int>> stands(size_t(attacks), {-1, -1});   // the places of v5rel's rows, one or two for each
    for (int place = 0; place < places; ++place)
        if (const int r = v5rel::file_row(place); r >= 0) (stands[size_t(r)].first < 0 ? stands[size_t(r)].first : stands[size_t(r)].second) = place;
    for (const RowSpan& s : spans)
        for (int from = s.first, n = 0; from < s.first + s.rows; from += n) {
            n = std::min(256, s.first + s.rows - from);
            if (!gather(psq + 4 * L1 + size_t(from) * T, size_t(n) * T, s.part)) break;
            for (int r = from; r < from + n; ++r) {
                const int32_t* const c = sum.data() + size_t(r - from) * T;
                const auto [one, two] = r < attacks ? stands[size_t(r)] : std::pair(places + r - attacks, -1);
                for (const int place : {one, two}) {
                    if (place < 0) continue;
                    int8_t* const w = g_rel_w.data() + size_t(place) * T;
                    for (size_t j = 0; j < T; ++j) w[j] = int8_t(std::clamp(w[j] + rounded(c[j], SR), -127, 127));
                }
            }
        }
    std::vector<float> x(tail);
    for (int q = 0; q < g_buckets; ++q) {
        const int part = q < 3 ? 7 : q < 6 ? 8 : 9;
        std::vector<double> c(tail, 0.0);
        bool any = false;
        for (int k = 0; k < h[0]; ++k)
            if (const int a = mix_amount[k][part]) {
                get(k, psq + 4 * L1 + rel + 4 * tail * size_t(q), x.data(), 4 * tail);
                for (size_t i = 0; i < tail; ++i) c[i] += a / 1024.0 * double(x[i]);
                any = true;
            }
        if (!any) continue;
        DenseTail& t = g_tails[size_t(q)];
        const double* p = c.data();
        // A row's real weights with their changes, in int8 again on the scale that the largest of them asks for
        const auto row = [&](int8_t* w, size_t n, float& scale, float& ics) {
            std::vector<float> m(n);
            float top = 1e-8f;
            for (size_t i = 0; i < n; ++i) {
                m[i] = float(double(w[i]) / double(scale) + p[i]);
                top = std::max(top, std::abs(m[i]));
            }
            p += n;
            scale = 127.0f / top;
            for (size_t i = 0; i < n; ++i) w[i] = int8_t(std::clamp(std::nearbyint(m[i] * scale), -127.0f, 127.0f));
            const float cs = scale * 127.0f;
            ics = 1.0f / cs;
        };
        for (size_t o = 0; o < L2; ++o) row(t.l2_w_file.data() + o * 2 * L1, 2 * L1, t.s2[o], t.ics2[o]);
        for (float& v : t.l2_b) v = float(double(v) + *p++);
        for (size_t o = 0; o < L3; ++o) row(t.l3_w_file.data() + o * L2, L2, t.s3[o], t.ics3[o]);
        for (float& v : t.l3_b) v = float(double(v) + *p++);
        row(t.out_w_i8.data(), L3, t.so, t.icso);
        t.out_b = float(double(t.out_b) + *p++);
    }
    return ok;
}

// Read a network from f, a file or the copy built into the binary, and name is
// what the report calls it.
static bool load_stream(std::istream& f, const std::string& name) {
    char magic[4];
    f.read(magic, 4);
    std::string mg(magic, 4);
    // LNN1: float tail. LNI8: int8 tail. LNB8: int8 tails, one per output
    // bucket. Its header carries the bucket count after the four sizes. LNR8:
    // LNB8 with a scale per row of L2 and L3 instead of one per layer. LNT8
    // (gen768t, docs/NNUE.md, V5-GEN768T), little-endian, every tensor after its
    // int32 element count as in LNR8: "LNT8". int32 L1, L2, L3, NI, NB. int32
    // T (relation lanes, a multiple of 64), NR (55,960 rows), FS (the feature
    // grid is x 2^FS), RS (a relation step is 2^RS units of it), PPM (pawn
    // pairs: 0 in contact, 1 all), LAYOUT (1: the v5rel index). int16
    // psq[NI][L1] (feature-major, x 2^FS). int32 psq_bias[L1]. int8 rel[NR][T],
    // then the NB tails and any tagged sections exactly as in LNR8. LAYOUT 2
    // (gen768w) has more rows in rel after the 55,960 and says what they are
    // between rel and the tails: int32 families, then for each in the table's
    // order its four-letter tag, int32 rows, int32 keys and int64 key[keys].
    // This engine knows PASS, the passed pawns' 10,368 rows, which have no
    // keys, PAWN, the pawns' shapes, a row for each key and 1,296 coarse
    // ones, and BALN, the balance, a row for each key and one for the rest.
    const bool lnt8 = (mg == "LNT8");
    if (mg != "LNN1" && mg != "LNI8" && mg != "LNB8" && mg != "LNR8" && !lnt8) { std::fprintf(stderr, "nnue: bad magic\n"); return false; }
    const bool rows = (mg == "LNR8" || lnt8);
    int32_t hdr[4];
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f) { std::fprintf(stderr, "nnue: truncated header\n"); return false; }
    int L1 = hdr[0], L2 = hdr[1], L3 = hdr[2], NI = hdr[3];
    int32_t NB = 1;
    if (mg == "LNB8" || mg == "LNR8" || lnt8) {
        f.read(reinterpret_cast<char*>(&NB), 4);
        if (!f || NB < 1 || NB > MAX_BUCKETS) { std::fprintf(stderr, "nnue: bucket count %d out of range\n", NB); return false; }
    }
    // LNT8's six fields, as above: T, NR, FS, RS, PPM (1: every pair on the same or adjacent files), LAYOUT
    int32_t rh[6] = {0, 0, 0, 0, 0, 0};
    if (lnt8) {
        f.read(reinterpret_cast<char*>(rh), sizeof(rh));
        if (!f) { std::fprintf(stderr, "nnue: truncated LNT8 header\n"); return false; }
        v5rel::init();
        if ((1 << std::clamp(rh[2], 0, 30)) != int(NNUE_FT_SCALE)) {
            std::fprintf(stderr, "nnue: LNT8 feature grid x2^%d, this engine's is x%d\n", rh[2], int(NNUE_FT_SCALE));
            return false;
        }
        if (!(rh[5] == 1 && rh[1] == v5rel::n_rows()) && !(rh[5] == 2 && rh[1] > v5rel::n_rows() && rh[1] < 1 << 20)) {
            std::fprintf(stderr, "nnue: LNT8 layout %d with %d rows; this engine knows layout 1 with %d rows and layout 2 with more\n",
                         rh[5], rh[1], v5rel::n_rows());
            return false;
        }
        if (rh[3] < 0 || rh[3] > 6 || rh[4] < 0 || rh[4] > 1) {
            std::fprintf(stderr, "nnue: LNT8 relation step 2^%d or pawn-pair mode %d out of range\n", rh[3], rh[4]);
            return false;
        }
    }
    // One block, or PB3's three (an LNT8 net with NI = 3 x NUM_INPUTS)
    const int blocks = NI == NUM_INPUTS ? 1 : (lnt8 && NI == NUM_INPUTS * PHASE_BLOCKS_MAX ? PHASE_BLOCKS_MAX : 0);
    if (!blocks) { std::fprintf(stderr, "nnue: NUM_INPUTS mismatch %d\n", NI); return false; }
    if (L1 <= 0 || L1 > NNUE_L1_MAX) { std::fprintf(stderr, "nnue: L1=%d out of range (max %d)\n", L1, NNUE_L1_MAX); return false; }
    // The SIMD loops step L1 in blocks of up to 64 lanes and L2/L3 in 8-lane blocks, and
    // the small VNNI dots read 8, 16, 32 or 64 bytes.
    const auto dense = [](int n) { return n == 8 || n == 16 || n == 32 || n == 64; };
    if (L1 % 64 != 0 || !dense(L2) || !dense(L3)) {
        std::fprintf(stderr, "nnue: unsupported layer sizes L1=%d L2=%d L3=%d\n", L1, L2, L3);
        return false;
    }
    if (lnt8 && (rh[0] <= 0 || rh[0] % 64 != 0 || rh[0] > L1)) {
        std::fprintf(stderr, "nnue: LNT8 relation lanes T=%d: a multiple of 64 up to L1=%d\n", rh[0], L1);
        return false;
    }
    // From here on the globals are overwritten. A failure part-way must not
    // leave a half-loaded net marked usable.
    g_loaded = false;
    g_int8 = (mg != "LNN1");
    g_tails.assign(NB, DenseTail{});
    g_buckets = NB;
    g_L1 = L1; g_L2 = L2; g_L3 = L3;
    g_blocks = blocks;
    g_rel_T = g_pass_base = 0;   // an LNT8 net sets these again once it has loaded whole
    g_shapes = g_balance = g_own_rows = false;
    int pass_base = 0;
    std::vector<RowSpan> spans{{0, v5rel::n_rows(), 3}};   // LAB
    bool shapes = false, balance = false;
    long long clamped = 0;
    if (lnt8) {
        // The feature layer as the engine holds it: int16 rows, feature-major, on the grid, and the bias in int32.
        auto read_count = [&](int32_t expected, const char* what) -> bool {
            int32_t n = 0;
            f.read(reinterpret_cast<char*>(&n), 4);
            if (!f || n != expected) { std::fprintf(stderr, "nnue: LNT8 %s size %d != %d\n", what, n, expected); return false; }
            return true; };
        if (!read_count(NI * L1, "piece-square table")) return false;
        ft_w.reset(static_cast<size_t>(NI) * L1);
        f.read(reinterpret_cast<char*>(ft_w.data()), std::streamsize(sizeof(int16_t) * size_t(NI) * size_t(L1)));
        if (!read_count(L1, "bias")) return false;
        ft_b_i32.resize(L1);
        f.read(reinterpret_cast<char*>(ft_b_i32.data()), std::streamsize(sizeof(int32_t) * size_t(L1)));
        ft_b.resize(L1);
        for (int l = 0; l < L1; ++l) ft_b[l] = float(ft_b_i32[l]) / FT_WSCALE;
        if (!read_count(rh[1] * rh[0], "relation table")) return false;
        const size_t T = size_t(rh[0]);
        std::vector<int8_t> rows(size_t(rh[1]) * T);
        f.read(reinterpret_cast<char*>(rows.data()), std::streamsize(rows.size()));
        if (!f) { std::fprintf(stderr, "nnue: truncated LNT8 tables\n"); return false; }
        const int places = v5rel::n_places(), attacks = v5rel::n_rows();   // the rows of other families follow the attacks' places in the file's order
        g_rel_w.reset(size_t(places + rh[1] - attacks) * T);
        g_rel_block = 0;
        for (int at = 0; at < places; ++at)
            if (const int r = v5rel::file_row(at); r >= 0) std::memcpy(g_rel_w.data() + size_t(at) * T, rows.data() + size_t(r) * T, T);
        std::memcpy(g_rel_w.data() + size_t(places) * T, rows.data() + size_t(attacks) * T, size_t(rh[1] - attacks) * T);
        if (rh[5] == 2) {
            int32_t families = 0;
            f.read(reinterpret_cast<char*>(&families), 4);
            int at = v5rel::n_rows();
            for (int i = 0; f && i < families; ++i) {
                char tag[5] = {};
                int32_t fam[2] = {0, 0};   // rows, keys
                f.read(tag, 4);
                f.read(reinterpret_cast<char*>(fam), sizeof(fam));
                if (!f || fam[1] < 0 || fam[0] < fam[1] || fam[0] > rh[1] - at) break;
                std::vector<int64_t> keys(static_cast<size_t>(fam[1]));
                f.read(reinterpret_cast<char*>(keys.data()), std::streamsize(keys.size() * sizeof(int64_t)));
                const int first = at - v5rel::n_rows();   // of the rows kept in 16 bits
                if (std::strcmp(tag, "PASS") == 0 && fam[0] == PASS_ROWS && keys.empty()) pass_base = places + first;
                else if (std::strcmp(tag, "PAWN") == 0 && fam[0] == fam[1] + SHAPE_COARSE && first + fam[0] <= 0xFFFF) {
                    shapes = true;
                    g_shape_first = first;
                    g_shape_exact = fam[1];
                    g_shape_rows.reset(keys.size());
                    for (size_t r = 0; r < keys.size(); ++r) g_shape_rows.add(shape_key_by_file(uint64_t(keys[r])), r);
                } else if (std::strcmp(tag, "BALN") == 0 && fam[0] == fam[1] + 1 && first + fam[0] <= 0xFFFF) {
                    balance = true;
                    g_balance_first = first;
                    g_balance_keys = fam[1];
                    g_balance_rows.reset(keys.size());
                    for (size_t r = 0; r < keys.size(); ++r) g_balance_rows.add(uint64_t(keys[r]), r);
                } else {
                    std::fprintf(stderr, "nnue: LNT8 layout 2 with rows of the family %s (%d, %d keys), which this engine does not know\n",
                                 tag, fam[0], fam[1]);
                    return false;
                }
                spans.push_back({at, fam[0], tag[1] == 'A' && tag[2] == 'W' ? 4 : tag[0] == 'B' ? 5 : 6});   // LAB
                at += fam[0];
            }
            if (!f || at != rh[1]) { std::fprintf(stderr, "nnue: LNT8 layout 2 whose row families do not fill its table\n"); return false; }
        }
    } else {
    std::vector<float> ft_w_raw;
    if (!read_tensor(f, ft_w_raw, L1 * NUM_INPUTS)) return false;
    ft_w.reset(static_cast<size_t>(NUM_INPUTS) * L1);
    // int16 at x2048 holds |w| < 16.0. Clamp instead of letting the cast wrap.
    for (int i = 0; i < NUM_INPUTS; ++i)
        for (int l = 0; l < L1; ++l) {
            long long q = std::llround(ft_w_raw[l * NUM_INPUTS + i] * FT_WSCALE);
            if (q > 32767 || q < -32767) { q = q > 0 ? 32767 : -32767; ++clamped; }
            ft_w[i * L1 + l] = (int16_t)q;
        }
    if (!read_tensor(f, ft_b, L1)) return false;
    ft_b_i32.resize(L1);
    for (int l = 0; l < L1; ++l) ft_b_i32[l] = std::lround(ft_b[l] * FT_WSCALE);
    }
    if (g_int8) {
        // LNI8 / LNB8: per tail, int8 weights + float bias + float scale per layer.
        // LNR8: the L2 and L3 scales are float tensors, one per row.
        auto read_i8 = [&](auto& v, int expected) -> bool {
            int32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);
            if (n != expected) { std::fprintf(stderr, "nnue: i8 size %d != %d\n", n, expected); return false; }
            v.resize(n); f.read(reinterpret_cast<char*>(v.data()), n); return f.good(); };
        // L2 and L3 are kept as stored, and arrange_tails lays them out for the kernels.
        // The factor 1 / (s x 127) of each output, computed once here (the same
        // floats, bit for bit, as computing it at every evaluation).
        std::vector<float> sc;   // LAB: the last scales read
        auto read_scales = [&](std::vector<float>& ics, int rows_n, bool per_row) -> bool {
            if (per_row) { if (!read_tensor(f, sc, rows_n)) return false; }
            else { float one = 1.0f; f.read(reinterpret_cast<char*>(&one), 4); sc.assign(rows_n, one); }
            ics.resize(rows_n);
            for (int o = 0; o < rows_n; ++o) {
                const float cs = sc[o] * 127.0f;
                ics[o] = 1.0f / cs;
            }
            return f.good(); };
        for (DenseTail& t : g_tails) {
        if (!read_i8(t.l2_w_file, L2 * 2 * L1)) return false;
        if (!read_tensor(f, t.l2_b, L2)) return false;
        if (!read_scales(t.ics2, L2, rows)) return false;
        t.s2 = sc;
        if (!read_i8(t.l3_w_file, L3 * L2)) return false;
        if (!read_tensor(f, t.l3_b, L3)) return false;
        if (!read_scales(t.ics3, L3, rows)) return false;
        t.s3 = sc;
        if (!read_i8(t.out_w_i8, L3)) return false;
        std::vector<float> ob;
        if (!read_tensor(f, ob, 1)) return false;
        t.out_b = ob[0];
        {   // the output layer has one row: its scale is a single float in every format
            std::vector<float> ico;
            if (!read_scales(ico, 1, false)) return false;
            t.icso = ico[0];
            t.so = sc[0];
        }
        if (!f) { std::fprintf(stderr, "nnue: truncated dense tail\n"); return false; }
        }
    } else {
        DenseTail& t = g_tails[0];
        if (!read_tensor(f, l2_w, L2 * 2 * L1)) return false;
        if (!read_tensor(f, t.l2_b, L2)) return false;
        if (!read_tensor(f, l3_w, L3 * L2)) return false;
        if (!read_tensor(f, t.l3_b, L3)) return false;
        std::vector<float> out_w_raw;
        if (!read_tensor(f, out_w_raw, L3)) return false;
        out_w = out_w_raw;
        int32_t ob_n;
        f.read(reinterpret_cast<char*>(&ob_n), 4);
        if (ob_n != 1) { std::fprintf(stderr, "nnue: out.bias size %d\n", ob_n); return false; }
        f.read(reinterpret_cast<char*>(&t.out_b), sizeof(float));
    }
    // An optional DOSL linear head (a LINH section of float weights), which this engine skips.
    long mix_at = 0;   // LAB: where the network ends and its lessons may begin
    {
        char tag[4] = {0,0,0,0};
        std::streampos save = f.tellg();
        mix_at = long(std::streamoff(save));
        f.read(tag, 4);
        if (f.gcount() == 4 && tag[0]=='L' && tag[1]=='I' && tag[2]=='N' && tag[3]=='H') {
            int32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);
            if (n > 0 && n <= NUM_INPUTS) {
                f.seekg(static_cast<long>(n) * 4, std::ios::cur);
            }
        } else {
            f.seekg(save);   // not a LINH section, so rewind (older net format)
        }
    }
    if (lnt8 && !g_mix_path.empty() && !mix_lessons(mix_at, NI, rh[1], size_t(rh[0]), spans)) {
        std::fprintf(stderr, "nnue: damaged lessons in %s\n", g_mix_path.c_str());
        return false;
    }
    choose_kernels();
    if (lnt8) {
        g_rel_T = rh[0];
        g_rel_rs = rh[3];
        g_rel_ppm = rh[4];
        g_pass_base = pass_base;
        g_shapes = shapes;
        g_balance = balance;
        g_own_rows = shapes || balance || pass_base;
        const char* chk = std::getenv("LUMINEX_REL_CHECK");
        g_rel_check = chk ? std::atoi(chk) : 0;
    }
    arrange_weights();
    g_loaded = true;
    ++g_net_id;   // refresh-cache entries of the previous net are stale
    // The report: an info string (stdout carries UCI traffic) ending with the
    // kernels' instruction-set level (SimdLevel), then any warning. It is kept
    // for take_report(), not printed here.
    // An LNT8 net's architecture is gen, its lanes and a letter: t with one block, u with phase blocks, w with the
    // rows of LAYOUT 2 (docs/NNUE.md).
    if (lnt8)
        g_report = std::format("info string NNUE evaluation using {} (gen{}{}: int8 L1={} L2={} L3={}{}, {} output buckets, "
                               "a scale per row, relation lanes T={}, {} rows, step 2^{}, pawn pairs {}{}), SIMD level {}\n",
                               name, L1, rh[5] == 2 ? 'w' : g_blocks > 1 ? 'u' : 't', L1, L2, L3,
                               g_blocks > 1 ? std::format(", {} phase blocks", g_blocks) : std::string(), NB,
                               g_rel_T, rh[1], g_rel_rs, g_rel_ppm ? "all" : "in contact",
                               g_rel_check ? ", LUMINEX_REL_CHECK on" : "", g_k->name);
    else if (NB > 1)
        g_report = std::format("info string NNUE evaluation using {} (int8 L1={} L2={} L3={}, {} output buckets{}), SIMD level {}\n",
                               name, L1, L2, L3, NB, rows ? ", a scale per row" : "", g_k->name);
    else
        g_report = std::format("info string NNUE evaluation using {} ({} L1={} L2={} L3={}), SIMD level {}\n",
                               name, g_int8 ? "int8" : "float", L1, L2, L3, g_k->name);
    if (clamped > 0)
        g_report += std::format("info string NNUE warning: {} feature weights exceed the int16 range and were clamped\n",
                                clamped);
    return true;
}

bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "nnue: cannot open %s\n", path.c_str()); return false; }
    g_mix_path = path;
    return load_stream(f, path);
}

namespace {
// Read-only stream buffer over bytes already in memory, seekable because the
// loader probes for an optional trailing section and rewinds when it is absent.
class MemoryBuffer : public std::streambuf {
public:
    MemoryBuffer(const unsigned char* data, std::size_t size) {
        char* p = reinterpret_cast<char*>(const_cast<unsigned char*>(data));
        setg(p, p, p + size);
    }

protected:
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
        if (!(which & std::ios_base::in)) return pos_type(off_type(-1));
        char* from = dir == std::ios_base::beg ? eback() : dir == std::ios_base::cur ? gptr() : egptr();
        if (off < eback() - from || off > egptr() - from) return pos_type(off_type(-1));
        setg(eback(), from + off, egptr());
        return pos_type(off_type(gptr() - eback()));
    }
    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(off_type(pos), std::ios_base::beg, which);
    }
};
} // namespace

bool has_embedded() { return embedded_net().size > 0; }

std::string take_report() {
    std::string report = std::exchange(g_report, std::string());
    return g_loaded ? report : std::string();   // a load that failed part-way left no net to report
}

bool load_embedded() {
    const EmbeddedNet net = embedded_net();
    if (net.size == 0) return false;
    MemoryBuffer buf(net.data, net.size);
    std::istream f(&buf);
    g_mix_path.clear();
#ifdef LUMINEX_EMBED_NAME
    return load_stream(f, std::string("built-in ") + LUMINEX_EMBED_NAME);   // the built-in file's own name
#else
    return load_stream(f, std::string("built-in ") + DEFAULT_NET);
#endif
}

static inline const int16_t* feature_row(bool white_pov, int ksq, int sq, Piece piece, int block) {
    return &ft_w[(static_cast<size_t>(block) * NUM_INPUTS + static_cast<size_t>(halfka_idx(white_pov, ksq, sq, piece)))
                 * g_L1];
}

// Rebuild side p's lanes from the board: the bias, then every piece's row in
// square order, in wrapping int16 arithmetic (refresh_lanes): the exact sum
// whenever it fits int16.
static void refresh_perspective(const Position& pos, Accumulator& a, int p) {
    bool white_pov = (p == 0);
    int ksq = static_cast<int>(pos.king_sq(white_pov ? WHITE : BLACK));
    const int block = phase_block(popcount(pos.pieces()));
    const int16_t* rows[NUM_SQ];
    int n = 0;
    for (int sq = 0; sq < NUM_SQ; ++sq) {
        Piece pc = pos.piece_on(Square(sq));
        if (pc == NO_PIECE) continue;
        rows[n++] = feature_row(white_pov, ksq, sq, pc, block);
    }
    NNUE_K(refresh_lanes)(a.v[p], ft_b_i32.data(), rows, n, g_L1);
}

// Refresh cache: per perspective, own-king square and phase block, the lanes
// of the board that king square last saw in that block. A king move then applies only the pieces that
// differ from that board instead of rebuilding from every piece. The cached
// sums are exact int32, saturated only on the copy into the int16
// accumulator, so an entry reused for a whole game never drifts. Entries
// built under a different net (net_id) start over from the bias.
struct alignas(64) RefreshEntry {
    int32_t acc[NNUE_L1_MAX];
    Bitboard pieces[2][6];   // [color][piece type] of the board acc describes
    uint32_t net_id = 0;
};

static inline RefreshEntry* refresh_cache() {
    thread_local std::vector<RefreshEntry> store(2 * NUM_SQ * PHASE_BLOCKS_MAX);
    return store.data();
}

// Rebuild side p from the board `pieces` with its king on ksq, through the
// refresh cache. The entry's int32 lanes are the exact sum for the board it
// holds, so after the diff they are the exact sum for `pieces`, saturated once
// here: the result does not depend on what the entry held before, which is
// what lets a rebuild wait until an evaluation needs it.
static void refresh_from_board(const Bitboard (&pieces)[2][6], int ksq, Accumulator& a, int p, int block) {
    bool white_pov = (p == 0);
    RefreshEntry& e = refresh_cache()[(block * 2 + p) * NUM_SQ + ksq];
    if (e.net_id != g_net_id) {
        std::memcpy(e.acc, ft_b_i32.data(), sizeof(int32_t) * size_t(g_L1));
        std::memset(e.pieces, 0, sizeof(e.pieces));
        e.net_id = g_net_id;
    }
    const int16_t* gone_rows[NUM_SQ];
    const int16_t* added_rows[NUM_SQ];
    int ngone = 0, nadded = 0;
    for (int c = 0; c < 2; ++c)
        for (int pt = PAWN; pt <= KING; ++pt) {
            Bitboard now = pieces[c][pt];
            Bitboard was = e.pieces[c][pt];
            if (now == was) continue;
            Piece pc = make_piece(Color(c), PieceType(pt));
            for (Bitboard gone = was & ~now; gone; )
                gone_rows[ngone++] = feature_row(white_pov, ksq, pop_lsb(gone), pc, block);
            for (Bitboard added = now & ~was; added; )
                added_rows[nadded++] = feature_row(white_pov, ksq, pop_lsb(added), pc, block);
            e.pieces[c][pt] = now;
        }
    NNUE_K(refresh_cached)(e.acc, gone_rows, ngone, added_rows, nadded, a.v[p], g_L1);
}

// Sides [p_begin, p_end) of `child` from those of `parent` and the move
// recorded in d (a ply that rebuilds none of these sides). The move is decoded
// once for both sides.
static void apply_delta(const PlyDelta& d, const Accumulator& parent, Accumulator& child,
                        int p_begin, int p_end) {
    if (d.null_move) {
        for (int p = p_begin; p < p_end; ++p)
            std::memcpy(child.v[p], parent.v[p], sizeof(int16_t) * size_t(g_L1));
        return;
    }
    const Move m = d.move;
    const Square from = m.from(), to = m.to();
    const Color us = color_of_piece(d.moved), them = ~us;
    const PieceType moved_pt = piece_type_of(d.moved);
    const bool promo = m.is_promotion(), ep = m.is_en_passant(), castling = m.is_castling();
    const Piece from_pc = make_piece(us, promo ? PAWN : moved_pt);
    const Piece to_pc   = make_piece(us, promo ? PieceType(m.promotion_type()) : moved_pt);
    Square rfrom = SQUARE_NONE, rto = SQUARE_NONE, cap_sq = to;
    Piece cap_pc = NO_PIECE;
    if (castling) {
        const bool kingside = to == (us == WHITE ? Square(G1) : Square(G8));
        rfrom = kingside ? (us == WHITE ? Square(H1) : Square(H8)) : (us == WHITE ? Square(A1) : Square(A8));
        rto   = kingside ? (us == WHITE ? Square(F1) : Square(F8)) : (us == WHITE ? Square(D1) : Square(D8));
    } else if (ep) {
        cap_sq = Square(to - (us == WHITE ? 8 : -8));
        cap_pc = make_piece(them, PAWN);
    } else if (d.captured != PT_NONE) {
        cap_pc = make_piece(them, d.captured);
    }
    const Piece rook = make_piece(us, ROOK);
    // Per side: + the moved piece on its new square, - it on the old one, then
    // - the captured piece, or for castling - and + the rook.
    DeltaRows jobs[2];
    int njobs = 0;
    for (int p = p_begin; p < p_end; ++p) {
        const bool white_pov = (p == 0);
        const int ksq = d.ksq[p];
        DeltaRows& r = jobs[njobs++];
        r.parent = parent.v[p];
        r.child = child.v[p];
        r.add0 = feature_row(white_pov, ksq, to, to_pc, d.block);
        r.sub0 = feature_row(white_pov, ksq, from, from_pc, d.block);
        r.sub1 = nullptr;
        r.add1 = nullptr;
        if (castling) {
            r.sub1 = feature_row(white_pov, ksq, rfrom, rook, d.block);
            r.add1 = feature_row(white_pov, ksq, rto, rook, d.block);
        } else if (cap_pc != NO_PIECE) {
            r.sub1 = feature_row(white_pov, ksq, cap_sq, cap_pc, d.block);
        }
    }
    NNUE_K(update_lanes)(jobs, njobs, g_L1);
}

// ---- gen768t: the relation lanes ----
// A ply's relation lanes come from its parent's and the rows its move adds and removes, which the finder reads
// off the board before the move (the board after each move is kept per ply). A side whose own king crossed the
// d/e files at a ply has every index changed there, so that side is rebuilt from that ply's board. Like the
// piece-square lanes they are brought current when an evaluation needs them. The rows of the plies a catch-up
// replays are found before the piece-square lanes are worked. The rows are not prefetched: four lines a row, about
// forty a ply, outrun the core's outstanding-miss slots and slow the search down.

static_assert(sizeof(Piece) == 1 && NO_PIECE == 12, "the finder reads the mailbox as bytes, 12 for an empty square");
static inline void rel_snapshot(const Position& pos, v5rel::Bd& b) {
    std::memcpy(b.pc, pos.mailbox(), 64);
    for (int c = 0; c < 2; ++c)
        for (int pt = PAWN; pt <= KING; ++pt) b.by[c * 6 + pt] = pos.pieces(Color(c), PieceType(pt));
    b.by[12] = 0;
    b.occ = pos.pieces();
    b.pawns = pos.pawn_key();
}

static inline void rel_apply(const int16_t* parent, int16_t* child, const uint32_t* add, int na, const uint32_t* sub, int ns) {
    NNUE_K(rel_rows)(parent, child, g_rel_w.data(), add, na, sub, ns, g_rel_T);
}
static inline void rel_apply(const int16_t* parent, int16_t* child, const v5rel::RowLists& L, int p) {
    rel_apply(parent, child, L.add.row[p], L.add.n[p], L.sub.row[p], L.sub.n[p]);
}

// gen768w: two families of rows that change only where a pawn moves or a piece falls. They stand in the relation lanes
// with the others.
//
// The pawns' shapes, six rows a view, one for every three neighbouring files (a to c up to f to h) of the board as the
// view sees it, its own pawns moving up and its king on files e to h. A row is the exact places of both sides' pawns on
// them, ranks 2 to 7, where the network's vocabulary has that shape, else a coarse row by what stands on each file.
//
// The balance, one row a view: each side's knights, bishops and rooks (up to 2 of each) and queens (none or some), whether
// single bishops run on opposite colours, each side's pawns on either half of the board as the view sees it (up to 4) and
// its passed pawns (up to 2), where the vocabulary has that balance. Else a row by the pieces, each side's number of
// pawns and whether one half of the board has none, or the last row where that is not in it either.
//
// Each ply has a record of its board's rows. A search meets the same pawns and the same balances again and again, so a
// thread keeps what it has worked out for them (OwnKept).
struct OwnRows {
    uint64_t row[2][2];   // each view's rows, counted from v5rel::n_rows(), 16 bits each: the six shapes', the balance's, a 0
    Bitboard passed;      // both sides' passed pawns on their fifth to seventh ranks (passed_rows)
    uint32_t pawns[2];    // what a view's balance reads of the pawns: their part of its key, then from bit 16 on that of its second key
};
static inline OwnRows* own_stack() {
    thread_local std::vector<OwnRows> store(NNUE_MAX_PLY);
    return store.data();
}
struct OwnKept {
    static constexpr size_t PAWNS = 1024, BALANCES = 1024;   // about one in four is worked out again
    struct Pawns { uint64_t key = 0; OwnRows rows; };                // by the pawns and the kings' halves, no balance in the rows
    struct Balance { uint64_t key = 0; uint32_t row[2] = {0, 0}; };  // both views' rows by everything a balance reads
    std::vector<Pawns> pawns{PAWNS};
    std::vector<Balance> balances{BALANCES};
    uint32_t net_id = 0;   // the network they are of
};
static inline OwnKept& own_kept() {
    thread_local OwnKept kept;
    if (kept.net_id != g_net_id) {
        std::fill(kept.pawns.begin(), kept.pawns.end(), OwnKept::Pawns{});
        std::fill(kept.balances.begin(), kept.balances.end(), OwnKept::Balance{});
        kept.net_id = g_net_id;
    }
    return kept;
}
constexpr Bitboard FAR_RANKS[2] = {0x00FFFFFF00000000ULL, 0x00000000FFFFFF00ULL};   // the fifth to seventh of each side

// A view's pawns by files: the places of ranks 2 to 7, six bits a file, from the view's file a on
static inline uint64_t pawn_places(Bitboard b, int p, bool mirrored) {
    if (p) b = std::byteswap(b);
    uint64_t t = (b ^ b << 28) & 0x0F0F0F0F00000000ULL;   // turned about the long diagonal, file f is byte f
    b ^= t ^ t >> 28;
    t = (b ^ b << 14) & 0x3333000033330000ULL;
    b ^= t ^ t >> 14;
    t = (b ^ b << 7) & 0x5500550055005500ULL;
    b ^= t ^ t >> 7;
    if (mirrored) b = std::byteswap(b);
    b = b >> 1 & 0x3F3F3F3F3F3F3F3FULL;
    b = (b & 0x003F003F003F003FULL) | (b >> 2 & 0x0FC00FC00FC00FC0ULL);
    b = (b & 0x00000FFF00000FFFULL) | (b >> 4 & 0x00FFF00000FFF000ULL);
    return (b & 0xFFFFFFULL) | (b >> 8 & 0xFFFFFF000000ULL);
}

static int shape_row(uint64_t own, uint64_t enemy, int w) {
    const uint64_t a = own >> 6 * w & 0x3FFFF, b = enemy >> 6 * w & 0x3FFFF;
    if (const int row = g_shape_rows.find(uint64_t(w) << 36 | a << 18 | b); row >= 0) return g_shape_first + row;
    int row = w;
    for (int f = 0; f < 18; f += 6) {   // 0 no pawn, 1 own ones, 2 enemy ones, or of both sides 3 a pair locked head on, 4 some still to meet, 5 all past each other
        const unsigned o = unsigned(a >> f) & 63, e = unsigned(b >> f) & 63;
        row = row * 6 + (!o ? (e ? 2 : 0) : !e ? 1 : (o << 1 & e) ? 3 : e > (o & (0 - o)) ? 4 : 5);
    }
    return g_shape_first + g_shape_exact + row;
}

// The pieces of a balance: White's knights, bishops, rooks and queens in seven bits, Black's in the next seven, then
// whether single bishops run on opposite colours
static inline uint64_t balance_pieces(const v5rel::Bd& b) {
    const auto pieces = [&](int c) {
        const auto count = [&](PieceType pt, int most) { return std::min(popcount(b.by[c * 6 + pt]), most); };
        return uint64_t(count(KNIGHT, 2) | count(BISHOP, 2) << 2 | count(ROOK, 2) << 4 | count(QUEEN, 1) << 6);
    };
    constexpr Bitboard LIGHT = 0x55AA55AA55AA55AAULL;
    const Bitboard white = b.by[BISHOP], black = b.by[6 + BISHOP];
    const bool opposite = popcount(white) == 1 && popcount(black) == 1 && !(white & LIGHT) != !(black & LIGHT);
    return pieces(WHITE) | pieces(BLACK) << 7 | uint64_t(opposite) << 14;
}

// The balance's row for a view, its own pieces first in `pieces` (balance_pieces) and `pawns` its OwnRows::pawns
static int balance_row(uint64_t pieces, uint32_t pawns) {
    int row = g_balance_rows.find(pieces << 16 | (pawns & 0xFFFF));
    if (row < 0) row = g_balance_rows.find(1ULL << 40 | pieces << 9 | pawns >> 16);
    return g_balance_first + (row < 0 ? g_balance_keys : row);
}

// Puts the balance's rows into a record that has everything else
static void put_balance(const v5rel::Bd& b, OwnRows& o) {
    const uint64_t pieces = balance_pieces(b);
    const uint64_t key = 1ULL << 63 | pieces << 41 | uint64_t(o.pawns[1] & 0xFFFF) << 25 | o.pawns[0];   // the rest of pawns[1] is in pawns[0]
    OwnKept::Balance& k = own_kept().balances[(key * 0x9E3779B97F4A7C15ULL >> 40) % OwnKept::BALANCES];
    if (k.key != key) {
        k.key = key;
        k.row[0] = uint32_t(balance_row(pieces, o.pawns[0]));
        k.row[1] = uint32_t(balance_row((pieces >> 7 & 0x7F) | (pieces & 0x7F) << 7 | (pieces & 1 << 14), o.pawns[1]));
    }
    for (int p = 0; p < 2; ++p) o.row[p][1] = (o.row[p][1] & 0xFFFFFFFF) | uint64_t(k.row[p]) << 32;
}

// Is side p's king on files a to d, so that its view is mirrored?
static inline bool mirrored_view(const v5rel::Bd& b, int p) { return (std::countr_zero(b.by[p * 6 + KING]) & 7) < 4; }

// Everything of a record but the balance's rows, worked out from the board
static void find_pawn_rows(const v5rel::Bd& b, OwnRows& o) {
    const Bitboard white = b.by[PAWN], black = b.by[6 + PAWN];
    // Where a pawn still has an enemy pawn ahead of it on its file or a file beside: below Black's pawns, above White's
    Bitboard below = black >> 8, above = white << 8;
    below |= below >> 8; below |= below >> 16; below |= below >> 32;
    above |= above << 8; above |= above << 16; above |= above << 32;
    const Bitboard passed[2] = {white & ~(below | shift_e(below) | shift_w(below)), black & ~(above | shift_e(above) | shift_w(above))};
    o.passed = (passed[0] & FAR_RANKS[0]) | (passed[1] & FAR_RANKS[1]);
    const auto upto = [](uint64_t pawns, int most) { return uint32_t(std::min(popcount(pawns), most)); };
    for (int p = 0; p < 2; ++p) {
        const bool mirrored = mirrored_view(b, p);
        const uint64_t own = pawn_places(b.by[p * 6 + PAWN], p, mirrored), enemy = pawn_places(b.by[(1 - p) * 6 + PAWN], p, mirrored), all = own | enemy;
        uint64_t row[SHAPE_WINDOWS] = {};
        if (g_shapes)
            for (int w = 0; w < SHAPE_WINDOWS; ++w) row[w] = uint64_t(shape_row(own, enemy, w));
        o.row[p][0] = row[0] | row[1] << 16 | row[2] << 32 | row[3] << 48;
        o.row[p][1] = row[4] | row[5] << 16;
        const uint32_t halves = upto(own & 0xFFFFFF, 4) | upto(own >> 24, 4) << 3 | upto(enemy & 0xFFFFFF, 4) << 6 | upto(enemy >> 24, 4) << 9;
        const uint32_t numbers = upto(own, 8) << 5 | upto(enemy, 8) << 1 | uint32_t(!(all & 0xFFFFFF) || !(all >> 24));
        o.pawns[p] = upto(passed[p], 2) | upto(passed[1 - p], 2) << 2 | halves << 4 | numbers << 16;
    }
}

// The record of the board b
static void own_rows(const v5rel::Bd& b, OwnRows& o) {
    const uint64_t key = b.pawns ^ (1 + uint64_t(mirrored_view(b, 0)) + 2 * uint64_t(mirrored_view(b, 1))) * 0x9E3779B97F4A7C15ULL;
    OwnKept::Pawns& k = own_kept().pawns[key % OwnKept::PAWNS];
    if (k.key != key) {
        find_pawn_rows(b, k.rows);
        k.key = key;
    }
    o = k.rows;
    if (g_balance) put_balance(b, o);
}

// Ply i's record: its parent's where the move changed nothing the rows depend on
static void own_rows_at(int i, const v5rel::Bd* boards, PlyDelta* ds, OwnRows* records) {
    PlyDelta& d = ds[i];
    if (d.own) return;
    d.own = true;
    if (i > 0 && ds[i - 1].own && boards[i].pawns == boards[i - 1].pawns && !d.relflip[0] && !d.relflip[1]) {
        records[i] = records[i - 1];
        if (g_balance && !d.null_move && d.captured != PT_NONE) put_balance(boards[i], records[i]);
    } else own_rows(boards[i], records[i]);
}

// The k-th of the four row numbers in a word of OwnRows::row, as a row of the table
static inline uint32_t own_row(uint64_t word, int k) { return uint32_t(v5rel::n_places()) + uint32_t(word >> 16 * k & 0xFFFF); }

// One side's relation lanes from the board alone, `own` its record.
static void rel_rebuild(const v5rel::Bd& b, int p, int16_t* lanes, const OwnRows& own) {
    alignas(64) static const int16_t zero[NNUE_L1_MAX] = {};
    uint32_t active[v5rel::MAX_ACTIVE + v5rel::MORE_ROWS];
    int n = v5rel::enumerate(b, p, g_rel_ppm, active);
    for (int k = g_shapes ? 0 : SHAPE_WINDOWS; k < SHAPE_WINDOWS + int(g_balance); ++k) active[n++] = own_row(own.row[p][k >> 2], k & 3);
    rel_apply(zero, lanes, active, n, nullptr, 0);
}

// gen768w: one table row for each passed pawn on its fifth rank or further (OwnRows::passed). A row binds what decides
// whether the pawn queens, all of it seen from the pawn's side: its rank and its file by the distance from the edge, its
// stop square (0 free, 1 free but attacked by the enemy, 2 an own piece on it, 3 an enemy piece on it), whether the
// enemy attacks the queening square, the enemy king's distance to that square, the own king's to the stop square, and
// the enemy's force (0 pawns only, 1 a minor piece, 2 a rook or queen). Attacks are those on the board as it stands. A
// view's own pawns have the first half of the rows, the other side's the second. rows[p] gets the rows of side p's
// view, in one order for both. Returns how many there are.
constexpr int MAX_PASSED = 48;   // a pawn on every square of those ranks, since a position set by hand may have more than sixteen

// Every square's diagonals on an empty board
constexpr auto DIAGONALS = [] {
    std::array<Bitboard, 64> t{};
    for (int s = 0; s < 64; ++s)
        for (int q = 0; q < 64; ++q) {
            const int df = (s & 7) - (q & 7), dr = (s >> 3) - (q >> 3);
            if (s != q && (df == dr || df == -dr)) t[size_t(s)] |= 1ULL << q;
        }
    return t;
}();

// Does side c attack square s? The sliders' tables, which cost a cache miss, are read only where a slider stands on a
// line through s.
static bool attacked_by(const Position& pos, Color c, Square s, Bitboard occ) {
    if ((pawn_attacks_bb(Color(c ^ 1), s) & pos.pieces(c, PAWN)) | (knight_attacks_bb(s) & pos.pieces(c, KNIGHT))
        | (king_attacks_bb(s) & square_bb(pos.king_sq(c)))) return true;
    const Bitboard straight = rook_attacks_bb(s) & pos.pieces(c, ROOK, QUEEN), diagonal = DIAGONALS[size_t(s)] & pos.pieces(c, BISHOP, QUEEN);
    return (straight && (rook_attacks_bb(s, occ) & straight)) || (diagonal && (bishop_attacks_bb(s, occ) & diagonal));
}

static int passed_rows(const Position& pos, Bitboard both, uint32_t (&rows)[2][MAX_PASSED]) {
    int n = 0;
    for (const Color us : {WHITE, BLACK}) {
        Bitboard passed = both & pos.pieces(us, PAWN);
        if (!passed) continue;
        const Color them = Color(us ^ 1);
        const Bitboard occ = pos.pieces();
        const int force = pos.pieces(them, ROOK, QUEEN) ? 2 : pos.pieces(them, KNIGHT, BISHOP) ? 1 : 0;
        do {
            const int s = int(pop_lsb(passed)), file = s & 7, rank = us == WHITE ? s >> 3 : 7 - (s >> 3);
            const Square stop = Square(us == WHITE ? s + 8 : s - 8), last = Square(us == WHITE ? 56 + file : file);
            const int held = attacked_by(pos, them, last, occ);
            const int state = pos.pieces(them) & square_bb(stop) ? 3 : pos.pieces(us) & square_bb(stop) ? 2 : stop == last ? held : attacked_by(pos, them, stop, occ);
            const int their_king = std::clamp(distance(pos.king_sq(them), last) - 1, 0, 5);
            const int our_king = std::clamp(distance(pos.king_sq(us), stop) - 1, 0, 2);
            const int row = g_pass_base + ((((((rank - 4) * 4 + std::min(file, 7 - file)) * 4 + state) * 2 + held) * 6 + their_king) * 3 + our_king) * 3 + force;
            rows[us][n] = uint32_t(row);
            rows[them][n] = uint32_t(row + PASS_ROWS / 2);
            ++n;
        } while (passed);
    }
    return n;
}

// Both sides' relation lanes as an evaluation reads them: the lanes kept move by move, or, where the net has the passed
// pawns' rows and the position has such pawns, those rows added to them in buf (nothing of it is kept, so a move costs
// these rows nothing). Sixteen of them on top of the 255 rows a lane can hold (Kernels::rel_rows) would pass int16 on
// paper. No position has both: so many relations need promoted queens, and a pawn that still stands is a queen less.
static void relation_lanes(const Position& pos, const int16_t* (&lanes)[2], int16_t (&buf)[2][NNUE_L1_MAX]) {
    int16_t* const R = rel_lane_stack();
    for (int p = 0; p < 2; ++p) lanes[p] = rel_side(R, pos.state_ply(), p);
    if (!g_pass_base) return;
    const Bitboard passed = own_stack()[pos.state_ply()].passed;
    if (!passed) return;
    uint32_t rows[2][MAX_PASSED];
    const int n = passed_rows(pos, passed, rows);
    for (int p = 0; p < 2; ++p) {
        rel_apply(lanes[p], buf[p], rows[p], n, nullptr, 0);
        lanes[p] = buf[p];
    }
}

struct RelPlan {
    bool todo[2], cold[2];
    int start[2];
    int lo;          // the first ply whose rows are needed
    bool buffered;   // the rows of plies lo..ply sit in rel_buf()
};

// The rows ply i's move adds and removes for each side p with need[p]: the finder's, then the shapes' and the balance's
// in which its record differs from its parent's.
static void ply_rows(int i, const v5rel::Bd* boards, PlyDelta* ds, const bool need[2], v5rel::RowLists& L) {
    v5rel::find(boards[i - 1], ds[i].move, g_rel_ppm, need, L);
    if (!g_own_rows) return;
    OwnRows* const S = own_stack();
    own_rows_at(i - 1, boards, ds, S);
    own_rows_at(i, boards, ds, S);
    for (int p = 0; p < 2; ++p) {
        if (!need[p]) continue;
        for (int h = 0; h < 2; ++h) {
            const uint64_t was = S[i - 1].row[p][h], now = S[i].row[p][h];
            for (uint64_t differ = was ^ now; differ; ) {
                const int k = std::countr_zero(differ) / 16;
                L.sub.row[p][L.sub.n[p]++] = own_row(was, k);
                L.add.row[p][L.add.n[p]++] = own_row(now, k);
                differ &= ~(0xFFFFULL << 16 * k);
            }
        }
    }
}

// Before the piece-square work: which plies each side's relation lanes need, and their rows.
static void rel_plan(int ply, PlyDelta* ds, RelPlan& rp, bool pr) {
    rp.lo = ply + 1;
    rp.buffered = false;
    for (int p = 0; p < 2; ++p) {
        rp.todo[p] = !ds[ply].relc[p];
        rp.cold[p] = false;
        rp.start[p] = ply;
        if (!rp.todo[p]) continue;
        int j = ply;
        while (j > 0 && !ds[j].relc[p] && !ds[j].relflip[p]) --j;
        if (!ds[j].relc[p] && !ds[j].relflip[p]) { rp.cold[p] = true; continue; }   // nothing below computed on this thread
        rp.start[p] = j;
        rp.lo = std::min(rp.lo, j + 1);
    }
    if (rp.lo > ply || ply - rp.lo + 1 > REL_WALK) return;
    const long long t0 = pr ? rdtsc() : 0;
    v5rel::RowLists* const buf = rel_buf();
    const v5rel::Bd* const boards = rel_boards();
    for (int i = rp.lo; i <= ply; ++i) {
        if (ds[i].null_move) continue;
        const bool need[2] = {rp.todo[0] && !rp.cold[0] && i > rp.start[0], rp.todo[1] && !rp.cold[1] && i > rp.start[1]};
        ply_rows(i, boards, ds, need, buf[i - rp.lo]);
    }
    rp.buffered = true;
    if (pr) { st_rel_find.cyc += rdtsc() - t0; st_rel_find.n += ply - rp.lo + 1; }
}

// After the piece-square work: bring this ply's relation lanes up to date.
static void rel_finish(const Position& pos, int ply, PlyDelta* ds, const RelPlan& rp, bool pr) {
    int16_t* const R = rel_lane_stack();
    OwnRows* const S = own_stack();
    v5rel::Bd* const boards = rel_boards();
    for (int p = 0; p < 2; ++p) {
        if (!rp.todo[p]) continue;
        if (rp.cold[p]) {
            const long long t0 = pr ? rdtsc() : 0;
            rel_snapshot(pos, boards[ply]);
            if (g_own_rows) own_rows(boards[ply], S[ply]);
            rel_rebuild(boards[ply], p, rel_side(R, ply, p), S[ply]);
            ds[ply].relc[p] = ds[ply].own = true;
            if (pr) { st_rel_rebuild.cyc += rdtsc() - t0; st_rel_rebuild.n++; }
            continue;
        }
        const int j = rp.start[p];
        if (!ds[j].relc[p]) {   // this side's king crossed d/e at j: every row changed
            const long long t0 = pr ? rdtsc() : 0;
            if (g_own_rows) own_rows_at(j, boards, ds, S);
            rel_rebuild(boards[j], p, rel_side(R, j, p), S[j]);
            ds[j].relc[p] = true;
            if (pr) { st_rel_rebuild.cyc += rdtsc() - t0; st_rel_rebuild.n++; }
        }
        const long long t0 = pr ? rdtsc() : 0;
        for (int i = j + 1; i <= ply; ++i) {
            if (g_own_rows) own_rows_at(i, boards, ds, S);
            if (ds[i].null_move) std::memcpy(rel_side(R, i, p), rel_side(R, i - 1, p), sizeof(int16_t) * size_t(g_rel_T));
            else {
                v5rel::RowLists local;
                const v5rel::RowLists* L;
                if (rp.buffered) L = &rel_buf()[i - rp.lo];
                else {   // a walk longer than the buffer: find the rows here
                    const bool need[2] = {p == 0, p == 1};
                    ply_rows(i, boards, ds, need, local);
                    L = &local;
                }
                rel_apply(rel_side(R, i - 1, p), rel_side(R, i, p), *L, p);
                if (pr) { g_rel_rows += L->add.n[p] + L->sub.n[p]; ++g_rel_plies; }
            }
            ds[i].relc[p] = true;
        }
        if (pr) { st_rel_apply.cyc += rdtsc() - t0; st_rel_apply.n++; }
    }
}

// LUMINEX_REL_CHECK: the lanes kept move by move against a rebuild from the board (relation lanes, exact: abort on
// a difference) and, at 2, every piece-square lane against its exact int32 sum (counted, for print_stats).
// LUMINEX_REL_CHECK=3: the kernel's combination against the spec's formula, lane by lane in plain integers, both
// through the same tail: the outputs must be the same float. Out of line, to keep it out of evaluate()'s code.
[[gnu::noinline]] static void rel_check_output(const Position& pos, const int16_t* acc_stm, const int16_t* acc_nstm,
                                               const RelLanes& rel, const TailView& tail, float ov) {
    alignas(64) int16_t cs[NNUE_L1_MAX], cn[NNUE_L1_MAX];
    for (int l = 0; l < g_L1; ++l) {
        cs[l] = acc_stm[l];
        cn[l] = acc_nstm[l];
        if (l < g_rel_T) {
            cs[l] = int16_t(std::clamp(int(acc_stm[l]) + std::clamp<int>(rel.stm[l], -NNUE_REL_L, NNUE_REL_L) * (1 << g_rel_rs), -32768, 32767));
            cn[l] = int16_t(std::clamp(int(acc_nstm[l]) + std::clamp<int>(rel.nstm[l], -NNUE_REL_L, NNUE_REL_L) * (1 << g_rel_rs), -32768, 32767));
        }
    }
    const float ref = NNUE_K(forward_int8)(cs, cn, tail, g_L1, g_L2, g_L3, nullptr);
    if (ref != ov) {
        std::fprintf(stderr, "NNUE RELATION COMBINATION MISMATCH kernel=%.9g formula=%.9g fen=%s\n", ov, ref, pos.fen().c_str());
        std::abort();
    }
}

static void rel_check(const Position& pos) {
    v5rel::Bd b;
    rel_snapshot(pos, b);
    const int ply = pos.state_ply();
    int16_t* const R = rel_lane_stack();
    OwnRows own;   // worked out here, not looked up
    find_pawn_rows(b, own);
    if (g_balance) {
        const uint64_t pieces = balance_pieces(b);
        own.row[0][1] |= uint64_t(balance_row(pieces, own.pawns[0])) << 32;
        own.row[1][1] |= uint64_t(balance_row((pieces >> 7 & 0x7F) | (pieces & 0x7F) << 7 | (pieces & 1 << 14), own.pawns[1])) << 32;
    }
    if (g_own_rows && own.passed != own_stack()[ply].passed) {
        std::fprintf(stderr, "NNUE PASSED PAWNS MISMATCH ply=%d fen=%s\n", ply, pos.fen().c_str());
        std::abort();
    }
    for (int p = 0; p < 2; ++p) {
        alignas(64) int16_t want[NNUE_L1_MAX];
        rel_rebuild(b, p, want, own);
        const int16_t* have = rel_side(R, ply, p);
        if (std::memcmp(want, have, sizeof(int16_t) * size_t(g_rel_T)) != 0) {
            int l = 0;
            while (want[l] == have[l]) ++l;
            std::fprintf(stderr, "NNUE RELATION LANES MISMATCH ply=%d side=%d lane=%d rebuilt=%d kept=%d fen=%s\n",
                         ply, p, l, want[l], have[l], pos.fen().c_str());
            std::abort();
        }
    }
    ++g_rel_checks;
    if (g_rel_check < 2) return;
    const Accumulator& a = nnue_acc_stack()[ply];
    for (int p = 0; p < 2; ++p) {
        const bool white_pov = (p == 0);
        const int ksq = static_cast<int>(pos.king_sq(white_pov ? WHITE : BLACK));
        std::vector<int32_t> ref(ft_b_i32.begin(), ft_b_i32.end());
        for (int sq = 0; sq < NUM_SQ; ++sq) {
            const Piece pc = pos.piece_on(Square(sq));
            if (pc == NO_PIECE) continue;
            const int16_t* row = feature_row(white_pov, ksq, sq, pc, phase_block(popcount(pos.pieces())));
            for (int l = 0; l < g_L1; ++l) ref[l] += row[l];
        }
        for (int l = 0; l < g_L1; ++l)
            if (ref[l] >= -32768 && ref[l] <= 32767) { ++g_psq_checked; g_psq_mismatch += (ref[l] != a.v[p][l]); }
    }
}

// The most frequent catch-up, about four in five: the ply before is computed whole, this one not at all, and its move is
// neither a king's nor a null move and keeps the phase block, so each side's lanes are one step away. Does it and says so,
// or leaves the ply to make_current. Only for a net with relation lanes: relc may still stand from one loaded before it.
static inline bool one_step(PlyDelta* ds, int ply) {
    const auto flags = [ds](int i, size_t at) {      // four of a ply's flags as one word
        uint32_t w;
        std::memcpy(&w, reinterpret_cast<const char*>(ds + i) + at, 4);
        return w;
    };
    constexpr size_t SPECIAL = offsetof(PlyDelta, rebuild), COMPUTED = offsetof(PlyDelta, current);
    if (ply == 0 || flags(ply - 1, COMPUTED) != 0x01010101 || (flags(ply, SPECIAL) | flags(ply, COMPUTED))) return false;
    static constexpr bool BOTH[2] = {true, true};
    v5rel::RowLists rows;
    ply_rows(ply, rel_boards(), ds, BOTH, rows);
    Accumulator* const acc = nnue_acc_stack();
    apply_delta(ds[ply], acc[ply - 1], acc[ply], 0, 2);
    int16_t* const R = rel_lane_stack();
    for (int p = 0; p < 2; ++p) rel_apply(rel_side(R, ply - 1, p), rel_side(R, ply, p), rows, p);
    ds[ply].current[0] = ds[ply].current[1] = ds[ply].relc[0] = ds[ply].relc[1] = true;
    return true;
}

// Bring both sides of the accumulator at pos's ply up to date. Each side walks
// back to the latest ply that is computed or rebuilds that side (its own king
// moved there) and rebuilds that one from its board snapshot if needed. Then
// the later plies are replayed in order, both sides together where both need
// them, and marked computed so siblings reuse them.
static void make_current(const Position& pos) {
    const int ply = pos.state_ply();
    PlyDelta* const ds = nnue_deltas();
    if (ds[ply].current[0] && ds[ply].current[1] && (!g_rel_T || (ds[ply].relc[0] && ds[ply].relc[1]))) return;
    const bool pr = profile_on();
    if (g_rel_T && !pr && one_step(ds, ply)) return;
    const long long t0 = pr ? rdtsc() : 0;
    Accumulator* const acc_stack = nnue_acc_stack();
    RelPlan relp;
    if (g_rel_T) rel_plan(ply, ds, relp, pr);
    int start[2];
    for (int p = 0; p < 2; ++p) {
        int j = ply;
        while (j > 0 && !ds[j].current[p] && !(ds[j].rebuild >> p & 1)) --j;
        if (!ds[j].current[p]) {
            if (!(ds[j].rebuild >> p & 1)) {
                // Nothing below was ever computed on this thread (no refresh
                // since the net loaded): rebuild this ply from the board.
                refresh_perspective(pos, acc_stack[ply], p);
                ds[ply].current[p] = true;
                j = ply;
            } else {
                const long long kr_t0 = pr ? rdtsc() : 0;
                refresh_from_board(nnue_king_boards()[j].pieces, ds[j].ksq[p], acc_stack[j], p, ds[j].block);
                ds[j].current[p] = true;
                if (pr) { st_king_refresh.cyc += rdtsc() - kr_t0; st_king_refresh.n++; }
            }
        }
        start[p] = j;
    }
    for (int i = std::min(start[0], start[1]) + 1; i <= ply; ++i) {
        const int p_begin = start[0] < i ? 0 : 1;
        const int p_end   = start[1] < i ? 2 : 1;
        const long long inc_t0 = pr ? rdtsc() : 0;
        apply_delta(ds[i], acc_stack[i - 1], acc_stack[i], p_begin, p_end);
        // Two stores, not a loop over [p_begin, p_end), which clang turns into a call to memset.
        if (p_begin == 0) ds[i].current[0] = true;
        if (p_end == 2) ds[i].current[1] = true;
        if (pr) { st_incremental.cyc += rdtsc() - inc_t0; st_incremental.n += p_end - p_begin; }
    }
    if (g_rel_T) rel_finish(pos, ply, ds, relp, pr);
    if (pr) { st_catchup.cyc += rdtsc() - t0; st_catchup.n++; }
}

void refresh(Position& pos) {
    if (!g_loaded) return;
    bool pr = profile_on();
    long long t0 = pr ? rdtsc() : 0;
    Accumulator* const acc_stack = nnue_acc_stack();
    Accumulator& a = acc_stack[pos.state_ply()];
    refresh_perspective(pos, a, 0);
    refresh_perspective(pos, a, 1);
    PlyDelta& d = nnue_deltas()[pos.state_ply()];
    d.null_move = false;
    d.rebuild = 0;
    d.block = uint8_t(phase_block(popcount(pos.pieces())));
    d.current[0] = d.current[1] = true;
    if (g_rel_T) {
        v5rel::Bd& b = rel_boards()[pos.state_ply()];
        rel_snapshot(pos, b);
        int16_t* const R = rel_lane_stack();
        OwnRows& own = own_stack()[pos.state_ply()];
        if (g_own_rows) own_rows(b, own);
        rel_rebuild(b, 0, rel_side(R, pos.state_ply(), 0), own);
        rel_rebuild(b, 1, rel_side(R, pos.state_ply(), 1), own);
        d.relc[0] = d.relc[1] = d.own = true;
        d.relflip[0] = d.relflip[1] = false;
    }
    if (pr) { st_refresh.cyc += rdtsc() - t0; st_refresh.n++; }
}

void copy_for_null(Position& pos) {
    if (!g_loaded) return;
    // The board is unchanged: the child's lanes will be a copy of the parent's,
    // made when an evaluation needs them.
    PlyDelta& d = nnue_deltas()[pos.state_ply()];
    d.null_move = true;
    d.rebuild = 0;
    d.block = uint8_t(phase_block(popcount(pos.pieces())));
    d.current[0] = d.current[1] = false;
    if (g_rel_T) {
        v5rel::Bd* const boards = rel_boards();
        boards[pos.state_ply()] = boards[pos.state_ply() - 1];
        d.relc[0] = d.relc[1] = d.own = false;
        d.relflip[0] = d.relflip[1] = false;
    }
}

void update(Position& pos, Move m, Piece moved, PieceType captured) {
    if (!g_loaded) return;

    bool pr = profile_on();
    long long t0 = pr ? rdtsc() : 0;
    const int ply = pos.state_ply();
    const Color us = color_of_piece(moved);
    const PieceType moved_pt = piece_type_of(moved);

    // Record the move, which make_current applies when an evaluation needs this ply.
    PlyDelta& d = nnue_deltas()[ply];
    d.move = m;
    d.moved = moved;
    d.captured = captured;
    d.ksq[0] = uint8_t(pos.king_sq(WHITE));
    d.ksq[1] = uint8_t(pos.king_sq(BLACK));
    d.rebuild = moved_pt == KING ? uint8_t(us == WHITE ? 1 : 2) : uint8_t(0);
    // PB3: a capture that takes the men from 26 to 25 or 13 to 12 changes every
    // feature of both sides, so both are rebuilt from this ply's board. The
    // count before the move is the count after it plus the captured piece (en
    // passant arrives with no captured type: its square was empty).
    const int men = popcount(pos.pieces());
    d.block = uint8_t(phase_block(men));
    if (g_blocks > 1 && (captured != PT_NONE || m.is_en_passant()) && phase_block(men + 1) != d.block)
        d.rebuild = 3;
    d.null_move = false;
    d.current[0] = d.current[1] = false;
    if (g_rel_T) {
        rel_snapshot(pos, rel_boards()[ply]);
        d.relc[0] = d.relc[1] = d.own = false;
        d.relflip[0] = d.relflip[1] = false;
        if (moved_pt == KING && ((int(m.from()) & 7) < 4) != ((int(m.to()) & 7) < 4)) d.relflip[us == WHITE ? 0 : 1] = true;
    }
    if (d.rebuild) {
        KingBoard& kb = nnue_king_boards()[ply];
        for (int c = 0; c < 2; ++c)
            for (int pt = PAWN; pt <= KING; ++pt)
                kb.pieces[c][pt] = pos.pieces(Color(c), PieceType(pt));
    }

    // No prefetch of the delta's feature rows here: the catch-up loads them only when an evaluation needs them.
    if (pr) { st_update.cyc += rdtsc() - t0; st_update.n++; }
}

// std::llround (half away from zero) without the libm call: the same result for every finite x
// below 2^62 in magnitude. The truncation t is exact, and so is x - t: for |x| < 1 it is x, for 1 <= |x| < 2^23 the
// two lie within a factor of two of each other, and from 2^23 on x is an integer and t equals it.
static inline long long round_half_away(float x) {
    const long long t = static_cast<long long>(x);
    const float f = x - static_cast<float>(t);
    return t + (f >= 0.5f) - (f <= -0.5f);
}

Value evaluate(const Position& pos) {
    // Bring this ply's accumulator up to date first (lazy updates). Its cost is
    // timed apart from st_eval, so cyc/eval stays the forward pass alone.
    make_current(pos);
    bool pr = profile_on();
    long long t0 = pr ? rdtsc() : 0;
    Accumulator* const acc_stack = nnue_acc_stack();
#if !defined(NDEBUG) || defined(NNUE_FORCE_SELFCHECK)
    // Self-check (debug builds, or release with -DNNUE_FORCE_SELFCHECK): recompute the
    // accumulator from scratch and compare to the incrementally-maintained one. Catches
    // any bug in update()'s feature deltas immediately.
    if (g_loaded) {
        const Accumulator& inc = acc_stack[pos.state_ply()];
        for (int p = 0; p < 2; ++p) {
            bool white_pov = (p == 0);
            int ksq = static_cast<int>(pos.king_sq(white_pov ? WHITE : BLACK));
            for (int l = 0; l < g_L1; ++l) {
                int32_t ref = ft_b_i32[l];
                for (int sq = 0; sq < NUM_SQ; ++sq) {
                    Piece pc = pos.piece_on(Square(sq));
                    if (pc == NO_PIECE) continue;
                    ref += feature_row(white_pov, ksq, sq, pc, phase_block(popcount(pos.pieces())))[l];
                }
                // The lane must be the exact sum whenever that fits int16: the
                // updates wrap, so a partial sum that left int16 on the way
                // cannot have changed it. g_sat_events counts sums that do not
                // fit. Such a lane wraps until its sum is back in range, and is
                // not compared.
                if (ref < -32768 || ref > 32767) { ++g_sat_events; continue; }
                if (inc.v[p][l] != ref) {
                    std::fprintf(stderr, "NNUE ACC MISMATCH ply=%d p=%d l=%d ref=%d inc=%d\n",
                                 pos.state_ply(), p, l, int(ref), int(inc.v[p][l]));
                    std::abort();
                }
            }
        }
    }
#endif
    const Accumulator& a = acc_stack[pos.state_ply()];
    bool stm_white = (pos.side_to_move() == WHITE);
    const int16_t* acc_stm  = stm_white ? a.v[0] : a.v[1];
    const int16_t* acc_nstm = stm_white ? a.v[1] : a.v[0];
    RelLanes rel{};
    const RelLanes* relp = nullptr;
    alignas(64) int16_t with_passed[2][NNUE_L1_MAX];   // relation_lanes()'s, written only where a position needs it
    if (g_rel_T) {
        const int16_t* lanes[2];
        relation_lanes(pos, lanes, with_passed);
        rel.stm  = lanes[stm_white ? 0 : 1];
        rel.nstm = lanes[stm_white ? 1 : 0];
        rel.T = g_rel_T;
        rel.rs = g_rel_rs;
        relp = &rel;
#if !defined(NDEBUG) || defined(NNUE_FORCE_SELFCHECK)
        rel_check(pos);   // debug builds check every evaluation, as the piece-square self-check above does
#else
        if (g_rel_check) rel_check(pos);
#endif
    }
    // This position's dense tail (the only one unless the net has output
    // buckets), as the kernels read it.
    const TailView& tail = g_tails[bucket_of(pos)].view;
    float ov;
    if (g_int8) {
        ov = relp ? NNUE_K(forward_int8_rel)(acc_stm, acc_nstm, *relp, tail, g_L1, g_L2, g_L3, pr ? &g_act_nz : nullptr)
                  : NNUE_K(forward_int8)(acc_stm, acc_nstm, tail, g_L1, g_L2, g_L3, pr ? &g_act_nz : nullptr);
        if (pr) g_act_tot += 2 * g_L1;
        if (relp && g_rel_check >= 3) rel_check_output(pos, acc_stm, acc_nstm, rel, tail, ov);
    } else {
        ov = NNUE_K(forward_float)(acc_stm, acc_nstm, tail, g_L1, g_L2, g_L3);
    }
    Value v = static_cast<Value>(round_half_away(ov * OUT_SCALE));
    if (pr) { st_eval.cyc += rdtsc() - t0; st_eval.n++; }
    return v;
}

// ---- gen768t debugging: the relrows and lanes UCI commands ----

std::string relation_rows(const Position& pos, int ppm) {
    v5rel::init();
    v5rel::Bd b;
    rel_snapshot(pos, b);
    std::string out;
    for (int p = 0; p < 2; ++p) {
        uint32_t rows[v5rel::MAX_ACTIVE];
        const int n = v5rel::enumerate(b, p, ppm, rows);
        for (int i = 0; i < n; ++i) rows[i] = uint32_t(v5rel::file_row(int(rows[i])));
        std::sort(rows, rows + n);
        out += "relrows " + std::to_string(p) + " " + std::to_string(n);
        for (int i = 0; i < n; ++i) out += " " + std::to_string(rows[i]);
        out += "\n";
    }
    return out;
}

std::string lane_dump(const Position& pos) {
    if (!g_loaded) return "lanes: no network loaded\n";
    make_current(pos);
    const Accumulator& a = nnue_acc_stack()[pos.state_ply()];
    alignas(64) int16_t buf[2][NNUE_L1_MAX];
    const int16_t* rel[2] = {nullptr, nullptr};
    if (g_rel_T) relation_lanes(pos, rel, buf);
    std::string out;
    for (int p = 0; p < 2; ++p) {
        out += "lanes " + std::to_string(p);
        for (int l = 0; l < g_L1; ++l) {
            int v = a.v[p][l];
            if (l < g_rel_T)
                v = std::clamp(v + std::clamp<int>(rel[p][l], -NNUE_REL_L, NNUE_REL_L) * (1 << g_rel_rs), -32768, 32767);
            out += " " + std::to_string(v);
        }
        out += "\n";
        if (g_rel_T) {
            out += "rel " + std::to_string(p);
            for (int l = 0; l < g_rel_T; ++l) out += " " + std::to_string(rel[p][l]);
            out += "\n";
        }
    }
    return out;
}

// ---- nnuecheck: the same evaluations at every kernel level ----
//
// A fixed set of games from a few positions, by moves a seeded generator
// picks, evaluated along the way as a search evaluates: after most moves (the
// plies left out make make_current catch up over several), after a sibling
// move tried and taken back, after a null move. Every level the CPU supports
// plays the same games, each in a fresh thread (its own accumulators and
// refresh cache), and their evaluations must agree exactly. The digest of the
// evaluations compares builds: the universal builds and OpenBench's print the
// same one for the same network.
namespace {

const char* const CHECK_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
};
constexpr int CHECK_GAMES = 6;     // per position
constexpr int CHECK_PLIES = 100;   // per game, at most

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct CheckEval {
    int32_t value;
    uint8_t fen, game, kind;   // kind: 0 after a move, 1 after a sibling, 2 after a null move
    uint16_t ply;
};
const char* const CHECK_KINDS[] = {"a move", "a sibling move", "a null move"};

std::vector<CheckEval> check_games() {
    std::vector<CheckEval> out;
    auto pos = std::make_unique<Position>();
    for (int f = 0; f < int(std::size(CHECK_FENS)); ++f)
        for (int g = 0; g < CHECK_GAMES; ++g) {
            uint64_t seed = 0x6C756D696E6578ull + uint64_t(f) * 1000 + uint64_t(g);
            pos->set(CHECK_FENS[f]);
            auto record = [&](int ply, int kind) {
                out.push_back({int32_t(nnue::evaluate(*pos)), uint8_t(f), uint8_t(g), uint8_t(kind), uint16_t(ply)});
            };
            record(0, 0);
            for (int ply = 1; ply <= CHECK_PLIES; ++ply) {
                ScoredMove moves[MAX_MOVES];
                const int n = int(generate<MOVES_LEGAL>(*pos, moves) - moves);
                if (n == 0) break;
                const uint64_t r = splitmix64(seed);
                if (n > 1 && (r & 3) == 0) {
                    const Move s = moves[(r >> 8) % uint64_t(n)].move;
                    if (pos->do_move(s)) { record(ply, 1); pos->undo_move(s); }
                }
                if ((r >> 2) % 7 == 0 && !pos->is_check()) {
                    pos->do_null_move();
                    record(ply, 2);
                    pos->undo_null_move();
                }
                const Move m = moves[(r >> 16) % uint64_t(n)].move;
                if (!pos->do_move(m)) break;
                if ((r >> 40) % 4 != 0) record(ply, 0);
            }
        }
    return out;
}

// FNV-1a over the evaluations' little-endian bytes.
uint64_t check_digest(const std::vector<CheckEval>& evals) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const CheckEval& e : evals) {
        const uint32_t v = uint32_t(e.value);
        for (int i = 0; i < 4; ++i) { h ^= (v >> (8 * i)) & 0xFF; h *= 0x100000001B3ull; }
    }
    return h;
}

#if defined(LUMINEX_NNUE_DISPATCH)
// The base level's software bias add (no FMA) against a level's hardware FMA:
// random operands, and operands whose sum in double lands exactly halfway
// between two floats while the exact sum does not, where rounding the double
// would go the wrong way about half the time (naive_wrong counts it).
struct RoundingCheck {
    long long cases = 0, halfway = 0, naive_wrong = 0;
    std::string mismatch;
};
RoundingCheck check_bias_rounding(const Kernels& soft, const Kernels& hard) {
    RoundingCheck res;
    auto bits = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; };
    auto test = [&](float b, int32_t d, float s) {
        ++res.cases;
        const float want = hard.bias_add(b, d, s), got = soft.bias_add(b, d, s);
        if (bits(want) != bits(got) && res.mismatch.empty()) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "bias_add(%a, %d, %a) is %a on %s, %a on %s",
                          double(b), int(d), double(s), double(want), hard.name, double(got), soft.name);
            res.mismatch = buf;
        }
    };
    uint64_t seed = 0x5EED;
    for (int i = 0; i < 1000000; ++i) {
        const uint64_t r1 = splitmix64(seed), r2 = splitmix64(seed);
        const float mb = float((r1 & 0x7FFFFF) | 0x800000), ms = float((r2 & 0x7FFFFF) | 0x800000);
        const float b = std::ldexp((r1 >> 63) ? -mb : mb, int((r1 >> 24) % 34) - 53);   // |b| in [2^-30, 2^4)
        const float s = std::ldexp(ms, -int((r2 >> 24) % 21) - 23);                      // s in [2^-20, 1)
        const int32_t d = int32_t((r2 >> 32) & 0x3FFFFFF) - 0x2000000;                   // |d| <= 2^25
        test(b, d, s);
    }
    // a * c = 2^47 +- m with 0 < m < 2^18 makes float(a) * c * 2^-71 = 2^-24
    // +- less than 2^-53, so 1 + it (or 1 + 2^-23 + it) rounds in double to
    // the midpoint of two floats. Scaled and mirrored.
    for (uint64_t k = 0; k < 40000; ++k) {
        const uint64_t a = (1ull << 23) + (k * 2654435761ull) % (1ull << 23);
        for (int up = 0; up < 2; ++up) {
            const uint64_t c = up ? ((1ull << 47) + a - 1) / a : (1ull << 47) / a;
            const uint64_t prod = a * c;
            const uint64_t m = up ? prod - (1ull << 47) : (1ull << 47) - prod;
            if (m == 0 || m >= (1ull << 18) || c > (1ull << 24)) continue;
            for (float b0 : {1.0f, 1.0f + 0x1p-23f})
                for (int e : {-12, 0, 9})
                    for (int sign : {1, -1}) {
                        const float b = std::ldexp(sign * b0, e);
                        const int32_t d = sign * int32_t(a);
                        const float s = std::ldexp(float(c), e - 71);
                        const double r = double(float(d)) * double(s) + double(b);
                        uint64_t u;
                        std::memcpy(&u, &r, sizeof u);
                        if ((u & 0x1FFFFFFFull) == 0x10000000ull) {
                            ++res.halfway;
                            if (bits(float(r)) != bits(hard.bias_add(b, d, s))) ++res.naive_wrong;
                        }
                        test(b, d, s);
                    }
        }
    }
    return res;
}
#endif

} // namespace

bool check_simd(std::string& report) {
    if (!g_loaded) { report = "nnuecheck FAILED: no network loaded"; return false; }
    if (!g_int8) {
        report = "nnuecheck FAILED: a float (LNN1) network; its levels sum in different orders, only int8 networks evaluate alike";
        return false;
    }
    choose_kernels();
    [[maybe_unused]] const Kernels* const in_use = g_k;
    const bool* ok = levels_supported();
    std::vector<int> levels;
    for (int i = 0; i < NUM_LEVELS; ++i)
        if (ok[i]) levels.push_back(i);
    std::vector<std::vector<CheckEval>> runs;
    for ([[maybe_unused]] int i : levels) {
#if defined(LUMINEX_NNUE_DISPATCH)
        g_k = LEVELS[i];
#endif
        arrange_weights();
        std::vector<CheckEval> evals;
        std::thread worker([&evals] { evals = check_games(); });
        worker.join();
        runs.push_back(std::move(evals));
    }
#if defined(LUMINEX_NNUE_DISPATCH)
    g_k = in_use;
#endif
    arrange_weights();

    std::string names;
    for (int i : levels) names += std::string(names.empty() ? "" : " ") + LEVELS[i]->name;
    report = "nnuecheck: levels " + names + " (in use: " + g_k->name + ")\n";
    char buf[320];
    std::snprintf(buf, sizeof buf, "nnuecheck: %zu evaluations per level, digest %016llx\n",
                  runs[0].size(), (unsigned long long)check_digest(runs[0]));
    report += buf;
    std::string failure;
    for (size_t k = 1; k < runs.size() && failure.empty(); ++k) {
        const std::vector<CheckEval>& want = runs[0];
        const std::vector<CheckEval>& got = runs[k];
        for (size_t j = 0; j < want.size() && failure.empty(); ++j)
            if (j >= got.size() || got[j].value != want[j].value) {
                const CheckEval& e = want[j];
                std::snprintf(buf, sizeof buf,
                              "%s differs from %s at evaluation %zu (position %d, game %d, ply %d, after %s): %d vs %d",
                              LEVELS[levels[k]]->name, LEVELS[levels[0]]->name, j, int(e.fen) + 1, int(e.game) + 1,
                              int(e.ply), CHECK_KINDS[e.kind], j < got.size() ? int(got[j].value) : 0, int(e.value));
                failure = buf;
            }
        if (failure.empty() && got.size() != want.size())
            failure = std::string(LEVELS[levels[k]]->name) + " made a different number of evaluations";
    }
#if defined(LUMINEX_NNUE_DISPATCH)
    // x86-64's base level adds the bias in software. Test it against hardware FMA
    // where the CPU has one (every level above base).
    if (failure.empty() && levels.size() > 1) {
        const Kernels& soft = *LEVELS[NUM_LEVELS - 1];
        const Kernels& hard = *LEVELS[levels[levels.size() - 2]];
        const RoundingCheck rc = check_bias_rounding(soft, hard);
        std::snprintf(buf, sizeof buf,
                      "nnuecheck: %s's bias rounding against %s's FMA: %lld operand sets, %lld halfway in double (%lld of them wrong if rounded twice)\n",
                      soft.name, hard.name, rc.cases, rc.halfway, rc.naive_wrong);
        report += buf;
        if (!rc.mismatch.empty()) failure = rc.mismatch;
        else if (rc.halfway == 0 || rc.naive_wrong == 0) failure = "the halfway rounding cases did not come out halfway";
    }
#endif
    if (!failure.empty()) {
        report += "nnuecheck FAILED: " + failure;
        return false;
    }
    report += "nnuecheck ok";
    return true;
}

} // namespace luminex::nnue

// =====================================================================================================================
// gen768t's relation inputs
// =====================================================================================================================

// The rules are those of the V5 design's reference script (v5-relations-ref.py, on python-chess), and the
// rows match the trainer's.
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>

namespace luminex::v5rel {

using u64 = uint64_t;
namespace {
constexpr int NOPC = 12;
constexpr u64 RANKS27 = 0x00FFFFFFFFFFFF00ULL;

inline int pop(u64& b) {
    const int s = std::countr_zero(b);
    b &= b - 1;
    return s;
}
inline int popc(u64 b) { return std::popcount(b); }
inline u64 bit(int s) { return 1ULL << s; }
inline bool same_diag(int x, int y) { return std::abs((x & 7) - (y & 7)) == std::abs((x >> 3) - (y >> 3)); }

// Tables, generated from the rules (no constant is typed in).
struct Tables {
    // What the finder needs of a square, on one cache line: its file, its rank and its two diagonals (without the square
    // itself), then what a knight, a king, a White pawn and a Black pawn on it attack.
    alignas(64) u64 from[64][8];
    uint8_t axis[64][64];           // which of from[z]'s four lines goes through x
    uint8_t rank_hits[64][8];       // the files a rook on file f sees along a rank, by what stands on the files b to g
    u64 below[64], files3[8];
    u64 e_pup[64], e_pdn[64], e_n[64], e_k[64], e_d[64], e_o[64];   // empty-board attack sets ("up" = toward rank 8)
    u64 patt[2][64];                                                // squares a pawn of colour c on s attacks

    // Where the rows stand in memory. The file counts a block's rows through its attackers' squares and their victims, so to
    // find one there takes an attack set and a running sum. In memory a row stands at 64 x its group + the attacker's square,
    // and the group is the block's first one + that of the step from the attacker to the victim. Two steps that one square can
    // take are never in one group, and a kind of piece still needs no more groups than it can have victims (a queen 27). Two
    // pieces of one kind may tell their attack either way round, so their rows stand at both places.
    struct Cls { uint16_t group, has; } cls[12][16][2] = {};        // [attacker piece][victim piece][perspective], has: 1 with rows, else 0
    uint8_t step_group[6][127] = {};                                // by the attacker's type and 63 + victim's square - attacker's
    int pair_group = 0, n_rel = 0, n_pp = 0;
    std::vector<int32_t> file_row;                                  // by place: the row in the file, or -1

    int place(Cls c, int kind, int x, int y) const { return 64 * (c.group + step_group[kind][63 + y - x]) + x; }
    // A pair of pawns, each given as its square in the view + 64 when it is the other side's. The groups go by whose the pawns
    // are, by the files between them and by the later one's rank
    int pair_place(int a, int b) const {
        if (a > b) std::swap(a, b);
        return 64 * (pair_group + 18 * ((a >> 6) + (b >> 6)) + 6 * ((b & 7) - (a & 7) + 1) + (b >> 3 & 7) - 1) + (a & 63);
    }

    // The lines and the diagonals as seen from z, blockers included. They are computed (the hyperbola quintessence of the chess
    // programming wiki, with a small table for the ranks), because the search's attack tables take 860 KB and a lookup in
    // them would mostly wait for memory here.
    struct Sight { u64 lines, diagonals; };
    Sight look(int z, u64 occ) const {
        const u64* m = from[z];
        const u64 r = 1ULL << z, back = std::byteswap(r);
        const auto along = [&](u64 line) {
            const u64 o = occ & line;
            return ((o - r) ^ std::byteswap(std::byteswap(o) - back)) & line;
        };
        const int row = z & 56;
        return {along(m[0]) | u64(rank_hits[occ >> (row + 1) & 63][z & 7]) << row, along(m[2]) | along(m[3])};
    }

    static int step(int s, int df, int dr) {
        const int f = (s & 7) + df, r = (s >> 3) + dr;
        return (f < 0 || f > 7 || r < 0 || r > 7) ? -1 : r * 8 + f;
    }
    static u64 pawn_facing(int x, int sv) {      // squares from which a pawn of side sv (0 = own, moving up) attacks x
        u64 m = 0;
        for (int df = -1; df <= 1; df += 2) {
            const int t = step(x, df, sv == 0 ? -1 : 1);
            if (t >= 0) m |= bit(t);
        }
        return m & RANKS27;
    }
    u64 block_mask(int sa, int ta, int sv, int tv, int x) const {
        if (ta == 5 && sa == 0) return 0;        // the own king's attacks: the king-bucketed piece-squares carry them
        if (ta == 0 && tv == 0) return 0;        // pawn on pawn: the pawn-pair group
        u64 m;
        switch (ta) {
            case 0:  m = sa == 0 ? e_pup[x] : e_pdn[x]; break;
            case 1:  m = e_n[x]; break;
            case 2:  m = e_d[x]; break;
            case 3:  m = e_o[x]; break;
            case 4:  m = tv == 2 ? e_o[x] : tv == 3 ? e_d[x] : (e_d[x] | e_o[x]); break;
            default: m = e_k[x]; break;
        }
        if (tv == 0) {
            m &= RANKS27;
            if (ta == 2 || ta == 4) m &= ~pawn_facing(x, sv);
        }
        if (ta == tv && ta >= 1 && ta <= 4) {
            if (sa == sv) m &= ~(bit(x) | below[x]);
            else if (sa == 1) return 0;
        }
        return m;
    }
    // Groups for the steps a kind of piece can make, given its attack sets by square: the step with the most groups ruled
    // out by the steps before it goes first, into the lowest one left. Returns how many groups that takes.
    static int group_steps(std::initializer_list<const u64*> attacks, uint8_t* group) {
        bool clash[127][127] = {}, left[127] = {};      // clash: some square can take both
        u64 out[127] = {};                              // the groups ruled out for a step
        for (const u64* from_square : attacks)
            for (int x = 0; x < 64; ++x)
                for (u64 v = from_square[x]; v;) {
                    const int d = 63 + pop(v) - x;
                    left[d] = true;
                    for (u64 w = from_square[x]; w;) clash[d][63 + pop(w) - x] = true;
                }
        for (int n = 0;;) {
            int next = -1;
            for (int d = 0; d < 127; ++d)
                if (left[d] && (next < 0 || popc(out[d]) > popc(out[next]) || (popc(out[d]) == popc(out[next]) && std::abs(d - 63) <= std::abs(next - 63)))) next = d;
            if (next < 0) return n;
            const int g = std::countr_one(out[next]);
            group[next] = uint8_t(g);
            left[next] = false;
            n = std::max(n, g + 1);
            for (int d = 0; d < 127; ++d)
                if (clash[next][d]) out[d] |= bit(g);
        }
    }
    Tables() {
        static const int KN[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        static const int KD[8][2] = {{1, 1}, {-1, 1}, {-1, -1}, {1, -1}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}};
        for (int o = 0; o < 64; ++o)
            for (int f = 0; f < 8; ++f) {
                int seen = 0;
                for (int way = -1; way <= 1; way += 2)
                    for (int g = f + way; g >= 0 && g < 8; g += way) {
                        seen |= 1 << g;
                        if (o << 1 >> g & 1) break;
                    }
                rank_hits[o][f] = uint8_t(seen);
            }
        for (int s = 0; s < 64; ++s) {
            below[s] = bit(s) - 1;
            e_pup[s] = e_pdn[s] = e_n[s] = e_k[s] = e_d[s] = e_o[s] = 0;
            patt[0][s] = patt[1][s] = 0;
            for (int df = -1; df <= 1; df += 2) {
                int t = step(s, df, 1);
                if (t >= 0) { patt[0][s] |= bit(t); if (s >= 8 && s < 56) e_pup[s] |= bit(t); }
                t = step(s, df, -1);
                if (t >= 0) { patt[1][s] |= bit(t); if (s >= 8 && s < 56) e_pdn[s] |= bit(t); }
            }
            for (const auto& d : KN) {
                const int t = step(s, d[0], d[1]);
                if (t >= 0) e_n[s] |= bit(t);
            }
            for (int k = 0; k < 4; ++k) from[s][k] = 0;
            for (int i = 0; i < 8; ++i) {
                const int line = i < 4 ? 2 + i % 2 : i % 2 ? 0 : 1;      // KD's ways by line: the diagonals, then rank and file
                if (const int t = step(s, KD[i][0], KD[i][1]); t >= 0) e_k[s] |= bit(t);
                for (int t = step(s, KD[i][0], KD[i][1]); t >= 0; t = step(t, KD[i][0], KD[i][1])) {
                    from[s][line] |= bit(t);
                    axis[s][t] = uint8_t(line);
                    (i < 4 ? e_d[s] : e_o[s]) |= bit(t);
                }
            }
            from[s][4] = e_n[s];
            from[s][5] = e_k[s];
            from[s][6] = patt[0][s];
            from[s][7] = patt[1][s];
        }
        for (int f = 0; f < 8; ++f) {
            files3[f] = 0;
            for (int g = std::max(0, f - 1); g <= std::min(7, f + 1); ++g) files3[f] |= 0x0101010101010101ULL << g;
        }
        u64 e_q[64];
        for (int s = 0; s < 64; ++s) e_q[s] = e_d[s] | e_o[s];
        const int kind_groups[6] = {group_steps({e_pup, e_pdn}, step_group[0]), group_steps({e_n}, step_group[1]), group_steps({e_d}, step_group[2]),
                                    group_steps({e_o}, step_group[3]), group_steps({e_q}, step_group[4]), group_steps({e_k}, step_group[5])};
        int groups = 0;
        const auto take = [&](int n) {
            groups += n;
            file_row.resize(size_t(64 * groups), -1);
            return uint16_t(groups - n);
        };
        Cls blk[2][6][2][5] = {};       // by [attacker side][type][victim side][type]
        for (int sa = 0; sa < 2; ++sa)
            for (int ta = 0; ta < 6; ++ta)
                for (int sv = 0; sv < 2; ++sv)
                    for (int tv = 0; tv < 5; ++tv) {
                        u64 victims[64], any = 0;
                        for (int x = 0; x < 64; ++x) any |= victims[x] = block_mask(sa, ta, sv, tv, x);
                        if (!any) continue;
                        const Cls c = blk[sa][ta][sv][tv] = {take(kind_groups[ta]), 1};
                        if (ta == tv && sa != sv) blk[sv][ta][sa][tv] = {take(kind_groups[ta]), 1};
                        const Cls back = blk[sv][ta][sa][tv];       // the attack told by the victim, when it is of the same kind
                        for (int x = 0; x < 64; ++x)
                            for (u64 v = victims[x]; v; ++n_rel) {
                                const int y = pop(v);
                                file_row[size_t(place(c, ta, x, y))] = n_rel;
                                if (ta == tv) file_row[size_t(place(back, ta, y, x))] = n_rel;
                            }
                    }
        pair_group = take(3 * 18);
        for (int a = 0; a < 128; ++a)
            for (int b = a + 1; b < 128; ++b)
                if ((bit(a & 63) & RANKS27) && (bit(b & 63) & RANKS27) && b != a + 64 && std::abs((a & 7) - (b & 7)) <= 1)
                    file_row[size_t(pair_place(a, b))] = n_rel + n_pp++;
        for (int persp = 0; persp < 2; ++persp)
            for (int pa = 0; pa < 12; ++pa)
                for (int pv = 0; pv < 12; ++pv)
                    if (pv % 6 != 5) cls[pa][pv][persp] = blk[(pa / 6) != persp][pa % 6][(pv / 6) != persp][pv % 6];
    }
};
const Tables* g_t = nullptr;

// Is the attack from x to y (known to hold on the board) a member of the canonical set?
inline bool rel_ok(const Tables& t, int pa, int x, int pv, int y) {
    const int ta = pa % 6, tv = pv % 6;
    if (tv == 5) return false;
    if (ta == 0 && tv == 0) return false;
    if (ta == tv && ta >= 1 && ta <= 4) return x < y;
    if (ta == 4 && tv == 2 && same_diag(x, y)) return false;
    if (ta == 4 && tv == 3 && !same_diag(x, y)) return false;
    if ((ta == 2 || ta == 4) && tv == 0 && (t.patt[pv >= 6][y] & bit(x))) return false;
    return true;
}

// The row of two pawns, p1 on s1 and p2 on s2, for side p's view with orientation ox
inline int pair_row(const Tables& t, int p, int ox, int s1, int s2, int p1, int p2) {
    return t.pair_place(((p1 / 6) != p) * 64 + (s1 ^ ox), ((p2 / 6) != p) * 64 + (s2 ^ ox));
}
inline int orient_of(const Bd& b, int p) {       // XOR 56 for Black, XOR 7 when that side's king is on files a-d
    return (p ? 56 : 0) ^ ((std::countr_zero(b.by[p ? 11 : 5]) & 7) < 4 ? 7 : 0);
}

// The rows a move changes, found in the steps above. Two pieces have at most one attack to tell between them: of two that
// attack each other the lower kind tells it (a pawn, then bishop, rook, queen), and of two of one kind either can. So a step
// gathers the pieces a square has to do with in one set, with a second set saying who tells, and walks it once.
struct Finder {
    using List = RowLists::List;
    const Bd* b;                    // the board before the move. A step passes the squares it sees taken, so only castling copies one
    const Tables& t;
    const int ppm;
    const int ox[2], need[2];
    List &went, &came;              // the rows a step takes away and adds
    u64 kind[6];                    // the squares of each kind of piece, both colours
    u64 before[6];                  // of the kinds that tell an attack before this one when both attack each other

    // A row for each view that keeps its lanes (need 1, else 0). A row that does not count is written and then overwritten.
    void rel(List& s, int x, int px, int y, int py) {
        for (int p = 0; p < 2; ++p) {
            const Tables::Cls c = t.cls[px][py][p];
            s.row[p][s.n[p]] = uint32_t(t.place(c, px < 6 ? px : px - 6, x ^ ox[p], y ^ ox[p]));
            s.n[p] += c.has & need[p];
        }
    }
    void pair(List& s, int x, int px, int y, int py) {
        for (int p = 0; p < 2; ++p) {
            s.row[p][s.n[p]] = uint32_t(pair_row(t, p, ox[p], x, y, px, py));
            s.n[p] += need[p];
        }
    }
    // How a piece attacks: by which of from[z]'s jumps, along the lines, along the diagonals (each all squares or none).
    struct Way { u64 jumps, lines, diagonals; int jump; };
    static constexpr u64 NO = 0, YES = ~0ULL;
    static constexpr Way WAYS[12] = {{YES, NO, NO, 6}, {YES, NO, NO, 4}, {NO, NO, YES, 0}, {NO, YES, NO, 0}, {NO, YES, YES, 0}, {YES, NO, NO, 5},
                                     {YES, NO, NO, 7}, {YES, NO, NO, 4}, {NO, NO, YES, 0}, {NO, YES, NO, 0}, {NO, YES, YES, 0}, {YES, NO, NO, 5}};

    // All that is told between piece p on z and the pieces around it, with the squares occ taken and seen the lines from z.
    void meet(List& list, int z, int p, u64 occ, Tables::Sight seen) {
        const u64* m = t.from[z];
        const Way& w = WAYS[p];
        const int k = p < 6 ? p : p - 6;
        u64 hits = ((m[w.jump] & w.jumps) | (seen.lines & w.lines) | (seen.diagonals & w.diagonals)) & occ & ~kind[5];
        u64 hit_by = (seen.diagonals & (kind[2] | kind[4])) | (seen.lines & (kind[3] | kind[4])) | (m[4] & kind[1]) | (m[5] & kind[5]) |
                     (m[7] & b->by[0]) | (m[6] & b->by[6]);
        hit_by &= k == 5 ? NO : occ;
        if (k == 0) {               // two pawns make a pair instead
            for (u64 c = ppm ? kind[0] & occ & t.files3[z & 7] & ~bit(z) : (hits | hit_by) & kind[0]; c;) {
                const int y = pop(c);
                pair(list, z, p, y, b->pc[y]);
            }
            hits &= ~kind[0];
            hit_by &= ~kind[0];
        }
        const u64 tells = hits & ~(hit_by & before[k]);
        for (u64 s = hits | hit_by; s;) {
            const int y = pop(s), q = b->pc[y];
            const bool mine = tells >> y & 1;
            rel(list, mine ? z : y, mine ? p : q, mine ? y : z, mine ? q : p);
        }
    }
    // What is told across the empty square z: a slider that reaches it attacks the first piece beyond.
    void across(List& list, int z, u64 occ, Tables::Sight seen) {
        const u64 ends = (seen.lines | seen.diagonals) & occ;
        const u64 sliders = occ & ((seen.diagonals & (kind[2] | kind[4])) | (seen.lines & (kind[3] | kind[4])));
        for (u64 s = sliders; s;) {
            const int x = pop(s), p = b->pc[x], k = p < 6 ? p : p - 6;
            const u64 far = ends & t.from[z][t.axis[z][x]] & ~(bit(x) | kind[5]);
            if (!far || (far & sliders & (before[k] | (kind[k] & t.below[x])))) continue;   // nothing there, or it tells it itself
            const int y = std::countr_zero(far);
            rel(list, x, p, y, b->pc[y]);
        }
    }
    void remove(int z, int p, u64& occ) {
        const Tables::Sight seen = t.look(z, occ);
        meet(went, z, p, occ, seen);
        across(came, z, occ, seen);
        occ &= ~bit(z);
    }
    void add(int z, int p, u64& occ) {
        const Tables::Sight seen = t.look(z, occ);
        across(went, z, occ, seen);
        meet(came, z, p, occ, seen);
        occ |= bit(z);
    }
    void replace(int z, int p, int np, u64 occ) {
        const Tables::Sight seen = t.look(z, occ);
        meet(went, z, p, occ, seen);
        meet(came, z, np, occ, seen);
    }
    void move(Move m) {
        const int from = int(m.from()), to = int(m.to()), pm = b->pc[from], us = pm / 6;
        u64 occ = b->occ;
        for (int k = 0; k < 6; ++k) kind[k] = b->by[k] | b->by[k + 6];
        before[0] = before[1] = before[3] = before[5] = 0;
        before[2] = kind[0];
        before[4] = kind[0] | kind[2] | kind[3];
        remove(from, pm, occ);
        if (m.is_castling()) {
            const bool kingside = (to & 7) == 6;
            const int rank = from & 56, rook = us * 6 + 3;
            remove(rank + (kingside ? 7 : 0), rook, occ);
            add(to, pm, occ);
            Bd king = *b;           // the rook finds the king on its new square
            king.pc[to] = uint8_t(pm);
            kind[5] |= bit(to);
            b = &king;
            add(rank + (kingside ? 5 : 3), rook, occ);
            return;
        }
        const int np = m.is_promotion() ? us * 6 + int(m.promotion_type()) : pm, taken = b->pc[to];
        if (m.is_en_passant()) remove(to + (us == 0 ? -8 : 8), us == 0 ? 6 : 0, occ);
        if (taken == NOPC) add(to, np, occ);
        else replace(to, taken, np, occ);
    }
};
}  // namespace

void init() {
    static const Tables t;
    g_t = &t;
}
int n_rows() { return g_t->n_rel + g_t->n_pp; }
int n_places() { return int(g_t->file_row.size()); }
int file_row(int place) { return g_t->file_row[size_t(place)]; }

void find(const Bd& before, Move m, int ppm, const bool need[2], RowLists& out) {
    for (RowLists::List* l : {&out.sub, &out.add}) l->n[0] = l->n[1] = 0;
    Finder{&before, *g_t, ppm, {orient_of(before, 0), orient_of(before, 1)}, {need[0], need[1]}, out.sub, out.add, {}, {}}.move(m);
}

int enumerate(const Bd& b, int persp, int ppm, uint32_t* out) {
    const Tables& t = *g_t;
    const int ox = orient_of(b, persp);
    const u64 pawns = b.by[0] | b.by[6];
    int n = 0;
    for (u64 o = b.occ; o;) {
        const int s = pop(o), p = b.pc[s];
        u64 att;
        switch (p % 6) {
            case 0:  att = t.patt[p >= 6][s]; break;
            case 1:  att = t.e_n[s]; break;
            case 2:  att = bishop_attacks_bb(Square(s), b.occ); break;
            case 3:  att = rook_attacks_bb(Square(s), b.occ); break;
            case 4:  att = bishop_attacks_bb(Square(s), b.occ) | rook_attacks_bb(Square(s), b.occ); break;
            default: att = t.e_k[s]; break;
        }
        for (u64 v = att & b.occ; v;) {
            const int y = pop(v);
            if (!rel_ok(t, p, s, b.pc[y], y)) continue;
            const Tables::Cls c = t.cls[p][b.pc[y]][persp];
            if (c.has && n < MAX_ACTIVE) out[n++] = uint32_t(t.place(c, p % 6, s ^ ox, y ^ ox));
        }
        if (p % 6 == 0) {
            const u64 partners = ppm ? (pawns & t.files3[s & 7]) : ((t.patt[p >= 6][s] & pawns) | (t.patt[1][s] & b.by[0]) | (t.patt[0][s] & b.by[6]));
            for (u64 c = partners & ~(bit(s) | t.below[s]); c;) {
                const int y = pop(c);
                if (n < MAX_ACTIVE) out[n++] = uint32_t(pair_row(t, persp, ox, s, y, p, b.pc[y]));
            }
        }
    }
    return n;
}

}  // namespace luminex::v5rel

// =====================================================================================================================
// The network built into the binary (last: on Windows it includes windows.h)
// =====================================================================================================================

// CMake's LUMINEX_EMBED_NET puts a network file inside the executable, so a
// release plays with NNUE on its own instead of needing the .nnue beside it.
// MSVC and clang-cl link the file as an RCDATA resource (luminex_net.rc,
// written by CMake). GCC and Clang assemble it in with .incbin. Builds without
// the option carry no network and embedded_net() reports none.

#if defined(LUMINEX_EMBED_NET_RC)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace luminex {

EmbeddedNet embedded_net() {
    // A resource stays mapped with the image: nothing to copy or free.
    HRSRC res = FindResourceA(nullptr, "LUMINEX_NET", MAKEINTRESOURCEA(10));  // 10 = RT_RCDATA
    HGLOBAL mem = res ? LoadResource(nullptr, res) : nullptr;
    const void* data = mem ? LockResource(mem) : nullptr;
    if (!data) return {nullptr, 0};
    return {static_cast<const unsigned char*>(data), std::size_t(SizeofResource(nullptr, res))};
}

} // namespace luminex

#elif defined(LUMINEX_EMBED_NET_FILE)

#include <cstdint>

// Assembler symbols carry the platform's C prefix (an underscore on macOS).
#define LUMINEX_STR_(x) #x
#define LUMINEX_STR(x) LUMINEX_STR_(x)
#define LUMINEX_SYM(name) LUMINEX_STR(__USER_LABEL_PREFIX__) #name

#if defined(__APPLE__)
#define LUMINEX_NET_SECTION ".const_data\n"
#elif defined(_WIN32)
#define LUMINEX_NET_SECTION ".section .rdata,\"dr\"\n"
#else
#define LUMINEX_NET_SECTION ".section .rodata\n"
#endif

__asm__(LUMINEX_NET_SECTION
        ".globl " LUMINEX_SYM(luminex_net_begin) "\n"
        ".globl " LUMINEX_SYM(luminex_net_end) "\n"
        ".p2align 6\n"
        LUMINEX_SYM(luminex_net_begin) ":\n"
        ".incbin \"" LUMINEX_EMBED_NET_FILE "\"\n"
        LUMINEX_SYM(luminex_net_end) ":\n"
        ".text\n");

extern "C" const unsigned char luminex_net_begin[];
extern "C" const unsigned char luminex_net_end[];

namespace luminex {

EmbeddedNet embedded_net() {
    const auto begin = reinterpret_cast<std::uintptr_t>(luminex_net_begin);
    const auto end = reinterpret_cast<std::uintptr_t>(luminex_net_end);
    return {luminex_net_begin, std::size_t(end - begin)};
}

} // namespace luminex

#else

namespace luminex {

EmbeddedNet embedded_net() { return {nullptr, 0}; }

} // namespace luminex

#endif
