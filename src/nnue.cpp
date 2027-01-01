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
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// The attack relations (the code is after the network's)
// =====================================================================================================================

// Attack relations (docs/NNUE.md, V9-GEN1024Y section 2). Which rows a position has, and which rows a move adds and
// removes, for one perspective or both. The rules and the index layout are below. The network code sums the rows into
// the relation lanes.
// These are threat inputs, which other engines had first: Stockfish's Full_Threats (crediting Monty, Yukari and
// PlentyChess), PlentyChess, Viridithas, Stormphrax, Berserk, Caissa, Integral and Triumviratus. This relation set and
// its encoding into the lanes are our own.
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
// 3. a and v are both pawns (find_touching has rows for them).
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
// What a move changes. Three steps on single squares. Each emits removals (-) and additions (+) of physical
// features, and each perspective maps them to its own indices (a relation that is not a feature in that perspective
// is skipped).
//
// remove(z):     - every relation the piece on z attacks in, - every relation it is the victim of. Empty z.
//                + (s to w) for every slider s whose line reaches z, w the first piece beyond z
// add(z, p):     - (s to w) for every slider s whose line reaches z, w the first piece beyond z.
//                Put p on z.
//                + every relation p attacks in, + every relation it is the victim of
// replace(z, p): - the old piece's relations. Put p on z. + the new piece's
//                (the occupancy is unchanged, so no line changes)
//
// A slider's line reaches z when z is on one of its lines with only empty squares between. Every + and - applies
// the rules above (kings as victims, mutual attacks told once, pawn on pawn left out).
//
//   Move                            Steps, in order
//   Quiet                           remove(from), add(to, piece)
//   Capture                         remove(from), replace(to, piece)
//   En passant                      remove(from), remove(captured pawn's square), add(to, pawn)
//   Promotion                       remove(from), then add(to, promoted piece) or replace(to, promoted piece)
//   Castling                        remove(king from), remove(rook from), add(king to, king), add(rook to, rook)
//   Null move                       nothing
//   Own king crosses the d/e files  the mover's perspective: every index changes, the relations are
//                                   rebuilt from the board. The other perspective: the steps above
//
// A feature a move both adds and removes may be cancelled or applied twice: the sums are exact either way.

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
constexpr int MORE_ROWS = 48;    // room behind either for a network's rows of other families

// The rows a move takes away and adds, by perspective. A row is the place it has in memory (n_places).
struct RowLists {
    struct List { int n[2]; uint32_t row[2][MAX_ROWS + MORE_ROWS]; } sub, add;
};

void init();             // builds the tables (once, later calls return at once)
int n_rows();            // the file's rows, 54,472
int n_places();          // the places the rows have in memory, where the finder needs no index table to find one
int file_row(int place); // the file's row that stands at a place, or -1. A few rows stand at two places

// The rows the move m adds and removes for each perspective p with need[p], from the board before it.
void find(const Bd& before, Move m, const bool need[2], RowLists& out);

// Every active row of one perspective on a board, in the order they are found. Returns their number.
int enumerate(const Bd& b, int persp, uint32_t* out);

}  // namespace luminex::v5rel

namespace luminex::nnue {

constexpr int NUM_SQ = 64;
constexpr int NUM_PLANES = 768;              // 64 sq * 12 piece types
constexpr int NUM_INPUTS = NUM_PLANES * 32;  // 24576 per half (32 king buckets)
constexpr int OUT_SCALE = 300;               // matches trainer's output *300
constexpr int NNUE_MAX_PLY = Position::MAX_STATES;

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

// The men that are gone, where the network has rows for them. Where a side has fewer men of a kind than at the start, how many
// it has left is a row too, at a place of that side's pawns on the first or last rank, where none can stand. The loader turns
// these rows into steps, each less the row for one man more, so that a man that goes changes one row, and a position's rows are
// the steps from the start down to the men it has.
static bool g_gone = false;
constexpr int MEN_AT_START[5] = {8, 2, 2, 2, 1};   // pawns, knights, bishops, rooks, queens
static inline int gone_place(int pt, int left) {
    const int at = pt == PAWN ? left : 6 + 2 * pt + left;
    return at < 7 ? at + 1 : at + 49;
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

// What the row of a side's own king tells (FeatureRows::king): 0 his square, else which pawns stand around him, as a number of
// six bits. Files count from the king's as his side sees them, those toward the middle below 0, and ranks from his rank on.
// 1: own pawns on files -1, 0 and 1 a rank before him, then two ranks. 3: own ones on these files within two ranks, then
// the other side's within four. 4: whether no own pawn is on his file (on the g-file if he stands on the last one), whether
// one is there within two ranks, then the other side's on files -3 and -2 within three ranks, on -1 and 1 within four
static int g_shelter = 0;
static Bitboard g_before[2][2][NUM_SQ];    // the squares of either part of the number, by the side and its king's square
static Bitboard g_watched[2][2][NUM_SQ];   // the squares whose own pawns count, and those whose pawns of the other side do
static uint8_t g_told[2][8][256];          // the bits that a part gives, by the king's file, for a set of files with a pawn on its squares
static void set_shelter(int kind) {
    g_shelter = kind;
    const auto off = [&](int king_file, int file) {
        const int turn = king_file < 4 ? 7 : 0, mid = king_file ^ turn;
        return (file ^ turn) - (kind == 4 ? std::min(mid, 6) : mid);
    };
    for (int side = 0; side < 2; ++side)
        for (int k = 0; k < NUM_SQ; ++k) {
            Bitboard part[2] = {0, 0}, file = 0;
            for (int q = 0; q < NUM_SQ; ++q) {
                const int up = ((q >> 3) - (k >> 3)) * (side ? -1 : 1), at = off(k & 7, q & 7), far = std::abs(at);
                if (kind == 4 && at == 0) file |= square_bb(Square(q));
                if (kind == 0 || up < 1) continue;
                if (kind == 4 ? at == 0 && up <= 2 : far <= 1 && up <= (kind == 1 ? 1 : 2)) part[0] |= square_bb(Square(q));
                if (kind == 4 ? (far == 1 && up <= 4) || ((at == -3 || at == -2) && up <= 3) : far <= 1 && (kind == 1 ? up == 2 : up <= 4))
                    part[1] |= square_bb(Square(q));
            }
            for (int half = 0; half < 2; ++half) g_before[side][half][k] = part[half];
            g_watched[side][0][k] = part[0] | file | (kind == 1 ? part[1] : 0);
            g_watched[side][1][k] = kind == 1 ? 0 : part[1];
        }
    for (int k = 0; k < 8; ++k)
        for (int files = 0; files < 256; ++files) {
            g_told[0][k][files] = g_told[1][k][files] = 0;
            for (int f = 0; f < 8; ++f) {
                const int at = off(k, f);
                if (!(files >> f & 1) || at < (kind == 4 ? -3 : -1) || at > 1) continue;
                g_told[0][k][files] |= uint8_t(kind != 4 ? 1 << (at + 1) : at == 0 ? 2 : 0);
                g_told[1][k][files] |= uint8_t(kind != 4 ? 8 << (at + 1) : at == 0 ? 0 : 1 << (at < 0 ? at + 5 : 5));
            }
        }
}

// The feature rows, a byte a weight. In 2 MiB pages where the system allows (LargeArray): the updates read them at
// random.
static LargeArray<Lane> ft_w;
static Windows g_windows;
static std::vector<Lane> ft_b;   // the lanes without a row: the bias, counted from the window's lower end

static bool g_loaded = false;
// The last load's report, until take_report() hands it to the UCI layer
static std::string g_report;
// The attack relations' rows, summed into relation lanes of their own and added into the first NNUE_REL lanes of the
// feature layer at evaluation (RelLanes).
static LargeArray<Lane> g_rel_w;   // [rows][NNUE_REL], a row per relation by its place, then those of four more families
static int g_rel_places = 0;       // the relations' places (v5rel::n_places()), which is where the others begin
// The passed pawns' (passed_rows), found at an evaluation and added to its lanes there: the first row.
static int g_pass_base = 0;
constexpr int PASS_ROWS = 2 * 3 * 4 * 4 * 2 * 6 * 3 * 3;   // 10,368: the parts are passed_rows()'s
// The pawns' shapes and the balance (OwnRows), kept move by move with the relation rows. Their rows are counted from the
// relations' last place on, so that 16 bits hold them.
constexpr int SHAPE_WINDOWS = 6, SHAPE_COARSE = SHAPE_WINDOWS * 6 * 6 * 6;
static int g_shape_first = 0, g_shape_exact = 0;   // the first shape row, and how many exact shapes come before the coarse ones
static int g_balance_first = 0, g_balance_keys = 0;   // the first balance row, and how many keys come before the last row
// Touching pawns (find_touching), kept with them: a row for the exact pawns on each two by two squares in which one pawn
// defends or attacks another. The first row, counted like theirs.
static int g_touch_first = 0;
constexpr int TOUCH_PLACES = 7 * 5, TOUCH_KINDS = 45;
// What stands on such four squares counts in digits of 3, from the lower left one to the right and then up: 0 no pawn, 1 an
// own one, 2 an enemy's. The number of each among the kinds in which pawns touch, from 1 on, and 0 for any other
constexpr std::array<uint8_t, 81> TOUCH_KIND = [] {
    std::array<uint8_t, 81> kind{};
    const auto touch = [](int low, int high) { return low && high && !(low == 2 && high == 1); };   // else they have passed each other
    for (int c = 0, n = 0; c < 81; ++c)
        if (touch(c % 3, c / 27) || touch(c / 3 % 3, c / 9 % 3)) kind[size_t(c)] = uint8_t(++n);
    return kind;
}();
static_assert(*std::max_element(TOUCH_KIND.begin(), TOUCH_KIND.end()) == TOUCH_KINDS);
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
// aborts on a difference. 2 = also compares every piece-square lane with its sum from the board (check_psq_lanes). 3 = also
// evaluates through the spec's formula for the relation term in plain integers and aborts unless the output equals the
// kernel's. A test, not a timing.
static int g_rel_check = 0;

// The dense tail after the feature transformer: L2/L3/out biases and int8
// weights with a scale for each row (output neuron). A net has one tail per
// output bucket, chosen by the number of pieces on the board (bucket_of). The
// dense weights start on cache lines: the kernels read them 32 or 64 bytes at a
// time.
using WeightBytes = std::vector<int8_t, CacheAligned<int8_t>>;
struct DenseTail {
    std::vector<int8_t> l2_w_file;   // L2 as the file stores it (output-major)
    WeightBytes l2_w_i8;             // the same, arranged for the kernels in use (arrange_tails)
    WeightBytes l3_w_i8;             // L3_BLOCKS blocks, which load() makes of L3 as the file stores it
    WeightBytes out_w_i8;
    std::vector<uint16_t> l2_slot;   // L2Layout::Groups: where each input chunk's slot begins (group_chunks)
    std::vector<float> l2_b, l3_b;
    // A dot of int8 weights (w x s) with uint8 activations (a x their steps to
    // 1.0) becomes the float sum when multiplied by one factor per output (TailView).
    std::vector<float> ics2, ics3;
    float icso = 1.0f;
    float out_b = 0.0f;
    TailView view;   // what the kernels read: the vectors above, and the layouts they got
};
static std::array<DenseTail, NNUE_BUCKETS> g_tails;

// Output bucket: (pieces on the board, kings included, minus 1) / 4, so 2-4, 5-8, ..., 29-32 pieces. The trainer uses the
// same rule.
static inline int bucket_of(const Position& pos) { return (popcount(pos.pieces()) - 1) / (32 / NNUE_BUCKETS); }

static uint32_t g_net_id = 0;   // incremented by every successful load() and keys the refresh cache

// Per-thread accumulator stack, indexed by Position::state_ply(). v[perspective][neuron].
// Cache-line aligned for clean loads during the SCReLU/quant8 pass.
// Padded so consecutive plies' entries sit 3,072 bytes apart, and the first one
// starts 512 past a 4 KB multiple (nnue_acc_stack). A child is built from its
// parent and from feature rows, which start at multiples of 1,024. Its stores then
// never share their low 12 bits with a load just ahead, 1,024 bytes away from the
// parent's and 512 from any row's: store-to-load forwarding treats such a match
// as a possible dependence on AMD Zen 2 (Software Optimization Guide 56305
// section 2.12). The padding is zeroed, so copying a whole Accumulator never
// reads indeterminate bytes, but nothing should copy one (its 1 KB of padding
// would move too). Every use is a reference, and the null move copies the lanes only.
struct alignas(64) Accumulator { Lane v[2][NNUE_L1]; char pad_[3072 - 2 * NNUE_L1] = {}; };
static_assert(sizeof(Accumulator) % 4096 == 3072, "accumulator stride: see above");

// Heap-allocated per thread, not a thread_local array, which would reserve its
// whole size of static TLS for every thread and overflow the stack at creation.
// Only the vector object is TLS, and its buffer is freed when the thread exits.
static inline Accumulator* nnue_acc_stack() {
    struct Stack {
        std::vector<char> bytes;
        Accumulator* first;
        Stack() : bytes(NNUE_MAX_PLY * sizeof(Accumulator) + 4096 + 1024) {
            const auto at = reinterpret_cast<uintptr_t>(bytes.data());
            first = reinterpret_cast<Accumulator*>((at + 4095) / 4096 * 4096 + 512);
        }
    };
    thread_local Stack stack;
    return stack.first;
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
    uint8_t left = 0;              // how many men of the captured kind that side has after the move
    // What is special about the ply, then what of it is computed (eight bytes, which one_step reads as two words)
    uint8_t rebuild = 0;           // bit p: side p is rebuilt here, not updated (its own king moved, a capture
                                   // changed the phase block or, with rows for the men that are gone, a pawn promoted:
                                   // both sides)
    bool null_move = false;
    bool relflip[2] = {false, false};   // this side's own king crossed the d/e files here
    bool current[2] = {false, false};
    bool relc[2] = {false, false};      // this ply's relation lanes are computed, per side
    bool own = false;                   // this ply's own_stack() record is its board's
};
static_assert(offsetof(PlyDelta, relc) == offsetof(PlyDelta, rebuild) + 6);
// The board after a king move, which the deferred rebuild of the mover's side reads.
struct KingBoard { Bitboard pieces[2][6]; };

// This thread's record of a kind for every state ply
template <class T>
static inline T* per_ply() {
    thread_local std::vector<T> store(NNUE_MAX_PLY);
    return store.data();
}
static inline PlyDelta* nnue_deltas() { return per_ply<PlyDelta>(); }
static inline KingBoard* nnue_king_boards() { return per_ply<KingBoard>(); }

// Per ply, both sides' relation lanes and the board after the ply's move (a move's rows are found from the board before it)
struct RelSides { Lane v[2][NNUE_REL]; };
constexpr int REL_WALK = 16;   // plies whose rows one catch-up finds ahead of the piece-square work
static inline RelSides* rel_lane_stack() { return per_ply<RelSides>(); }
static inline v5rel::Bd* rel_boards() { return per_ply<v5rel::Bd>(); }
static inline v5rel::RowLists* rel_buf() {
    thread_local std::vector<v5rel::RowLists> store(REL_WALK);
    return store.data();
}

bool loaded() { return g_loaded; }

// ---- Kernel levels ----
// The kernel set in use (g_k). A build without LUMINEX_DISPATCH has one, for
// the level its compiler targets, and calls it directly. The universal builds
// (x86-64, and 64-bit ARM Linux) have every level's, best first, and use the
// best one the CPU and its OS support, or the best at or below the one the
// SimdLevel option asks for. The choice is made once, before the first network
// is arranged for it, and again only when SimdLevel changes.
#if defined(LUMINEX_NNUE_DISPATCH)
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

static void arrange_tails();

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
    if (g_loaded) arrange_tails();   // the network, in the new kernels' layout
    std::string msg = std::string("SIMD level ") + g_k->name;
    if (want >= 0 && got != want) msg += " (this CPU cannot run " + request + ")";
    return msg;
}

// Group L2's 32-input chunks for L2Layout::Groups. Chunk c's int16 lane j holds inputs 32c + 2j and 32c + 2j + 1:
// two products of an activation in [0, LANE_TOP] and an int8 weight. An activation is never negative, so a sum of
// such products lies between LANE_TOP times its negative weights and LANE_TOP times its positive ones.
// Chunks may share an int16 sum when both fit int16 for every output and lane: then it is exact whatever the
// activations, and in whatever order they are added. The groups are equal, so that the kernel's loops have fixed
// lengths: of 8 chunks where that can be done, else of 4, of 2 or of 1. The chunks go by falling size, each into the
// group with room whose lanes it meets least. Then, while a sum does not fit, the group with the largest overload
// swaps the chunk that lowers it most. In whole numbers, so every machine finds the same groups. Returns the size of
// a group, and order gets the chunks slot by slot, a group's side by side.
static int group_chunks(const std::vector<int8_t>& w, std::vector<uint8_t>& order) {
    constexpr int n = 2 * NNUE_L1 / 32, lim = 32767 / LANE_TOP;
    constexpr size_t m = size_t(NNUE_L2) * 32;
    // s[c * m + i]: what chunk c's weights add to each output's 16 lanes, the positive ones, then the negative ones' |w|
    std::vector<int> s(size_t(n) * m);
    std::vector<int64_t> size(size_t(n), 0);
    for (int o = 0; o < NNUE_L2; ++o)
        for (int c = 0; c < n; ++c)
            for (int i = 0; i < 32; ++i) {
                const int v = w[size_t(o) * 2 * NNUE_L1 + 32 * c + i];
                s[size_t(c) * m + size_t(o) * 32 + size_t(i / 2 + (v < 0 ? 16 : 0))] += std::abs(v);
            }
    for (int c = 0; c < n; ++c)
        for (size_t i = 0; i < m; ++i) size[c] += int64_t(s[c * m + i]) * s[c * m + i];
    std::vector<int> falling(n);
    for (int c = 0; c < n; ++c) falling[c] = c;
    std::stable_sort(falling.begin(), falling.end(), [&](int a, int b) { return size[a] > size[b]; });
    for (int G = 8; G > 1; G /= 2) {
        const int groups = n / G;
        std::vector<std::vector<int>> member(groups);
        std::vector<int> sum(size_t(groups) * m, 0);
        for (const int c : falling) {
            int best = -1;
            int64_t least = 0;
            for (int g = 0; g < groups; ++g) {
                if (int(member[g].size()) == G) continue;
                int64_t meet = 0;
                for (size_t i = 0; i < m; ++i) meet += int64_t(sum[g * m + i]) * s[c * m + i];
                if (best < 0 || meet < least) { best = g; least = meet; }
            }
            member[best].push_back(c);
            for (size_t i = 0; i < m; ++i) sum[best * m + i] += s[c * m + i];
        }
        // the squares of what a group's lanes hold too much, with chunk out taken away and chunk in put in its place
        const auto overload = [&](int g, int out, int in) {
            int64_t over = 0;
            for (size_t i = 0; i < m; ++i) {
                const int x = sum[g * m + i] - s[out * m + i] + s[in * m + i] - lim;
                if (x > 0) over += int64_t(x) * x;
            }
            return over;
        };
        std::vector<int64_t> over(groups);
        for (int g = 0; g < groups; ++g) over[g] = overload(g, 0, 0);
        for (int swaps = 0; swaps < 64; ++swaps) {
            const int a = int(std::max_element(over.begin(), over.end()) - over.begin());
            if (over[a] == 0) break;
            int64_t gain = 0;
            int at = -1, b = -1, with = -1;
            for (int i = 0; i < G; ++i)
                for (int g = 0; g < groups; ++g)
                    for (int j = 0; j < G && g != a; ++j) {
                        const int c = member[a][i], d = member[g][j];
                        const int64_t change = overload(a, c, d) + overload(g, d, c) - over[a] - over[g];
                        if (change < gain) { gain = change; at = i; b = g; with = j; }
                    }
            if (at < 0) break;
            const int c = member[a][at], d = member[b][with];
            for (size_t i = 0; i < m; ++i) {
                sum[a * m + i] += s[d * m + i] - s[c * m + i];
                sum[b * m + i] += s[c * m + i] - s[d * m + i];
            }
            std::swap(member[a][at], member[b][with]);
            over[a] = overload(a, 0, 0);
            over[b] = overload(b, 0, 0);
        }
        if (*std::max_element(over.begin(), over.end()) > 0) continue;   // smaller groups then
        order.clear();
        for (const std::vector<int>& g : member)
            for (const int c : g) order.push_back(uint8_t(c));
        return G;
    }
    order.resize(size_t(n));
    for (int c = 0; c < n; ++c) order[c] = uint8_t(c);
    return 1;
}

// Arrange every tail's L2 weights the way the kernels in use read them, from the
// file's output-major order, and point the kernels' view at the tail.
static void arrange_tails() {
    constexpr int inputs = 2 * NNUE_L1;
    const L2Layout layout = g_k->l2_layout;
    for (DenseTail& t : g_tails) {
        TailView v;
        v.windows = g_windows;
        t.l2_slot.clear();
        t.l2_w_i8.clear();
        // Output o's weights for the n inputs from input i on
        const auto put = [&](int o, int i, int n) {
            const auto w = t.l2_w_file.begin() + o * inputs + i;
            t.l2_w_i8.insert(t.l2_w_i8.end(), w, w + n);
        };
        if (layout == L2Layout::Groups) {
            // Four outputs a pass: for each pass, slot by slot, the chunk's 32 weights for each of the four
            std::vector<uint8_t> order;
            v.l2_group = group_chunks(t.l2_w_file, order);
            t.l2_slot.resize(order.size());
            for (size_t s = 0; s < order.size(); ++s) t.l2_slot[order[s]] = uint16_t(32 * s);
            for (int q = 0; q < NNUE_L2; q += 4)
                for (const int c : order)
                    for (int o = q; o < q + 4; ++o) put(o, 32 * c, 32);
        } else {
            const int n = layout == L2Layout::Chunk32 ? 32 : layout == L2Layout::Chunk64 ? 64 : inputs;
            for (int i = 0; i < inputs; i += n)
                for (int o = 0; o < NNUE_L2; ++o) put(o, i, n);
        }
        v.l2_w = t.l2_w_i8.data();
        v.l3_w = t.l3_w_i8.data();
        v.out_w = t.out_w_i8.data();
        v.l2_slot = t.l2_slot.data();
        v.l2_b = t.l2_b.data();
        v.l3_b = t.l3_b.data();
        v.ics2 = t.ics2.data(); v.ics3 = t.ics3.data(); v.icso = t.icso;
        v.out_b = t.out_b;
        t.view = v;
    }
}

static bool read_tensor(std::istream& f, std::vector<float>& v, int expected) {
    int32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    if (n != expected) { std::fprintf(stderr, "nnue: size mismatch %d != %d\n", n, expected); return false; }
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), sizeof(float) * n);
    return f.good() && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// Read a network from f, a file or the copy built into the binary, and name is
// what the report calls it.
static bool load_stream(std::istream& f, const std::string& name) {
    // LNY8, little-endian, every tensor after its int32 element count: "LNY8". int32 L1, L2, L3, NI (piece-square
    // rows), NB (output buckets), T (relation lanes), NR (rows of the relation table), ONE (a lane's
    // steps to the top of SCReLU's window), TOP and RTOP (the first step above the window of the piece-square sums and
    // above that of the relation sums), LAYOUT, which is 2, or 4 with rows for the men that are gone, and 8, 24 or 64 more where
    // the rows of a side's own king tell of the pawns around him (g_shelter 1, 3 or 4), and 32 more where L3 has weights for both
    // directions of L2's sums (TailView), as many again behind the first ones. With 4 and three phase blocks the two int32 0 and 1
    // and the bytes 0 to 95 follow. int8 psq[NI][L1] (feature-major), int32 psq_bias[L1] and int8
    // rel[NR][T] in those steps: v5rel's 54,472 relations, 1,488 rows that nothing reads (gen1024w had its pawn pairs
    // there), then four families of rows, which the file names before the tails: int32 families, then for each in the
    // table's order its four-letter tag, int32 rows, int32 keys and int64 key[keys]. They are PAWN, the pawns' shapes, a
    // row for each key and 1,296 coarse ones, BALN, the balance, a row for each key and one for the rest, and without keys
    // PASS, the passed pawns' 10,368 rows, and FOUR, the touching pawns' 1,575. Then the NB tails: of L2, L3 and the
    // output the int8 weights, the float biases and a float scale for each neuron, the output's without a count.
    char magic[4];
    int32_t hdr[11];
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || std::memcmp(magic, "LNY8", 4) != 0) { std::fprintf(stderr, "nnue: no network with lanes in bytes\n"); return false; }
    const auto [L1, L2, L3, NI, NB, T, NR, ONE, TOP, RTOP, LAYOUT] = hdr;
    if (L1 != NNUE_L1 || T != NNUE_REL || L2 != NNUE_L2 || L3 != NNUE_L3 || NB != NNUE_BUCKETS) {
        std::fprintf(stderr, "nnue: L1=%d with T=%d and %d tails with L2=%d and L3=%d, this engine reads %d, %d, %d, %d and %d\n",
                     L1, T, NB, L2, L3, NNUE_L1, NNUE_REL, NNUE_BUCKETS, NNUE_L2, NNUE_L3);
        return false;
    }
    v5rel::init();
    const int more = v5rel::n_rows() + 1488;   // the first of the four families' rows
    const int kind = (LAYOUT >> 3 & 3) | (LAYOUT >> 4 & 4);   // g_shelter
    const bool gone = (LAYOUT & 7) == 4;
    if (LAYOUT >> 7 || (!gone && (LAYOUT & 7) != 2) || kind == 2 || kind > 4 || NR <= more || NR >= 1 << 20) {
        std::fprintf(stderr, "nnue: layout %d with %d relation rows, this engine knows 2 and 4, these with 8, 24 or 64 more and all of "
                             "them with 32 more, with more than %d\n", LAYOUT, NR, more);
        return false;
    }
    // The windows hold SCReLU's, and together they reach 255 steps and more below 0, as activate() has it
    if (ONE != LANE_ONE || TOP <= ONE || RTOP <= 0 || RTOP > 257 - TOP) {
        std::fprintf(stderr, "nnue: lanes of %d steps with windows up to %d and %d. This engine's have %d steps, and the ends of "
                             "their windows are more than %d and 0 and together 257 at the most\n", ONE, TOP, RTOP, LANE_ONE, LANE_ONE);
        return false;
    }
    // One block, or PB3's three
    const int blocks = NI == NUM_INPUTS ? 1 : NI == NUM_INPUTS * PHASE_BLOCKS_MAX ? PHASE_BLOCKS_MAX : 0;
    if (!blocks) { std::fprintf(stderr, "nnue: NUM_INPUTS mismatch %d\n", NI); return false; }
    if (gone && blocks > 1) {   // which block serves each place of the king: each its own
        int32_t fact[2] = {-1, -1};
        uint8_t own[32 * PHASE_BLOCKS_MAX] = {};
        f.read(reinterpret_cast<char*>(fact), sizeof(fact));
        f.read(reinterpret_cast<char*>(own), sizeof(own));
        bool each = f && fact[0] == 0 && fact[1] == 1;
        for (int i = 0; i < 32 * PHASE_BLOCKS_MAX; ++i) each &= own[i] == i;
        if (!each) { std::fprintf(stderr, "nnue: king places that share their rows\n"); return false; }
    }
    // From here on the globals are overwritten. A failure part-way must not
    // leave a half-loaded net marked usable.
    g_loaded = false;
    g_blocks = blocks;
    g_gone = gone;
    set_shelter(kind);
    g_windows = {256 - TOP, 256 - RTOP};
    // Reads the count before a table and compares it, before any room is made for that table
    const auto counted = [&](int32_t n, const char* what) -> bool {
        int32_t have = 0;
        f.read(reinterpret_cast<char*>(&have), 4);
        if (!f || have != n) { std::fprintf(stderr, "nnue: %s of %d numbers, %d expected\n", what, have, n); return false; }
        return true;
    };
    if (!counted(NI * L1, "a piece-square table")) return false;
    ft_w.reset(size_t(NI) * size_t(L1));
    f.read(reinterpret_cast<char*>(ft_w.data()), std::streamsize(NI) * L1);
    for (int bucket = 0; gone && bucket < NI; bucket += NUM_PLANES)
        for (int pawns = bucket; pawns < bucket + 2 * NUM_SQ; pawns += NUM_SQ)   // the view's own, then the other side's
            for (int pt = PAWN; pt <= QUEEN; ++pt)
                for (int left = 0; left + 1 < MEN_AT_START[pt]; ++left) {   // a row becomes its step, less the one for a man more
                    Lane* const row = &ft_w[size_t(pawns + gone_place(pt, left)) * NNUE_L1];
                    const Lane* const one_more = &ft_w[size_t(pawns + gone_place(pt, left + 1)) * NNUE_L1];
                    for (int l = 0; l < NNUE_L1; ++l) row[l] = Lane(row[l] - one_more[l]);
                }
    if (!counted(L1, "a bias")) return false;
    std::vector<int32_t> bias(static_cast<size_t>(L1));
    f.read(reinterpret_cast<char*>(bias.data()), std::streamsize(L1) * 4);
    ft_b.clear();
    for (const int32_t b : bias) ft_b.push_back(Lane(uint32_t(b) + uint32_t(g_windows.board)));
    if (!counted(NR * T, "a relation table")) return false;
    std::vector<Lane> rows(size_t(NR) * size_t(T));
    f.read(reinterpret_cast<char*>(rows.data()), std::streamsize(NR) * T);
    const int places = v5rel::n_places();   // the four families follow them in the file's order
    g_rel_w.reset(size_t(places + NR - more) * size_t(T));
    for (int at = 0; at < places; ++at)
        if (const int r = v5rel::file_row(at); r >= 0)
            std::memcpy(g_rel_w.data() + size_t(at) * size_t(T), rows.data() + size_t(r) * size_t(T), size_t(T));
    std::memcpy(g_rel_w.data() + size_t(places) * size_t(T), rows.data() + size_t(more) * size_t(T), size_t(NR - more) * size_t(T));
    int32_t families = 0;
    f.read(reinterpret_cast<char*>(&families), 4);
    int at = more, shapes = -1, balance = -1, pass = -1, touch = -1;   // each family's first row, counted from `more` on
    for (int i = 0; f && i < families; ++i) {
        char tag[5] = {};
        int32_t fam[2] = {0, 0};   // rows, keys
        f.read(tag, 4);
        f.read(reinterpret_cast<char*>(fam), sizeof(fam));
        if (!f || fam[1] < 0 || fam[0] < fam[1] || fam[0] > NR - at) {
            std::fprintf(stderr, "nnue: a family of rows for which the relation table has no room\n");
            return false;
        }
        std::vector<int64_t> keys(static_cast<size_t>(fam[1]));
        f.read(reinterpret_cast<char*>(keys.data()), std::streamsize(keys.size() * sizeof(int64_t)));
        const int first = at - more;
        const auto fits = [&](int others, int bits) {   // keys of so many bits, so many rows without one, row numbers of 16 bits
            return fam[0] == fam[1] + others && first + fam[0] <= 0xFFFF
                   && std::all_of(keys.begin(), keys.end(), [&](int64_t k) { return k >= 0 && k >> bits == 0; });
        };
        if (std::strcmp(tag, "PASS") == 0 && pass < 0 && fam[0] == PASS_ROWS && keys.empty()) pass = first;
        else if (std::strcmp(tag, "FOUR") == 0 && touch < 0 && fam[0] == TOUCH_PLACES * TOUCH_KINDS && keys.empty()) touch = first;
        else if (std::strcmp(tag, "PAWN") == 0 && shapes < 0 && fits(SHAPE_COARSE, 39)
                 && std::all_of(keys.begin(), keys.end(), [](int64_t k) { return k >> 36 < SHAPE_WINDOWS; })) {
            shapes = first;
            g_shape_exact = fam[1];
            g_shape_rows.reset(keys.size());
            for (size_t r = 0; r < keys.size(); ++r) g_shape_rows.add(shape_key_by_file(uint64_t(keys[r])), r);
        } else if (std::strcmp(tag, "BALN") == 0 && balance < 0 && fits(1, 48)) {
            balance = first;
            g_balance_keys = fam[1];
            g_balance_rows.reset(keys.size());
            for (size_t r = 0; r < keys.size(); ++r) g_balance_rows.add(uint64_t(keys[r]), r);
        } else {
            std::fprintf(stderr, "nnue: rows of the family %s (%d, %d keys), which this engine does not know\n", tag, fam[0], fam[1]);
            return false;
        }
        at += fam[0];
    }
    if (!f || at != NR || shapes < 0 || balance < 0 || pass < 0 || touch < 0) {
        std::fprintf(stderr, "nnue: families of rows that do not fill the relation table, or not all four of them\n");
        return false;
    }
    auto read_i8 = [&](auto& v, int expected) -> bool {
        int32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);
        if (n != expected) { std::fprintf(stderr, "nnue: i8 size %d != %d\n", n, expected); return false; }
        v.resize(n); f.read(reinterpret_cast<char*>(v.data()), n); return f.good(); };
    // L2 is kept as stored, and arrange_tails lays it out for the kernels.
    // The factor 1 / (s x top) of each output, top an input byte's value for an activation of 1, computed once here
    // (the same floats, bit for bit, as computing it at every evaluation). False for a factor that is no positive number.
    const auto to_factor = [](float& x, float top) { x = 1.0f / (x * top); return x > 0.0f && std::isfinite(x); };
    auto read_scales = [&](std::vector<float>& ics, int n, float top) -> bool {
        bool good = read_tensor(f, ics, n);
        for (float& x : ics) good &= to_factor(x, top);
        return good; };
    const int l3_in = LAYOUT & 32 ? 2 * L2 : L2;
    for (DenseTail& t : g_tails) {
        std::vector<float> out_b;
        std::vector<int8_t> l3_w;
        if (!read_i8(t.l2_w_file, L2 * 2 * L1) || !read_tensor(f, t.l2_b, L2) || !read_scales(t.ics2, L2, LANE_LEVELS)
            || !read_i8(l3_w, L3 * l3_in) || !read_tensor(f, t.l3_b, L3) || !read_scales(t.ics3, L3, 127)
            || !read_i8(t.out_w_i8, L3) || !read_tensor(f, out_b, 1) || !f.read(reinterpret_cast<char*>(&t.icso), 4)
            || !to_factor(t.icso, 127)) {
            std::fprintf(stderr, "nnue: a dense tail that is cut off or has a number of no use\n");
            return false;
        }
        t.l3_w_i8.clear();
        for (int block = 0; block < L3_BLOCKS; ++block)   // the order that TailView names
            for (int o = 0; o < L3; ++o)
                for (int k = 0; k < 4; ++k) {
                    const int in = (block >> 4) * 4 + k + (block >> k & 1 ? L2 : 0);   // the sum, then its other direction
                    t.l3_w_i8.push_back(in < l3_in ? l3_w[size_t(o * l3_in + in)] : int8_t(0));
                }
        t.out_b = out_b[0];
    }
    choose_kernels();
    g_rel_places = places;
    g_pass_base = places + pass;
    g_shape_first = shapes;
    g_balance_first = balance;
    g_touch_first = touch;
    const char* chk = std::getenv("LUMINEX_REL_CHECK");
    g_rel_check = chk ? std::atoi(chk) : 0;
    arrange_tails();
    g_loaded = true;
    ++g_net_id;   // refresh-cache entries of the previous net are stale
    // The report: an info string (stdout carries UCI traffic) ending with the
    // kernels' instruction-set level (SimdLevel), then any warning. It is kept
    // for take_report(), not printed here.
    g_report = std::format("info string NNUE evaluation using {} (gen{}y: int8 L1={} L2={} L3={}, {} phase blocks, {} output buckets, "
                           "relation lanes T={}, {} rows, lanes in bytes of {} steps with sums up to {} and {}{}{}{}{}), SIMD level {}\n",
                           name, L1, L1, L2, L3, blocks, NB, T, NR, LANE_ONE, 255 - g_windows.board, 255 - g_windows.rel,
                           g_gone ? ", rows for the men that are gone" : "",
                           g_shelter ? std::format(", the king's row of kind {}", g_shelter) : "", LAYOUT & 32 ? ", L3 reads both directions" : "",
                           g_rel_check ? ", LUMINEX_REL_CHECK on" : "", g_k->name);
    return true;
}

bool load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "nnue: cannot open %s\n", path.c_str()); return false; }
    return load_stream(f, path);
}

bool has_embedded() { return embedded_net().size > 0; }

std::string take_report() {
    std::string report = std::exchange(g_report, std::string());
    return g_loaded ? report : std::string();   // a load that failed part-way left no net to report
}

bool load_embedded() {
    const EmbeddedNet net = embedded_net();
    if (net.size == 0) return false;
    // A stream over bytes already in memory (not every library has C++23's std::ispanstream)
    struct Bytes : std::streambuf {
        explicit Bytes(const EmbeddedNet& n) {
            char* const p = reinterpret_cast<char*>(const_cast<unsigned char*>(n.data));
            setg(p, p, p + n.size);
        }
    } bytes(net);
    std::istream f(&bytes);
#ifdef LUMINEX_EMBED_NAME
    return load_stream(f, std::string("built-in ") + LUMINEX_EMBED_NAME);   // the built-in file's own name
#else
    return load_stream(f, std::string("built-in ") + DEFAULT_NET);
#endif
}

// Side p's feature rows with its king on ksq, in a phase block (HalfKAv2_hm): the king's bucket, and in it a row for each
// piece on each square, the board turned so that the side moves up and its king stands on files e to h
struct FeatureRows {
    int p, ksq, turn;    // turn: what a square is XORed with
    const Lane* first;   // the bucket's first row
    FeatureRows(int side, int king_sq, int block) : p(side), ksq(king_sq), turn((side ? 56 : 0) ^ ((king_sq & 7) < 4 ? 7 : 0)) {
        first = &ft_w[size_t(block * NUM_INPUTS + KingBuckets[ksq ^ turn] * NUM_PLANES) * NNUE_L1];
    }
    const Lane* operator()(int sq, Piece piece) const {
        const int plane = int(piece_type_of(piece)) * 2 + (int(piece >= BLACK_PAWN) ^ p);   // an own piece's, then the same of the enemy
        return first + size_t(plane * NUM_SQ + (sq ^ turn)) * NNUE_L1;
    }
    // The step for one more man of a kind gone from a side that has `left` of them now, or nullptr if that is no fewer than at
    // the start or the network has no such rows
    const Lane* gone(int side, int pt, int left) const {
        return g_gone && left < MEN_AT_START[pt] ? first + size_t((side ^ p) * NUM_SQ + gone_place(pt, left)) * NNUE_L1 : nullptr;
    }
    // The row of the side's own king on the board `by`, twelve bitboards, White's first. The bucket names his square, so his
    // plane's 64 rows can tell which pawns stand around him (g_shelter)
    const Lane* king(const Bitboard* by) const {
        const Bitboard own = by[6 * p + PAWN], other = by[6 * (p ^ 1) + PAWN];
        const auto told = [&](int half, Bitboard pawns) {
            pawns &= g_before[p][half][ksq];
            pawns |= pawns >> 32;
            pawns |= pawns >> 16;
            pawns |= pawns >> 8;
            return int(g_told[half][ksq & 7][pawns & 0xFF]);
        };
        int at = ksq ^ turn;
        if (g_shelter) at = told(0, own) | told(1, g_shelter == 1 ? own : other) | int(g_shelter == 4 && !(own & g_watched[p][0][ksq]));
        return first + size_t(2 * KING * NUM_SQ + at) * NNUE_L1;
    }
    // Whether that row may be another one once pawns of White (by[0]) or Black (by[1]) have come or gone on these squares
    bool tells(const Bitboard (&by)[2]) const { return (by[p] & g_watched[p][0][ksq]) | (by[p ^ 1] & g_watched[p][1][ksq]); }
};

// Refresh cache: per perspective, own-king square and phase block, the lanes
// of the board that king square last saw in that block. A king move then applies only the pieces that
// differ from that board instead of rebuilding from every piece. The idea is Finn
// Eggers's, for the engine Koivisto, and such caches are known as Finny tables. The cached
// lanes wrap like the accumulator's, so an entry reused for a whole game never
// drifts. Entries built under a different net (net_id) start over from the
// bias.
struct alignas(64) RefreshEntry {
    Lane acc[NNUE_L1];
    Bitboard pieces[2][6];   // [color][piece type] of the board acc describes
    const Lane* king;        // the row in acc of the side's own king, which other men change too
    uint32_t net_id = 0;
};

static inline RefreshEntry* refresh_cache() {
    thread_local std::vector<RefreshEntry> store(2 * NUM_SQ * PHASE_BLOCKS_MAX);
    return store.data();
}

// Rebuild side p from the board `pieces` with its king on ksq, through the
// refresh cache. The entry's lanes are the sum for the board it holds, modulo
// 256, so after the diff they are the sum for `pieces`: the result does not
// depend on what the entry held before, which is what lets a rebuild wait until
// an evaluation needs it.
static void refresh_from_board(const Bitboard (&pieces)[2][6], int ksq, Accumulator& a, int p, int block) {
    const FeatureRows row(p, ksq, block);
    RefreshEntry& e = refresh_cache()[(block * 2 + p) * NUM_SQ + ksq];
    const bool fresh = e.net_id != g_net_id;   // the entry has no board yet, and nobody counts as gone
    if (fresh) {
        std::memcpy(e.acc, ft_b.data(), sizeof(e.acc));
        std::memset(e.pieces, 0, sizeof(e.pieces));
        e.king = nullptr;
        e.net_id = g_net_id;
    }
    const Lane* gone_rows[NUM_SQ];   // 32 men and 30 steps at the most, in either
    const Lane* added_rows[NUM_SQ];
    int ngone = 0, nadded = 0;
    if (const Lane* const king = row.king(&pieces[0][0]); king != e.king) {
        if (e.king) gone_rows[ngone++] = e.king;
        added_rows[nadded++] = e.king = king;
    }
    for (int c = 0; c < 2; ++c)
        for (int pt = PAWN; pt <= KING; ++pt) {
            Bitboard now = pieces[c][pt];
            Bitboard was = e.pieces[c][pt];
            if ((now == was && !fresh) || (pt == KING && c == p)) continue;
            if (g_gone && pt != KING)
                for (int left = fresh ? MEN_AT_START[pt] : popcount(was), to = popcount(now); left != to; ) {
                    const bool goes = left > to;
                    const Lane* const step = row.gone(c, pt, goes ? --left : left++);
                    if (step) (goes ? added_rows[nadded++] : gone_rows[ngone++]) = step;
                }
            Piece pc = make_piece(Color(c), PieceType(pt));
            for (Bitboard gone = was & ~now; gone; ) gone_rows[ngone++] = row(pop_lsb(gone), pc);
            for (Bitboard added = now & ~was; added; ) added_rows[nadded++] = row(pop_lsb(added), pc);
            e.pieces[c][pt] = now;
        }
    NNUE_K(refresh_cached)(e.acc, gone_rows, ngone, added_rows, nadded, a.v[p]);
}

static void note_board(const Position& pos, KingBoard& b) {
    for (int c = 0; c < 2; ++c)
        for (int pt = PAWN; pt <= KING; ++pt) b.pieces[c][pt] = pos.pieces(Color(c), PieceType(pt));
}

// The same for the position as it stands
static void refresh_perspective(const Position& pos, Accumulator& a, int p) {
    KingBoard b;
    note_board(pos, b);
    refresh_from_board(b.pieces, pos.king_sq(Color(p)), a, p, phase_block(popcount(pos.pieces())));
}

// The end of apply_delta for a ply where a pawn comes or goes, after which a side's own king may have another row: - and +
// it, in the same pass if nothing was captured, else in one more. jobs are those of sides [p_begin, p_end)
[[gnu::noinline]] static void pawn_delta(const PlyDelta& d, const v5rel::Bd* board, DeltaRows* jobs, int p_begin, int p_end) {
    const Bitboard *const was = board[-1].by, *const now = board->by;
    const Bitboard pawns[2] = {was[PAWN] ^ now[PAWN], was[6 + PAWN] ^ now[6 + PAWN]};   // where White's and Black's come or go
    DeltaRows late[2];
    int nlate = 0;
    for (int p = p_begin; p < p_end; ++p) {
        const FeatureRows row(p, d.ksq[p], d.block);
        if (!row.tells(pawns)) continue;
        const Lane *const gone = row.king(was), *const added = row.king(now);
        if (gone == added) continue;
        DeltaRows& job = jobs[p - p_begin];
        if (job.sub1) late[nlate++] = {job.child, job.child, added, gone, nullptr, nullptr};
        else { job.sub1 = gone; job.add1 = added; }
    }
    NNUE_K(update_lanes)(jobs, p_end - p_begin);
    NNUE_K(update_lanes)(late, nlate);
}

// Sides [p_begin, p_end) of `child` from those of `parent` and the move
// recorded in d (a ply that rebuilds none of these sides), whose board after
// the move is *board, the one before it just ahead. The move is decoded
// once for both sides.
static void apply_delta(const PlyDelta& d, const v5rel::Bd* board, const Accumulator& parent, Accumulator& child,
                        int p_begin, int p_end) {
    if (d.null_move) {
        for (int p = p_begin; p < p_end; ++p)
            std::memcpy(child.v[p], parent.v[p], sizeof(child.v[p]));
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
    // - the captured piece and + the step for one more man gone, or for castling - and + the rook.
    DeltaRows jobs[2];
    int njobs = 0;
    for (int p = p_begin; p < p_end; ++p) {
        const FeatureRows row(p, d.ksq[p], d.block);
        jobs[njobs++] = {parent.v[p], child.v[p], row(to, to_pc), row(from, from_pc),
                         castling ? row(rfrom, rook) : cap_pc != NO_PIECE ? row(cap_sq, cap_pc) : nullptr,
                         castling ? row(rto, rook) : cap_pc != NO_PIECE ? row.gone(them, piece_type_of(cap_pc), d.left) : nullptr};
    }
    if (moved_pt == PAWN || (cap_pc != NO_PIECE && piece_type_of(cap_pc) == PAWN)) pawn_delta(d, board, jobs, p_begin, p_end);
    else NNUE_K(update_lanes)(jobs, njobs);
}

// ---- the relation lanes ----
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

static inline void rel_apply(const Lane* parent, Lane* child, const uint32_t* add, int na, const uint32_t* sub, int ns) {
    NNUE_K(rel_rows)(parent, child, g_rel_w.data(), add, na, sub, ns);
}
static inline void rel_apply(const Lane* parent, Lane* child, const v5rel::RowLists& L, int p) {
    rel_apply(parent, child, L.add.row[p], L.add.n[p], L.sub.row[p], L.sub.n[p]);
}

// Three families of rows that change only where a pawn moves or a piece falls. They stand in the relation lanes with the
// others.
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
// The touching pawns, one row for each two by two squares of ranks 2 to 7 in which a pawn defends or attacks another, by
// the exact pawns on the four. None or a few of the 35 places have one.
//
// Each ply has a record of its board's rows. A search meets the same pawns and the same balances again and again, so a
// thread keeps what it has worked out for them (OwnKept).
struct OwnRows {
    uint64_t row[2][2];   // each view's rows, counted from the relations' last place on, 16 bits each: the six shapes', the balance's, a 0
    Bitboard passed;      // both sides' passed pawns on their fifth to seventh ranks (passed_rows)
    uint32_t pawns[2];    // what a view's balance reads of the pawns: their part of its key, then from bit 16 on that of its second key
    uint64_t touch[2][(TOUCH_PLACES + 7) / 8];   // each view's touching pawns: a byte for each place, its TOUCH_KIND
};
static inline OwnRows* own_stack() { return per_ply<OwnRows>(); }
struct OwnKept {
    static constexpr size_t PAWNS = 1024, BALANCES = 1024;   // a third of the first and a tenth of the second are worked out again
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

// A view's touching pawns out of its pawns by files. A place counts by its lower left square, seven to a rank
static void find_touching(uint64_t own, uint64_t enemy, uint64_t (&touch)[(TOUCH_PLACES + 7) / 8]) {
    constexpr uint64_t PLACES = 0x1F * 0x1041041041ULL;   // ranks 2 to 6 of files a to g
    // By lower left squares: where the pawns on two squares of the four, the lower one named first, touch
    const auto meet = [&](int low, int high) { return (own >> low & (own | enemy) >> high) | (enemy >> low & enemy >> high); };
    std::fill(std::begin(touch), std::end(touch), 0);
    for (uint64_t left = (meet(0, 7) | meet(6, 1)) & PLACES; left; left &= left - 1) {
        const int s = std::countr_zero(left), place = s % 6 * 7 + s / 6;
        const auto man = [&](int d) { return int(own >> (s + d) & 1) + 2 * int(enemy >> (s + d) & 1); };
        touch[place >> 3] |= uint64_t(TOUCH_KIND[size_t(man(0) + 3 * man(6) + 9 * man(1) + 27 * man(7))]) << 8 * (place & 7);
    }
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

// Both views' rows, `pieces` with White's first
static void balance_rows(uint64_t pieces, const uint32_t (&pawns)[2], uint32_t (&rows)[2]) {
    rows[0] = uint32_t(balance_row(pieces, pawns[0]));
    rows[1] = uint32_t(balance_row((pieces >> 7 & 0x7F) | (pieces & 0x7F) << 7 | (pieces & 1 << 14), pawns[1]));
}

// Puts the balance's rows into a record that has everything else
static void put_balance(const v5rel::Bd& b, OwnRows& o) {
    const uint64_t pieces = balance_pieces(b);
    const uint64_t key = 1ULL << 63 | pieces << 41 | uint64_t(o.pawns[1] & 0xFFFF) << 25 | o.pawns[0];   // the rest of pawns[1] is in pawns[0]
    OwnKept::Balance& k = own_kept().balances[key * 0x9E3779B97F4A7C15ULL >> (64 - std::countr_zero(OwnKept::BALANCES))];   // the top bits, which hang on the whole key
    if (k.key != key) {
        k.key = key;
        balance_rows(pieces, o.pawns, k.row);
    }
    for (int p = 0; p < 2; ++p) o.row[p][1] = (o.row[p][1] & 0xFFFFFFFF) | uint64_t(k.row[p]) << 32;
}

// Is side p's king on files a to d, so that its view is mirrored?
static inline bool mirrored_view(const v5rel::Bd& b, int p) { return (std::countr_zero(b.by[p * 6 + KING]) & 7) < 4; }

// Everything of a record but the balance's rows, worked out from the board. A shape of the same pawns comes from the record
// `was` of the board `before`, where they are given
static void find_pawn_rows(const v5rel::Bd& b, OwnRows& o, const v5rel::Bd* before = nullptr, const OwnRows* was = nullptr) {
    const Bitboard white = b.by[PAWN], black = b.by[6 + PAWN];
    // Where a pawn still has an enemy pawn ahead of it on its file or a file beside: below Black's pawns, above White's
    Bitboard below = black >> 8, above = white << 8;
    below |= below >> 8; below |= below >> 16; below |= below >> 32;
    above |= above << 8; above |= above << 16; above |= above << 32;
    const Bitboard passed[2] = {white & ~(below | shift_e(below) | shift_w(below)), black & ~(above | shift_e(above) | shift_w(above))};
    o.passed = (passed[0] & FAR_RANKS[0]) | (passed[1] & FAR_RANKS[1]);
    const auto upto = [](uint64_t pawns, int most) { return uint32_t(std::min(popcount(pawns), most)); };
    Bitboard moved = before ? (white ^ before->by[PAWN]) | (black ^ before->by[6 + PAWN]) : 0;
    moved |= moved >> 32; moved |= moved >> 16; moved |= moved >> 8;   // the lowest byte has the files on which the pawns differ
    for (int p = 0; p < 2; ++p) {
        const bool mirrored = mirrored_view(b, p);
        const uint64_t own = pawn_places(b.by[p * 6 + PAWN], p, mirrored), enemy = pawn_places(b.by[(1 - p) * 6 + PAWN], p, mirrored), all = own | enemy;
        const unsigned files = before && mirrored_view(*before, p) == mirrored ? unsigned(moved & 0xFF) : 0xFF;
        uint64_t row[SHAPE_WINDOWS];
        for (int w = 0; w < SHAPE_WINDOWS; ++w)
            row[w] = files >> (mirrored ? SHAPE_WINDOWS - 1 - w : w) & 7 ? uint64_t(shape_row(own, enemy, w)) : was->row[p][w >> 2] >> 16 * (w & 3) & 0xFFFF;
        o.row[p][0] = row[0] | row[1] << 16 | row[2] << 32 | row[3] << 48;
        o.row[p][1] = row[4] | row[5] << 16;
        const uint32_t halves = upto(own & 0xFFFFFF, 4) | upto(own >> 24, 4) << 3 | upto(enemy & 0xFFFFFF, 4) << 6 | upto(enemy >> 24, 4) << 9;
        const uint32_t numbers = upto(own, 8) << 5 | upto(enemy, 8) << 1 | uint32_t(!(all & 0xFFFFFF) || !(all >> 24));
        o.pawns[p] = upto(passed[p], 2) | upto(passed[1 - p], 2) << 2 | halves << 4 | numbers << 16;
        find_touching(own, enemy, o.touch[p]);
    }
}

// The record of the board b, with the board before it and that one's record where it has one
static void own_rows(const v5rel::Bd& b, OwnRows& o, const v5rel::Bd* before = nullptr, const OwnRows* was = nullptr) {
    const uint64_t key = b.pawns ^ (1 + uint64_t(mirrored_view(b, 0)) + 2 * uint64_t(mirrored_view(b, 1))) * 0x9E3779B97F4A7C15ULL;
    OwnKept::Pawns& k = own_kept().pawns[key % OwnKept::PAWNS];
    if (k.key != key) {
        find_pawn_rows(b, k.rows, before, was);
        k.key = key;
    }
    o = k.rows;
    put_balance(b, o);
}

// Ply i's record: its parent's where the move changed nothing the rows depend on
static void own_rows_at(int i, const v5rel::Bd* boards, PlyDelta* ds, OwnRows* records) {
    PlyDelta& d = ds[i];
    if (d.own) return;
    d.own = true;
    if (i == 0 || !ds[i - 1].own) own_rows(boards[i], records[i]);
    else if (boards[i].pawns != boards[i - 1].pawns || d.relflip[0] || d.relflip[1]) own_rows(boards[i], records[i], &boards[i - 1], &records[i - 1]);
    else {
        records[i] = records[i - 1];
        if (!d.null_move && d.captured != PT_NONE) put_balance(boards[i], records[i]);
    }
}

// The k-th of the four row numbers in a word of OwnRows::row, as a row of the table
static inline uint32_t own_row(uint64_t word, int k) { return uint32_t(g_rel_places) + uint32_t(word >> 16 * k & 0xFFFF); }
// The row of the k-th of eight places in a word of OwnRows::touch, the h-th word, or 0 where no pawns touch
static inline uint32_t touch_row(uint64_t word, int h, int k) {
    const int kind = int(word >> 8 * k & 0xFF);
    return kind ? uint32_t(g_rel_places + g_touch_first + (8 * h + k) * TOUCH_KINDS + kind - 1) : 0;
}

// One side's relation lanes from the board alone, `own` its record.
static void rel_rebuild(const v5rel::Bd& b, int p, Lane* lanes, const OwnRows& own) {
    alignas(64) Lane none[NNUE_REL];   // the lanes without a row
    std::memset(none, g_windows.rel, sizeof(none));
    uint32_t active[v5rel::MAX_ACTIVE + v5rel::MORE_ROWS];
    int n = v5rel::enumerate(b, p, active);
    for (int k = 0; k <= SHAPE_WINDOWS; ++k) active[n++] = own_row(own.row[p][k >> 2], k & 3);   // the shapes', then the balance's
    for (int k = 0; k < TOUCH_PLACES; ++k)
        if (const uint32_t row = touch_row(own.touch[p][k >> 3], k >> 3, k & 7)) active[n++] = row;
    rel_apply(none, lanes, active, n, nullptr, 0);
}

// Does side c attack square s? A slider's view is worked out only where one stands on a line through s
static bool attacked_by(const Position& pos, Color c, Square s, Bitboard occ) {
    if ((pawn_attacks_bb(Color(c ^ 1), s) & pos.pieces(c, PAWN)) | (knight_attacks_bb(s) & pos.pieces(c, KNIGHT))
        | (king_attacks_bb(s) & square_bb(pos.king_sq(c)))) return true;
    const Bitboard straight = rook_attacks_bb(s) & pos.pieces(c, ROOK, QUEEN), diagonal = bishop_attacks_bb(s) & pos.pieces(c, BISHOP, QUEEN);
    return (straight && (rook_attacks_bb(s, occ) & straight)) || (diagonal && (bishop_attacks_bb(s, occ) & diagonal));
}

// One table row for each passed pawn on its fifth rank or further (OwnRows::passed). A row binds what decides
// whether the pawn queens, all of it seen from the pawn's side: its rank and its file by the distance from the edge, its
// stop square (0 free, 1 free but attacked by the enemy, 2 an own piece on it, 3 an enemy piece on it), whether the
// enemy attacks the queening square, the enemy king's distance to that square, the own king's to the stop square, and
// the enemy's force (0 pawns only, 1 a minor piece, 2 a rook or queen). Attacks are those on the board as it stands. A
// view's own pawns have the first half of the rows, the other side's the second. rows[p] gets the rows of side p's
// view, in one order for both. Returns how many there are.
constexpr int MAX_PASSED = 48;   // a pawn on every square of those ranks, since a position set by hand may have more than sixteen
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

// Both sides' relation lanes as an evaluation reads them: the lanes kept move by move, or, where the position has passed
// pawns on their fifth rank or further, those with the pawns' rows added in buf (nothing of it is kept, so a move costs
// these rows nothing).
static void relation_lanes(const Position& pos, const Lane* (&lanes)[2], Lane (&buf)[2][NNUE_REL]) {
    for (int p = 0; p < 2; ++p) lanes[p] = rel_lane_stack()[pos.state_ply()].v[p];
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

// The rows ply i's move adds and removes for each side p with need[p]: the finder's, then those of the shapes, the
// balance and the touching pawns in which its record differs from its parent's.
static void ply_rows(int i, const v5rel::Bd* boards, PlyDelta* ds, const bool need[2], v5rel::RowLists& L) {
    v5rel::find(boards[i - 1], ds[i].move, need, L);
    OwnRows* const S = own_stack();
    own_rows_at(i - 1, boards, ds, S);
    own_rows_at(i, boards, ds, S);
    const bool same_pawns = boards[i].pawns == boards[i - 1].pawns;   // then only the balance can differ, in the second word
    for (int p = 0; p < 2; ++p) {
        if (!need[p]) continue;
        for (int h = same_pawns; h < 2; ++h) {
            const uint64_t was = S[i - 1].row[p][h], now = S[i].row[p][h];
            for (uint64_t differ = was ^ now; differ; ) {
                const int k = std::countr_zero(differ) / 16;
                L.sub.row[p][L.sub.n[p]++] = own_row(was, k);
                L.add.row[p][L.add.n[p]++] = own_row(now, k);
                differ &= ~(0xFFFFULL << 16 * k);
            }
        }
        for (int h = 0; !same_pawns && h < int(std::size(S[i].touch[p])); ++h) {
            const uint64_t was = S[i - 1].touch[p][h], now = S[i].touch[p][h];
            for (uint64_t differ = was ^ now; differ; ) {
                const int k = std::countr_zero(differ) / 8;
                if (const uint32_t row = touch_row(was, h, k)) L.sub.row[p][L.sub.n[p]++] = row;
                if (const uint32_t row = touch_row(now, h, k)) L.add.row[p][L.add.n[p]++] = row;
                differ &= ~(0xFFULL << 8 * k);
            }
        }
    }
}

// Before the piece-square work: which plies each side's relation lanes need, and their rows.
static void rel_plan(int ply, PlyDelta* ds, RelPlan& rp) {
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
    v5rel::RowLists* const buf = rel_buf();
    const v5rel::Bd* const boards = rel_boards();
    for (int i = rp.lo; i <= ply; ++i) {
        if (ds[i].null_move) continue;
        const bool need[2] = {rp.todo[0] && !rp.cold[0] && i > rp.start[0], rp.todo[1] && !rp.cold[1] && i > rp.start[1]};
        ply_rows(i, boards, ds, need, buf[i - rp.lo]);
    }
    rp.buffered = true;
}

// After the piece-square work: bring this ply's relation lanes up to date.
static void rel_finish(const Position& pos, int ply, PlyDelta* ds, const RelPlan& rp) {
    RelSides* const R = rel_lane_stack();
    OwnRows* const S = own_stack();
    v5rel::Bd* const boards = rel_boards();
    for (int p = 0; p < 2; ++p) {
        if (!rp.todo[p]) continue;
        if (rp.cold[p]) {
            rel_snapshot(pos, boards[ply]);
            own_rows(boards[ply], S[ply]);
            rel_rebuild(boards[ply], p, R[ply].v[p], S[ply]);
            ds[ply].relc[p] = ds[ply].own = true;
            continue;
        }
        const int j = rp.start[p];
        if (!ds[j].relc[p]) {   // this side's king crossed d/e at j: every row changed
            own_rows_at(j, boards, ds, S);
            rel_rebuild(boards[j], p, R[j].v[p], S[j]);
            ds[j].relc[p] = true;
        }
        for (int i = j + 1; i <= ply; ++i) {
            own_rows_at(i, boards, ds, S);
            if (ds[i].null_move) std::memcpy(R[i].v[p], R[i - 1].v[p], sizeof(R[i].v[p]));
            else {
                v5rel::RowLists local;
                const v5rel::RowLists* L;
                if (rp.buffered) L = &rel_buf()[i - rp.lo];
                else {   // a walk longer than the buffer: find the rows here
                    const bool need[2] = {p == 0, p == 1};
                    ply_rows(i, boards, ds, need, local);
                    L = &local;
                }
                rel_apply(R[i - 1].v[p], R[i].v[p], *L, p);
            }
            ds[i].relc[p] = true;
        }
    }
}

// A lane l < NNUE_REL as the forward pass reads it: the sum of its two in the window of the piece-square one, which holds
// all of SCReLU's
static Lane lane_with_rel(int psq, int rel) { return Lane(std::clamp(psq + rel - g_windows.rel, 0, 255)); }

// LUMINEX_REL_CHECK=3: the kernel's combination against the spec's formula, both
// through the same tail: the outputs must be the same float. Out of line, to keep it out of evaluate()'s code.
[[gnu::noinline]] static void rel_check_output(const Position& pos, const Lane* acc_stm, const Lane* acc_nstm,
                                               const RelLanes& rel, const TailView& tail, float ov) {
    alignas(64) Lane cs[NNUE_L1], cn[NNUE_L1];
    for (int l = 0; l < NNUE_L1; ++l) {
        cs[l] = l < NNUE_REL ? lane_with_rel(acc_stm[l], rel.stm[l]) : acc_stm[l];
        cn[l] = l < NNUE_REL ? lane_with_rel(acc_nstm[l], rel.nstm[l]) : acc_nstm[l];
    }
    const float ref = NNUE_K(forward_int8)(cs, cn, tail);
    if (ref != ov) {
        std::fprintf(stderr, "NNUE RELATION COMBINATION MISMATCH kernel=%.9g formula=%.9g fen=%s\n", ov, ref, pos.fen().c_str());
        std::abort();
    }
}

// Every piece-square lane kept move by move against its sum from the board, both modulo 256
static void check_psq_lanes(const Position& pos) {
    const Accumulator& a = nnue_acc_stack()[pos.state_ply()];
    for (int p = 0; p < 2; ++p) {
        std::vector<int32_t> sum(ft_b.begin(), ft_b.end());
        const FeatureRows rows(p, pos.king_sq(Color(p)), phase_block(popcount(pos.pieces())));
        const auto add = [&](const Lane* row) { for (int l = 0; l < NNUE_L1; ++l) sum[l] += row[l]; };
        KingBoard board;
        note_board(pos, board);
        for (Bitboard b = pos.pieces(); b;) {
            const Square sq = pop_lsb(b);
            add(sq == pos.king_sq(Color(p)) ? rows.king(&board.pieces[0][0]) : rows(sq, pos.piece_on(sq)));
        }
        for (int side = 0; g_gone && side < 2; ++side)
            for (int pt = PAWN; pt <= QUEEN; ++pt)
                for (int left = popcount(pos.pieces(Color(side), PieceType(pt))); left < MEN_AT_START[pt]; ++left) add(rows.gone(side, pt, left));
        for (int l = 0; l < NNUE_L1; ++l)
            if (Lane(sum[l]) != a.v[p][l]) {
                std::fprintf(stderr, "NNUE ACC MISMATCH ply=%d p=%d l=%d ref=%d inc=%d fen=%s\n", pos.state_ply(), p, l, int(sum[l]),
                             int(a.v[p][l]), pos.fen().c_str());
                std::abort();
            }
    }
}

// The relation lanes kept move by move against a rebuild from the board
static void rel_check(const Position& pos) {
    v5rel::Bd b;
    rel_snapshot(pos, b);
    const int ply = pos.state_ply();
    OwnRows own;   // worked out here, not looked up
    find_pawn_rows(b, own);
    uint32_t balance[2];
    balance_rows(balance_pieces(b), own.pawns, balance);
    for (int p = 0; p < 2; ++p) own.row[p][1] |= uint64_t(balance[p]) << 32;
    if (own.passed != own_stack()[ply].passed) {
        std::fprintf(stderr, "NNUE PASSED PAWNS MISMATCH ply=%d fen=%s\n", ply, pos.fen().c_str());
        std::abort();
    }
    for (int p = 0; p < 2; ++p) {
        alignas(64) Lane want[NNUE_REL];
        rel_rebuild(b, p, want, own);
        const Lane* have = rel_lane_stack()[ply].v[p];
        if (std::memcmp(want, have, sizeof(want)) != 0) {
            int l = 0;
            while (want[l] == have[l]) ++l;
            std::fprintf(stderr, "NNUE RELATION LANES MISMATCH ply=%d side=%d lane=%d rebuilt=%d kept=%d fen=%s\n",
                         ply, p, l, want[l], have[l], pos.fen().c_str());
            std::abort();
        }
    }
}

// Whether every evaluation checks its lanes: in debug builds, and in releases with -DNNUE_FORCE_SELFCHECK
#if !defined(NDEBUG) || defined(NNUE_FORCE_SELFCHECK)
constexpr bool SELFCHECK = true;
#else
constexpr bool SELFCHECK = false;
#endif
[[gnu::noinline]] static void check_lanes(const Position& pos) {
    if (SELFCHECK || g_rel_check >= 2) check_psq_lanes(pos);
    rel_check(pos);
}

// The most frequent catch-up, about four in five: the ply before is computed whole, this one not at all, and its move is
// neither a king's nor a null move and keeps the phase block, so each side's lanes are one step away. Does it and says so,
// or leaves the ply to make_current.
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
    apply_delta(ds[ply], rel_boards() + ply, acc[ply - 1], acc[ply], 0, 2);
    RelSides* const R = rel_lane_stack();
    for (int p = 0; p < 2; ++p) rel_apply(R[ply - 1].v[p], R[ply].v[p], rows, p);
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
    if (ds[ply].current[0] && ds[ply].current[1] && ds[ply].relc[0] && ds[ply].relc[1]) return;
    if (one_step(ds, ply)) return;
    Accumulator* const acc_stack = nnue_acc_stack();
    RelPlan relp;
    rel_plan(ply, ds, relp);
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
                refresh_from_board(nnue_king_boards()[j].pieces, ds[j].ksq[p], acc_stack[j], p, ds[j].block);
                ds[j].current[p] = true;
            }
        }
        start[p] = j;
    }
    for (int i = std::min(start[0], start[1]) + 1; i <= ply; ++i) {
        const int p_begin = start[0] < i ? 0 : 1;
        const int p_end   = start[1] < i ? 2 : 1;
        apply_delta(ds[i], rel_boards() + i, acc_stack[i - 1], acc_stack[i], p_begin, p_end);
        // Two stores, not a loop over [p_begin, p_end), which clang turns into a call to memset.
        if (p_begin == 0) ds[i].current[0] = true;
        if (p_end == 2) ds[i].current[1] = true;
    }
    rel_finish(pos, ply, ds, relp);
}

void refresh(Position& pos) {
    if (!g_loaded || pos.king_sq(WHITE) == SQUARE_NONE) return;   // no net, or no position was set yet
    Accumulator& a = nnue_acc_stack()[pos.state_ply()];
    refresh_perspective(pos, a, 0);
    refresh_perspective(pos, a, 1);
    PlyDelta& d = nnue_deltas()[pos.state_ply()];
    d.null_move = false;
    d.rebuild = 0;
    d.block = uint8_t(phase_block(popcount(pos.pieces())));
    d.current[0] = d.current[1] = true;
    v5rel::Bd& b = rel_boards()[pos.state_ply()];
    rel_snapshot(pos, b);
    OwnRows& own = own_stack()[pos.state_ply()];
    own_rows(b, own);
    for (int p = 0; p < 2; ++p) rel_rebuild(b, p, rel_lane_stack()[pos.state_ply()].v[p], own);
    d.relc[0] = d.relc[1] = d.own = true;
    d.relflip[0] = d.relflip[1] = false;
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
    v5rel::Bd* const boards = rel_boards();
    boards[pos.state_ply()] = boards[pos.state_ply() - 1];
    d.relc[0] = d.relc[1] = d.own = false;
    d.relflip[0] = d.relflip[1] = false;
}

void update(Position& pos, Move m, Piece moved, PieceType captured) {
    if (!g_loaded) return;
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
    const PieceType taken = m.is_en_passant() ? PAWN : captured;
    if (g_blocks > 1 && taken != PT_NONE && phase_block(men + 1) != d.block)
        d.rebuild = 3;
    if (g_gone) {
        if (m.is_promotion()) d.rebuild = 3;   // it changes the numbers of two kinds of men
        if (taken != PT_NONE) d.left = uint8_t(popcount(pos.pieces(~us, taken)));
    }
    d.null_move = false;
    d.current[0] = d.current[1] = false;
    rel_snapshot(pos, rel_boards()[ply]);
    d.relc[0] = d.relc[1] = d.own = false;
    d.relflip[0] = d.relflip[1] = false;
    if (moved_pt == KING && ((int(m.from()) & 7) < 4) != ((int(m.to()) & 7) < 4)) d.relflip[us == WHITE ? 0 : 1] = true;
    if (d.rebuild) note_board(pos, nnue_king_boards()[ply]);
    // No prefetch of the delta's feature rows here: the catch-up loads them only when an evaluation needs them.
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
    make_current(pos);   // this ply's lanes first (lazy updates)
    if (SELFCHECK || g_rel_check) check_lanes(pos);
    const Accumulator& a = nnue_acc_stack()[pos.state_ply()];
    const int us = pos.side_to_move(), them = us ^ 1;
    const TailView& tail = g_tails[size_t(bucket_of(pos))].view;   // this position's dense tail
    alignas(64) Lane with_passed[2][NNUE_REL];   // relation_lanes()'s, written only where a position needs it
    const Lane* lanes[2];
    relation_lanes(pos, lanes, with_passed);
    const RelLanes rel = {lanes[us], lanes[them]};
    const float ov = NNUE_K(forward_int8_rel)(a.v[us], a.v[them], rel, tail);
    if (g_rel_check >= 3) rel_check_output(pos, a.v[us], a.v[them], rel, tail, ov);
    return static_cast<Value>(round_half_away(ov * OUT_SCALE));
}

// ---- debugging: the lanes UCI command ----

std::string lane_dump(const Position& pos) {
    if (!g_loaded) return "lanes: no network loaded\n";
    make_current(pos);
    const Accumulator& a = nnue_acc_stack()[pos.state_ply()];
    alignas(64) Lane buf[2][NNUE_REL];
    const Lane* rel[2];
    relation_lanes(pos, rel, buf);
    std::string out;
    for (int p = 0; p < 2; ++p) {
        out += "lanes " + std::to_string(p);
        for (int l = 0; l < NNUE_L1; ++l) out += " " + std::to_string(a.v[p][l] - g_windows.board);
        out += "\nrel " + std::to_string(p);
        for (int l = 0; l < NNUE_REL; ++l) out += " " + std::to_string(rel[p][l] - g_windows.rel);
        out += "\n";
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
    const auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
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
                        if ((std::bit_cast<uint64_t>(r) & 0x1FFFFFFFull) == 0x10000000ull) {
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
        arrange_tails();
        std::vector<CheckEval> evals;
        std::thread worker([&evals] { evals = check_games(); });
        worker.join();
        runs.push_back(std::move(evals));
    }
#if defined(LUMINEX_NNUE_DISPATCH)
    g_k = in_use;
#endif
    arrange_tails();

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
// The attack relations
// =====================================================================================================================

// The rules are those of the V5 design's reference script (v5-relations-ref.py, on python-chess), and the
// rows match the trainer's.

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
    u64 below[64];
    u64 e_pup[64], e_pdn[64], e_n[64], e_k[64], e_d[64], e_o[64];   // empty-board attack sets ("up" = toward rank 8)
    u64 patt[2][64];                                                // squares a pawn of colour c on s attacks

    // Where the rows stand in memory. The file counts a block's rows through its attackers' squares and their victims, so to
    // find one there takes an attack set and a running sum. In memory a row stands at 64 x its group + the attacker's square,
    // and the group is the block's first one + that of the step from the attacker to the victim. Two steps that one square can
    // take are never in one group, and a kind of piece still needs no more groups than it can have victims (a queen 27). Two
    // pieces of one kind may tell their attack either way round, so their rows stand at both places.
    struct Cls { uint16_t group, has; } cls[12][16][2] = {};        // [attacker piece][victim piece][perspective], has: 1 with rows, else 0
    uint8_t step_group[6][127] = {};                                // by the attacker's type and 63 + victim's square - attacker's
    int n_rel = 0;
    std::vector<int32_t> file_row;                                  // by place: the row in the file, or -1

    int place(Cls c, int kind, int x, int y) const { return 64 * (c.group + step_group[kind][63 + y - x]) + x; }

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
        if (ta == 0 && tv == 0) return 0;        // pawn on pawn: find_touching has rows for them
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
        if (k == 0) {               // pawn on pawn is no relation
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
int n_rows() { return g_t->n_rel; }
int n_places() { return int(g_t->file_row.size()); }
int file_row(int place) { return g_t->file_row[size_t(place)]; }

void find(const Bd& before, Move m, const bool need[2], RowLists& out) {
    for (RowLists::List* l : {&out.sub, &out.add}) l->n[0] = l->n[1] = 0;
    Finder{&before, *g_t, {orient_of(before, 0), orient_of(before, 1)}, {need[0], need[1]}, out.sub, out.add, {}, {}}.move(m);
}

int enumerate(const Bd& b, int persp, uint32_t* out) {
    const Tables& t = *g_t;
    const int ox = orient_of(b, persp);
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
