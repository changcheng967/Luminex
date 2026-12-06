#include "luminex.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace luminex {

// =====================================================================================================================
// Endgame tables
// =====================================================================================================================
// Ronald de Man's Syzygy tables (github.com/syzygy1/tb) hold every position of up to 7 men: its value under the
// 50-move rule (the .rtbw files) and the plies to its next capture or pawn move on the best line (the .rtbz files).
// This reader is ours, written for Luminex from the format, which we learned from python-chess's reader (Niklas
// Fiekas, chess/syzygy.py); our tests compare its every probe with that reader's. The index tables are built from
// their definitions here, not copied.

namespace tb {

namespace {

constexpr int MEN = 7;                      // the most men in a table
constexpr uint32_t WDL_MAGIC = 0x5d23e871;  // a file's first four bytes, little-endian
constexpr uint32_t DTZ_MAGIC = 0xa50c66d7;

uint32_t le16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
uint32_t le32(const uint8_t* p) { return le16(p) | le16(p + 2) << 16; }
uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint64_t be64(const uint8_t* p) { return uint64_t(be32(p)) << 32 | be32(p + 4); }

// --- a position's index ----------------------------------------------------------------------------------------------
// A table without pawns folds the board's 8 symmetries into the triangle a1-d1-d4: its first man stands in the
// triangle and, when that man stands on the a1-h8 diagonal, the first man of its leading group off the diagonal
// stands below it. The leading group (the two kings, or three men each alone of its kind) is one digit of the
// index; every other group of like men is a combination of the squares the men before it leave free. A table with
// pawns folds the board left to right only, and keeps a sub-table per file a-d of its leading pawn: of the leading
// side's pawns, the one nearest the a/h-file and then the 2nd rank.

uint64_t choose_[MEN][64];    // choose_[k][n] = C(n, k)
int8_t tri_[64];              // a square's class in the triangle: b1 c1 d1 c2 d2 d3 0-5, a1 b2 c3 d4 6-9
uint8_t lower_[64];           // below the diagonal 0-27 in square order, on it 28-35, above it its mirror's
int16_t kings_[10][64];       // the kings' digit: the first king's class, the second's square
uint8_t flap_[64];            // a pawn's file folded to a-d, times 6, plus its rank - 2: the leader's is the lowest
uint8_t twist_[64];           // the other leading pawns' order: files d/e, c/f, b/g, a/h, each from the 7th rank down
uint64_t lead_at_[MEN][24];   // the leader's digit with k more leading pawns: where its flap_ starts
uint64_t lead_n_[MEN][4];     // and the digit's values on each file

constexpr int CLASS_SQ[10] = {1, 2, 3, 10, 11, 19, 0, 9, 18, 27};

constexpr int sq_file(int s) { return s & 7; }
constexpr int sq_rank(int s) { return s >> 3; }
constexpr int diag_side(int s) { return sq_rank(s) - sq_file(s); }   // < 0 below the a1-h8 diagonal, > 0 above it
constexpr int diag_flip(int s) { return ((s >> 3) | (s << 3)) & 63; }

void init_index() {
    for (int n = 0; n < 64; ++n)
        for (int k = 0; k < MEN; ++k)
            choose_[k][n] = k == 0 ? 1 : n == 0 ? 0 : choose_[k - 1][n - 1] + choose_[k][n - 1];
    for (int s = 0; s < 64; ++s) {
        int f = sq_file(s), r = sq_rank(s);
        if (f > 3) f = 7 - f;
        if (r > 3) r = 7 - r;
        if (r > f) std::swap(r, f);
        for (int c = 0; c < 10; ++c)
            if (CLASS_SQ[c] == r * 8 + f) tri_[s] = int8_t(c);
    }
    int below = 0;
    for (int s = 0; s < 64; ++s)
        if (diag_side(s) < 0) lower_[s] = uint8_t(below++);
    for (int s = 0; s < 64; ++s) {
        if (diag_side(s) == 0) lower_[s] = uint8_t(28 + sq_file(s));
        if (diag_side(s) > 0) lower_[s] = lower_[diag_flip(s)];
    }
    // The kings never touch. A first king on the diagonal has the second below it, or on it after all the others.
    const auto touch = [](int a, int b) {
        return std::abs(sq_file(a) - sq_file(b)) <= 1 && std::abs(sq_rank(a) - sq_rank(b)) <= 1;
    };
    int16_t kk = 0;
    for (int c = 0; c < 10; ++c)
        for (int s = 0; s < 64; ++s)
            kings_[c][s] = touch(CLASS_SQ[c], s) || (c >= 6 && diag_side(s) >= 0) ? int16_t(-1) : kk++;
    for (int c = 6; c < 10; ++c)
        for (int s = 0; s < 64; s += 9)
            if (!touch(CLASS_SQ[c], s)) kings_[c][s] = kk++;
    for (int s = 0; s < 64; ++s) {
        const int r = sq_rank(s), f = std::min(sq_file(s), 7 - sq_file(s));
        const bool pawn_rank = r >= 1 && r <= 6;
        flap_[s] = pawn_rank ? uint8_t(f * 6 + r - 1) : 0;
        twist_[s] = pawn_rank ? uint8_t((3 - f) * 12 + (6 - r) * 2 + (sq_file(s) < 4)) : 0;
    }
    for (int k = 0; k < MEN; ++k)
        for (int f = 0; f < 4; ++f) {
            uint64_t n = 0;
            for (int j = 0; j < 6; ++j) {
                lead_at_[k][f * 6 + j] = n;
                n += choose_[k][twist_[(j + 1) * 8 + f]];
            }
            lead_n_[k][f] = n;
        }
}

// How a table orders the men of one side to move (and one file of its leading pawn)
struct Layout {
    uint8_t man[MEN] = {};       // the format's codes: 1-6 pawn to king, plus 8 for black
    uint8_t group[MEN] = {};     // at a group's first man: its size
    uint64_t weight[MEN] = {};   // at a group's first man: its digit's weight in the index
    uint64_t size = 0;           // the positions
};

// Sets the groups and weights: the digits run in the men's order, the leading group's at place 'order' and the
// other side's pawns' at 'order2', the first digit the lowest. False for a header that makes no sense.
bool weigh(Layout& L, int men, bool pawns, int lead, int other, int order, int order2, int file) {
    L.group[0] = uint8_t(lead);
    int i = lead;
    if (other) {
        L.group[i] = uint8_t(other);
        i += other;
    }
    while (i < men) {
        int j = i;
        while (j < men && L.man[j] == L.man[i]) ++j;
        L.group[i] = uint8_t(j - i);
        i = j;
    }
    i = lead + (other && order2 < 15 ? other : 0);
    int free = 64 - i;
    uint64_t w = 1;
    for (int k = 0; i < men || k == order || (other && k == order2); ++k) {
        if (k > 15) return false;
        if (k == order) {
            L.weight[0] = w;
            w *= pawns ? lead_n_[lead - 1][file] : lead == 3 ? 31332 : 462;
        } else if (other && k == order2) {
            L.weight[lead] = w;
            w *= choose_[other][48 - lead];
        } else {
            if (i >= men) return false;
            L.weight[i] = w;
            w *= choose_[L.group[i]][free];
            free -= L.group[i];
            i += L.group[i];
        }
    }
    L.size = w;
    return true;
}

// A group of like men as a combination of the squares the men before it leave free (off: 8 for pawns, which
// stand on ranks 2-7); sorts the group's squares
uint64_t combination(int* sq, int from, int count, int off) {
    for (int a = from + 1; a < from + count; ++a)
        for (int b = a; b > from && sq[b - 1] > sq[b]; --b) std::swap(sq[b - 1], sq[b]);
    uint64_t c = 0;
    for (int m = 0; m < count; ++m) {
        const int s = sq[from + m];
        int earlier = 0;
        for (int l = 0; l < from; ++l) earlier += sq[l] < s;
        c += choose_[m + 1][s - earlier - off];
    }
    return c;
}

// The index of a position in a table without pawns. sq: the men's squares in the layout's order (the symmetry is
// applied to them); lead: the leading group's men, 3 or 2.
uint64_t index_pieces(const Layout& L, int men, int lead, int* sq) {
    if (sq[0] & 4)
        for (int i = 0; i < men; ++i) sq[i] ^= 7;
    if (sq[0] & 32)
        for (int i = 0; i < men; ++i) sq[i] ^= 56;
    for (int i = 0; i < lead; ++i)
        if (diag_side(sq[i])) {
            if (diag_side(sq[i]) > 0)
                for (int j = 0; j < men; ++j) sq[j] = diag_flip(sq[j]);
            break;
        }
    uint64_t idx;
    if (lead == 2)
        idx = uint64_t(kings_[tri_[sq[0]]][sq[1]]);
    else {
        const int a = sq[1] > sq[0], b = (sq[2] > sq[0]) + (sq[2] > sq[1]);
        if (diag_side(sq[0]))
            idx = uint64_t(tri_[sq[0]] * 63 * 62 + (sq[1] - a) * 62 + (sq[2] - b));
        else if (diag_side(sq[1]))
            idx = uint64_t(6 * 63 * 62 + sq_file(sq[0]) * 28 * 62 + lower_[sq[1]] * 62 + (sq[2] - b));
        else if (diag_side(sq[2]))
            idx = uint64_t(6 * 63 * 62 + 4 * 28 * 62 + sq_file(sq[0]) * 7 * 28 + (sq_file(sq[1]) - a) * 28
                           + lower_[sq[2]]);
        else
            idx = uint64_t(6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + sq_file(sq[0]) * 7 * 6 + (sq_file(sq[1]) - a) * 6
                           + (sq_file(sq[2]) - b));
    }
    idx *= L.weight[0];
    for (int i = lead; i < men; i += L.group[i]) idx += combination(sq, i, L.group[i], 0) * L.weight[i];
    return idx;
}

// The index of a position in a table with pawns: sq starts with the leading pawns, the leader first, then the
// other side's pawns
uint64_t index_pawns(const Layout& L, int men, int lead, int other, int* sq) {
    if (sq[0] & 4)
        for (int i = 0; i < men; ++i) sq[i] ^= 7;
    for (int i = 1; i < lead; ++i)
        for (int j = i + 1; j < lead; ++j)
            if (twist_[sq[i]] < twist_[sq[j]]) std::swap(sq[i], sq[j]);
    uint64_t idx = lead_at_[lead - 1][flap_[sq[0]]];
    for (int i = 1; i < lead; ++i) idx += choose_[lead - i][twist_[sq[i]]];
    idx *= L.weight[0];
    int i = lead;
    if (other) {
        idx += combination(sq, i, other, 8) * L.weight[i];
        i += other;
    }
    for (; i < men; i += L.group[i]) idx += combination(sq, i, L.group[i], 0) * L.weight[i];
    return idx;
}

// --- the values --------------------------------------------------------------------------------------------------------
// A table's values are the leaves of a grammar of pairs of symbols; the symbols are Huffman-coded (canonically,
// longer codes numerically lower) in blocks of 2^block_bits bytes, and an index every 2^index_bits values says
// where in which block the middle one starts.

struct Coder {
    const uint8_t* index = nullptr;   // per index entry: the block (le32) and the place in it (le16)
    const uint8_t* sizes = nullptr;   // per block: its values - 1 (le16)
    const uint8_t* blocks = nullptr;
    const uint8_t* pairs = nullptr;   // per symbol, 3 bytes: two 12-bit halves; the second 0xfff: a value
    const uint8_t* first = nullptr;   // per code length from min_len: its first symbol (le16)
    std::vector<uint64_t> base;       // per code length from min_len: its lowest code, left-aligned in 64 bits
    std::vector<uint16_t> span;       // per symbol: the values it stands for - 1
    uint64_t index_n = 0;             // index entries
    uint64_t sizes_n = 0;             // sizes: the data's blocks, then padding the index may point into
    uint64_t data_n = 0;              // blocks of data, 2^block_bits bytes each
    int block_bits = 0, index_bits = 0, min_len = 0;
    int constant = -1;                // >= 0: every position's value (the table stores no blocks)
    uint8_t flags = 0;
};

// Reads the coder's header at p for a table of 'positions' positions: returns the byte after it, null if broken
const uint8_t* setup(Coder& c, const uint8_t* p, const uint8_t* end, uint64_t positions, bool wdl) {
    if (end - p < 2) return nullptr;
    c.flags = p[0];
    if (p[0] & 0x80) {
        c.constant = wdl ? p[1] : 0;
        return p + 2;
    }
    if (end - p < 12) return nullptr;
    c.block_bits = p[1];
    c.index_bits = p[2];
    c.data_n = le32(p + 4);
    c.sizes_n = c.data_n + p[3];
    const int max_len = p[8];
    c.min_len = p[9];
    const int lengths = max_len - c.min_len + 1;
    // The decoder refills its 64-bit window 32 bits at a time and so keeps at least 33 bits ahead: a code of up to
    // 32 bits always lies inside it. A longer one could need bits the window does not hold yet.
    if (c.min_len < 1 || lengths < 1 || max_len > 32 || c.index_bits < 1 || c.index_bits > 40 || c.block_bits > 30
        || end - p < 12 + 2 * lengths)
        return nullptr;
    c.first = p + 10;
    const int symbols = int(le16(p + 10 + 2 * lengths));
    c.pairs = p + 12 + 2 * lengths;
    const uint64_t pair_bytes = 3 * uint64_t(symbols) + (symbols & 1);
    if (uint64_t(end - c.pairs) < pair_bytes) return nullptr;
    const uint8_t* next = c.pairs + pair_bytes;
    c.index_n = (positions + (uint64_t(1) << c.index_bits) - 1) >> c.index_bits;
    // Each symbol's span from its halves' (depth first: a symbol's halves can come after it)
    c.span.assign(size_t(symbols), 0);
    std::vector<uint8_t> state(size_t(symbols), 0);   // 0 new, 1 waiting for its halves, 2 done
    std::vector<int> stack;
    for (int root = 0; root < symbols; ++root) {
        if (state[root] == 2) continue;
        stack.assign(1, root);
        while (!stack.empty()) {
            const int s = stack.back();
            if (state[s] == 2) {
                stack.pop_back();
                continue;
            }
            const uint8_t* w = c.pairs + 3 * s;
            const int left = w[0] | (w[1] & 15) << 8, right = w[1] >> 4 | w[2] << 4;
            if (right == 0xfff) {
                state[s] = 2;
                stack.pop_back();
                continue;
            }
            if (left >= symbols || right >= symbols) return nullptr;
            if (state[left] == 2 && state[right] == 2) {
                c.span[s] = uint16_t(std::min(c.span[left] + c.span[right] + 1, 0xffff));
                state[s] = 2;
                stack.pop_back();
                continue;
            }
            if (state[left] == 1 || state[right] == 1) return nullptr;   // a cycle
            state[s] = 1;
            if (state[left] == 0) stack.push_back(left);
            if (state[right] == 0 && right != left) stack.push_back(right);
        }
    }
    c.base.assign(size_t(lengths), 0);
    for (int i = lengths - 2; i >= 0; --i)
        c.base[i] = (c.base[i + 1] + le16(c.first + 2 * i) - le16(c.first + 2 * i + 2)) / 2;
    for (int i = 0; i < lengths; ++i) c.base[i] <<= 64 - (c.min_len + i);
    return next;
}

// The value at index idx; -1 when the table's data is broken: a block number outside the sizes or the data, a
// block whose codes run out before the value, or a code that is no symbol. Every byte read is inside the file.
int decode(const Coder& c, uint64_t idx, bool wdl) {
    if (c.constant >= 0) return c.constant;
    const uint8_t* entry = c.index + 6 * (idx >> c.index_bits);
    int64_t lit = int64_t(idx & ((uint64_t(1) << c.index_bits) - 1)) - (int64_t(1) << (c.index_bits - 1))
                + int64_t(le16(entry + 4));
    uint64_t block = le32(entry);
    if (block >= c.sizes_n) return -1;
    while (lit < 0) {
        if (block == 0) return -1;
        lit += int64_t(le16(c.sizes + 2 * --block)) + 1;
    }
    while (lit > int64_t(le16(c.sizes + 2 * block))) {
        lit -= int64_t(le16(c.sizes + 2 * block)) + 1;
        if (++block >= c.sizes_n) return -1;
    }
    if (block >= c.data_n) return -1;
    const uint8_t* p = c.blocks + (block << c.block_bits);
    // A block's codes lie inside it, and the window reads at most 8 bytes past the bits it has used: a refill
    // from further on means the block holds fewer values than its size says. (open_wdl and open_dtz keep 8 bytes
    // of the file after the last block.)
    const uint8_t* const last_refill = p + (uint64_t(1) << c.block_bits) + 4;
    uint64_t code = be64(p);
    p += 8;
    int used = 0;   // code's empty low bits
    int sym;
    for (;;) {
        int i = 0;
        while (code < c.base[i]) ++i;   // ends at the last length, whose base is 0
        const int len = c.min_len + i;
        const uint64_t s = le16(c.first + 2 * i) + ((code - c.base[i]) >> (64 - len));
        if (s >= c.span.size()) return -1;
        sym = int(s);
        if (lit <= c.span[sym]) break;
        lit -= int64_t(c.span[sym]) + 1;
        code <<= len;
        used += len;
        if (used >= 32) {
            if (p > last_refill) return -1;
            used -= 32;
            code |= uint64_t(be32(p)) << used;
            p += 4;
        }
    }
    while (c.span[sym]) {
        const uint8_t* w = c.pairs + 3 * sym;
        const int left = w[0] | (w[1] & 15) << 8;
        if (lit <= c.span[left])
            sym = left;
        else {
            lit -= int64_t(c.span[left]) + 1;
            sym = w[1] >> 4 | w[2] << 4;
        }
    }
    const uint8_t* w = c.pairs + 3 * sym;
    return wdl ? w[0] : w[0] | (w[1] & 15) << 8;
}

// --- the files -----------------------------------------------------------------------------------------------------------

// A file mapped read-only
struct Mapped {
    const uint8_t* data = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE mapping = nullptr;
#endif

    bool open(const std::string& path) {
#ifdef _WIN32
        HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER bytes;
        const bool sized = GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0;
        HANDLE m = sized ? CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        CloseHandle(file);
        if (!m) return false;
        void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(m);
            return false;
        }
        mapping = m;
        data = static_cast<const uint8_t*>(view);
        size = uint64_t(bytes.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat info;
        if (fstat(fd, &info) != 0 || info.st_size <= 0) {
            ::close(fd);
            return false;
        }
        void* view = mmap(nullptr, size_t(info.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) return false;
#ifdef MADV_RANDOM
        madvise(view, size_t(info.st_size), MADV_RANDOM);
#endif
        data = static_cast<const uint8_t*>(view);
        size = uint64_t(info.st_size);
#endif
        return true;
    }

    void close() {
        if (!data) return;
#ifdef _WIN32
        UnmapViewOfFile(data);
        CloseHandle(mapping);
        mapping = nullptr;
#else
        munmap(const_cast<uint8_t*>(data), size_t(size));
#endif
        data = nullptr;
        size = 0;
    }
};

// One material's tables
struct Table {
    std::string wdl_path, dtz_path;      // empty: no such file
    int men = 0, lead = 0, other = 0;    // lead: the leading group's men; other: the other side's pawns
    bool pawns = false, symmetric = false;
    uint32_t key = 0;                    // the material, the file name's first side as white
    uint32_t wdl_key = 0, dtz_key = 0;   // the material with each file's first colour as white
    std::mutex lock;
    std::atomic<int> wdl_state{0}, dtz_state{0};   // 0 not opened, 1 ready, -1 missing or broken
    Mapped wdl, dtz;
    int wdl_sides = 0;
    Layout wdl_layout[4][2], dtz_layout[4];
    Coder wdl_coder[4][2], dtz_coder[4];
    const uint8_t* dtz_maps = nullptr;   // the DTZ file's value maps
    uint32_t dtz_map_at[4][4] = {};      // per file and WDL value: where its map starts
};

// The material in 3 bits per colour and piece type, pawn to queen, white's in the low 15
uint32_t material(const Position& pos) {
    uint32_t key = 0;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 5; ++t)
            key |= uint32_t(popcount(pos.pieces(Color(c), PieceType(t)))) << (3 * (5 * c + t));
    return key;
}

uint32_t swap_colours(uint32_t key) { return key >> 15 | (key & 0x7fff) << 15; }

// A layout's material, its first colour as white; -1 unless it has one king of each colour
int64_t layout_material(const Layout& L, int men) {
    uint32_t key = 0;
    int kings = 0;
    for (int i = 0; i < men; ++i) {
        const int type = L.man[i] & 7, colour = L.man[i] >> 3;
        if (type < 1 || type > 6 || colour > 1) return -1;
        if (type == 6)
            kings += colour ? 16 : 1;
        else
            key += uint32_t(1) << (3 * (5 * colour + type - 1));
    }
    return kings == 17 ? int64_t(key) : -1;
}

// Whether a layout's men are the table's (in either colour order) with the leading group the format's, and like men
// next to each other: weigh() makes each run of like men a group, and read_table() fills a run with every man of
// its kind, so a kind in two runs would have its men counted twice.
bool valid(const Table& t, const Layout& L, uint32_t key) {
    if (layout_material(L, t.men) != int64_t(key) || (key != t.key && key != swap_colours(t.key))) return false;
    for (int i = 1; i < t.men; ++i)
        if (L.man[i] != L.man[i - 1])
            for (int j = 0; j < i - 1; ++j)
                if (L.man[j] == L.man[i]) return false;
    if (t.pawns) {
        for (int i = 0; i < t.lead + t.other; ++i)
            if ((L.man[i] & 7) != 1 || L.man[i] != L.man[i < t.lead ? 0 : t.lead]) return false;
        return !t.other || L.man[t.lead] != L.man[0];
    }
    if (t.lead == 2) return (L.man[0] == 6 && L.man[1] == 14) || (L.man[0] == 14 && L.man[1] == 6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < t.men; ++j)
            if (j != i && L.man[j] == L.man[i]) return false;
    return true;
}

int nibble(uint8_t b, int side) { return side ? b >> 4 : b & 15; }

// Reads the men's orders for every file (one with no pawns) and side into at(file, side); returns the byte after
template <class At>
const uint8_t* read_layouts(const Table& t, const uint8_t* p, const uint8_t* end, int sides, At at) {
    const int files = t.pawns ? 4 : 1;
    const int head = t.other ? 2 : 1;
    for (int f = 0; f < files; ++f) {
        if (end - p < head + t.men) return nullptr;
        for (int s = 0; s < sides; ++s) {
            Layout& L = at(f, s);
            for (int i = 0; i < t.men; ++i) L.man[i] = uint8_t(nibble(p[head + i], s));
            if (!weigh(L, t.men, t.pawns, t.lead, t.other, nibble(p[0], s), t.other ? nibble(p[1], s) : 15, f))
                return nullptr;
        }
        p += head + t.men;
    }
    return p;
}

// Moves p past a section of n bytes: false, with p unchanged, when fewer than n remain before end. Sizes come from
// the file, so they are checked before p moves (p <= end throughout).
bool skip(const uint8_t*& p, const uint8_t* end, uint64_t n) {
    if (uint64_t(end - p) < n) return false;
    p += n;
    return true;
}

// Moves p up to the next multiple of `to` bytes from the file's start d, as skip does
bool align(const uint8_t* d, const uint8_t*& p, const uint8_t* end, int to) {
    const uint64_t at = uint64_t(p - d);
    return skip(p, end, ((at + uint64_t(to) - 1) & ~uint64_t(to - 1)) - at);
}

// The decoder reads up to 8 bytes past a block (decode): the file must hold them after the last one. A
// well-formed file ends with 16 more bytes, a checksum.
constexpr int READ_AHEAD = 8;

bool open_wdl(Table& t) {
    if (t.wdl_path.empty() || !t.wdl.open(t.wdl_path)) return false;
    const uint8_t* const d = t.wdl.data;
    const uint8_t* const end = d + t.wdl.size;
    if (t.wdl.size % 64 != 16 || le32(d) != WDL_MAGIC || bool(d[4] & 2) != t.pawns) return false;
    t.wdl_sides = d[4] & 1 ? 2 : 1;
    const uint8_t* p = read_layouts(t, d + 5, end, 2, [&](int f, int s) -> Layout& { return t.wdl_layout[f][s]; });
    if (!p || layout_material(t.wdl_layout[0][0], t.men) < 0) return false;
    t.wdl_key = uint32_t(layout_material(t.wdl_layout[0][0], t.men));
    const int files = t.pawns ? 4 : 1;
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < 2; ++s)
            if (!valid(t, t.wdl_layout[f][s], t.wdl_key)) return false;
    if (!align(d, p, end, 2)) return false;
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s)
            if (!(p = setup(t.wdl_coder[f][s], p, end, t.wdl_layout[f][s].size, true))) return false;
    // Each section's size comes from the header: it must fit in the file before the next starts
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            t.wdl_coder[f][s].index = p;
            if (!skip(p, end, 6 * t.wdl_coder[f][s].index_n)) return false;
        }
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            t.wdl_coder[f][s].sizes = p;
            if (!skip(p, end, 2 * t.wdl_coder[f][s].sizes_n)) return false;
        }
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            if (!align(d, p, end, 64)) return false;
            t.wdl_coder[f][s].blocks = p;
            if (!skip(p, end, t.wdl_coder[f][s].data_n << t.wdl_coder[f][s].block_bits)) return false;
        }
    return end - p >= READ_AHEAD;
}

bool open_dtz(Table& t) {
    if (t.dtz_path.empty() || !t.dtz.open(t.dtz_path)) return false;
    const uint8_t* const d = t.dtz.data;
    const uint8_t* const end = d + t.dtz.size;
    if (t.dtz.size % 64 != 16 || le32(d) != DTZ_MAGIC || bool(d[4] & 2) != t.pawns) return false;
    const uint8_t* p = read_layouts(t, d + 5, end, 1, [&](int f, int) -> Layout& { return t.dtz_layout[f]; });
    if (!p || layout_material(t.dtz_layout[0], t.men) < 0) return false;
    t.dtz_key = uint32_t(layout_material(t.dtz_layout[0], t.men));
    const int files = t.pawns ? 4 : 1;
    for (int f = 0; f < files; ++f)
        if (!valid(t, t.dtz_layout[f], t.dtz_key)) return false;
    if (!align(d, p, end, 2)) return false;
    for (int f = 0; f < files; ++f)
        if (!(p = setup(t.dtz_coder[f], p, end, t.dtz_layout[f].size, false))) return false;
    // The maps from a stored value to plies, per WDL value: win, loss, cursed win, blessed loss. Each is its length,
    // then its entries, of one byte or (flag 16) two.
    t.dtz_maps = p;
    for (int f = 0; f < files; ++f) {
        const int flags = t.dtz_coder[f].flags;
        if (!(flags & 2)) continue;
        const int wide = flags & 16 ? 2 : 1;
        if (wide == 2 && !align(d, p, end, 2)) return false;
        for (int i = 0; i < 4; ++i) {
            if (end - p < wide) return false;
            const uint64_t n = wide == 2 ? le16(p) : p[0];
            t.dtz_map_at[f][i] = uint32_t((p + wide - t.dtz_maps) / wide);
            if (!skip(p, end, wide * (1 + n))) return false;
        }
    }
    if (!align(d, p, end, 2)) return false;
    // Each section's size comes from the header: it must fit in the file before the next starts
    for (int f = 0; f < files; ++f) {
        t.dtz_coder[f].index = p;
        if (!skip(p, end, 6 * t.dtz_coder[f].index_n)) return false;
    }
    for (int f = 0; f < files; ++f) {
        t.dtz_coder[f].sizes = p;
        if (!skip(p, end, 2 * t.dtz_coder[f].sizes_n)) return false;
    }
    for (int f = 0; f < files; ++f) {
        if (!align(d, p, end, 64)) return false;
        t.dtz_coder[f].blocks = p;
        if (!skip(p, end, t.dtz_coder[f].data_n << t.dtz_coder[f].block_bits)) return false;
    }
    return end - p >= READ_AHEAD;
}

// Opens a table's file on its first probe
bool ready(Table& t, bool dtz) {
    std::atomic<int>& state = dtz ? t.dtz_state : t.wdl_state;
    if (const int s = state.load(std::memory_order_acquire)) return s > 0;
    std::lock_guard<std::mutex> hold(t.lock);
    int s = state.load(std::memory_order_relaxed);
    if (!s) {
        s = (dtz ? open_dtz(t) : open_wdl(t)) ? 1 : -1;
        if (s < 0) (dtz ? t.dtz : t.wdl).close();
        state.store(s, std::memory_order_release);
    }
    return s > 0;
}

std::vector<std::unique_ptr<Table>> tables_;
struct Slot {
    uint32_t key = 0;
    Table* table = nullptr;
};
constexpr uint32_t SLOTS = 1 << 13;
Slot slots_[SLOTS];
int max_men_ = 0;

uint32_t slot_of(uint32_t key) { return (key * 0x9e3779b1u) >> 19; }

Table* find(uint32_t key) {
    for (uint32_t h = slot_of(key); slots_[h].table; h = (h + 1) & (SLOTS - 1))
        if (slots_[h].key == key) return slots_[h].table;
    return nullptr;
}

void insert(uint32_t key, Table* t) {
    uint32_t h = slot_of(key);
    while (slots_[h].table && slots_[h].key != key) h = (h + 1) & (SLOTS - 1);
    slots_[h] = Slot{key, t};
}

// A file name's material ("KRPvKR": white first) and men; false for any other name
bool parse_stem(const std::string& stem, uint32_t& key, int& men) {
    static constexpr char LETTERS[] = "PNBRQK";
    const size_t v = stem.find('v');
    if (v == std::string::npos || stem.empty() || stem[0] != 'K' || v + 1 >= stem.size() || stem[v + 1] != 'K')
        return false;
    key = 0;
    men = 0;
    for (size_t i = 0; i < stem.size(); ++i) {
        if (i == v) continue;
        const char* at = stem[i] ? std::strchr(LETTERS, stem[i]) : nullptr;
        if (!at) return false;
        const int type = int(at - LETTERS);
        if (type == 5 && i != 0 && i != v + 1) return false;
        if (type < 5) key += uint32_t(1) << (3 * (5 * (i > v) + type));
        ++men;
    }
    return men >= 3 && men <= MEN;
}

// --- probing -------------------------------------------------------------------------------------------------------------

enum class Found : uint8_t { Value, OtherSide, Missing };

// The value pos's table stores for it: its WDL (dtz false), or its DTZ in plies with wdl, pos's WDL, choosing the
// map. A position whose best move is a capture may store anything: the callers settle the captures first.
Found read_table(const Position& pos, bool dtz, int wdl, int& out) {
    const uint32_t mat = material(pos);
    Table* t = find(mat);
    if (!t || !ready(*t, dtz)) return Found::Missing;
    const bool black = pos.side_to_move() == BLACK;
    // The table's first colour is white with the colours as they stand, or swapped (the board flipped with them)
    const bool flip = t->symmetric ? black : mat != (dtz ? t->dtz_key : t->wdl_key);
    const int side = flip != black;
    const int sflip = flip && t->pawns ? 56 : 0;
    int sq[MEN];
    int i = 0, file = 0;
    if (t->pawns) {
        const int lead_man = (dtz ? t->dtz_layout[0] : t->wdl_layout[0][0]).man[0];
        for (Bitboard b = pos.pieces(Color((lead_man >> 3) ^ flip), PAWN); b;) sq[i++] = pop_lsb(b) ^ sflip;
        for (int j = 1; j < t->lead; ++j)
            if (flap_[sq[j]] < flap_[sq[0]]) std::swap(sq[0], sq[j]);
        file = std::min(sq_file(sq[0]), 7 - sq_file(sq[0]));
    }
    const Coder* c;
    const Layout* L;
    if (dtz) {
        c = &t->dtz_coder[file];
        if ((t->pawns || !t->symmetric) && (c->flags & 1) != side) return Found::OtherSide;
        L = &t->dtz_layout[file];
    } else {
        if (side >= t->wdl_sides) return Found::Missing;
        c = &t->wdl_coder[file][side];
        L = &t->wdl_layout[file][side];
    }
    while (i < t->men) {
        const int man = L->man[i];
        for (Bitboard b = pos.pieces(Color((man >> 3) ^ flip), PieceType((man & 7) - 1)); b;)
            sq[i++] = pop_lsb(b) ^ sflip;
    }
    int v = decode(*c, t->pawns ? index_pawns(*L, t->men, t->lead, t->other, sq)
                                : index_pieces(*L, t->men, t->lead, sq), !dtz);
    if (v < 0) return Found::Missing;   // the table's data is broken
    if (!dtz) {
        out = v - 2;
        return Found::Value;
    }
    if (c->flags & 2) {
        // The stored value indexes the map of the WDL value the captures settled, which need not be the one it was
        // stored for, so it can index past that map's end; the reference readers then read on, and our probes
        // match theirs. The bound is the file's end: past it the table is broken.
        const uint64_t at = t->dtz_map_at[file][wdl == 2 ? 0 : wdl == -2 ? 1 : wdl == 1 ? 2 : 3] + uint64_t(v);
        const uint64_t wide = c->flags & 16 ? 2 : 1;
        if (wide * (at + 1) > uint64_t(t->dtz.data + t->dtz.size - t->dtz_maps)) return Found::Missing;
        v = wide == 2 ? int(le16(t->dtz_maps + 2 * at)) : int(t->dtz_maps[at]);
    }
    if (!(c->flags & (wdl == 2 ? 4 : wdl == -2 ? 8 : 0)) || (wdl & 1)) v *= 2;
    out = v;
    return Found::Value;
}

// The WDL value with the captures settled: the tables leave a position whose best move is a capture any value, so
// alpha-beta over the captures (en passant aside: the tables know none) decides. capture_wins: set when the best
// move is a winning capture, which makes the DTZ one ply.
int settle(Position& pos, int alpha, int beta, bool& ok, bool* capture_wins) {
    if (popcount(pos.pieces()) == 2) return 0;
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!m.is_capture() || m.is_en_passant() || !pos.do_move(m)) continue;
        const int v = -settle(pos, -beta, -alpha, ok, nullptr);
        pos.undo_move(m);
        if (!ok) return 0;
        if (v > alpha) {
            if (v >= beta) {
                if (capture_wins) *capture_wins = true;
                return v;
            }
            alpha = v;
        }
    }
    int v = 0;
    if (read_table(pos, false, 0, v) != Found::Value) {
        ok = false;
        return 0;
    }
    if (alpha >= v) {
        if (capture_wins) *capture_wins = alpha > 0;
        return alpha;
    }
    return v;
}

// The best en passant capture's settled value (-3: none), and whether every legal move is one
int en_passant(Position& pos, bool& ok, bool& only) {
    int best = -3;
    only = true;
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!m.is_en_passant()) {
            only = false;
            continue;
        }
        if (!pos.do_move(m)) continue;
        const int v = -settle(pos, -2, 2, ok, nullptr);
        pos.undo_move(m);
        if (!ok) return -3;
        best = std::max(best, v);
    }
    return best;
}

int wdl_full(Position& pos, bool& ok) {
    int v = settle(pos, -2, 2, ok, nullptr);
    if (!ok || pos.ep_square() == SQUARE_NONE) return v;
    bool only = false;
    const int ep = en_passant(pos, ok, only);
    if (!ok) return 0;
    if (ep > -3 && (ep >= v || (v == 0 && only))) v = ep;
    return v;
}

int dtz_before_zeroing(int wdl) { return wdl == 2 ? 1 : wdl == 1 ? 101 : wdl == -1 ? -101 : wdl == -2 ? -1 : 0; }

bool mated(const Position& pos) {
    ScoredMove list[Position::MAX_MOVES];
    return pos.is_check() && generate<MOVES_LEGAL>(pos, list) == list;
}

int dtz_full(Position& pos, bool& ok);

int dtz_no_ep(Position& pos, bool& ok) {
    bool capture_wins = false;
    const int wdl = settle(pos, -2, 2, ok, &capture_wins);
    if (!ok || wdl == 0) return 0;
    if (capture_wins) return dtz_before_zeroing(wdl);
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    if (wdl > 0)   // a pawn move that keeps the win zeroes at once
        for (const ScoredMove* it = list; it != end; ++it) {
            const Move m = it->move;
            if (pos.piece_type_on(m.from()) != PAWN || m.is_capture() || !pos.do_move(m)) continue;
            const int v = -wdl_full(pos, ok);
            pos.undo_move(m);
            if (!ok) return 0;
            if (v == wdl) return wdl == 2 ? 1 : 101;
        }
    int dtz = 0;
    const Found found = read_table(pos, true, wdl, dtz);
    if (found == Found::Value) return dtz_before_zeroing(wdl) + (wdl > 0 ? dtz : -dtz);
    if (found == Found::Missing) {
        ok = false;
        return 0;
    }
    // The table holds the other side to move: one ply
    if (wdl > 0) {
        int best = 0xffff;
        for (const ScoredMove* it = list; it != end; ++it) {
            const Move m = it->move;
            if (pos.piece_type_on(m.from()) == PAWN || m.is_capture() || !pos.do_move(m)) continue;
            const int v = -dtz_full(pos, ok);
            const bool mate = v == 1 && mated(pos);
            pos.undo_move(m);
            if (!ok) return 0;
            if (mate)
                best = 1;
            else if (v > 0 && v + 1 < best)
                best = v + 1;
        }
        return best;
    }
    int best = -1;
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!pos.do_move(m)) continue;
        int v;
        if (pos.halfmove_clock() == 0)
            v = wdl == -2 ? -1 : settle(pos, 1, 2, ok, nullptr) == 2 ? 0 : -101;
        else
            v = -dtz_full(pos, ok) - 1;
        pos.undo_move(m);
        if (!ok) return 0;
        best = std::min(best, v);
    }
    return best;
}

int dtz_full(Position& pos, bool& ok) {
    int v = dtz_no_ep(pos, ok);
    if (!ok || pos.ep_square() == SQUARE_NONE) return v;
    bool only = false;
    const int ep = en_passant(pos, ok, only);
    if (!ok) return 0;
    if (ep == -3) return v;
    const int e = dtz_before_zeroing(ep);
    if (v < -100) {
        if (e >= 0) v = e;
    } else if (v < 0) {
        if (e >= 0 || e < -100) v = e;
    } else if (v > 100) {
        if (e > 0) v = e;
    } else if (v > 0) {
        if (e == 1) v = e;
    } else if (e >= 0 || only)
        v = e;
    return v;
}

} // namespace

int init(const std::string& paths) {
    static std::once_flag built;
    std::call_once(built, init_index);
    for (const std::unique_ptr<Table>& t : tables_) {
        t->wdl.close();
        t->dtz.close();
    }
    tables_.clear();
    std::fill(std::begin(slots_), std::end(slots_), Slot{});
    max_men_ = 0;
    if (paths.empty() || paths == "<empty>") return 0;
#ifdef _WIN32
    constexpr char SEPARATOR = ';';
#else
    constexpr char SEPARATOR = ':';
#endif
    int found = 0;
    for (size_t at = 0; at <= paths.size();) {
        size_t end = paths.find(SEPARATOR, at);
        if (end == std::string::npos) end = paths.size();
        const std::string dir = paths.substr(at, end - at);
        at = end + 1;
        if (dir.empty()) continue;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec);
        for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            const std::filesystem::path& path = it->path();
            const std::string ext = path.extension().string();
            if (ext != ".rtbw" && ext != ".rtbz") continue;
            uint32_t key = 0;
            int men = 0;
            if (!parse_stem(path.stem().string(), key, men)) continue;
            Table* t = find(key);
            if (!t) {
                tables_.push_back(std::make_unique<Table>());
                t = tables_.back().get();
                t->key = key;
                t->men = men;
                t->symmetric = key == swap_colours(key);
                const int white_pawns = int(key & 7), black_pawns = int(key >> 15 & 7);
                t->pawns = white_pawns + black_pawns > 0;
                if (t->pawns) {
                    t->lead = !white_pawns ? black_pawns : !black_pawns ? white_pawns
                                                                        : std::min(white_pawns, black_pawns);
                    t->other = white_pawns + black_pawns - t->lead;
                } else {
                    int alone = 2;   // the kings
                    for (int s = 0; s < 10; ++s) alone += (key >> (3 * s) & 7) == 1;
                    t->lead = alone >= 3 ? 3 : 2;
                }
                insert(key, t);
                insert(swap_colours(key), t);
            }
            std::string& file = ext == ".rtbw" ? t->wdl_path : t->dtz_path;
            if (file.empty()) {
                file = path.string();
                ++found;
            }
        }
    }
    for (const std::unique_ptr<Table>& t : tables_)
        if (!t->wdl_path.empty()) max_men_ = std::max(max_men_, t->men);
    return found;
}

int max_men() { return max_men_; }

int probe_wdl(Position& pos, bool& ok) {
    ok = true;
    return wdl_full(pos, ok);
}

int probe_dtz(Position& pos, bool& ok) {
    ok = true;
    return dtz_full(pos, ok);
}

} // namespace tb

} // namespace luminex
