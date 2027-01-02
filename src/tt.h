#pragma once

#include "largepages.h"

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <bit>
#include <cstdint>

namespace luminex {

// A copy of what the table holds of a position
struct TTEntry {
    uint16_t move16;
    int16_t value16, eval16;   // in a game none lies beyond VALUE_INFINITE, 30,000
    uint16_t state;            // from the lowest bit: depth + 1 (7 bits, 0 in an empty place), bound (2), PV node (1), and
                               // the number of the last search that wrote this entry or found it (6)

    Move move() const { return Move(move16); }
    Value value() const { return value16; }
    Value eval() const { return eval16; }
    Depth depth() const { return (state & 127) - 1; }
    Bound bound() const { return Bound(state >> 7 & 3); }
    bool is_pv() const { return state >> 9 & 1; }
    unsigned search() const { return state >> 10; }
};

// A cache line holds six entries, each part of them side by side, so that one comparison asks all six at once. Of a key it
// has the first 16 bits, and the next 5 fill the rest of the line. The move is mixed with 16 more, so in an entry that
// belongs to another position it comes out as noise (see hash_value_stands). Entries this small are known from Stockfish
// (Ron Britvich, 2014), a key mixed into the data from lockless hashing (Robert Hyatt and Tim Mann, 2002)
struct TTCluster {
    uint16_t key16[6], state[6], move16[6];
    int16_t value16[6], eval16[6];
    uint32_t key5;
};

static_assert(sizeof(TTCluster) == 64, "TTCluster size must be 64 bytes");

// Transposition table
class TranspositionTable {
public:
    void resize(size_t mb);
    void clear();
    // Allocated on first use (isready or a search), not at startup, so a
    // GUI's Hash setting is the only allocation. Until then it is one cluster.
    void ensure_allocated() { if (table.size() == 1) resize(DEFAULT_MB); }
    static constexpr size_t DEFAULT_MB = 256;

    // A copy of the position's entry. It loses a ply of depth for every search since the last one that wrote or found it
    TTEntry probe(uint64_t key, bool& found);
    // The static eval in the position's entry, VALUE_INFINITE for none. It leaves the entry's age alone
    Value peek_eval(uint64_t key) const;
    // Its whole entry, an empty one (depth -1) for none, which leaves the age alone too (last_short)
    TTEntry peek(uint64_t key) const;
    void prefetch(uint64_t key) const;

    // An entry that the position has already stays if it is more than spare plies deeper
    void save(uint64_t key, Value value, bool pv, Bound bound, Depth depth, Move move, Value eval, Depth spare = 0);

    void begin_search() { search_ = (search_ + 1) & 63; }  // once per "go": entry ages by 1/search
    size_t hashfull() const;
    int age_step = 1;   // the plies that an entry loses for each of them (an option of the lab)

private:
    // The cluster that holds key, in a table of any size N: the high half of
    // rotl(key, 64 - k) * N, 2^k being the first power of two not below N. The
    // rotation puts the key's low k bits on top with its high bits below them, so
    // the product spreads keys evenly over all N clusters, and where N is 2^k it
    // is those k bits. An entry checks the key's high 21 bits: they only put a key
    // on one side of a boundary between two clusters, so a false match with one
    // entry comes about once in 2^21.
    size_t cluster_of(uint64_t key) const { return size_t((unsigned __int128)std::rotl(key, rot_) * table.size() >> 64); }

    int age_of(const TTEntry& entry) const { return (search_ - entry.search()) & 63; }

    LargeArray<TTCluster> table{1};   // 2 MiB pages where the system allows (LargeArray)
    int rot_ = 64;                    // 64 - k
    unsigned search_ = 0;             // the number of the search, from 0 to 63
};

inline TranspositionTable TT;

} // namespace luminex
