#pragma once

#include "largepages.h"

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <bit>
#include <cstdint>

namespace luminex {

// Transposition table entry
struct TTEntry {
    uint32_t key32;
    uint16_t move16;
    int32_t value_;  // as wide as Value, so nothing truncates
    int32_t eval_;
    uint8_t depth_;
    uint8_t bound_;
    uint8_t pv_flag;    // how much is left of the position's time on the PV (the lab's FlagMost and FlagFade), 0 if nothing
    uint8_t search_id_; // the last search that wrote this entry or found it

    Move move() const { return Move(move16); }
    Depth depth() const { return Depth(depth_ - 127); }
    Bound bound() const { return Bound(bound_); }
    bool is_pv() const { return pv_flag != 0; }
    Value value() const { return Value(value_); }
    Value eval() const { return Value(eval_); }

    void save(uint64_t k, Value v, int pv, Bound b, Depth d, Move m, Value ev);
};

// Transposition table cluster (cache line size = 64 bytes)
// Entry size is 20 bytes (3 * 20 = 60), padding = 4 bytes
struct TTCluster {
    TTEntry entry[3];
    char padding[4];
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

    TTEntry* probe(uint64_t key, bool& found);
    // The entry for key, read only (no ageing), or null
    const TTEntry* peek(uint64_t key) const;
    void prefetch(uint64_t key) const;

    // Store policy for probe-returned entries: always store on a miss (the
    // replacement victim was already chosen by probe). On a same-key hit keep
    // the old entry unless this search is at least as deep.
    static bool should_store(const TTEntry* tte, bool found, Depth d) { return !found || d >= tte->depth(); }

    uint8_t search_id() const { return search_id8; }
    void begin_search() { ++search_id8; }  // once per "go": entry ages by 1/search
    size_t hashfull() const;

private:
    // The cluster that holds key, in a table of any size N: the high half of
    // rotl(key, 64 - k) * N, 2^k being the first power of two not below N. The
    // rotation puts the key's low k bits on top with its high bits below them, so
    // the product spreads keys evenly over all N clusters, and where N is 2^k it
    // is those k bits. key32 checks the key's high 32 bits: they only put a key on
    // one side of a boundary between two clusters, which keeps a false match at 1
    // in 2^32 or rarer. (Past 2^32 clusters, Hash 262,144, index and key32 share
    // bits.)
    size_t cluster_of(uint64_t key) const { return size_t((unsigned __int128)std::rotl(key, rot_) * table.size() >> 64); }

    LargeArray<TTCluster> table{1};   // 2 MiB pages where the system allows (LargeArray)
    int rot_ = 64;                    // 64 - k
    uint8_t search_id8 = 0;
};

inline TranspositionTable TT;

} // namespace luminex
