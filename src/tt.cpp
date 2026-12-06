#include "luminex.h"

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <cstring>
#include <algorithm>

namespace luminex {

void TTEntry::save(uint64_t k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, uint8_t g) {
    // A store without a move (a fail-low node, a qsearch node with no capture
    // worth recording) keeps the move already saved for this position: that
    // move is still the best ordering hint the position has.
    const bool same_position = depth_ != 0 && key32 == uint32_t(k >> 32);
    if (m != MOVE_NONE || !same_position)
        move16 = uint16_t(m.raw());
    key32 = uint32_t(k >> 32);
    value_ = int32_t(v);
    eval_ = int32_t(ev);
    // Stored as d + 127 for d in [0, 128]: qsearch entries keep depth 0, so a
    // main-search node (depth >= 1) never takes a cutoff from a qsearch bound.
    // depth_ == 0 is the empty slot left by clear(); 128 caps the uint8 range.
    depth_ = uint8_t(std::clamp<Depth>(d, 0, 128) + 127);
    // g arrives pre-shifted (generation8 advances in steps of 4, keeping the
    // low 2 bits free for the bound); shifting again here would desynchronize
    // save and probe encodings.
    gen_bound = uint8_t(g | b);
    pv_flag = pv ? 1 : 0;
    search_id_ = TT.search_id();
}

size_t TranspositionTable::resize(size_t mb) {
    // Exactly the Hash given, 16,384 clusters of 64 bytes a MB: cluster_of()
    // indexes any number of them, not only powers of two. The new table is
    // taken while the old one is held, so a size the system will not give
    // keeps the old table. When the two do not fit at once, the old one is
    // freed and the new size tried alone, then the old size again; failing
    // all of these the table stays empty (probe and save handle that).
    const size_t clusters = mb * 1024 * 1024 / sizeof(TTCluster);
    const size_t old_clusters = table.size();
    if (!table.try_reset(clusters)) {
        table.reset(0);
        if (!table.try_reset(clusters))
            table.try_reset(old_clusters);
    }
    const size_t n = table.size();
    pow2_ = std::has_single_bit(n);
    rot_ = n > 1 ? 64 - int(std::bit_width(n - 1)) : 0;
    entries = n * 3;
    return n * sizeof(TTCluster) >> 20;
}

void TranspositionTable::clear() {
    if (entries == 0) return;

    std::memset(table.data(), 0, table.size() * sizeof(TTCluster));
}

void TranspositionTable::new_search() {
    generation8 += 4;
}

TTEntry* TranspositionTable::probe(uint64_t key, bool& found) {
    if (table.empty()) {
        static TTEntry dummy;
        found = false;
        return &dummy;
    }

    const size_t idx = cluster_of(key);
    TTEntry* entry = &table[idx].entry[0];

    // depth_ == 0 marks an empty slot (clear() zeroes the table); stored
    // entries are depth + 127 >= 127.
    for (int i = 0; i < 3; ++i, ++entry) {
        if (entry->depth_ != 0 && entry->key32 == uint32_t(key >> 32)) {
            if ((entry->gen_bound & 0xFC) != generation8) {
                entry->gen_bound = uint8_t(generation8 | (entry->gen_bound & 0x3));
            }
            found = true;
            // Self-cleaning cross-search aging: age the STORED depth byte so the
            // entry drops out of both the cutoff check and the depth-preferred
            // replacement ranking (a read-time-only discount leaves stale deep
            // entries squatting in slots they can never be trusted for). Clamp at
            // 127 (depth 0) so an aged entry never reads as an empty slot.
            if (entry->search_id_ != search_id8) {
                int age = int(uint8_t(search_id8 - entry->search_id_));
                entry->depth_ = uint8_t(std::max(127, int(entry->depth_) - 2 * age));
                entry->search_id_ = search_id8;
            }
            return entry;
        }
    }

    // Find the least valuable entry to replace. Old-generation entries are
    // discounted first (they lose authority to anything current); within the
    // same generation the shallowest depth goes.
    TTEntry* replace = &table[idx].entry[0];
    for (int i = 1; i < 3; ++i) {
        TTEntry* e = &table[idx].entry[i];
        if (e->depth_ - ((e->gen_bound & 0xFC) == generation8 ? 0 : 127) <
            replace->depth_ - ((replace->gen_bound & 0xFC) == generation8 ? 0 : 127)) {
            replace = e;
        }
    }

    found = false;
    return replace;
}

const TTEntry* TranspositionTable::peek(uint64_t key) const {
    if (table.empty()) return nullptr;
    const TTEntry* entry = &table[cluster_of(key)].entry[0];
    for (int i = 0; i < 3; ++i, ++entry)
        if (entry->depth_ != 0 && entry->key32 == uint32_t(key >> 32)) return entry;
    return nullptr;
}

// The permille of the entries in the first 1,000 clusters that this search
// ("go") has written or refreshed: an empty slot (depth_ 0) has generation 0
// too, so it is tested apart, or it would count as full in every 64th search
size_t TranspositionTable::hashfull() const {
    if (table.empty()) return 0;

    const size_t clusters = std::min<size_t>(1000, table.size());
    size_t cnt = 0;
    for (size_t i = 0; i < clusters; ++i)
        for (const TTEntry& e : table[i].entry)
            cnt += e.depth_ != 0 && (e.gen_bound & 0xFC) == generation8;

    return cnt * 1000 / (clusters * 3);
}

void TranspositionTable::prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
    // do_move prefetches before the table exists too (perft, bench's perft):
    // an empty table has no entry to index.
    if (!table.empty())
        __builtin_prefetch(&table[cluster_of(key)], 0, 3);
#endif
}

} // namespace luminex
