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
    // depth_ == 0 is the empty slot left by clear(), and 128 caps the uint8 range.
    depth_ = uint8_t(std::clamp<Depth>(d, 0, 128) + 127);
    // g arrives pre-shifted (generation8 advances in steps of 4, keeping the
    // low 2 bits free for the bound), so shifting again here would desynchronize
    // save and probe encodings.
    gen_bound = uint8_t(g | b);
    pv_flag = pv ? 1 : 0;
    search_id_ = TT.search_id();
}

void TranspositionTable::resize(size_t mb) {
    // Exactly the Hash given, 16,384 clusters of 64 bytes a MB: cluster_of()
    // indexes any number of them, not only powers of two.
    const size_t clusters = mb * 1024 * 1024 / sizeof(TTCluster);
    pow2_ = std::has_single_bit(clusters);
    rot_ = clusters > 1 ? 64 - int(std::bit_width(clusters - 1)) : 0;
    entries = clusters * 3;
    table.reset(clusters);   // frees the old table first, the new one zeroed
}

void TranspositionTable::clear() {
    if (entries == 0) return;

    std::memset(table.data(), 0, table.size() * sizeof(TTCluster));
}

void TranspositionTable::new_search() {
    generation8 += 4;
}

// The place of the first entry that holds the key's position, 3 for none. depth_ == 0 marks an empty slot (clear() zeroes
// the table), and stored entries are depth + 127 >= 127. All three are asked at once, since no processor can guess which
// one it is, and a wrong guess costs more than the other two questions
static int place_of(const TTCluster& cluster, uint64_t key) {
    unsigned hits = 1u << 3;
    for (int i = 0; i < 3; ++i) {
        const TTEntry& e = cluster.entry[i];
        hits |= unsigned((e.key32 == uint32_t(key >> 32)) & (e.depth_ != 0)) << i;
    }
    return std::countr_zero(hits);
}

TTEntry* TranspositionTable::probe(uint64_t key, bool& found) {
    if (table.empty()) {
        static TTEntry dummy;
        found = false;
        return &dummy;
    }

    const size_t idx = cluster_of(key);
    if (const int place = place_of(table[idx], key); place < 3) {
        TTEntry* entry = &table[idx].entry[place];
        if ((entry->gen_bound & 0xFC) != generation8) {
            entry->gen_bound = uint8_t(generation8 | (entry->gen_bound & 0x3));
        }
        found = true;
        // Cross-search aging lowers the stored depth byte by a ply a search, so
        // an old entry drops out of both the cutoff check and the replacement ranking.
        // The clamp at 127 (depth 0) keeps it from reading as an empty slot.
        if (entry->search_id_ != search_id8) {
            const int step = own_on(SPSAParams::get().age_none) ? 0 : own_on(SPSAParams::get().ko_hash_age) ? 2 : 1;
            int age = int(uint8_t(search_id8 - entry->search_id_)) * step;
            entry->depth_ = uint8_t(std::max(127, int(entry->depth_) - age));
            entry->search_id_ = search_id8;
        }
        return entry;
    }

    // Find the least valuable entry to replace. Old-generation entries are
    // discounted first (they lose authority to anything current). Within the
    // same generation the shallowest depth goes.
    const bool keep_old = own_on(SPSAParams::get().keep_old);
    const auto worth = [&](const TTEntry& e) {
        const int searches = uint8_t(generation8 - (e.gen_bound & 0xFC)) >> 2;
        return int(e.depth_) - (searches == 0 ? 0 : keep_old ? 8 * searches : 127);
    };
    TTEntry* replace = &table[idx].entry[0];
    for (int i = 1; i < 3; ++i) {
        TTEntry* e = &table[idx].entry[i];
        if (worth(*e) < worth(*replace)) replace = e;
    }

    found = false;
    return replace;
}

const TTEntry* TranspositionTable::peek(uint64_t key) const {
    if (table.empty()) return nullptr;
    const TTCluster& cluster = table[cluster_of(key)];
    const int place = place_of(cluster, key);
    return place < 3 ? &cluster.entry[place] : nullptr;
}

// The permille of the slots in the first 1,000 clusters that this search has
// written or refreshed. An empty slot (depth_ 0) has generation 0 too, so it is
// tested apart, or the empty slots would count as full whenever the
// generation wraps to 0, one search in 64.
size_t TranspositionTable::hashfull() const {
    if (entries == 0) return 0;

    int cnt = 0;
    for (size_t i = 0; i < std::min<size_t>(1000, table.size()); ++i) {
        for (int j = 0; j < 3; ++j) {
            if (table[i].entry[j].depth_ != 0 && (table[i].entry[j].gen_bound & 0xFC) == generation8) {
                ++cnt;
            }
        }
    }

    return cnt * 1000 / (std::min(size_t(1000), table.size()) * 3);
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
