#include "luminex.h"

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <cstring>
#include <algorithm>

namespace luminex {

// What an entry of the same position leaves to the one that takes its place. HeldMove, ours: how often the same move came
// back as the best, up to three times. TwoBounds: the bound on the side where the new one says nothing, if the two do not
// contradict each other. That an entry may hold both bounds is known from Plaat's MTD(f) (1996). With HeldLow, ours, the
// count is of answers that fail low in a row too, and one of the other kind starts it again
uint16_t TTEntry::more_after(Value v, Bound b, Move m) const {
    int held = more_ >> 14, other = 0;
    const bool counts_low = own_side(SPSAParams::get().held_low) != 0;
    if (counts_low && (b == BOUND_UPPER || bound() == BOUND_UPPER))
        held = b == BOUND_UPPER && bound() == BOUND_UPPER ? std::min(held + 1, 3) : 0;
    else if (m != MOVE_NONE)
        held = m.raw() == move16 ? std::min(held + 1, 3) : 0;
    if ((b == BOUND_LOWER || b == BOUND_UPPER) && std::abs(v) < VALUE_KNOWN_WIN && std::abs(value_) < VALUE_KNOWN_WIN
        && ((bound() & ~b) || has_other())) {
        const bool own = bound() & ~b;   // the old bound itself says it, else it is the one that it kept
        const int gap = (own ? value_ : int(other_value())) - int(v);
        const int width = b == BOUND_LOWER ? gap : -gap;
        if (width >= 0 && width <= 1016) other = ((width + 3) / 4 + 1) | std::min(own ? depth() : other_depth(), 63) << 8;
    }
    return uint16_t(held << 14 | other);
}

void TTEntry::save(uint64_t k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, uint8_t g, int effort) {
    // A store without a move (a fail-low node, a qsearch node with no capture
    // worth recording) keeps the move already saved for this position: that
    // move is still the best ordering hint the position has.
    const bool same_position = depth_ != 0 && key32 == uint32_t(k >> 32);
    const SPSAParams& sp = SPSAParams::get();
    more_ = (sp.two_bounds | sp.held_move | sp.held_low) && same_position ? more_after(v, b, m) : 0;
    // FormerBest, ours: the best move that gives way to another one stays beside it
    former_ = !own_on(sp.former_best) || !same_position ? 0 : m != MOVE_NONE && m.raw() != move16 ? move16 : former_;
    if (m != MOVE_NONE || !same_position)
        move16 = uint16_t(m.raw());
    key32 = uint32_t(k >> 32);
    value_ = int32_t(v);
    eval_ = int16_t(std::clamp<int>(ev, -INT16_MAX, INT16_MAX));
    // Stored as d + 127 for d in [0, 128]: qsearch entries keep depth 0, so a
    // main-search node (depth >= 1) never takes a cutoff from a qsearch bound.
    // depth_ == 0 is the empty slot left by clear(), and 128 caps the uint8 range.
    depth_ = uint8_t(std::clamp<Depth>(d, 0, 128) + 127);
    // g arrives pre-shifted (generation8 advances in steps of 4, keeping the
    // low 2 bits free for the bound), so shifting again here would desynchronize
    // save and probe encodings.
    gen_bound = uint8_t(g | b);
    pv_flag = uint8_t(effort << 1 | (pv ? 1 : 0) | (own_on(sp.asked_keep) && same_position ? 0x80 : 0));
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
            int age = int(uint8_t(search_id8 - entry->search_id_));
            entry->depth_ = uint8_t(std::max(127, int(entry->depth_) - age));
            entry->search_id_ = search_id8;
            // The other side's bound ages alike (TwoBounds), and a depth of 0 keeps it from ending any node
            if (entry->has_other())
                entry->more_ = uint16_t((entry->more_ & 0xC0FF) | std::max(0, entry->other_depth() - age) << 8);
        }
        if (own_on(SPSAParams::get().asked_keep)) entry->pv_flag |= 0x80;
        return entry;
    }

    // EffortKeep, ours: a lost entry costs the search behind it once more, so the one with the smallest search goes, and
    // nothing is guessed from its depth. An entry that this search has not touched goes first, as below. That the nodes
    // behind an entry are a better measure than its depth was found by Breuker, Uiterwijk and van den Herik (1994).
    // AskedKeep: what was asked for once is asked for again, so such an entry counts two doublings more, or three plies
    // without EffortKeep. Known from paging as the second chance (Corbato, 1968)
    const SPSAParams& sp = SPSAParams::get();
    if (own_on(sp.effort_keep) || own_on(sp.asked_keep)) {
        const bool by_effort = own_on(sp.effort_keep), by_asking = own_on(sp.asked_keep);
        const auto worth = [&](const TTEntry& e) {
            return e.depth_ == 0 ? -200 : (by_effort ? e.effort() : e.depth_ - 127) - ((e.gen_bound & 0xFC) == generation8 ? 0 : 150)
                                              + (by_asking && e.was_asked() ? (by_effort ? 4 : 3) : 0);
        };
        TTEntry* cheapest = &table[idx].entry[0];
        for (int i = 1; i < 3; ++i)
            if (worth(table[idx].entry[i]) < worth(*cheapest)) cheapest = &table[idx].entry[i];
        found = false;
        return cheapest;
    }

    // Find the least valuable entry to replace. Old-generation entries are
    // discounted first (they lose authority to anything current). Within the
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
    const TTCluster& cluster = table[cluster_of(key)];
    const int place = place_of(cluster, key);
    return place < 3 ? &cluster.entry[place] : nullptr;
}

// The permille of the slots in the first clusters, about 1,000 slots, that this
// search has written or refreshed. An empty slot (depth_ 0) has generation 0
// too, so it is tested apart, or the empty slots would count as full whenever
// the generation wraps to 0, one search in 64.
size_t TranspositionTable::hashfull() const {
    if (entries == 0) return 0;

    const size_t sample = std::min<size_t>(334, table.size());
    int cnt = 0;
    for (size_t i = 0; i < sample; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (table[i].entry[j].depth_ != 0 && (table[i].entry[j].gen_bound & 0xFC) == generation8) {
                ++cnt;
            }
        }
    }

    return cnt * 1000 / (sample * 3);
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
