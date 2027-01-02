#include "luminex.h"

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <cstring>
#include <algorithm>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace luminex {

void TranspositionTable::resize(size_t mb) {
    // Exactly the Hash given, 16,384 clusters of 64 bytes a MB: cluster_of()
    // indexes any number of them, not only powers of two.
    const size_t clusters = mb * 1024 * 1024 / sizeof(TTCluster);
    rot_ = 64 - int(std::bit_width(clusters - 1));
    table.reset(clusters);   // frees the old table first, the new one zeroed
}

void TranspositionTable::clear() { std::memset(table.data(), 0, table.size() * sizeof(TTCluster)); }

// What the move in an entry is mixed with
static uint16_t noise(uint64_t key) { return uint16_t(key >> 27); }

// The place of the entry whose key begins with the same 16 bits, 6 for none. One thread lets no two such into a cluster.
// All six are asked at once, since no processor can guess which one it is, and a wrong guess costs more than the questions
static int place_of(const TTCluster& cluster, uint64_t key) {
#if defined(__SSE4_1__)
    const __m128i keys = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cluster.key16));
    const __m128i same = _mm_cmpeq_epi16(keys, _mm_set1_epi16(short(key >> 48)));
    return std::countr_zero((unsigned(_mm_movemask_epi8(same)) & 0xFFF) | 0x1000) / 2;   // two bits a key
#else
    unsigned hits = 1u << 6;
    for (int i = 0; i < 6; ++i) hits |= unsigned(cluster.key16[i] == uint16_t(key >> 48)) << i;
    return std::countr_zero(hits);
#endif
}

// Whether the entry found there is the position's own: the next 5 bits of the key agree too, and the place is not an empty
// one, whose key bits are 0
static bool holds(const TTCluster& cluster, int place, uint64_t key) {
    return place < 6 && ((cluster.key5 >> 5 * place ^ key >> 43) & 31) == 0 && cluster.state[place] != 0;
}

// The place of the least valuable entry. An empty place goes first, then the entries that this search has neither written
// nor found, and of two alike the shallower
static int least_worth(const TTCluster& cluster, unsigned search) {
#if defined(__SSE4_1__)
    // The two lanes behind the six states hold moves and may not win
    const __m128i state = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cluster.state));
    const __m128i depth = _mm_or_si128(_mm_and_si128(state, _mm_set1_epi16(127)), _mm_set_epi16(-1, -1, 0, 0, 0, 0, 0, 0));
    const __m128i this_search = _mm_cmpeq_epi16(_mm_srli_epi16(state, 10), _mm_set1_epi16(short(search)));
    return _mm_extract_epi16(_mm_minpos_epu16(_mm_blendv_epi8(depth, _mm_slli_epi16(depth, 7), this_search)), 1);
#else
    const auto worth = [&](int i) { return (cluster.state[i] & 127) << (cluster.state[i] >> 10 == search ? 7 : 0); };
    int place = 0;
    for (int i = 1, least = worth(0); i < 6; ++i)
        if (worth(i) < least) {
            least = worth(i);
            place = i;
        }
    return place;
#endif
}

TTEntry TranspositionTable::probe(uint64_t key, bool& found) {
    TTCluster& cluster = table[cluster_of(key)];
    const int place = place_of(cluster, key);
    found = holds(cluster, place, key);
    if (!found) return {};

    TTEntry entry = {uint16_t(cluster.move16[place] ^ noise(key)), cluster.value16[place], cluster.eval16[place],
                     cluster.state[place]};
    // Cross-search aging takes a ply off for every search since, so an old
    // entry drops out of both the cutoff check and the replacement ranking
    if (const int age = age_of(entry))
        cluster.state[place] = entry.state =
            uint16_t((std::max(0, entry.depth() - age * age_step) + 1) | (entry.state & 0x380) | search_ << 10);
    return entry;
}

Value TranspositionTable::peek_eval(uint64_t key) const {
    const TTCluster& cluster = table[cluster_of(key)];
    const int place = place_of(cluster, key);
    return holds(cluster, place, key) ? Value(cluster.eval16[place]) : VALUE_INFINITE;
}

TTEntry TranspositionTable::peek(uint64_t key) const {
    const TTCluster& cluster = table[cluster_of(key)];
    const int place = place_of(cluster, key);
    if (!holds(cluster, place, key)) return {};
    return {uint16_t(cluster.move16[place] ^ noise(key)), cluster.value16[place], cluster.eval16[place], cluster.state[place]};
}

void TranspositionTable::save(uint64_t key, Value value, bool pv, Bound bound, Depth depth, Move move, Value eval,
                              Depth spare) {
    TTCluster& cluster = table[cluster_of(key)];
    int place = place_of(cluster, key);
    const bool same_position = holds(cluster, place, key);
    if (same_position) {
        const TTEntry old = {0, 0, 0, cluster.state[place]};
        if (depth + spare < old.depth() - age_of(old) * age_step) return;
    }
    if (place == 6) place = least_worth(cluster, search_);

    // A store without a move (a fail-low node, a qsearch node with no capture
    // worth recording) keeps the move already saved for this position: that
    // move is still the best ordering hint the position has.
    if (move != MOVE_NONE || !same_position) cluster.move16[place] = uint16_t(move.raw() ^ noise(key));
    cluster.key16[place] = uint16_t(key >> 48);
    cluster.key5 = (cluster.key5 & ~(31u << 5 * place)) | (unsigned(key >> 43) & 31) << 5 * place;
    cluster.value16[place] = int16_t(value);
    cluster.eval16[place] = int16_t(eval);
    // qsearch entries keep depth 0, so a main-search node (depth >= 1) takes no
    // cutoff from a qsearch bound but a proven mate. 126 is the deepest that 7
    // bits hold beside the empty place's 0.
    cluster.state[place] = uint16_t((std::min(depth, 126) + 1) | bound << 7 | pv << 9 | search_ << 10);
}

// The permille of the places in the first clusters, about 1,000 places, that
// this search has written or found. An empty place names search 0, so it is
// tested apart, or the empty ones would count as full whenever the number of
// the search is 0.
size_t TranspositionTable::hashfull() const {
    const size_t sample = std::min<size_t>(167, table.size());
    int cnt = 0;
    for (size_t i = 0; i < sample; ++i)
        for (const unsigned state : table[i].state) cnt += state != 0 && state >> 10 == search_;
    return cnt * 1000 / (sample * 6);
}

void TranspositionTable::prefetch(uint64_t key) const { __builtin_prefetch(&table[cluster_of(key)], 0, 3); }

} // namespace luminex
