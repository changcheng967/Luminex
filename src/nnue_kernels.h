// nnue_kernels.h: the network's SIMD kernels, written once for every
// instruction-set level, and the table nnue.cpp calls them through.
//
// The kernels are the loops over accumulator lanes and the dense tail: a
// side's lanes rebuilt from the board, a child's lanes from its parent's, the
// forward pass. Their declarations come first, then their code. With CMake's
// LUMINEX_DISPATCH off (the default, and OpenBench's build) nnue.cpp includes
// both and calls the kernels of the level the compiler targets directly. With
// it on, nnue.cpp includes the declarations only, and CMake compiles this file
// once per level with that level's instruction-set flags (through the
// nnue_k_<level>.cpp it writes into the build folder: LK_NAMESPACE and
// LK_EXPECT, then this file). Each exports its table, and nnue.cpp, compiled
// for the oldest CPU the binary runs on (x86-64-v2, or Armv8-A on ARM), picks
// the best table the CPU supports at run time, so one binary runs every CPU of
// its architecture at its own speed.
//
// The per-level compilations include none of the engine's code, and the
// declarations are plain data: nothing with a constructor, no inline function.
#pragma once
#include <cstdint>

namespace luminex::nnue {

// The sizes of the one kind of network the engine reads (docs/NNUE.md, V9-GEN1024Y). load() refuses any other, so the
// kernels' loops have fixed lengths.
inline constexpr int NNUE_L1 = 1024;              // lanes a side
inline constexpr int NNUE_REL = 256;              // the first of them, which have a relation term
inline constexpr int NNUE_L2 = 8, NNUE_L3 = 32;   // the outputs of the two small layers
inline constexpr int NNUE_BUCKETS = 8;            // dense tails, chosen by the number of men
// Rows and accumulator lanes are bytes, LANE_ONE steps to the top of SCReLU's window, so a lane has a window of 256
// steps for its sum, and the network says where it lies. A lane is kept as the steps from the window's lower end
// (Windows). The updates wrap, and the network was trained with lanes that wrap in just this way (the option `bytes`
// of Luminex-NNUE's trainer): whatever a sum does, both read the same.
using Lane = uint8_t;
inline constexpr int LANE_ONE = 90;
struct Windows {
    int board, rel;   // how many steps the windows of the piece-square lanes and of the relation lanes reach below 0
};
// The activation of a lane c between 0 and LANE_ONE is c * c / 2^LANE_SHIFT to the nearest whole number, up to LANE_TOP
inline constexpr int LANE_SHIFT = 6;
inline constexpr int LANE_TOP = (LANE_ONE * LANE_ONE + (1 << (LANE_SHIFT - 1))) >> LANE_SHIFT;
inline constexpr float LANE_LEVELS = float(LANE_ONE * LANE_ONE) / float(1 << LANE_SHIFT);   // its steps to 1.0, not rounded

// How a kernel set wants L2's int8 weights (2 * NNUE_L1 inputs x NNUE_L2 outputs)
// arranged. The file stores them output-major.
enum class L2Layout : uint8_t {
    OutputMajor,   // as stored: row o holds output o's weights
    Chunk32,       // AVX2 with AVX-512 or AVX-VNNI, and NEON: per 32-input chunk, the outputs' 32 weights each
    Chunk64,       // AVX-512 VNNI: the same per 64 inputs
    Groups,        // AVX2 alone and SSE4.1: 32-input chunks in groups (TailView::l2_slot), four outputs a pass
};

// L3 reads each of L2's eight sums z in both directions, clamp(z, 0, 1)^2 and clamp(-z, 0, 1)^2, of which one at the most is
// not 0. So its weights stand in blocks of NNUE_L3 outputs times four inputs, and the signs of four sums pick the block with
// the directions that count: 16 blocks for the first four sums, then 16 for the others, where bit k of a block's number is
// set if sum k lies below 0. Both directions cost no more than one.
inline constexpr int L3_BLOCK = 4 * NNUE_L3, L3_BLOCKS = 2 * 16;

// One dense tail as the kernels read it, pointing into nnue.cpp's DenseTail:
// int8 weights, L2's in the layout the kernel set asked for and L3's in the
// blocks above, float biases and the factors that scale each output's dot.
struct TailView {
    const int8_t* l2_w = nullptr;
    const int8_t* l3_w = nullptr;
    // The weights for the first four (half 0) or the last four of L2's sums, bit k of below set where sum k lies below 0
    const int8_t* l3_block(int half, unsigned below) const { return l3_w + L3_BLOCK * (16 * half + int(below >> (4 * half) & 15)); }
    const int8_t* out_w = nullptr;
    const float* l2_b = nullptr;
    const float* l3_b = nullptr;
    // What makes each output's dot the float sum: 1 over the scale of its row and the steps to 1.0 of the bytes it
    // reads, LANE_LEVELS for L2 and 127 for L3 and the output
    const float* ics2 = nullptr;
    const float* ics3 = nullptr;
    float icso = 1.0f;
    float out_b = 0.0f;
    Windows windows = {};
    // Groups: where each 32-input chunk's slot begins in the activation bytes the kernel reads, and how many neighbouring
    // slots are a group, whose products may meet in one int16 sum (1, 2, 4 or 8, group_chunks)
    const uint16_t* l2_slot = nullptr;
    int l2_group = 1;
};

// One side of a child accumulator, from its parent's lanes and the feature
// rows its move changes: parent + add0 - sub0, then - sub1 and + add1 where
// given (a capture has sub1, castling both), in wrapping arithmetic. The child
// may be the parent itself.
struct DeltaRows {
    const Lane* parent;
    Lane* child;
    const Lane* add0;
    const Lane* sub0;
    const Lane* sub1;   // or nullptr
    const Lane* add1;   // or nullptr (only given with sub1)
};

// The relation lanes for the forward pass (docs/NNUE.md, V9-GEN1024Y section 3): lane l < NNUE_REL of each side
// is read as the sum of its piece-square lane and rel[l], each in its own window, and this sum does not wrap.
struct RelLanes {
    const Lane* stm;    // the side to move's relation lanes
    const Lane* nstm;   // the other side's
};

// A kernel set
struct Kernels {
    const char* name;      // the level: avx512vnni, avx512, avxvnni, avx2, base, dotprod
    L2Layout l2_layout;
    // jobs[0..njobs) as DeltaRows describes
    void (*update_lanes)(const DeltaRows* jobs, int njobs);
    // entry -= sub rows, entry += add rows in wrapping arithmetic, then
    // lanes = entry (the two may be the same)
    void (*refresh_cached)(Lane* entry, const Lane* const* sub, int nsub,
                           const Lane* const* add, int nadd, Lane* lanes);
    // The forward pass from the side to move's and the other side's lanes, the
    // relation term already in them (rel_check_output): the output before the
    // x300 and rounding.
    float (*forward_int8)(const Lane* stm, const Lane* nstm, const TailView& t);
    // b + d * s rounded once, as one FMA: how the int8 tail adds a layer's
    // bias to its integer dot d scaled by s. Exposed so nnuecheck can test the
    // base level's software version against hardware FMA.
    float (*bias_add)(float b, int32_t d, float s);
    // The relation lanes: child = parent + the table's rows add[0..na) - its
    // rows sub[0..ns), NNUE_REL weights a row, in wrapping arithmetic
    void (*rel_rows)(const Lane* parent, Lane* child, const Lane* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns);
    // The forward pass of an evaluation, which reads the first lanes with the
    // relation term (RelLanes)
    float (*forward_int8_rel)(const Lane* stm, const Lane* nstm, const RelLanes& rel, const TailView& t);
};

#if defined(LUMINEX_NNUE_DISPATCH)
// The universal builds' kernel sets, best first: x86-64's from avx512vnni to
// base, 64-bit ARM's dotprod and base. Each is defined by this file's code
// compiled for its level.
namespace k_dotprod    { extern const Kernels kernels; }   // Armv8-A + the dot product
namespace k_avx512vnni { extern const Kernels kernels; }   // x86-64-v4 + AVX512-VNNI
namespace k_avx512     { extern const Kernels kernels; }   // x86-64-v4 (AVX-512 F/BW/CD/DQ/VL)
namespace k_avxvnni    { extern const Kernels kernels; }   // x86-64-v3 + AVX-VNNI
namespace k_avx2       { extern const Kernels kernels; }   // x86-64-v3 (AVX2, BMI2, FMA)
namespace k_base       { extern const Kernels kernels; }   // what the rest of the engine targets
#endif

} // namespace luminex::nnue

#if !defined(LUMINEX_NNUE_DISPATCH) || defined(LK_NAMESPACE)

// The kernels' code, written once for every instruction-set level (the
// declarations above say what each computes, and the file's head how it is
// built: namespace k_native without LUMINEX_DISPATCH, LK_NAMESPACE with it).
//
// A per-level compilation is for CPUs the rest of the program must not
// assume, so nothing in it may run before main (no constructors, no dynamic
// initialization: the table is constinit), and it must not define an inline
// function another file also defines: the linker keeps one copy of such a
// function for the whole program, and this file's copy could then run on a CPU
// without its instructions. So everything here except the table is internal to
// the including file (an unnamed namespace), and the code calls no standard
// library function but memcpy and lrintf, which are the C library's.
//
// Every level computes the same evaluation, bit for bit:
// - The integer dot products are exact everywhere (the AVX2 level's paired
//   int16 sums in L2 too: see the kernel). AVX2's vpmaddubsw adds
//   pairs of uint8 x int8 products with int16 saturation, which would differ
//   from VNNI's vpdpbusd (no intermediate saturation) for activations up to
//   255, but the activations are quantized to [0, 127] (ACT_MAX below), so a
//   pair is at most 2 * 127 * 128 = 32512 in magnitude and never saturates.
//   The int32 sums cannot overflow (2,048 * 127 * 128 < 2^25), so every order
//   of adding them gives the same total.
// - The float steps between layers are the same operations in the same order
//   at every level. The one place compilers differ is the bias add,
//   b + d * s: GCC and Clang contract it into one FMA (one rounding) wherever
//   the target has FMA, so builds without FMA rounded it twice. The dispatch
//   build makes it explicit at every level, one rounding (bias_add below):
//   hardware FMA from AVX2 up and on 64-bit ARM, which always has it, an exact
//   software version at x86-64's base level and in a build for x86-64-v2. It
//   matches the contracted builds (OpenBench's included).
// - The accumulator lanes add and subtract rows with wrapping byte arithmetic
//   at every level, the SIMD ones and the portable scalar loops alike, so the
//   lanes are the same everywhere bit for bit ("accumulator lanes" below).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define LK_X86 1
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define LK_NEON 1              // 64-bit ARM: NEON relation lanes and dense layers, on every such CPU
#endif

// ---- the level, from what the compiler targets ----
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define LK_AVX512 1            // AVX-512 accumulator and activation kernels
#endif
#if defined(LK_AVX512) && defined(__AVX512VNNI__)
#define LK_AVX512VNNI 1        // VPDPBUSD dense layers on zmm
#endif
#if defined(__AVX2__)
#define LK_AVX2 1              // AVX2 kernels (every x86-64-v3 CPU, which includes FMA)
#endif
#if defined(LK_AVX2) && defined(__AVXVNNI__) && !defined(LK_AVX512VNNI)
#define LK_AVXVNNI 1           // AVX2 dense layers with VEX VPDPBUSD
#endif
#if defined(LK_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define LK_DOTPROD 1           // the NEON kernels' dots with SDOT
#endif
#if defined(LK_AVX512VNNI)
#define LK_NAME "avx512vnni"
#define LK_ID 0
#elif defined(LK_AVX512)
#define LK_NAME "avx512"
#define LK_ID 1
#elif defined(LK_AVXVNNI)
#define LK_NAME "avxvnni"
#define LK_ID 2
#elif defined(LK_AVX2)
#define LK_NAME "avx2"
#define LK_ID 3
#elif defined(LK_DOTPROD)
#define LK_NAME "dotprod"
#define LK_ID 5
#else
#define LK_NAME "base"
#define LK_ID 4
#endif
#if defined(LK_EXPECT) && LK_EXPECT != LK_ID
#error "this kernel file was compiled without its level's instruction-set flags (see LUMINEX_DISPATCH in CMakeLists.txt)"
#endif
#if defined(LK_NAMESPACE)
#define LK_DISPATCH 1          // a per-level file of the universal build
#else
#define LK_NAMESPACE k_native
#endif
#if defined(LK_X86) && !defined(LK_AVX2)
#define LK_SSE2_LANES 1        // x86-64 without AVX2: SSE2 lane kernels
#if defined(__SSE4_1__)
#define LK_SSE41 1             // with SSE4.1 (x86-64-v2) also the AVX2 level's forward pass, at half its width
#endif
#endif
#if (defined(LK_AVX2) && !defined(LK_AVX512) && !defined(LK_AVXVNNI)) || defined(LK_SSE41)
#define LK_L2_GROUPS 1         // L2 over groups of input chunks (L2Layout::Groups): AVX2 alone, which Zen 2 runs, and SSE4.1
#endif

namespace luminex::nnue::LK_NAMESPACE {
namespace {

// The largest activation byte a dense layer reads, what L3 and the output have for an activation of 1 (L2 has LANE_TOP).
// vpmaddubsw is exact only while two products fit int16: 2 * ACT_MAX * 128 <= 32767.
constexpr int ACT_MAX = 127;
static_assert(2 * ACT_MAX * 128 <= 32767, "AVX2's vpmaddubsw would saturate and differ from VNNI");
static_assert(LANE_TOP <= ACT_MAX);
// The grouped L2 kernel's low-byte sums: at most one term a slot (AVX2) or two (SSE4.1, a slot's halves), each in
// [0, 255], must stay below 2^15.
static_assert(2 * NNUE_L1 / 16 * 255 <= 32767, "the grouped L2 kernel's low-byte sums would not fit int16");
#if defined(LK_L2_GROUPS)
// f with the size of L2's groups (TailView::l2_group) as a constant
template <class F>
inline void by_group(int group, const F& f) {
    if (group == 8) f(std::integral_constant<int, 8>());
    else if (group == 4) f(std::integral_constant<int, 4>());
    else if (group == 2) f(std::integral_constant<int, 2>());
    else f(std::integral_constant<int, 1>());
}
#endif

inline float clip01(float x) { float c = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); return c * c; }

// A quantized activation: x in [0, 127] rounded to the nearest integer, ties
// to even (the default rounding mode), as cvtps rounds on the SIMD levels.
inline uint8_t round_u8(float x) {
#if defined(LK_DISPATCH) && defined(LK_X86)
    return uint8_t(_mm_cvtss_si32(_mm_set_ss(x)));   // the instruction lrintf is, without the call
#else
    return uint8_t(std::lrintf(x));
#endif
}

// ---- the bias add: b + d * s ----
#if defined(LK_DISPATCH) && (defined(LK_AVX2) || defined(LK_NEON))
// One rounding, by the FMA every level from AVX2 up and every 64-bit ARM CPU has.
inline float bias_add(float b, int32_t d, float s) { return __builtin_fmaf(float(d), s, b); }
#elif defined(LK_DISPATCH) || defined(LK_SSE41)
// One rounding without FMA hardware, the same as an FMA's. The product of the
// two 24-bit significands is exact in double, so p + z rounds once to double
// and then to float. Those two roundings give the FMA's result except when
// the double lands exactly halfway between two floats, the one case where the
// double's own rounding decides the float's. There the exact error of the
// double sum (TwoSum) tells which side the true sum is on, and the double
// steps one unit toward it. Exact for finite inputs whose sum is zero or a
// normal float, which every bias add of a network is.
inline float bias_add(float b, int32_t d, float s) {
    const double p = double(float(d)) * double(s);
    const double z = double(b);
    double r = p + z;
    uint64_t u;
    std::memcpy(&u, &r, sizeof u);
    if ((u & 0x1FFFFFFFull) == 0x10000000ull) {   // halfway: 1 then 28 zeros below float precision
        const double t = r - p;
        const double err = (p - (r - t)) + (z - t);
        if (err != 0.0) {
            u += (err > 0.0) == (r > 0.0) ? uint64_t(1) : ~uint64_t(0);
            std::memcpy(&r, &u, sizeof r);
        }
    }
    return float(r);
}
#else
// LUMINEX_DISPATCH off, from AVX2 up and on ARM: rounded as the compiler contracts
// it (one FMA wherever the target has FMA, under GCC's and Clang's default contraction).
inline float bias_add(float b, int32_t d, float s) { return b + float(d) * s; }
#endif

#if defined(LK_AVX2)
// Eight outputs' sums from their integer dots d, bias_add lane by lane. The FMA is its single rounding (AVX2 has FMA: explicit
// in the dispatch build, the compilers' contraction otherwise).
inline __m256 bias8(__m256i d, const float* b, const float* s) {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_loadu_ps(s), _mm256_loadu_ps(b));
}
// Eight activations for the next layer from sums x that are not negative: clip01(x) x 127 to the nearest integer, ties to
// even, the scalar steps bit for bit.
inline __m256i square8(__m256 x) {
    const __m256 c = _mm256_min_ps(x, _mm256_set1_ps(1.0f));
    return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(c, c), _mm256_set1_ps(127.0f)));
}
// 32 uint8 x int8 products, summed in fours into 8 int32 lanes and added to acc.
inline __m256i dpbusd256(__m256i acc, __m256i a, __m256i w) {
#if defined(LK_AVXVNNI)
    return _mm256_dpbusd_avx_epi32(acc, a, w);    // VEX VPDPBUSD: one instruction
#elif defined(LK_AVX512VNNI)
    return _mm256_dpbusd_epi32(acc, a, w);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p16 = _mm256_maddubs_epi16(a, w);     // a(uint8) x w(int8) gives 16 int16, exact (see ACT_MAX)
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#endif
}
// The sums of eight registers' int32 lanes, in one: two vphaddd levels leave, in each 128-bit half, four registers' sums
// over that half's lanes. The halves added give the first four, and the second four likewise.
inline __m256i sums8(const __m256i (&v)[8]) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
#endif

#if !defined(LK_AVX2) && !defined(LK_NEON)
// The dot of n uint8 x int8 pairs, on x86-64 in blocks of 16
inline int32_t dot_i8(const int8_t* w, const uint8_t* a, int n) {
    int32_t sum = 0;
    int i = 0;
#if defined(LK_SSE2_LANES)
    __m128i acc = _mm_setzero_si128();
    for (; i + 16 <= n; i += 16) {
        const __m128i x = _mm_loadu_si128((const __m128i*)(a + i)), y = _mm_loadu_si128((const __m128i*)(w + i));
#if defined(__SSSE3__)
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(x, y), _mm_set1_epi16(1)));   // exact, as in dpbusd256
#else
        const __m128i none = _mm_setzero_si128();   // both widened to int16
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpacklo_epi8(x, none), _mm_srai_epi16(_mm_unpacklo_epi8(y, y), 8)));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_unpackhi_epi8(x, none), _mm_srai_epi16(_mm_unpackhi_epi8(y, y), 8)));
#endif
    }
    acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4E));   // + the other 64-bit half
    sum = _mm_cvtsi128_si32(_mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xB1)));   // + the neighbouring lane
#endif
    for (; i < n; ++i) sum += w[i] * a[i];
    return sum;
}
#endif

#if defined(LK_SSE41)
// Four outputs' bytes for the next layer from their integer dots d: clip01(bias_add(b, d, s)) x 127 to the nearest
// integer, ties to even, the scalar steps lane by lane. BOTH: of the sum's size, whatever its sign. Returns the sums' signs,
// a bit for each below 0. The product and the sum of bias_add run in double. Where a sum lies halfway between two floats,
// which the scalar steps take care of, all four go through them.
template <bool BOTH>
inline unsigned tail4(uint8_t* out, __m128i d, const float* b, const float* s) {
    const __m128 f = _mm_cvtepi32_ps(d), sv = _mm_loadu_ps(s), bv = _mm_loadu_ps(b);
    const auto sum = [](__m128 x, __m128 y, __m128 z) {
        return _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(x), _mm_cvtps_pd(y)), _mm_cvtps_pd(z));
    };
    const __m128d r0 = sum(f, sv, bv), r1 = sum(_mm_movehl_ps(f, f), _mm_movehl_ps(sv, sv), _mm_movehl_ps(bv, bv));
    __m128 x = _mm_movelh_ps(_mm_cvtpd_ps(r0), _mm_cvtpd_ps(r1));
    const __m128i low = _mm_castps_si128(_mm_shuffle_ps(_mm_castpd_ps(r0), _mm_castpd_ps(r1), _MM_SHUFFLE(2, 0, 2, 0)));
    const __m128i half = _mm_cmpeq_epi32(_mm_and_si128(low, _mm_set1_epi32(0x1FFFFFFF)), _mm_set1_epi32(0x10000000));
    if (_mm_movemask_epi8(half)) {
        alignas(16) int32_t di[4];
        alignas(16) float y[4];
        _mm_store_si128((__m128i*)di, d);
        for (int k = 0; k < 4; ++k) y[k] = bias_add(b[k], di[k], s[k]);
        x = _mm_load_ps(y);
    }
    const __m128 c = _mm_min_ps(BOTH ? _mm_andnot_ps(_mm_set1_ps(-0.0f), x) : _mm_max_ps(x, _mm_setzero_ps()), _mm_set1_ps(1.0f));
    const __m128i q = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(c, c), _mm_set1_ps(127.0f)));
    const int32_t bytes = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(q, q), q));
    std::memcpy(out, &bytes, 4);
    return unsigned(_mm_movemask_ps(x));
}
#endif

#if defined(LK_NEON)
// 16 int8 x uint8 products, added to acc's four int32 lanes. An activation is at most ACT_MAX, so int8 holds it.
// Without SDOT two products share an int16 lane, exact as in dpbusd256 (see ACT_MAX).
inline int32x4_t dot16(int32x4_t acc, int8x16_t w, uint8x16_t a) {
    const int8x16_t s = vreinterpretq_s8_u8(a);
#if defined(LK_DOTPROD)
    return vdotq_s32(acc, w, s);
#else
    return vpadalq_s16(acc, vmlal_high_s8(vmull_s8(vget_low_s8(w), vget_low_s8(s)), w, s));
#endif
}
// The dots of N outputs with n inputs a (a multiple of 8), added to s, four lanes an output. Output k's weights
// start at w + k * row. Each output adds in a register of its own, so no dot waits on another output's.
template <int N>
inline void dot_rows(int32x4_t (&s)[N], const int8_t* w, int row, const uint8_t* a, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t x = vld1q_u8(a + i);
        for (int k = 0; k < N; ++k) s[k] = dot16(s[k], vld1q_s8(w + k * row + i), x);
    }
    if (i < n) {   // the last eight
        const uint8x16_t x = vcombine_u8(vld1_u8(a + i), vdup_n_u8(0));
        for (int k = 0; k < N; ++k) s[k] = dot16(s[k], vcombine_s8(vld1_s8(w + k * row + i), vdup_n_s8(0)), x);
    }
}
// 16 int8 x uint8 products, four in a row added to each of acc's int32 lanes. Exact without SDOT too (see ACT_MAX).
inline int32x4_t dot4(int32x4_t acc, int8x16_t w, int8x16_t a) {
#if defined(LK_DOTPROD)
    return vdotq_s32(acc, w, a);
#else
    return vpadalq_s16(acc, vpaddq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(a)), vmull_high_s8(w, a)));
#endif
}
// Four outputs' sums from their integer dots d, bias_add lane by lane (the FMA is its one rounding)
inline float32x4_t bias4(int32x4_t d, const float* b, const float* f) { return vfmaq_f32(vld1q_f32(b), vcvtq_f32_s32(d), vld1q_f32(f)); }
// Eight outputs' bytes for the next layer from sums x and y that are not negative: clip01(x) x 127 to the nearest integer,
// ties to even, the scalar path's steps lane by lane
inline uint8x8_t square8(float32x4_t x, float32x4_t y) {
    const auto four = [](float32x4_t v) {
        const float32x4_t c = vminq_f32(v, vdupq_n_f32(1.0f));
        return vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(c, c), 127.0f)));
    };
    return vqmovun_s16(vcombine_s16(four(x), four(y)));
}
#endif

// ---- accumulator lanes ----
// The lanes are kept modulo 256: rows are added and subtracted with wrapping byte arithmetic at every level, so a lane
// does not depend on the order in which its rows came, nor on how it was reached, by moves or by a refresh.

// A vector of LANEV lanes and the steps the kernels below need, on every level with vectors. lanev_over is a - b, or 0
// where b is more. lanev_squares has c * c / 2^LANE_SHIFT to the nearest whole number for lanes c up to LANE_ONE
#if defined(LK_AVX512)
#define LANEV 64
using LaneV = __m512i;
inline LaneV lanev_load(const Lane* p) { return _mm512_loadu_si512(p); }
inline void lanev_store(Lane* p, LaneV v) { _mm512_storeu_si512(p, v); }
inline LaneV lanev_add(LaneV a, LaneV b) { return _mm512_add_epi8(a, b); }
inline LaneV lanev_sub(LaneV a, LaneV b) { return _mm512_sub_epi8(a, b); }
inline LaneV lanev_set1(int x) { return _mm512_set1_epi8(int8_t(x)); }
inline LaneV lanev_over(LaneV a, LaneV b) { return _mm512_subs_epu8(a, b); }
inline LaneV lanev_min(LaneV a, LaneV b) { return _mm512_min_epu8(a, b); }
inline LaneV lanev_squares(LaneV c) {
    const LaneV byte = _mm512_set1_epi16(0xFF), half = _mm512_set1_epi16(1 << (LANE_SHIFT - 1));
    const LaneV even = _mm512_and_si512(c, byte), odd = _mm512_srli_epi16(c, 8);
    return _mm512_or_si512(_mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(even, even), half), LANE_SHIFT),
                           _mm512_andnot_si512(byte, _mm512_slli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(odd, odd), half), 8 - LANE_SHIFT)));
}
#elif defined(LK_AVX2)
#define LANEV 32
using LaneV = __m256i;
inline LaneV lanev_load(const Lane* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline void lanev_store(Lane* p, LaneV v) { _mm256_storeu_si256((__m256i*)p, v); }
inline LaneV lanev_add(LaneV a, LaneV b) { return _mm256_add_epi8(a, b); }
inline LaneV lanev_sub(LaneV a, LaneV b) { return _mm256_sub_epi8(a, b); }
inline LaneV lanev_set1(int x) { return _mm256_set1_epi8(int8_t(x)); }
inline LaneV lanev_over(LaneV a, LaneV b) { return _mm256_subs_epu8(a, b); }
inline LaneV lanev_min(LaneV a, LaneV b) { return _mm256_min_epu8(a, b); }
// The multiply rounds and shifts by 15 itself, so c * 256 times c * 2 is c * c / 2^6. Zen 2 has one pipe for shifts
inline LaneV lanev_squares(LaneV c) {
    static_assert(LANE_SHIFT == 6 && 2 * LANE_ONE <= 255);
    const LaneV none = _mm256_setzero_si256(), c2 = _mm256_add_epi8(c, c);
    return _mm256_packus_epi16(_mm256_mulhrs_epi16(_mm256_unpacklo_epi8(none, c), _mm256_unpacklo_epi8(c2, none)),
                               _mm256_mulhrs_epi16(_mm256_unpackhi_epi8(none, c), _mm256_unpackhi_epi8(c2, none)));
}
#elif defined(LK_SSE2_LANES)
#define LANEV 16
using LaneV = __m128i;
inline LaneV lanev_load(const Lane* p) { return _mm_loadu_si128((const __m128i*)p); }
inline void lanev_store(Lane* p, LaneV v) { _mm_storeu_si128((__m128i*)p, v); }
inline LaneV lanev_add(LaneV a, LaneV b) { return _mm_add_epi8(a, b); }
inline LaneV lanev_sub(LaneV a, LaneV b) { return _mm_sub_epi8(a, b); }
inline LaneV lanev_set1(int x) { return _mm_set1_epi8(int8_t(x)); }
inline LaneV lanev_over(LaneV a, LaneV b) { return _mm_subs_epu8(a, b); }
inline LaneV lanev_min(LaneV a, LaneV b) { return _mm_min_epu8(a, b); }
inline LaneV lanev_squares(LaneV c) {
    const LaneV byte = _mm_set1_epi16(0xFF), half = _mm_set1_epi16(1 << (LANE_SHIFT - 1));
    const LaneV even = _mm_and_si128(c, byte), odd = _mm_srli_epi16(c, 8);
    return _mm_or_si128(_mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(even, even), half), LANE_SHIFT),
                        _mm_andnot_si128(byte, _mm_slli_epi16(_mm_add_epi16(_mm_mullo_epi16(odd, odd), half), 8 - LANE_SHIFT)));
}
#elif defined(LK_NEON)
#define LANEV 16
using LaneV = uint8x16_t;
inline LaneV lanev_load(const Lane* p) { return vld1q_u8(p); }
inline void lanev_store(Lane* p, LaneV v) { vst1q_u8(p, v); }
inline LaneV lanev_add(LaneV a, LaneV b) { return vaddq_u8(a, b); }
inline LaneV lanev_sub(LaneV a, LaneV b) { return vsubq_u8(a, b); }
inline LaneV lanev_set1(int x) { return vdupq_n_u8(uint8_t(x)); }
inline LaneV lanev_over(LaneV a, LaneV b) { return vqsubq_u8(a, b); }
inline LaneV lanev_min(LaneV a, LaneV b) { return vminq_u8(a, b); }
inline LaneV lanev_squares(LaneV c) {
    return vrshrn_high_n_u16(vrshrn_n_u16(vmull_u8(vget_low_u8(c), vget_low_u8(c)), LANE_SHIFT), vmull_high_u8(c, c), LANE_SHIFT);
}
#else
#define LANEV 0
#endif

// One perspective of a child accumulator (DeltaRows), written in a single pass, with sub1 (S1) and add1 (A1) where the
// move has them
template <bool S1, bool A1>
inline void delta_rows(const DeltaRows& rows) {
    const auto [parent, child, add0, sub0, sub1, add1] = rows;
#if LANEV && !defined(LK_NEON)   // for NEON the compiler makes vectors of the plain loop
    for (int l = 0; l < NNUE_L1; l += LANEV) {
        LaneV v = lanev_sub(lanev_add(lanev_load(parent + l), lanev_load(add0 + l)), lanev_load(sub0 + l));
        if constexpr (S1) v = lanev_sub(v, lanev_load(sub1 + l));
        if constexpr (A1) v = lanev_add(v, lanev_load(add1 + l));
        lanev_store(child + l, v);
    }
#else
    for (int l = 0; l < NNUE_L1; ++l) {
        int v = parent[l] + add0[l] - sub0[l];
        if constexpr (S1) v -= sub1[l];
        if constexpr (A1) v += add1[l];
        child[l] = Lane(v);   // modulo 256, as the vectors wrap
    }
#endif
}

// ---- the table's entries ----
void update_lanes(const DeltaRows* jobs, int njobs) {
    for (int j = 0; j < njobs; ++j) {
        if (jobs[j].add1) delta_rows<true, true>(jobs[j]);
        else if (jobs[j].sub1) delta_rows<true, false>(jobs[j]);
        else delta_rows<false, false>(jobs[j]);
    }
}

// Lanes wrap, so the order of the rows does not matter.
void refresh_cached(Lane* entry, const Lane* const* sub, int nsub,
                    const Lane* const* add, int nadd, Lane* lanes) {
#if LANEV
    // R vectors at a time are held in registers through every row, so the entry is read and written once rather than once
    // a row. AVX2 adds a row from memory, so all its sixteen registers hold lanes. NEON has 32
#if (defined(LK_AVX2) && !defined(LK_AVX512)) || defined(LK_NEON)
    constexpr int R = 16;
#else
    constexpr int R = 8;
#endif
    static_assert(NNUE_L1 % (R * LANEV) == 0);
    for (int l = 0; l < NNUE_L1; l += R * LANEV) {
        LaneV a[R];
        for (int k = 0; k < R; ++k) a[k] = lanev_load(entry + l + LANEV * k);
        for (int i = 0; i < nsub; ++i)
            for (int k = 0; k < R; ++k) a[k] = lanev_sub(a[k], lanev_load(sub[i] + l + LANEV * k));
        for (int i = 0; i < nadd; ++i)
            for (int k = 0; k < R; ++k) a[k] = lanev_add(a[k], lanev_load(add[i] + l + LANEV * k));
        for (int k = 0; k < R; ++k) {
            lanev_store(entry + l + LANEV * k, a[k]);
            lanev_store(lanes + l + LANEV * k, a[k]);
        }
    }
#else
    for (int l = 0; l < NNUE_L1; ++l) {
        int v = entry[l];
        for (int i = 0; i < nsub; ++i) v -= sub[i][l];
        for (int i = 0; i < nadd; ++i) v += add[i][l];
        entry[l] = lanes[l] = Lane(v);
    }
#endif
}

// child = parent + the add rows - the sub rows on the relation lanes
void rel_rows(const Lane* parent, Lane* child, const Lane* table, const uint32_t* add, int na,
              const uint32_t* sub, int ns) {
#if LANEV
    // R vectors at a time are held in registers through every row
#if defined(LK_SSE2_LANES)
    constexpr int R = 8;   // sixteen registers cannot hold 256 lanes and a row beside them
#else
    constexpr int R = 256 / LANEV;
#endif
    static_assert(NNUE_REL % (R * LANEV) == 0);
    for (int l = 0; l < NNUE_REL; l += R * LANEV) {
        LaneV a[R];
        for (int k = 0; k < R; ++k) a[k] = lanev_load(parent + l + LANEV * k);
        for (int i = 0; i < na; ++i) {
            const Lane* row = table + size_t(add[i]) * NNUE_REL + l;
            for (int k = 0; k < R; ++k) a[k] = lanev_add(a[k], lanev_load(row + LANEV * k));
        }
        for (int i = 0; i < ns; ++i) {
            const Lane* row = table + size_t(sub[i]) * NNUE_REL + l;
            for (int k = 0; k < R; ++k) a[k] = lanev_sub(a[k], lanev_load(row + LANEV * k));
        }
        for (int k = 0; k < R; ++k) lanev_store(child + l + LANEV * k, a[k]);
    }
#else
    for (int l = 0; l < NNUE_REL; ++l) {
        int v = parent[l];
        for (int i = 0; i < na; ++i) v += table[size_t(add[i]) * NNUE_REL + l];
        for (int i = 0; i < ns; ++i) v -= table[size_t(sub[i]) * NNUE_REL + l];
        child[l] = Lane(v);
    }
#endif
}

// SCReLU and quantization in one pass, both sides' activation bytes, the side to move's first. REL: the first lanes are
// read with their relation term, the sum of two lanes that each count from the lower end of a window. It has reached 255
// where it comes to the window of SCReLU, if not before (load() checks that), so what it has above 255 is all that counts.
template <bool REL>
inline void activate(const Lane* acc_stm, const Lane* acc_nstm, [[maybe_unused]] const RelLanes* rel,
                     const TailView& t, uint8_t* out) {
    constexpr int T = REL ? NNUE_REL : 0;
    const int one = t.windows.board, two = one + t.windows.rel - 255;
    for (int side = 0; side < 2; ++side) {
        const Lane* acc = side == 0 ? acc_stm : acc_nstm;
        [[maybe_unused]] const Lane* r = !REL ? nullptr : side == 0 ? rel->stm : rel->nstm;
#if LANEV
        const LaneV top = lanev_set1(LANE_ONE), most = lanev_set1(255), below = lanev_set1(one), beside = lanev_set1(two);
        // The clipped lanes c from l on, squared, to their place
        const auto put = [&](int l, LaneV c) {
#if defined(LK_L2_GROUPS)
            uint8_t* const at = out + t.l2_slot[(side * NNUE_L1 + l) / 32] + l % 32;   // the chunk's slot
#else
            uint8_t* const at = out + side * NNUE_L1 + l;
#endif
            lanev_store(at, lanev_squares(lanev_min(c, top)));
        };
        // Two loops, so that none has to ask where the relation lanes end
        for (int l = 0; l < T; l += LANEV)
            put(l, lanev_over(lanev_over(lanev_load(acc + l), lanev_sub(most, lanev_load(r + l))), beside));
        for (int l = T; l < NNUE_L1; l += LANEV) put(l, lanev_over(lanev_load(acc + l), below));
#else
        for (int l = 0; l < NNUE_L1; ++l) {
            const int c = std::clamp(l < T ? acc[l] + r[l] - 255 - two : acc[l] - one, 0, LANE_ONE);
            out[side * NNUE_L1 + l] = uint8_t((c * c + (1 << (LANE_SHIFT - 1))) >> LANE_SHIFT);
        }
#endif
    }
}

template <bool REL>
float forward_int8_impl(const Lane* acc_stm, const Lane* acc_nstm, [[maybe_unused]] const RelLanes* rel, const TailView& t) {
    constexpr int INPUTS = 2 * NNUE_L1;
    alignas(64) uint8_t h_i8[INPUTS];
#if !defined(LK_AVX2)   // which keeps these in registers
    [[maybe_unused]] uint8_t h2_i8[NNUE_L2];   // NEON has the first one in a register too
    uint8_t h3_i8[NNUE_L3];
#endif
    activate<REL>(acc_stm, acc_nstm, rel, t, h_i8);
#if defined(LK_AVX2)
    __m256i sum[NNUE_L2];   // each of L2's dots, spread over a register's eight lanes
#if defined(LK_L2_GROUPS)
    // L2 for AVX2 alone, the level Zen 2 runs, where vpmaddubsw and vpmaddwd share one pipe (FP0), so vpmaddubsw is the
    // loop's only multiply. A group of G chunks (G slots side by side) adds its products in int16, x: group_chunks chose
    // the groups so that the sum is exact for every output whatever the activations. Each output keeps two int16 sums: lo,
    // of the x's in wrapping arithmetic, and hi, of their high bytes x >> 8 (in [-128, 127]). x - 256 (x >> 8) is x's low
    // byte, in [0, 255], so lo - 256 hi is the low bytes' sum, exact although lo wrapped: it lies in [0, 255 n] for n
    // terms, below 2^15 for n <= 128 (the static_assert at ACT_MAX), and hi stays within 128 n. The lane's total is then
    // 256 hi + (lo - 256 hi), widened once at the end. Four outputs a pass keep the eight sums in registers.
    const __m256i ones = _mm256_set1_epi16(1), k256 = _mm256_set1_epi16(256);
    const auto add = [](__m256i& lo, __m256i& hi, __m256i x) {
        lo = _mm256_add_epi16(lo, x);
        hi = _mm256_add_epi16(hi, _mm256_srai_epi16(x, 8));
    };
    // an output's 16 lane totals 256 hi + (lo - 256 hi), summed in pairs to eight int32 lanes
    const auto total = [&](__m256i lo, __m256i hi) {
        return _mm256_add_epi32(_mm256_madd_epi16(hi, k256),
                                _mm256_madd_epi16(_mm256_sub_epi16(lo, _mm256_slli_epi16(hi, 8)), ones));
    };
    by_group(t.l2_group, [&]<int G>(std::integral_constant<int, G>) {
        const int8_t* w = t.l2_w;
        for (int q = 0; q < NNUE_L2; q += 4) {
            __m256i lo0 = _mm256_setzero_si256(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
            __m256i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
            for (const uint8_t* a = h_i8; a < h_i8 + INPUTS; a += 32 * G, w += 128 * G) {
                // chunk c's products for output q + o
                const auto x = [&](int c, int o) {
                    return _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a + 32 * c)),
                                                _mm256_loadu_si256((const __m256i*)(w + 128 * c + 32 * o)));
                };
                __m256i x0 = x(0, 0), x1 = x(0, 1), x2 = x(0, 2), x3 = x(0, 3);
                for (int c = 1; c < G; ++c) {
                    x0 = _mm256_add_epi16(x0, x(c, 0));
                    x1 = _mm256_add_epi16(x1, x(c, 1));
                    x2 = _mm256_add_epi16(x2, x(c, 2));
                    x3 = _mm256_add_epi16(x3, x(c, 3));
                }
                add(lo0, hi0, x0); add(lo1, hi1, x1); add(lo2, hi2, x2); add(lo3, hi3, x3);
            }
            sum[q] = total(lo0, hi0);
            sum[q + 1] = total(lo1, hi1);
            sum[q + 2] = total(lo2, hi2);
            sum[q + 3] = total(lo3, hi3);
        }
    });
#elif defined(LK_AVX512VNNI)
    // Each output's dot of 64 inputs is one VPDPBUSD
    const int8_t* w = t.l2_w;
    __m512i wide[NNUE_L2];
    for (__m512i& s : wide) s = _mm512_setzero_si512();
    for (int i = 0; i < INPUTS; i += 64) {
        const __m512i chunk = _mm512_loadu_si512(h_i8 + i);
        for (int o = 0; o < NNUE_L2; ++o, w += 64) wide[o] = _mm512_dpbusd_epi32(wide[o], chunk, _mm512_loadu_si512(w));
    }
    for (int o = 0; o < NNUE_L2; ++o)
        sum[o] = _mm256_add_epi32(_mm512_castsi512_si256(wide[o]), _mm512_extracti64x4_epi64(wide[o], 1));
#else
    // Each output's dot of 32 inputs, with AVX-VNNI one VPDPBUSD
    const int8_t* w = t.l2_w;
    for (__m256i& s : sum) s = _mm256_setzero_si256();
    for (int i = 0; i < INPUTS; i += 32) {
        const __m256i chunk = _mm256_loadu_si256((const __m256i*)(h_i8 + i));
        for (int o = 0; o < NNUE_L2; ++o, w += 32) sum[o] = dpbusd256(sum[o], chunk, _mm256_loadu_si256((const __m256i*)w));
    }
#endif
    // Nothing goes on before the value is known, so what follows stays in registers: bytes that are stored in parts and read
    // back in one piece would have to wait for the cache
    const __m256 z = bias8(sums8(sum), t.l2_b, t.ics2);
    const unsigned below = unsigned(_mm256_movemask_ps(z));
    const __m256i h2 = square8(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z));
    const __m128i h2_i16 = _mm_packs_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1)), h2_i8 = _mm_packus_epi16(h2_i16, h2_i16);
    // L3, eight outputs a register, from four of L2's bytes at a time
    const __m256i none = _mm256_setzero_si256(), in0 = _mm256_broadcastd_epi32(h2_i8), in1 = _mm256_broadcastd_epi32(_mm_srli_si128(h2_i8, 4));
    const int8_t* const w0 = t.l3_block(0, below);
    const int8_t* const w1 = t.l3_block(1, below);
    static_assert(NNUE_L3 == 32);
    __m256i h3[4];
    for (int k = 0; k < 4; ++k) {
        const __m256i four = dpbusd256(none, in0, _mm256_loadu_si256((const __m256i*)(w0 + 32 * k)));
        const __m256i dots = dpbusd256(four, in1, _mm256_loadu_si256((const __m256i*)(w1 + 32 * k)));
        h3[k] = square8(_mm256_max_ps(bias8(dots, t.l3_b + 8 * k, t.ics3 + 8 * k), _mm256_setzero_ps()));
    }
    const __m256i h3_i8 = _mm256_packus_epi16(_mm256_packs_epi32(h3[0], h3[1]), _mm256_packs_epi32(h3[2], h3[3]));   // in fours, their order mixed
    const __m256i d = dpbusd256(none, _mm256_permutevar8x32_epi32(h3_i8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)),
                                _mm256_loadu_si256((const __m256i*)t.out_w));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
    s = _mm_hadd_epi32(s, s);
    return bias_add(t.out_b, _mm_cvtsi128_si32(_mm_hadd_epi32(s, s)), t.icso);
#elif defined(LK_SSE41)
    // x86-64-v2, the CPUs before AVX2 (Westmere to Ivy Bridge): the AVX2 level's steps, a register of its at a time in
    // two halves.
    // L2 in groups of chunks, the AVX2 kernel's steps and its layout (its comment says why the int16 sums lo and hi are
    // exact): on these CPUs too pmaddubsw and pmaddwd share one port, so the loop does without pmaddwd. A chunk's two
    // halves add to the same sums, twice the terms a lane (the static_assert at ACT_MAX).
    const __m128i ones = _mm_set1_epi16(1), k256 = _mm_set1_epi16(256);
    const auto load = [](const void* p) { return _mm_loadu_si128((const __m128i*)p); };
    const auto add = [](__m128i& lo, __m128i& hi, __m128i x) {
        lo = _mm_add_epi16(lo, x);
        hi = _mm_add_epi16(hi, _mm_srai_epi16(x, 8));
    };
    // an output's 8 lane totals 256 hi + (lo - 256 hi), summed in pairs to four int32 lanes
    const auto total = [&](__m128i lo, __m128i hi) {
        return _mm_add_epi32(_mm_madd_epi16(hi, k256), _mm_madd_epi16(_mm_sub_epi16(lo, _mm_slli_epi16(hi, 8)), ones));
    };
    unsigned below = 0;
    by_group(t.l2_group, [&]<int G>(std::integral_constant<int, G>) {
        const int8_t* w = t.l2_w;
        for (int q = 0; q < NNUE_L2; q += 4) {
            __m128i lo0 = _mm_setzero_si128(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
            __m128i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
            for (const uint8_t* a = h_i8; a < h_i8 + INPUTS; a += 32 * G, w += 128 * G)
                for (int half = 0; half < 32; half += 16) {
                    // half of chunk c's products for output q + o
                    const auto x = [&](int c, int o) {
                        return _mm_maddubs_epi16(load(a + 32 * c + half), load(w + 128 * c + 32 * o + half));
                    };
                    __m128i x0 = x(0, 0), x1 = x(0, 1), x2 = x(0, 2), x3 = x(0, 3);
                    for (int c = 1; c < G; ++c) {
                        x0 = _mm_add_epi16(x0, x(c, 0));
                        x1 = _mm_add_epi16(x1, x(c, 1));
                        x2 = _mm_add_epi16(x2, x(c, 2));
                        x3 = _mm_add_epi16(x3, x(c, 3));
                    }
                    add(lo0, hi0, x0); add(lo1, hi1, x1); add(lo2, hi2, x2); add(lo3, hi3, x3);
                }
            const __m128i d = _mm_hadd_epi32(_mm_hadd_epi32(total(lo0, hi0), total(lo1, hi1)),
                                             _mm_hadd_epi32(total(lo2, hi2), total(lo3, hi3)));
            below |= tail4<true>(h2_i8 + q, d, t.l2_b + q, t.ics2 + q) << q;
        }
    });
    // L3, four outputs a register, from four of L2's bytes at a time
    const __m128i h2 = _mm_loadl_epi64((const __m128i*)h2_i8), in0 = _mm_shuffle_epi32(h2, 0x00), in1 = _mm_shuffle_epi32(h2, 0x55);
    const int8_t* const w0 = t.l3_block(0, below);
    const int8_t* const w1 = t.l3_block(1, below);
    for (int o = 0; o < NNUE_L3; o += 4) {
        const auto four = [&](__m128i in, const int8_t* w) { return _mm_madd_epi16(_mm_maddubs_epi16(in, load(w + 4 * o)), ones); };
        tail4<false>(h3_i8 + o, _mm_add_epi32(four(in0, w0), four(in1, w1)), t.l3_b + o, t.ics3 + o);
    }
    return bias_add(t.out_b, dot_i8(t.out_w, h3_i8, NNUE_L3), t.icso);
#elif defined(LK_NEON)
    // L2Layout::Chunk32: the outputs' weights for a chunk of 32 inputs lie side by side
    int32x4_t s[NNUE_L2] = {};
    const int8_t* w = t.l2_w;
    for (int i = 0; i < INPUTS; i += 32, w += 32 * NNUE_L2) dot_rows(s, w, 32, h_i8 + i, 32);
    const auto sums = [&](int o) {
        return bias4(vpaddq_s32(vpaddq_s32(s[o], s[o + 1]), vpaddq_s32(s[o + 2], s[o + 3])), t.l2_b + o, t.ics2 + o);
    };
    const float32x4_t z0 = sums(0), z1 = sums(4);
    const uint32x4_t bits = {1, 2, 4, 8};
    const auto signs = [&](float32x4_t z) { return vaddvq_u32(vandq_u32(vcltzq_f32(z), bits)); };
    const unsigned below = signs(z0) | signs(z1) << 4;
    // L3, four outputs a register, from four of L2's bytes at a time
    const uint32x2_t h2 = vreinterpret_u32_u8(square8(vabsq_f32(z0), vabsq_f32(z1)));
    const int8x16_t in0 = vreinterpretq_s8_u32(vdupq_lane_u32(h2, 0)), in1 = vreinterpretq_s8_u32(vdupq_lane_u32(h2, 1));
    const int8_t* const w0 = t.l3_block(0, below);
    const int8_t* const w1 = t.l3_block(1, below);
    for (int o = 0; o < NNUE_L3; o += 8) {
        const auto four = [&](int k) {
            const int32x4_t d = dot4(dot4(vdupq_n_s32(0), vld1q_s8(w0 + 4 * k), in0), vld1q_s8(w1 + 4 * k), in1);
            return vmaxq_f32(bias4(d, t.l3_b + k, t.ics3 + k), vdupq_n_f32(0.0f));
        };
        vst1_u8(h3_i8 + o, square8(four(o), four(o + 4)));
    }
    int32x4_t d[1] = {};
    dot_rows(d, t.out_w, NNUE_L3, h3_i8, NNUE_L3);
    return bias_add(t.out_b, vaddvq_s32(d[0]), t.icso);
#else
    // Any other CPU, x86-64 without SSE4.1 among them
    unsigned below = 0;
    for (int o = 0; o < NNUE_L2; ++o) {
        const float z = bias_add(t.l2_b[o], dot_i8(t.l2_w + o * INPUTS, h_i8, INPUTS), t.ics2[o]);
        below |= unsigned(z < 0.0f) << o;
        h2_i8[o] = round_u8(clip01(std::fabs(z)) * 127.0f);
    }
    const int8_t* const w0 = t.l3_block(0, below);
    const int8_t* const w1 = t.l3_block(1, below);
    for (int o = 0; o < NNUE_L3; ++o) {
        int32_t d = 0;
        for (int k = 4 * o; k < 4 * o + 4; ++k) d += w0[k] * h2_i8[k & 3] + w1[k] * h2_i8[4 + (k & 3)];
        h3_i8[o] = round_u8(clip01(bias_add(t.l3_b[o], d, t.ics3[o])) * 127.0f);
    }
    return bias_add(t.out_b, dot_i8(t.out_w, h3_i8, NNUE_L3), t.icso);
#endif
}

float forward_int8(const Lane* acc_stm, const Lane* acc_nstm, const TailView& t) {
    return forward_int8_impl<false>(acc_stm, acc_nstm, nullptr, t);
}

float forward_int8_rel(const Lane* acc_stm, const Lane* acc_nstm, const RelLanes& rel, const TailView& t) {
    return forward_int8_impl<true>(acc_stm, acc_nstm, &rel, t);
}

} // namespace

#if defined(LK_AVX512VNNI)
#define LK_L2_LAYOUT L2Layout::Chunk64
#elif defined(LK_L2_GROUPS)
#define LK_L2_LAYOUT L2Layout::Groups
#elif defined(LK_AVX2) || defined(LK_NEON)
#define LK_L2_LAYOUT L2Layout::Chunk32
#else
#define LK_L2_LAYOUT L2Layout::OutputMajor
#endif

#if defined(LK_DISPATCH)
constinit const Kernels kernels = {
#else
constexpr Kernels kernels = {
#endif
    LK_NAME, LK_L2_LAYOUT,
    &update_lanes, &refresh_cached,
    &forward_int8, &bias_add,
    &rel_rows, &forward_int8_rel,
};

} // namespace luminex::nnue::LK_NAMESPACE

#undef LK_X86
#undef LK_AVX512
#undef LK_AVX512VNNI
#undef LK_AVX2
#undef LK_AVXVNNI
#undef LK_NEON
#undef LK_DOTPROD
#undef LK_NAME
#undef LK_ID
#undef LK_DISPATCH
#undef LK_SSE2_LANES
#undef LK_SSE41
#undef LK_L2_GROUPS
#undef LK_L2_LAYOUT
#undef LANEV

#endif  // !LUMINEX_NNUE_DISPATCH || LK_NAMESPACE
