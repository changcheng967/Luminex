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

// Compile-time cap on L1 width (the runtime L1, read from the net, may be
// smaller). The accumulator lanes and the dense input are sized from it.
inline constexpr int NNUE_L1_MAX = 1024;
// The widest L2 and L3 a net may have (load() checks it). The dense layers'
// buffers are sized from it.
inline constexpr int NNUE_DENSE_MAX = 64;
// The largest activation byte a dense layer reads (SCReLU's window top, x127). The int16 sums of the AVX2
// kernels are exact up to it, and arrange_tails pairs L2's input chunks from it (L2Layout::Pairs).
inline constexpr int NNUE_ACT_MAX = 127;
// Feature weights and accumulator lanes are int16 at this scale: SCReLU's
// window [0, 1] is lanes [0, 2048], and int16 holds sums up to 16.0 window
// units in magnitude. The updates wrap rather than saturate, so a lane is
// exact whenever its sum fits (DeltaRows).
// The trainer's QAT rounds to the same grid (FT_GRID in Luminex-NNUE's
// trainer/resident_train.py, and that repository's CI checks the two agree).
inline constexpr float NNUE_FT_SCALE = 2048.0f;

// How a kernel set wants L2's int8 weights (2*L1 inputs x L2 outputs)
// arranged. The file stores them output-major.
enum class L2Layout : uint8_t {
    OutputMajor,   // as stored: row o holds output o's 2*L1 weights
    Chunk32,       // AVX2 with AVX-512 or AVX-VNNI, and NEON: per 32-input chunk, the L2 outputs' 32 weights each
    Pairs,         // AVX2 alone and SSE4.1: 32-input chunks in pairs (TailView::l2_slot), in vpackuswb's order, four outputs a pass
    ByInput4,      // AVX-512 VNNI with L2 = 16: per 4 inputs, the 16 outputs' 4 weights each
};

// One dense tail as the kernels read it, pointing into nnue.cpp's DenseTail:
// int8 weights in the layout the kernel set asked for (l2_by_input and
// l3_batched say which it got), float biases, the factors that scale each output's dot,
// or for LNN1 nets the float weights instead.
struct TailView {
    const int8_t* l2_w = nullptr;
    const int8_t* l3_w = nullptr;
    const int8_t* out_w = nullptr;
    const float* l2_b = nullptr;
    const float* l3_b = nullptr;
    const float* l2_wf = nullptr;   // LNN1 float weights
    const float* l3_wf = nullptr;
    const float* out_wf = nullptr;
    // 1 / (s x 127) for each output of L2 and L3 (one scale per row in LNR8 nets, the layer's in
    // LNI8 / LNB8), and for the output
    const float* ics2 = nullptr;
    const float* ics3 = nullptr;
    float icso = 1.0f;
    float out_b = 0.0f;
    bool l2_by_input = false;
    bool l3_batched = false;
    // Pairs: each 32-input chunk's slot in the activation bytes the kernel reads (slots 2k and 2k + 1 are pair
    // k), and the number of pairs. The slots after the pairs hold one chunk each
    const uint8_t* l2_slot = nullptr;
    int l2_pairs = 0;
};

// One side of a child accumulator, from its parent's lanes and the feature
// rows its move changes: parent + add0 - sub0, then - sub1 and + add1 where
// given (a capture has sub1, castling both), in wrapping int16 arithmetic: the
// exact sum whenever it fits int16, whatever a partial sum did on the way.
struct DeltaRows {
    const int16_t* parent;
    int16_t* child;
    const int16_t* add0;
    const int16_t* sub0;
    const int16_t* sub1;   // or nullptr
    const int16_t* add1;   // or nullptr (only given with sub1)
};

// gen768t's relation lanes for the forward pass (docs/NNUE.md, V5-GEN768T section 3): lane l < T of each
// side's piece-square lanes is read as the saturating int16 sum lane + clamp(rel[l], -NNUE_REL_L,
// NNUE_REL_L) * 2^rs. SCReLU reads a lane only through clamp(a, 0, 1), so a sum that saturates activates
// as the exact one would. rs is at most 6, so the shifted term itself fits int16.
inline constexpr int NNUE_REL_L = 511;
struct RelLanes {
    const int16_t* stm;    // the side to move's relation lanes, T of them
    const int16_t* nstm;   // the other side's
    int T;                 // a multiple of 64, at most L1
    int rs;                // a relation step is 2^rs units of the feature grid
};

// A kernel set. n is the lane count (L1, a multiple of 32).
struct Kernels {
    const char* name;      // the level: avx512vnni, avx512, avxvnni, avx2, base, dotprod
    L2Layout l2_layout;
    bool l3_batched;       // reads L3 interleaved for batched VNNI when L2 = 16 and L3 % 4 = 0
    int rel_block;         // lanes a block of the arranged relation rows (rel_rows), 0: rows as the file has them
    // lanes = the int16-clamped bias, then + rows[0], + rows[1], ... in
    // wrapping int16 arithmetic (exact whenever the sum fits)
    void (*refresh_lanes)(int16_t* lanes, const int32_t* bias, const int16_t* const* rows, int nrows, int n);
    // jobs[0..njobs) as DeltaRows describes
    void (*update_lanes)(const DeltaRows* jobs, int njobs, int n);
    // exact int32 sums: entry -= sub rows, entry += add rows, then lanes = entry
    // saturated to int16
    void (*refresh_cached)(int32_t* entry, const int16_t* const* sub, int nsub,
                           const int16_t* const* add, int nadd, int16_t* lanes, int n);
    // The forward pass of an int8 tail (LNI8/LNB8/LNR8) or a float one (LNN1)
    // from the side to move's and the other side's lanes: the output before
    // the x300 and rounding. act_nonzero, if given, gains the number of
    // nonzero L1 activations (NNUE_PROFILE).
    float (*forward_int8)(const int16_t* stm, const int16_t* nstm, const TailView& t,
                          int L1, int L2, int L3, long long* act_nonzero);
    float (*forward_float)(const int16_t* stm, const int16_t* nstm, const TailView& t,
                           int L1, int L2, int L3);
    // b + d * s rounded once, as one FMA: how the int8 tail adds a layer's
    // bias to its integer dot d scaled by s. Exposed so nnuecheck can test the
    // base level's software version against hardware FMA.
    float (*bias_add)(float b, int32_t d, float s);
    // gen768t's relation lanes (T of them, a multiple of 64): child = parent + the
    // table's rows add[0..na) - its rows sub[0..ns), T int8 weights a row, summed
    // in int16 (the sums never overflow: at most 248 relation rows and gen768w's 7
    // of |q| <= 127 are kept in them). Where rel_block = B is not 0 the rows are arranged first
    // (arrange_relations in nnue.cpp): in each block of B lanes, byte 2j holds lane
    // j and byte 2j + 1 lane B / 2 + j, each plus 128
    void (*rel_rows)(const int16_t* parent, int16_t* child, const int8_t* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns, int T);
    // forward_int8 for an LNT8 net: lanes 0..T-1 read with the relation term
    // (RelLanes). A separate entry keeps the relation term out of the other
    // formats' forward pass.
    float (*forward_int8_rel)(const int16_t* stm, const int16_t* nstm, const RelLanes& rel, const TailView& t,
                              int L1, int L2, int L3, long long* act_nonzero);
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
// Every level computes the same evaluation, bit for bit, for int8 nets:
// - The integer dot products are exact everywhere (the AVX2 level's paired
//   int16 sums in L2 too: see the kernel). AVX2's vpmaddubsw adds
//   pairs of uint8 x int8 products with int16 saturation, which would differ
//   from VNNI's vpdpbusd (no intermediate saturation) for activations up to
//   255, but the activations are quantized to [0, 127] (ACT_MAX below), so a
//   pair is at most 2 * 127 * 128 = 32512 in magnitude and never saturates.
//   The int32 sums cannot overflow (2*L1 * 127 * 128 < 2^25), so every order
//   of adding them gives the same total.
// - The float steps between layers are the same operations in the same order
//   at every level. The one place compilers differ is the bias add,
//   b + d * s: GCC and Clang contract it into one FMA (one rounding) wherever
//   the target has FMA, so builds without FMA rounded it twice. The dispatch
//   build makes it explicit at every level, one rounding (bias_add below):
//   hardware FMA from AVX2 up and on 64-bit ARM, which always has it, an exact
//   software version at x86-64's base level and in a build for x86-64-v2. It
//   matches the contracted builds (OpenBench's included).
// - The accumulator lanes add and subtract rows with wrapping int16 arithmetic
//   at every level, the SIMD ones and the portable scalar loops alike, so the
//   lanes are the same everywhere bit for bit, and exact whenever the sum fits
//   int16 ("accumulator lanes" below).
// Float (LNN1) nets sum in a different order per level and are not exact
// across levels.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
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
#define LK_L2_PAIRS 1          // L2 over paired input chunks (L2Layout::Pairs): AVX2 alone, which Zen 2 runs, and SSE4.1
#endif

namespace luminex::nnue::LK_NAMESPACE {
namespace {

constexpr float FT_WINV = 1.0f / NNUE_FT_SCALE;
// The largest quantized activation. vpmaddubsw is exact only while two
// products fit int16: 2 * ACT_MAX * 128 <= 32767.
constexpr int ACT_MAX = NNUE_ACT_MAX;
static_assert(2 * ACT_MAX * 128 <= 32767, "AVX2's vpmaddubsw would saturate and differ from VNNI");
// The paired L2 kernel's low-byte sums: at most one term a slot (AVX2) or two (SSE4.1, a slot's halves), each in
// [0, 255], must stay below 2^15.
static_assert(2 * NNUE_L1_MAX / 16 * 255 <= 32767, "the paired L2 kernel's low-byte sums would not fit int16");

inline float clip01(float x) { float c = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); return c * c; }

// SCReLU's activation byte from an accumulator lane in 16-bit integer steps.
// The float steps give round(c^2 * 127 / 2^22) for the lane clamped to
// c in [0, 2048]: c^2 is exact in a float, the x127 rounds once, and no c
// lands on or next to a half. Here c is clamped to [0, 2047] (2047 and 2048
// both give 127). v = c^2 / 64 comes from the high half of (c << 5)^2, and
// round(v * 127 / 2^16) is (the high half of v * 254, plus 1) / 2. Dropping
// c^2's low 6 bits moves the result by less than 0.002, which changes it for
// c = 340 only (exact value 3.50027), so a comparison adds its 1. The
// static_assert checks every c, so the SIMD versions below, which take these
// steps lane by lane, give the float steps' bytes.
constexpr int screlu_i16(int x) {
    const int c = x < 0 ? 0 : (x > 2047 ? 2047 : x);
    const unsigned a = unsigned(c) << 5, v = (a * a) >> 16, h = (v * 254u) >> 16;
    return int((h + 1) >> 1) + (c == 340);
}
constexpr bool screlu_i16_exact() {
    for (int c = 0; c <= int(NNUE_FT_SCALE); ++c)
        if (screlu_i16(c) != int((static_cast<long long>(c) * c * 127 + (1 << 21)) >> 22)) return false;
    return true;
}
static_assert(screlu_i16_exact(), "the 16-bit SCReLU must equal round(c^2 * 127 / 2^22) for every c");

#if defined(LK_AVX2)
// screlu_i16 on 16 lanes
inline __m256i screlu_i16_256(__m256i x) {
    const __m256i c = _mm256_min_epi16(_mm256_max_epi16(x, _mm256_setzero_si256()), _mm256_set1_epi16(2047));
    const __m256i a = _mm256_slli_epi16(c, 5);
    const __m256i h = _mm256_mulhi_epu16(_mm256_mulhi_epu16(a, a), _mm256_set1_epi16(254));
    const __m256i y = _mm256_avg_epu16(h, _mm256_setzero_si256());
    return _mm256_sub_epi16(y, _mm256_cmpeq_epi16(c, _mm256_set1_epi16(340)));
}
#endif
#if defined(LK_AVX512)
// screlu_i16 on 32 lanes
inline __m512i screlu_i16_512(__m512i x) {
    const __m512i c = _mm512_min_epi16(_mm512_max_epi16(x, _mm512_setzero_si512()), _mm512_set1_epi16(2047));
    const __m512i a = _mm512_slli_epi16(c, 5);
    const __m512i h = _mm512_mulhi_epu16(_mm512_mulhi_epu16(a, a), _mm512_set1_epi16(254));
    const __m512i y = _mm512_avg_epu16(h, _mm512_setzero_si512());
    return _mm512_mask_add_epi16(y, _mm512_cmpeq_epi16_mask(c, _mm512_set1_epi16(340)), y, _mm512_set1_epi16(1));
}
#endif
#if defined(LK_SSE41)
// screlu_i16 on 8 lanes
inline __m128i screlu_i16_128(__m128i x) {
    const __m128i c = _mm_min_epi16(_mm_max_epi16(x, _mm_setzero_si128()), _mm_set1_epi16(2047));
    const __m128i a = _mm_slli_epi16(c, 5);
    const __m128i h = _mm_mulhi_epu16(_mm_mulhi_epu16(a, a), _mm_set1_epi16(254));
    const __m128i y = _mm_avg_epu16(h, _mm_setzero_si128());
    return _mm_sub_epi16(y, _mm_cmpeq_epi16(c, _mm_set1_epi16(340)));
}
#endif
#if defined(LK_NEON)
// The same byte in NEON's steps, whose high half of a 16-bit product is the
// signed doubling one, 2ab / 2^16. From a = 16c, v = c^2 / 128 is the rounded
// high half of its square, and v * 127 / 2^15 is (v * 32255 / 2^15 + v / 128)
// / 256, rounded in the narrowing add. Checked for every c, as above, and for
// the a of 32767 that a saturating shift gives from c = 2048 up.
constexpr int screlu_neon(int a) {
    const int v = (2 * a * a + 32768) >> 16;
    return (((2 * v * 32255 + 32768) >> 16) + (v >> 7) + 128) >> 8;
}
constexpr bool screlu_neon_exact() {
    for (int c = 0; c < int(NNUE_FT_SCALE); ++c)
        if (screlu_neon(16 * c) != screlu_i16(c)) return false;
    return screlu_neon(32767) == ACT_MAX;
}
static_assert(screlu_neon_exact(), "NEON's SCReLU must equal round(c^2 * 127 / 2^22) for every c");
// 16 times 8 lanes clamped to the window. The saturating shift is the shorter
// way, but the base level is also what Android's emulators run, and their ARM
// translators take many times a plain instruction's time for it.
inline int16x8_t window16(int16x8_t x) {
#if defined(LK_DOTPROD)
    return vmaxq_s16(vqshlq_n_s16(x, 4), vdupq_n_s16(0));
#else
    return vshlq_n_s16(vminq_s16(vmaxq_s16(x, vdupq_n_s16(0)), vdupq_n_s16(2047)), 4);
#endif
}
// screlu_neon on 16 lanes
inline uint8x16_t screlu_neon_16(int16x8_t x0, int16x8_t x1) {
    const int16x8_t a0 = window16(x0), a1 = window16(x1);
    const int16x8_t v0 = vqrdmulhq_s16(a0, a0), v1 = vqrdmulhq_s16(a1, a1);
    const int8x8_t y0 = vraddhn_s16(vqrdmulhq_n_s16(v0, 32255), vshrq_n_s16(v0, 7));
    return vreinterpretq_u8_s8(vraddhn_high_s16(y0, vqrdmulhq_n_s16(v1, 32255), vshrq_n_s16(v1, 7)));
}
#endif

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
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline __m256 screlu8(__m256 x, __m256 z, __m256 one) {
    __m256 c = _mm256_min_ps(_mm256_max_ps(x, z), one);
    return _mm256_mul_ps(c, c);
}
// Quantize 8 floats ([0,1]) to 8 uint8 ([0,127]), stored contiguously at dst.
inline void quant8(const float* h, uint8_t* dst, __m256 scale127) {
    __m256i i32 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(h), scale127));
    __m128i lo = _mm256_castsi256_si128(i32);
    __m128i hi = _mm256_extracti128_si256(i32, 1);
    __m128i i16 = _mm_packs_epi32(lo, hi);        // 8 int16 (in-order)
    __m128i i8 = _mm_packus_epi16(i16, i16);      // 16 uint8 (low 8 = ours)
    _mm_storel_epi64((__m128i*)dst, i8);
}
// Eight outputs' float steps after their integer dots d: h = clip01(bias_add(b, d, s)), lane by lane. The FMA
// is bias_add's single rounding (AVX2 has FMA: explicit in the dispatch build, the compilers' contraction
// otherwise), and max, min and the square are clip01's, so each lane equals the scalar steps bit for bit.
inline void tail8(__m256i d, const float* b, const float* s, float* h) {
    const __m256 x = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_loadu_ps(s), _mm256_loadu_ps(b));
    const __m256 c = _mm256_min_ps(_mm256_max_ps(x, _mm256_setzero_ps()), _mm256_set1_ps(1.0f));
    _mm256_storeu_ps(h, _mm256_mul_ps(c, c));
}
// 32 uint8 x int8 products, summed in fours into 8 int32 lanes and added to acc.
inline __m256i dpbusd256(__m256i acc, __m256i a, __m256i w) {
#if defined(LK_AVXVNNI)
    return _mm256_dpbusd_avx_epi32(acc, a, w);    // VEX VPDPBUSD: one instruction
#else
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p16 = _mm256_maddubs_epi16(a, w);     // a(uint8) x w(int8) gives 16 int16, exact (see ACT_MAX)
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#endif
}
// int8 dot product over n bytes: sum(w_signed[i] * a_unsigned[i]) as int32. Handles
// any n (SIMD for multiples of 32, scalar tail for the remainder, e.g. L2=16 inputs).
inline int32_t dot_i8(const int8_t* w, const uint8_t* a, int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32)
        acc = dpbusd256(acc, _mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(w + i)));
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_hadd_epi32(_mm_add_epi32(lo, hi), _mm_setzero_si128());
    int32_t sum = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
    for (; i < n; ++i) sum += (int32_t)w[i] * (int32_t)a[i];
    return sum;
}
#endif
#if defined(LK_AVX512VNNI)
// VPDPBUSD: 64 uint8 x int8 products summed into 16 int32 lanes per instruction.
inline int32_t dot_i8_vnni(const int8_t* w, const uint8_t* a, int n) {
    // Four independent accumulator chains, as one chain would wait on each
    // vpdpbusd's latency. Integer adds are associative, so the sum is exact.
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512(),
            acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
    int i = 0;
    for (; i + 256 <= n; i += 256) {
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512((const __m512i*)(a + i)),       _mm512_loadu_si512((const __m512i*)(w + i)));
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512((const __m512i*)(a + i + 64)),  _mm512_loadu_si512((const __m512i*)(w + i + 64)));
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512((const __m512i*)(a + i + 128)), _mm512_loadu_si512((const __m512i*)(w + i + 128)));
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512((const __m512i*)(a + i + 192)), _mm512_loadu_si512((const __m512i*)(w + i + 192)));
    }
    for (; i + 64 <= n; i += 64)
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512((const __m512i*)(a + i)), _mm512_loadu_si512((const __m512i*)(w + i)));
    __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    int32_t sum = _mm512_reduce_add_epi32(acc);
    for (; i < n; ++i) sum += (int32_t)w[i] * (int32_t)a[i];
    return sum;
}
// Small-n dot for L3 and the output (n up to 64): one VPDPBUSD over
// zero-extended inputs, then reduce.
inline int32_t dot_i8_vnni_small(const int8_t* w, const uint8_t* a, int n) {
    __m512i av, wv;
    if (n <= 8) {
        av = _mm512_zextsi128_si512(_mm_loadl_epi64((const __m128i*)a));
        wv = _mm512_zextsi128_si512(_mm_loadl_epi64((const __m128i*)w));
    } else if (n <= 16) {
        av = _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i*)a));
        wv = _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i*)w));
    } else if (n <= 32) {
        av = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i*)a));
        wv = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i*)w));
    } else {  // 32 < n <= 64: load full 64 bytes (caller guarantees bounds).
        av = _mm512_loadu_si512((const void*)a);
        wv = _mm512_loadu_si512((const void*)w);
    }
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), av, wv);
    return _mm512_reduce_add_epi32(acc);
}
#endif

#if defined(LK_SSE2_LANES)
// 16 uint8 x int8 products, summed in fours into 4 int32 lanes and added to acc.
inline __m128i dpbusd128(__m128i acc, __m128i a, __m128i w) {
#if defined(__SSSE3__)
    __m128i p16 = _mm_maddubs_epi16(a, w);        // exact, as dpbusd256's (see ACT_MAX)
    return _mm_add_epi32(acc, _mm_madd_epi16(p16, _mm_set1_epi16(1)));
#else
    // SSE2: widen both to int16 (zero- and sign-extended), then pmaddwd
    const __m128i zero = _mm_setzero_si128();
    const __m128i alo = _mm_unpacklo_epi8(a, zero), ahi = _mm_unpackhi_epi8(a, zero);
    const __m128i wlo = _mm_srai_epi16(_mm_unpacklo_epi8(w, w), 8), whi = _mm_srai_epi16(_mm_unpackhi_epi8(w, w), 8);
    return _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(alo, wlo), _mm_madd_epi16(ahi, whi)));
#endif
}
inline int32_t hsum128(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));   // + the other 64-bit half
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));   // + the neighbouring lane
    return _mm_cvtsi128_si32(v);
}
// int8 dot product over n bytes, 16 at a time, a scalar tail for the rest.
inline int32_t dot_i8_128(const int8_t* w, const uint8_t* a, int n) {
    __m128i acc = _mm_setzero_si128();
    int i = 0;
    for (; i + 16 <= n; i += 16)
        acc = dpbusd128(acc, _mm_loadu_si128((const __m128i*)(a + i)), _mm_loadu_si128((const __m128i*)(w + i)));
    int32_t sum = hsum128(acc);
    for (; i < n; ++i) sum += (int32_t)w[i] * (int32_t)a[i];
    return sum;
}
#endif

#if defined(LK_SSE41)
// Four outputs' bytes for the next layer from their integer dots d: clip01(bias_add(b, d, s)) x 127 to the nearest
// integer, ties to even, the scalar steps lane by lane. The product and the sum of bias_add run in double. Where a
// sum lies halfway between two floats, which the scalar steps take care of, all four go through them.
inline void tail4(uint8_t* out, __m128i d, const float* b, const float* s) {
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
    const __m128 c = _mm_min_ps(_mm_max_ps(x, _mm_setzero_ps()), _mm_set1_ps(1.0f));
    const __m128i q = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(c, c), _mm_set1_ps(127.0f)));
    const int32_t bytes = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(q, q), q));
    std::memcpy(out, &bytes, 4);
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
// Four outputs' float steps after their dots (s, four lanes an output): clip01(bias_add(b, d, f)) x 127 to the
// nearest integer, ties to even, the scalar path's steps lane by lane (the FMA is bias_add's one rounding).
inline int32x4_t tail4(const int32x4_t* s, const float* b, const float* f) {
    const int32x4_t d = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
    const float32x4_t x = vfmaq_f32(vld1q_f32(b), vcvtq_f32_s32(d), vld1q_f32(f));
    const float32x4_t c = vminq_f32(vmaxq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
    return vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(c, c), 127.0f));
}
// Eight outputs' bytes for the next layer
inline void tail8(uint8_t* out, const int32x4_t* s, const float* b, const float* f) {
    vst1_u8(out, vqmovun_s16(vcombine_s16(vmovn_s32(tail4(s, b, f)), vmovn_s32(tail4(s + 4, b + 4, f + 4)))));
}
#endif

// ---- accumulator lanes ----
// The lanes are kept modulo 2^16: rows are added and subtracted with wrapping
// int16 arithmetic at every level, so a lane equals the exact sum of the bias
// and its rows whenever that sum fits int16 (up to 16.0 in magnitude on the
// x2048 grid), in whatever order the rows came and however far a partial sum
// strayed on the way. Saturating per row would clip such a partial sum and
// leave the lane wrong for the rest of the line. A sum that does not fit
// wraps, and the lane is exact again once the sum is back in range. The cached
// refresh's int32 entries are exact and saturate only on their copy into the
// lanes (store_saturated).

// Add one feature row to a perspective's lanes (wrapping int16).
inline void add_row(int16_t* acc, const int16_t* w, int n) {
#if defined(LK_AVX512)
    for (int l = 0; l < n; l += 32)
        _mm512_storeu_si512((__m512i*)(acc + l), _mm512_add_epi16(
            _mm512_loadu_si512((const __m512i*)(acc + l)),
            _mm512_loadu_si512((const __m512i*)(w + l))));
#elif defined(LK_AVX2)
    for (int l = 0; l < n; l += 16)
        _mm256_storeu_si256((__m256i*)(acc + l), _mm256_add_epi16(
            _mm256_loadu_si256((const __m256i*)(acc + l)),
            _mm256_loadu_si256((const __m256i*)(w + l))));
#elif defined(LK_SSE2_LANES)
    for (int l = 0; l < n; l += 8)
        _mm_storeu_si128((__m128i*)(acc + l), _mm_add_epi16(
            _mm_loadu_si128((const __m128i*)(acc + l)),
            _mm_loadu_si128((const __m128i*)(w + l))));
#else
    // int arithmetic, then the conversion to int16_t keeps it modulo 2^16 (C++20)
    for (int l = 0; l < n; ++l) acc[l] = int16_t(int(acc[l]) + int(w[l]));
#endif
}

// One perspective of a child accumulator, written in a single pass from the
// parent's lanes: +add0 -sub0, then -sub1 (S1), then +add1 (A1), all wrapping
// int16, so every level (and the portable scalar build) gives the same lanes
// bit for bit, and the exact sum whenever it fits.
template <bool S1, bool A1>
inline void delta_rows(const int16_t* parent, int16_t* child, const int16_t* add0,
                       const int16_t* sub0, const int16_t* sub1, const int16_t* add1, int n) {
#if defined(LK_AVX512)
    for (int l = 0; l < n; l += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(parent + l));
        v = _mm512_add_epi16(v, _mm512_loadu_si512((const __m512i*)(add0 + l)));
        v = _mm512_sub_epi16(v, _mm512_loadu_si512((const __m512i*)(sub0 + l)));
        if constexpr (S1) v = _mm512_sub_epi16(v, _mm512_loadu_si512((const __m512i*)(sub1 + l)));
        if constexpr (A1) v = _mm512_add_epi16(v, _mm512_loadu_si512((const __m512i*)(add1 + l)));
        _mm512_storeu_si512((__m512i*)(child + l), v);
    }
#elif defined(LK_AVX2)
    for (int l = 0; l < n; l += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(parent + l));
        v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(add0 + l)));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(sub0 + l)));
        if constexpr (S1) v = _mm256_sub_epi16(v, _mm256_loadu_si256((const __m256i*)(sub1 + l)));
        if constexpr (A1) v = _mm256_add_epi16(v, _mm256_loadu_si256((const __m256i*)(add1 + l)));
        _mm256_storeu_si256((__m256i*)(child + l), v);
    }
#elif defined(LK_SSE2_LANES)
    for (int l = 0; l < n; l += 8) {
        __m128i v = _mm_loadu_si128((const __m128i*)(parent + l));
        v = _mm_add_epi16(v, _mm_loadu_si128((const __m128i*)(add0 + l)));
        v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(sub0 + l)));
        if constexpr (S1) v = _mm_sub_epi16(v, _mm_loadu_si128((const __m128i*)(sub1 + l)));
        if constexpr (A1) v = _mm_add_epi16(v, _mm_loadu_si128((const __m128i*)(add1 + l)));
        _mm_storeu_si128((__m128i*)(child + l), v);
    }
#else
    for (int l = 0; l < n; ++l) {
        int v = int(parent[l]) + int(add0[l]) - int(sub0[l]);
        if constexpr (S1) v -= int(sub1[l]);
        if constexpr (A1) v += int(add1[l]);
        child[l] = int16_t(v);   // modulo 2^16, as the SIMD levels wrap
    }
#endif
}

// Lanes of an empty board: the FT bias, clamped to int16.
inline void init_bias(int16_t* acc, const int32_t* bias, int n) {
#if defined(LK_AVX512)
    {   // inputs clamped to the int16 range first, so the saturating
        // conversion is exact
        const __m512i lo32 = _mm512_set1_epi32(-32768), hi32 = _mm512_set1_epi32(32767);
        for (int l = 0; l < n; l += 32) {
            __m512i b0 = _mm512_min_epi32(hi32, _mm512_max_epi32(lo32, _mm512_loadu_si512((const __m512i*)&bias[l])));
            __m512i b1 = _mm512_min_epi32(hi32, _mm512_max_epi32(lo32, _mm512_loadu_si512((const __m512i*)&bias[l + 16])));
            _mm256_storeu_si256((__m256i*)(acc + l),      _mm512_cvtsepi32_epi16(b0));
            _mm256_storeu_si256((__m256i*)(acc + l + 16), _mm512_cvtsepi32_epi16(b1));
        }
    }
#else
    for (int l = 0; l < n; ++l)
        acc[l] = int16_t(bias[l] < -32768 ? -32768 : (bias[l] > 32767 ? 32767 : bias[l]));
#endif
}

inline void add_row_i32(int32_t* acc, const int16_t* w, int n) {
#if defined(LK_AVX512)
    for (int l = 0; l < n; l += 16)
        _mm512_storeu_si512((__m512i*)(acc + l), _mm512_add_epi32(
            _mm512_loadu_si512((const __m512i*)(acc + l)),
            _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(w + l)))));
#elif defined(LK_AVX2)
    for (int l = 0; l < n; l += 8)
        _mm256_storeu_si256((__m256i*)(acc + l), _mm256_add_epi32(
            _mm256_loadu_si256((const __m256i*)(acc + l)),
            _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + l)))));
#else
    for (int l = 0; l < n; ++l) acc[l] += w[l];
#endif
}
inline void sub_row_i32(int32_t* acc, const int16_t* w, int n) {
#if defined(LK_AVX512)
    for (int l = 0; l < n; l += 16)
        _mm512_storeu_si512((__m512i*)(acc + l), _mm512_sub_epi32(
            _mm512_loadu_si512((const __m512i*)(acc + l)),
            _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(w + l)))));
#elif defined(LK_AVX2)
    for (int l = 0; l < n; l += 8)
        _mm256_storeu_si256((__m256i*)(acc + l), _mm256_sub_epi32(
            _mm256_loadu_si256((const __m256i*)(acc + l)),
            _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(w + l)))));
#else
    for (int l = 0; l < n; ++l) acc[l] -= w[l];
#endif
}
// int32 lanes to int16 lanes with signed saturation.
inline void store_saturated(int16_t* dst, const int32_t* src, int n) {
#if defined(LK_AVX512)
    for (int l = 0; l < n; l += 16)
        _mm256_storeu_si256((__m256i*)(dst + l),
            _mm512_cvtsepi32_epi16(_mm512_loadu_si512((const __m512i*)(src + l))));
#elif defined(LK_AVX2)
    for (int l = 0; l < n; l += 16) {
        __m256i lo = _mm256_loadu_si256((const __m256i*)(src + l));
        __m256i hi = _mm256_loadu_si256((const __m256i*)(src + l + 8));
        // packs works per 128-bit half: reorder the 64-bit quarters back
        __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
        _mm256_storeu_si256((__m256i*)(dst + l), p);
    }
#else
    for (int l = 0; l < n; ++l) dst[l] = int16_t(src[l] < -32768 ? -32768 : (src[l] > 32767 ? 32767 : src[l]));
#endif
}

// ---- the table's entries ----
void refresh_lanes(int16_t* lanes, const int32_t* bias, const int16_t* const* rows, int nrows, int n) {
    init_bias(lanes, bias, n);
    for (int i = 0; i < nrows; ++i) add_row(lanes, rows[i], n);
}

void update_lanes(const DeltaRows* jobs, int njobs, int n) {
    for (int j = 0; j < njobs; ++j) {
        const DeltaRows& r = jobs[j];
        if (r.add1)
            delta_rows<true, true>(r.parent, r.child, r.add0, r.sub0, r.sub1, r.add1, n);
        else if (r.sub1)
            delta_rows<true, false>(r.parent, r.child, r.add0, r.sub0, r.sub1, nullptr, n);
        else
            delta_rows<false, false>(r.parent, r.child, r.add0, r.sub0, nullptr, nullptr, n);
    }
}

#if defined(LK_AVX512) || defined(LK_AVX2) || defined(LK_NEON) || defined(LK_SSE41)
// R vectors of an entry's int32 lanes from lane l, held in registers through every row of the refresh, so the
// entry is read and written once rather than once a row. Then the int16 lanes, saturated as store_saturated does.
template <int R>
inline void refresh_tile(int32_t* entry, const int16_t* const* sub, int nsub,
                         const int16_t* const* add, int nadd, int16_t* lanes, int l) {
#if defined(LK_AVX512)
    __m512i a[R];
    for (int k = 0; k < R; ++k) a[k] = _mm512_loadu_si512((const void*)(entry + l + 16 * k));
    for (int i = 0; i < nsub; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm512_sub_epi32(a[k], _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(sub[i] + l + 16 * k))));
    for (int i = 0; i < nadd; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm512_add_epi32(a[k], _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(add[i] + l + 16 * k))));
    for (int k = 0; k < R; ++k) {
        _mm512_storeu_si512((void*)(entry + l + 16 * k), a[k]);
        _mm256_storeu_si256((__m256i*)(lanes + l + 16 * k), _mm512_cvtsepi32_epi16(a[k]));
    }
#elif defined(LK_NEON)
    static_assert(R % 2 == 0, "a load of a row's int16 weights serves two vectors");
    int32x4_t a[R];
    for (int k = 0; k < R; ++k) a[k] = vld1q_s32(entry + l + 4 * k);
    for (int i = 0; i < nsub; ++i)
        for (int k = 0; k < R; k += 2) {
            const int16x8_t w = vld1q_s16(sub[i] + l + 4 * k);
            a[k] = vsubw_s16(a[k], vget_low_s16(w));
            a[k + 1] = vsubw_high_s16(a[k + 1], w);
        }
    for (int i = 0; i < nadd; ++i)
        for (int k = 0; k < R; k += 2) {
            const int16x8_t w = vld1q_s16(add[i] + l + 4 * k);
            a[k] = vaddw_s16(a[k], vget_low_s16(w));
            a[k + 1] = vaddw_high_s16(a[k + 1], w);
        }
    for (int k = 0; k < R; k += 2) {
        vst1q_s32(entry + l + 4 * k, a[k]);
        vst1q_s32(entry + l + 4 * k + 4, a[k + 1]);
        vst1q_s16(lanes + l + 4 * k, vqmovn_high_s32(vqmovn_s32(a[k]), a[k + 1]));
    }
#elif defined(LK_SSE41)
    static_assert(R % 2 == 0, "the int16 lanes are packed from pairs of vectors");
    __m128i a[R];
    for (int k = 0; k < R; ++k) a[k] = _mm_loadu_si128((const __m128i*)(entry + l + 4 * k));
    for (int i = 0; i < nsub; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm_sub_epi32(a[k], _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i*)(sub[i] + l + 4 * k))));
    for (int i = 0; i < nadd; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm_add_epi32(a[k], _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i*)(add[i] + l + 4 * k))));
    for (int k = 0; k < R; k += 2) {
        _mm_storeu_si128((__m128i*)(entry + l + 4 * k), a[k]);
        _mm_storeu_si128((__m128i*)(entry + l + 4 * k + 4), a[k + 1]);
        _mm_storeu_si128((__m128i*)(lanes + l + 4 * k), _mm_packs_epi32(a[k], a[k + 1]));
    }
#else
    static_assert(R % 2 == 0, "the int16 lanes are packed from pairs of vectors");
    __m256i a[R];
    for (int k = 0; k < R; ++k) a[k] = _mm256_loadu_si256((const __m256i*)(entry + l + 8 * k));
    for (int i = 0; i < nsub; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm256_sub_epi32(a[k], _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(sub[i] + l + 8 * k))));
    for (int i = 0; i < nadd; ++i)
        for (int k = 0; k < R; ++k)
            a[k] = _mm256_add_epi32(a[k], _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(add[i] + l + 8 * k))));
    for (int k = 0; k < R; k += 2) {
        _mm256_storeu_si256((__m256i*)(entry + l + 8 * k), a[k]);
        _mm256_storeu_si256((__m256i*)(entry + l + 8 * k + 8), a[k + 1]);
        // packs works per 128-bit half: reorder the 64-bit quarters back
        _mm256_storeu_si256((__m256i*)(lanes + l + 8 * k), _mm256_permute4x64_epi64(_mm256_packs_epi32(a[k], a[k + 1]), 0xD8));
    }
#endif
}
#endif

// The int32 sums are exact, so the order of the rows does not matter.
void refresh_cached(int32_t* entry, const int16_t* const* sub, int nsub,
                    const int16_t* const* add, int nadd, int16_t* lanes, int n) {
#if defined(LK_AVX512) || defined(LK_AVX2) || defined(LK_NEON) || defined(LK_SSE41)
#if defined(LK_AVX512)
    constexpr int VW = 16, R = 8;   // int32 lanes a vector, vectors a tile
#elif defined(LK_AVX2)
    constexpr int VW = 8, R = 8;
#elif defined(LK_SSE41)
    constexpr int VW = 4, R = 8;    // of the 16 registers
#else
    constexpr int VW = 4, R = 16;
#endif
    int l = 0;
    for (; l + R * VW <= n; l += R * VW) refresh_tile<R>(entry, sub, nsub, add, nadd, lanes, l);
    for (; l < n; l += 32) refresh_tile<32 / VW>(entry, sub, nsub, add, nadd, lanes, l);   // L1 is a multiple of 32
#else
    for (int i = 0; i < nsub; ++i) sub_row_i32(entry, sub[i], n);
    for (int i = 0; i < nadd; ++i) add_row_i32(entry, add[i], n);
    store_saturated(lanes, entry, n);
#endif
}

// The relation kernel's vector of RELV_BLOCK / 2 int16 lanes and the steps it needs, on every level with vectors
#if defined(LK_AVX512)
#define RELV_BLOCK 64
using RelV = __m512i;
inline RelV relv_load(const void* p) { return _mm512_loadu_si512(p); }
inline void relv_store(void* p, RelV v) { _mm512_storeu_si512(p, v); }
inline RelV relv_set1(int x) { return _mm512_set1_epi16(int16_t(x)); }
inline RelV relv_add(RelV a, RelV b) { return _mm512_add_epi16(a, b); }
inline RelV relv_sub(RelV a, RelV b) { return _mm512_sub_epi16(a, b); }
inline RelV relv_high(RelV a) { return _mm512_srli_epi16(a, 8); }
inline RelV relv_to_high(RelV a) { return _mm512_slli_epi16(a, 8); }
#elif defined(LK_AVX2)
#define RELV_BLOCK 32
using RelV = __m256i;
inline RelV relv_load(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline void relv_store(void* p, RelV v) { _mm256_storeu_si256((__m256i*)p, v); }
inline RelV relv_set1(int x) { return _mm256_set1_epi16(int16_t(x)); }
inline RelV relv_add(RelV a, RelV b) { return _mm256_add_epi16(a, b); }
inline RelV relv_sub(RelV a, RelV b) { return _mm256_sub_epi16(a, b); }
inline RelV relv_high(RelV a) { return _mm256_srli_epi16(a, 8); }
inline RelV relv_to_high(RelV a) { return _mm256_slli_epi16(a, 8); }
#elif defined(LK_SSE2_LANES)
#define RELV_BLOCK 16
using RelV = __m128i;
inline RelV relv_load(const void* p) { return _mm_loadu_si128((const __m128i*)p); }
inline void relv_store(void* p, RelV v) { _mm_storeu_si128((__m128i*)p, v); }
inline RelV relv_set1(int x) { return _mm_set1_epi16(int16_t(x)); }
inline RelV relv_add(RelV a, RelV b) { return _mm_add_epi16(a, b); }
inline RelV relv_sub(RelV a, RelV b) { return _mm_sub_epi16(a, b); }
inline RelV relv_high(RelV a) { return _mm_srli_epi16(a, 8); }
inline RelV relv_to_high(RelV a) { return _mm_slli_epi16(a, 8); }
#else
#define RELV_BLOCK 0
#endif

#if RELV_BLOCK
// R blocks of the relation lanes from lane l, held in registers through every row. Read as 16-bit words, a row's
// block is e + 256 o, where e is a byte of the block's first half of lanes and o one of its second half
// (Kernels::rel_block). w sums the words and h their high bytes, both in wrapping arithmetic, so h is the second
// half's sum and w - 256 h the first half's: one load gives a whole block, and no byte is widened. bias, 128 a
// row, takes the rows' offset out again.
template <int R>
inline void rel_tile(const int16_t* parent, int16_t* child, const int8_t* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns, int T, RelV bias, int l) {
    constexpr int B = RELV_BLOCK;
    RelV w[R], h[R];
    for (int k = 0; k < R; ++k) {
        w[k] = relv_sub(relv_load(parent + l + B * k), bias);
        h[k] = relv_set1(0);
    }
    for (int i = 0; i < na; ++i) {
        const int8_t* row = table + size_t(add[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) {
            const RelV x = relv_load(row + B * k);
            w[k] = relv_add(w[k], x);
            h[k] = relv_add(h[k], relv_high(x));
        }
    }
    for (int i = 0; i < ns; ++i) {
        const int8_t* row = table + size_t(sub[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) {
            const RelV x = relv_load(row + B * k);
            w[k] = relv_sub(w[k], x);
            h[k] = relv_sub(h[k], relv_high(x));
        }
    }
    for (int k = 0; k < R; ++k) {
        const RelV second = relv_sub(relv_load(parent + l + B * k + B / 2), bias);
        relv_store(child + l + B * k, relv_sub(w[k], relv_to_high(h[k])));
        relv_store(child + l + B * k + B / 2, relv_add(second, h[k]));
    }
}
#elif defined(LK_NEON)
// R times 16 relation lanes from lane l, held in registers through every row. NEON adds bytes to 16-bit lanes in one
// step, so its rows stay as the file has them.
template <int R>
inline void rel_tile(const int16_t* parent, int16_t* child, const int8_t* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns, int T, int l) {
    int16x8_t v[2 * R];
    for (int k = 0; k < 2 * R; ++k) v[k] = vld1q_s16(parent + l + 8 * k);
    for (int i = 0; i < na; ++i) {
        const int8_t* row = table + size_t(add[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) {
            const int8x16_t x = vld1q_s8(row + 16 * k);
            v[2 * k] = vaddw_s8(v[2 * k], vget_low_s8(x));
            v[2 * k + 1] = vaddw_high_s8(v[2 * k + 1], x);
        }
    }
    for (int i = 0; i < ns; ++i) {
        const int8_t* row = table + size_t(sub[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) {
            const int8x16_t x = vld1q_s8(row + 16 * k);
            v[2 * k] = vsubw_s8(v[2 * k], vget_low_s8(x));
            v[2 * k + 1] = vsubw_high_s8(v[2 * k + 1], x);
        }
    }
    for (int k = 0; k < 2 * R; ++k) vst1q_s16(child + l + 8 * k, v[k]);
}
#endif

// gen768t (LNT8 nets): child = parent + the add rows - the sub rows on the T relation lanes, in int16. At most 255
// rows of |q| <= 127 are ever kept in them, so no lane overflows and the order of the rows does not matter.
void rel_rows(const int16_t* parent, int16_t* child, const int8_t* table, const uint32_t* add, int na,
              const uint32_t* sub, int ns, int T) {
#if RELV_BLOCK
    constexpr int R = 4;   // blocks a tile, two registers each
    const RelV bias = relv_set1(128 * (na - ns));
    int l = 0;
    for (; l + R * RELV_BLOCK <= T; l += R * RELV_BLOCK) rel_tile<R>(parent, child, table, add, na, sub, ns, T, bias, l);
    for (; l < T; l += 64) rel_tile<64 / RELV_BLOCK>(parent, child, table, add, na, sub, ns, T, bias, l);
#elif defined(LK_NEON)
    int l = 0;
    for (; l + 128 <= T; l += 128) rel_tile<8>(parent, child, table, add, na, sub, ns, T, l);
    for (; l < T; l += 64) rel_tile<4>(parent, child, table, add, na, sub, ns, T, l);
#else
    for (int l = 0; l < T; ++l) {
        int v = parent[l];
        for (int i = 0; i < na; ++i) v += table[size_t(add[i]) * size_t(T) + size_t(l)];
        for (int i = 0; i < ns; ++i) v -= table[size_t(sub[i]) * size_t(T) + size_t(l)];
        child[l] = int16_t(v);
    }
#endif
}

#if defined(LK_AVX512)
// combine_rel's steps on 32 lanes, sh the shift rs
inline __m512i with_rel_512(const int16_t* psq, const int16_t* rel, __m128i sh) {
    const __m512i lo = _mm512_set1_epi16(int16_t(-NNUE_REL_L)), hi = _mm512_set1_epi16(int16_t(NNUE_REL_L));
    const __m512i r = _mm512_sll_epi16(_mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(rel), lo), hi), sh);
    return _mm512_adds_epi16(_mm512_loadu_si512(psq), r);
}
#endif
#if defined(LK_AVX2)
// combine_rel's steps on 16 lanes, sh the shift rs
inline __m256i with_rel_256(const int16_t* psq, const int16_t* rel, __m128i sh) {
    const __m256i lo = _mm256_set1_epi16(int16_t(-NNUE_REL_L)), hi = _mm256_set1_epi16(int16_t(NNUE_REL_L));
    const __m256i r = _mm256_sll_epi16(_mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256((const __m256i*)rel), lo), hi), sh);
    return _mm256_adds_epi16(_mm256_loadu_si256((const __m256i*)psq), r);
}
#endif

#if defined(LK_SSE2_LANES)
// combine_rel's steps on 8 lanes, sh the shift rs
inline __m128i with_rel_128(const int16_t* psq, const int16_t* rel, __m128i sh) {
    const __m128i lo = _mm_set1_epi16(int16_t(-NNUE_REL_L)), hi = _mm_set1_epi16(int16_t(NNUE_REL_L));
    const __m128i r = _mm_sll_epi16(_mm_min_epi16(_mm_max_epi16(_mm_loadu_si128((const __m128i*)rel), lo), hi), sh);
    return _mm_adds_epi16(_mm_loadu_si128((const __m128i*)psq), r);
}
#endif
#if defined(LK_NEON)
// combine_rel's steps on 8 lanes, sh the shift rs
inline int16x8_t with_rel_128(const int16_t* psq, const int16_t* rel, int16x8_t sh) {
    const int16x8_t lo = vdupq_n_s16(int16_t(-NNUE_REL_L)), hi = vdupq_n_s16(int16_t(NNUE_REL_L));
    return vqaddq_s16(vld1q_s16(psq), vshlq_s16(vminq_s16(vmaxq_s16(vld1q_s16(rel), lo), hi), sh));
}
#endif

// gen768t (LNT8 nets): out = the saturating int16 sum psq + clamp(rel, -L, L) * 2^rs, lane by lane, for
// lanes 0..T-1 (RelLanes). Integer steps only, so every level computes the same lanes, and rs <= 6 keeps the
// shifted term inside int16.
void combine_rel(int16_t* out, const int16_t* psq, const int16_t* rel, int T, int rs) {
#if defined(LK_AVX2)
    const __m128i sh = _mm_cvtsi32_si128(rs);
    for (int l = 0; l < T; l += 16) _mm256_storeu_si256((__m256i*)(out + l), with_rel_256(psq + l, rel + l, sh));
#elif defined(LK_SSE2_LANES)
    const __m128i sh = _mm_cvtsi32_si128(rs);
    for (int l = 0; l < T; l += 8) _mm_storeu_si128((__m128i*)(out + l), with_rel_128(psq + l, rel + l, sh));
#else
    for (int l = 0; l < T; ++l) {
        const int r = std::clamp<int>(rel[l], -NNUE_REL_L, NNUE_REL_L) * (1 << rs);
        out[l] = int16_t(std::clamp(int(psq[l]) + r, -32768, 32767));
    }
#endif
}

// REL (an LNT8 net): lanes 0..T-1 with the relation term, read from rel_comb instead of the accumulator. T is
// a multiple of 64, so every block of lanes each path below reads lies on one side of it. The AVX2, AVX-512, SSE4.1
// and NEON activation passes add the term in registers instead (in_pass). Without REL the lanes are read where they are.
template <bool REL>
float forward_int8_impl(const int16_t* acc_stm, const int16_t* acc_nstm, const RelLanes* rel, const TailView& t,
                        int L1, int L2, int L3, long long* act_nonzero) {
    [[maybe_unused]] alignas(64) int16_t rel_comb[REL ? 2 : 1][REL ? NNUE_L1_MAX : 1];
    [[maybe_unused]] int relT = 0;
#if defined(LK_AVX512)
    [[maybe_unused]] const bool in_pass = L1 % 64 == 0;
#elif defined(LK_AVX2)
    [[maybe_unused]] const bool in_pass = L1 % 32 == 0;
#elif defined(LK_NEON) || defined(LK_SSE41)
    [[maybe_unused]] constexpr bool in_pass = true;   // load() admits only L1 a multiple of 32
#else
    [[maybe_unused]] constexpr bool in_pass = false;
#endif
    if constexpr (REL) {
        relT = rel->T;
        if (!in_pass) {
            combine_rel(rel_comb[0], acc_stm, rel->stm, relT, rel->rs);
            combine_rel(rel_comb[1], acc_nstm, rel->nstm, relT, rel->rs);
        }
    } else {
        (void)rel;
    }
    [[maybe_unused]] auto src = [&](int side, int l) -> const int16_t* {
        if constexpr (REL) {
            if (l < relT) return rel_comb[side] + l;
        }
        return (side == 0 ? acc_stm : acc_nstm) + l;
    };
#if defined(LK_AVX2)
    // ---- SCReLU and quantization in one pass, without a float h[] ----
    uint8_t h_i8[2 * NNUE_L1_MAX];
    const __m256 sc127 = _mm256_set1_ps(127.0f);  // shared for quant8 (L3/out)
#if defined(LK_AVX512)
    // AVX-512, 64 lanes per pass, in 16-bit integer steps (screlu_i16): the
    // float steps' bytes. packus works inside 128-bit lanes, so a qword
    // permute restores input order.
    if (in_pass) {
        const __m512i order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        for (int side = 0; side < 2; ++side) {
            const int16_t* acc = side == 0 ? acc_stm : acc_nstm;
            uint8_t* out = h_i8 + side * L1;
            auto put = [&](int l, __m512i x0, __m512i x1) {
                const __m512i y = _mm512_packus_epi16(screlu_i16_512(x0), screlu_i16_512(x1));
                _mm512_storeu_si512(out + l, _mm512_permutexvar_epi64(order, y));
            };
            int l = 0;
            if constexpr (REL) {
                const int16_t* r = side == 0 ? rel->stm : rel->nstm;
                const __m128i sh = _mm_cvtsi32_si128(rel->rs);
                for (; l < relT; l += 64) put(l, with_rel_512(acc + l, r + l, sh), with_rel_512(acc + l + 32, r + l + 32, sh));
            }
            for (; l < L1; l += 64) put(l, _mm512_loadu_si512(acc + l), _mm512_loadu_si512(acc + l + 32));
        }
    } else {
    const __m512 z16 = _mm512_setzero_ps(), one16 = _mm512_set1_ps(1.0f), sc16 = _mm512_set1_ps(127.0f);
    const __m512 winv16 = _mm512_set1_ps(FT_WINV);
    for (int l = 0; l < L1; l += 16) {
        __m512 s = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)src(0, l)))), winv16);
        __m512 c = _mm512_min_ps(_mm512_max_ps(s, z16), one16);
        __m512 sq = _mm512_mul_ps(c, c);
        __m512i i32 = _mm512_cvtps_epi32(_mm512_mul_ps(sq, sc16));
        __m256i i16 = _mm512_cvtepi32_epi16(i32);  // AVX512F: 16 int32 to 16 int16
        __m128i i8 = _mm256_cvtepi16_epi8(i16);     // AVX512BW+VL: 16 int16 to 16 int8
        // c squared is in [0, 1], so x127 lands in [0, 127] and needs no clamp.
        _mm_storeu_si128((__m128i*)(h_i8 + l), i8);
        // nstm
        s = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)src(1, l)))), winv16);
        c = _mm512_min_ps(_mm512_max_ps(s, z16), one16);
        sq = _mm512_mul_ps(c, c);
        i32 = _mm512_cvtps_epi32(_mm512_mul_ps(sq, sc16));
        i16 = _mm512_cvtepi32_epi16(i32);
        i8 = _mm256_cvtepi16_epi8(i16);
        _mm_storeu_si128((__m128i*)(h_i8 + L1 + l), i8);
    }
    }
#else
    if (in_pass) {
        // 32 lanes per pass in 16-bit integer steps (screlu_i16): the float
        // steps' bytes. packus works inside 128-bit lanes. Pairs' weights are
        // laid out in its order, elsewhere a qword permute restores input order.
        for (int side = 0; side < 2; ++side) {
            const int16_t* acc = side == 0 ? acc_stm : acc_nstm;
            auto put = [&](int l, __m256i x0, __m256i x1) {
                const __m256i y = _mm256_packus_epi16(screlu_i16_256(x0), screlu_i16_256(x1));
#if defined(LK_L2_PAIRS)
                _mm256_storeu_si256((__m256i*)(h_i8 + 32 * t.l2_slot[(side * L1 + l) / 32]), y);   // the chunk's slot
#else
                _mm256_storeu_si256((__m256i*)(h_i8 + side * L1 + l), _mm256_permute4x64_epi64(y, 0xD8));
#endif
            };
            int l = 0;
            if constexpr (REL) {
                const int16_t* r = side == 0 ? rel->stm : rel->nstm;
                const __m128i sh = _mm_cvtsi32_si128(rel->rs);
                for (; l < relT; l += 32) put(l, with_rel_256(acc + l, r + l, sh), with_rel_256(acc + l + 16, r + l + 16, sh));
            }
            for (; l < L1; l += 32)
                put(l, _mm256_loadu_si256((const __m256i*)(acc + l)), _mm256_loadu_si256((const __m256i*)(acc + l + 16)));
        }
    } else {
    const __m256 z = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), winv8 = _mm256_set1_ps(FT_WINV);
    for (int l = 0; l < L1; l += 8) {
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)src(0, l)))), winv8);
        __m256 c = _mm256_min_ps(_mm256_max_ps(s, z), one);
        __m256 sq = _mm256_mul_ps(c, c);
        __m256i i32 = _mm256_cvtps_epi32(_mm256_mul_ps(sq, sc127));
        __m128i lo = _mm256_castsi256_si128(i32), hi = _mm256_extracti128_si256(i32, 1);
        _mm_storel_epi64((__m128i*)(h_i8 + l), _mm_packus_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128()));
        s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)src(1, l)))), winv8);
        c = _mm256_min_ps(_mm256_max_ps(s, z), one);
        sq = _mm256_mul_ps(c, c);
        i32 = _mm256_cvtps_epi32(_mm256_mul_ps(sq, sc127));
        lo = _mm256_castsi256_si128(i32); hi = _mm256_extracti128_si256(i32, 1);
        _mm_storel_epi64((__m128i*)(h_i8 + L1 + l), _mm_packus_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128()));
    }
    }
#endif
    if (act_nonzero) { long long nz = 0; for (int i = 0; i < 2 * L1; ++i) nz += (h_i8[i] != 0); *act_nonzero += nz; }
    // Each output's dot is scaled by its own factor 1 / (s x 127), computed once at load (TailView).
    float h2[NNUE_DENSE_MAX];
#if defined(LK_AVX512VNNI)
    if (t.l2_by_input) {
        // One VPDPBUSD per 4 inputs adds their products to all 16 output sums
        // (lane o = output o), so no per-output horizontal sum is needed.
        // Integer adds associate: each sum equals the per-output dot exactly.
        const int n4 = 2 * L1 / 4;
        const int8_t* w = t.l2_w;
        auto chunk = [&](int c) {
            int32_t v; std::memcpy(&v, h_i8 + 4 * c, 4);
            return _mm512_set1_epi32(v);
        };
        __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
        int c = 0;
        for (; c + 4 <= n4; c += 4) {
            s0 = _mm512_dpbusd_epi32(s0, chunk(c + 0), _mm512_loadu_si512(w + 64 * (c + 0)));
            s1 = _mm512_dpbusd_epi32(s1, chunk(c + 1), _mm512_loadu_si512(w + 64 * (c + 1)));
            s2 = _mm512_dpbusd_epi32(s2, chunk(c + 2), _mm512_loadu_si512(w + 64 * (c + 2)));
            s3 = _mm512_dpbusd_epi32(s3, chunk(c + 3), _mm512_loadu_si512(w + 64 * (c + 3)));
        }
        for (; c < n4; ++c)
            s0 = _mm512_dpbusd_epi32(s0, chunk(c), _mm512_loadu_si512(w + 64 * c));
        alignas(64) int32_t d[16];
        _mm512_store_si512(d, _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)));
        tail8(_mm256_load_si256((const __m256i*)d), t.l2_b, t.ics2, h2);
        tail8(_mm256_load_si256((const __m256i*)(d + 8)), t.l2_b + 8, t.ics2 + 8, h2 + 8);
    } else
    // Per-output dot (output-major weights, no reorder).
    for (int o = 0; o < L2; ++o)
        h2[o] = clip01(bias_add(t.l2_b[o], dot_i8_vnni(&t.l2_w[static_cast<size_t>(o) * 2 * L1], h_i8, 2 * L1), t.ics2[o]));
#elif defined(LK_L2_PAIRS)
    // L2 for AVX2 alone, the level Zen 2 runs, where vpmaddubsw and vpmaddwd share one pipe (FP0), so
    // vpmaddubsw is the loop's only multiply. Pair k's two chunks (slots 2k, 2k + 1) add their products in int16, x: arrange_tails
    // paired them so that the sum is exact for every output whatever the activations (in each lane, ACT_MAX x
    // the four weights' |w| fits int16). Each output keeps two int16 sums: lo, of the x's in wrapping
    // arithmetic, and hi, of their high bytes x >> 8 (in [-128, 127]). x - 256 (x >> 8) is x's low byte, in
    // [0, 255], so lo - 256 hi is the low bytes' sum, exact although lo wrapped: it lies in [0, 255 n] for n
    // terms, below 2^15 for n <= 128 (the static_assert at ACT_MAX), and hi stays within 128 n. The lane's
    // total is then 256 hi + (lo - 256 hi), widened once at the end. Four outputs a pass keep the eight sums
    // in registers. load()
    // admits only L1 a multiple of 32, so the activations came from the 32-lane loop above, which writes each
    // chunk to its slot.
    {
        const int nslot = 2 * L1 / 32, np = t.l2_pairs;
        const int8_t* w = t.l2_w;
        const __m256i ones = _mm256_set1_epi16(1), k256 = _mm256_set1_epi16(256);
        auto add = [](__m256i& lo, __m256i& hi, __m256i x) {
            lo = _mm256_add_epi16(lo, x);
            hi = _mm256_add_epi16(hi, _mm256_srai_epi16(x, 8));
        };
        // each output's 16 lane totals 256 hi + (lo - 256 hi), summed in pairs to eight int32 lanes
        auto total = [&](__m256i lo, __m256i hi) {
            return _mm256_add_epi32(_mm256_madd_epi16(hi, k256),
                                    _mm256_madd_epi16(_mm256_sub_epi16(lo, _mm256_slli_epi16(hi, 8)), ones));
        };
        alignas(32) int32_t d[NNUE_DENSE_MAX];
        for (int q = 0; q < L2; q += 4) {
            __m256i lo0 = _mm256_setzero_si256(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
            __m256i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
            const uint8_t* a = h_i8;
            for (int k = 0; k < np; ++k, a += 64, w += 256) {
                const __m256i a0 = _mm256_loadu_si256((const __m256i*)a);
                const __m256i a1 = _mm256_loadu_si256((const __m256i*)(a + 32));
                auto two = [&](int o) {
                    return _mm256_add_epi16(_mm256_maddubs_epi16(a0, _mm256_loadu_si256((const __m256i*)(w + 64 * o))),
                                            _mm256_maddubs_epi16(a1, _mm256_loadu_si256((const __m256i*)(w + 64 * o + 32))));
                };
                add(lo0, hi0, two(0)); add(lo1, hi1, two(1)); add(lo2, hi2, two(2)); add(lo3, hi3, two(3));
            }
            for (int s = 2 * np; s < nslot; ++s, a += 32, w += 128) {
                const __m256i a0 = _mm256_loadu_si256((const __m256i*)a);
                auto one = [&](int o) { return _mm256_maddubs_epi16(a0, _mm256_loadu_si256((const __m256i*)(w + 32 * o))); };
                add(lo0, hi0, one(0)); add(lo1, hi1, one(1)); add(lo2, hi2, one(2)); add(lo3, hi3, one(3));
            }
            // the four outputs' sums: two vphaddd levels, then the 128-bit halves added (outputs q to q + 3)
            const __m256i r = _mm256_hadd_epi32(_mm256_hadd_epi32(total(lo0, hi0), total(lo1, hi1)),
                                                _mm256_hadd_epi32(total(lo2, hi2), total(lo3, hi3)));
            _mm_store_si128((__m128i*)(d + q), _mm_add_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
        }
        for (int o = 0; o < L2; o += 8)
            tail8(_mm256_load_si256((const __m256i*)(d + o)), t.l2_b + o, t.ics2 + o, h2 + o);
    }
#else
    // AVX2 SF-style chunk L2 (chunk-major weights, reordered at load). With
    // AVX-VNNI each chunk's dot is one VPDPBUSD.
    const int total_in = 2 * L1;
    const int num_chunks = total_in / 32;
    for (int pass = 0; pass < (L2 + 7) / 8; ++pass) {
        int base_o = pass * 8;
        int n_out = L2 - base_o < 8 ? L2 - base_o : 8;
        __m256i acc8[8];
        for (int i = 0; i < 8; ++i) acc8[i] = _mm256_setzero_si256();
        for (int c = 0; c < num_chunks; ++c) {
            __m256i hv = _mm256_loadu_si256((const __m256i*)(h_i8 + c * 32));
            const int8_t* wp = &t.l2_w[(static_cast<size_t>(c) * L2 + base_o) * 32];
            for (int o = 0; o < n_out; ++o)
                acc8[o] = dpbusd256(acc8[o], hv, _mm256_loadu_si256((const __m256i*)(wp + o * 32)));
        }
        if (n_out == 8) {
            // The eight outputs' sums in one register: two vphaddd levels leave, in each 128-bit half, four
            // outputs' sums over that half's lanes. The halves added give outputs 0-3, the second pair 4-7.
            const __m256i s0 = _mm256_hadd_epi32(_mm256_hadd_epi32(acc8[0], acc8[1]), _mm256_hadd_epi32(acc8[2], acc8[3]));
            const __m256i s1 = _mm256_hadd_epi32(_mm256_hadd_epi32(acc8[4], acc8[5]), _mm256_hadd_epi32(acc8[6], acc8[7]));
            const __m128i d0 = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
            const __m128i d1 = _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1));
            tail8(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1), t.l2_b + base_o, t.ics2 + base_o, h2 + base_o);
        } else {
            for (int o = 0; o < n_out; ++o) {
                __m128i lo = _mm256_castsi256_si128(acc8[o]);
                __m128i hi = _mm256_extracti128_si256(acc8[o], 1);
                __m128i sv = _mm_hadd_epi32(_mm_add_epi32(lo, hi), _mm_setzero_si128());
                int32_t d = _mm_cvtsi128_si32(_mm_hadd_epi32(sv, sv));
                h2[base_o + o] = clip01(bias_add(t.l2_b[base_o + o], d, t.ics2[base_o + o]));
            }
        }
    }
#endif // AVX2 SF-L2 vs AVX512 VNNI L2
    // L3/out (shared, uses VNNI when available, AVX2 otherwise)
    uint8_t h2_i8[NNUE_DENSE_MAX];
    for (int l = 0; l < L2; l += 8) quant8(h2 + l, h2_i8 + l, sc127);
    float h3[NNUE_DENSE_MAX];
    uint8_t h3_i8[NNUE_DENSE_MAX];
#if defined(LK_AVX512VNNI)
    if (t.l3_batched) {
        // L3's dots by dpbusd and a lane-group reduction, exact as integer adds
        // associate.
        const __m128i h2_128 = _mm_loadu_si128((const __m128i*)h2_i8);
        const __m512i av = _mm512_broadcast_i32x4(h2_128);   // replicate 16B into each lane group
        const __m512i pairswap = _mm512_setr_epi32(1,0,3,2, 5,4,7,6, 9,8,11,10, 13,12,15,14);
        const __m512i groupswap = _mm512_setr_epi32(2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
        // Butterfly leaves each group's sum in ALL its lanes. The four output
        // dots sit at lanes {0,4,8,12}, so gather them into 0..3 before extract.
        const __m512i pick0408 = _mm512_setr_epi32(0,4,8,12, 0,4,8,12, 0,4,8,12, 0,4,8,12);
        int o = 0;
        for (int v = 0; v < L3 / 4; ++v, o += 4) {
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), av,
                            _mm512_loadu_si512((const __m512i*)&t.l3_w[v * 64]));
            __m512i t1 = _mm512_add_epi32(acc, _mm512_permutexvar_epi32(pairswap, acc));
            __m512i t2 = _mm512_add_epi32(t1, _mm512_permutexvar_epi32(groupswap, t1));
            // t2 lane 4k = dot for output (v*4 + k)
            __m128i sums = _mm512_castsi512_si128(_mm512_permutexvar_epi32(pick0408, t2));
            h3[o+0] = clip01(bias_add(t.l3_b[o+0], _mm_extract_epi32(sums, 0), t.ics3[o+0]));
            h3[o+1] = clip01(bias_add(t.l3_b[o+1], _mm_extract_epi32(sums, 1), t.ics3[o+1]));
            h3[o+2] = clip01(bias_add(t.l3_b[o+2], _mm_extract_epi32(sums, 2), t.ics3[o+2]));
            h3[o+3] = clip01(bias_add(t.l3_b[o+3], _mm_extract_epi32(sums, 3), t.ics3[o+3]));
        }
    } else
    for (int o = 0; o < L3; ++o)
        h3[o] = clip01(bias_add(t.l3_b[o], dot_i8_vnni_small(&t.l3_w[static_cast<size_t>(o) * L2], h2_i8, L2), t.ics3[o]));
    for (int l = 0; l < L3; l += 8) quant8(h3 + l, h3_i8 + l, sc127);
    return bias_add(t.out_b, dot_i8_vnni_small(t.out_w, h3_i8, L3), t.icso);
#else
    if (L2 == 16 && L3 % 8 == 0) {
        // L3's dots two outputs a register: the 16 L2 bytes in both 128-bit halves against outputs o's and o+1's
        // 16 weights (stored one after the other), vpmaddubsw + vpmaddwd to four partial sums each, then a
        // vphaddd tree for eight outputs at a time. Integer sums: the order does not change them. The tree
        // leaves the eight in the order 0 2 4 6 1 3 5 7. One vpermd restores 0-7.
        const __m256i a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)h2_i8));
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int g = 0; g < L3; g += 8) {
            __m256i p[4];
            for (int k = 0; k < 4; ++k)
                p[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_loadu_si256(
                           (const __m256i*)&t.l3_w[static_cast<size_t>(g + 2 * k) * 16])), ones);
            const __m256i r = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            tail8(_mm256_permutevar8x32_epi32(r, order), t.l3_b + g, t.ics3 + g, h3 + g);
        }
    } else if (L2 == 8 && L3 % 8 == 0) {
        // The same for 8 inputs, four outputs a register: the 8 L2 bytes in every quarter. One vphaddd ends each
        // output's sum and leaves the eight in the order 0 1 4 5 2 3 6 7.
        const __m256i a = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)h2_i8));
        const __m256i ones = _mm256_set1_epi16(1);
        for (int g = 0; g < L3; g += 8) {
            auto four = [&](int o) {
                return _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_loadu_si256(
                           (const __m256i*)&t.l3_w[static_cast<size_t>(g + o) * 8])), ones);
            };
            const __m256i r = _mm256_hadd_epi32(four(0), four(4));
            tail8(_mm256_permute4x64_epi64(r, _MM_SHUFFLE(3, 1, 2, 0)), t.l3_b + g, t.ics3 + g, h3 + g);
        }
    } else {
        for (int o = 0; o < L3; ++o)
            h3[o] = clip01(bias_add(t.l3_b[o], dot_i8(&t.l3_w[static_cast<size_t>(o) * L2], h2_i8, L2), t.ics3[o]));
    }
    for (int l = 0; l < L3; l += 8) quant8(h3 + l, h3_i8 + l, sc127);
    return bias_add(t.out_b, dot_i8(t.out_w, h3_i8, L3), t.icso);
#endif
#elif defined(LK_SSE41)
    // x86-64-v2, the CPUs before AVX2 (Westmere to Ivy Bridge): the AVX2 level's steps, a register of its at a time in
    // two halves. SCReLU and quantization, 32 lanes a pass in 16-bit integer steps (screlu_i16), each chunk's bytes in its
    // slot and in vpackuswb's order, as the weights are laid out (L2Layout::Pairs).
    uint8_t h_i8[2 * NNUE_L1_MAX];
    for (int side = 0; side < 2; ++side) {
        const int16_t* acc = side == 0 ? acc_stm : acc_nstm;
        const auto put = [&](int l, auto lanes) {
            uint8_t* out = h_i8 + 32 * t.l2_slot[(side * L1 + l) / 32];
            _mm_storeu_si128((__m128i*)out, _mm_packus_epi16(screlu_i16_128(lanes(l)), screlu_i16_128(lanes(l + 16))));
            _mm_storeu_si128((__m128i*)(out + 16), _mm_packus_epi16(screlu_i16_128(lanes(l + 8)), screlu_i16_128(lanes(l + 24))));
        };
        int l = 0;
        if constexpr (REL) {
            const int16_t* r = side == 0 ? rel->stm : rel->nstm;
            const __m128i sh = _mm_cvtsi32_si128(rel->rs);
            for (; l < relT; l += 32) put(l, [&](int i) { return with_rel_128(acc + i, r + i, sh); });
        }
        for (; l < L1; l += 32) put(l, [&](int i) { return _mm_loadu_si128((const __m128i*)(acc + i)); });
    }
    if (act_nonzero) { long long nz = 0; for (int i = 0; i < 2 * L1; ++i) nz += (h_i8[i] != 0); *act_nonzero += nz; }
    // L2 in pairs of chunks, the AVX2 kernel's steps and its layout (its comment says why the int16 sums lo and hi are
    // exact): on these CPUs too pmaddubsw and pmaddwd share one port, so the loop does without pmaddwd. A chunk's two
    // halves add to the same sums, twice the terms a lane (the static_assert at ACT_MAX).
    const __m128i ones = _mm_set1_epi16(1);
    uint8_t h2_i8[NNUE_DENSE_MAX];
    {
        const int nslot = 2 * L1 / 32, np = t.l2_pairs;
        const int8_t* w = t.l2_w;
        const __m128i k256 = _mm_set1_epi16(256);
        const auto load = [](const void* p) { return _mm_loadu_si128((const __m128i*)p); };
        const auto add = [](__m128i& lo, __m128i& hi, __m128i x) {
            lo = _mm_add_epi16(lo, x);
            hi = _mm_add_epi16(hi, _mm_srai_epi16(x, 8));
        };
        // an output's 8 lane totals 256 hi + (lo - 256 hi), summed in pairs to four int32 lanes
        const auto total = [&](__m128i lo, __m128i hi) {
            return _mm_add_epi32(_mm_madd_epi16(hi, k256), _mm_madd_epi16(_mm_sub_epi16(lo, _mm_slli_epi16(hi, 8)), ones));
        };
        for (int q = 0; q < L2; q += 4) {
            __m128i lo0 = _mm_setzero_si128(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
            __m128i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
            const uint8_t* a = h_i8;
            for (int k = 0; k < np; ++k, a += 64, w += 256)
                for (int half = 0; half < 32; half += 16) {
                    const __m128i a0 = load(a + half), a1 = load(a + half + 32);
                    const auto two = [&](int o) {
                        return _mm_add_epi16(_mm_maddubs_epi16(a0, load(w + 64 * o + half)),
                                             _mm_maddubs_epi16(a1, load(w + 64 * o + half + 32)));
                    };
                    add(lo0, hi0, two(0)); add(lo1, hi1, two(1)); add(lo2, hi2, two(2)); add(lo3, hi3, two(3));
                }
            for (int s = 2 * np; s < nslot; ++s, a += 32, w += 128)
                for (int half = 0; half < 32; half += 16) {
                    const __m128i a0 = load(a + half);
                    const auto one = [&](int o) { return _mm_maddubs_epi16(a0, load(w + 32 * o + half)); };
                    add(lo0, hi0, one(0)); add(lo1, hi1, one(1)); add(lo2, hi2, one(2)); add(lo3, hi3, one(3));
                }
            const __m128i d = _mm_hadd_epi32(_mm_hadd_epi32(total(lo0, hi0), total(lo1, hi1)),
                                             _mm_hadd_epi32(total(lo2, hi2), total(lo3, hi3)));
            tail4(h2_i8 + q, d, t.l2_b + q, t.ics2 + q);
        }
    }
    // L3, four outputs a pass: two outputs a register for 8 inputs, one for 16
    uint8_t h3_i8[NNUE_DENSE_MAX];
    int o = 0;
    if (L2 == 8 || L2 == 16) {
        const __m128i in = L2 == 16 ? _mm_loadu_si128((const __m128i*)h2_i8)
                                    : _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)h2_i8), _mm_loadl_epi64((const __m128i*)h2_i8));
        for (; o + 4 <= L3; o += 4) {
            const int8_t* w = t.l3_w + static_cast<size_t>(o) * L2;
            const auto sums = [&](int r) {
                return _mm_madd_epi16(_mm_maddubs_epi16(in, _mm_loadu_si128((const __m128i*)(w + 16 * r))), ones);
            };
            const __m128i d = L2 == 16 ? _mm_hadd_epi32(_mm_hadd_epi32(sums(0), sums(1)), _mm_hadd_epi32(sums(2), sums(3)))
                                       : _mm_hadd_epi32(sums(0), sums(1));
            tail4(h3_i8 + o, d, t.l3_b + o, t.ics3 + o);
        }
    }
    for (; o < L3; ++o)
        h3_i8[o] = round_u8(clip01(bias_add(t.l3_b[o], dot_i8_128(t.l3_w + static_cast<size_t>(o) * L2, h2_i8, L2), t.ics3[o])) * 127.0f);
    return bias_add(t.out_b, dot_i8_128(t.out_w, h3_i8, L3), t.icso);
#elif defined(LK_SSE2_LANES)
    // x86-64 without SSE4.1: the portable path's operations, four lanes at a
    // time in SSE2, and the dense dots in 16-byte blocks (SSSE3's pmaddubsw
    // where the build has it, SSE2 widening otherwise).
    uint8_t h_i8[2 * NNUE_L1_MAX];
    {
        const __m128 z = _mm_setzero_ps(), one = _mm_set1_ps(1.0f), winv = _mm_set1_ps(FT_WINV);
        const __m128 sc = _mm_set1_ps(127.0f);
        for (int side = 0; side < 2; ++side) {
            uint8_t* out = h_i8 + side * L1;
            for (int l = 0; l < L1; l += 8) {
                const __m128i v = _mm_loadu_si128((const __m128i*)src(side, l));
                // int16 to int32 sign-extended, to float, x 2^-13 (exact), clamp to [0, 1],
                // square, x 127, round to nearest even: the scalar path's steps per lane
                __m128 flo = _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(v, v), 16)), winv);
                __m128 fhi = _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(v, v), 16)), winv);
                flo = _mm_min_ps(_mm_max_ps(flo, z), one);
                fhi = _mm_min_ps(_mm_max_ps(fhi, z), one);
                const __m128i qlo = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(flo, flo), sc));
                const __m128i qhi = _mm_cvtps_epi32(_mm_mul_ps(_mm_mul_ps(fhi, fhi), sc));
                _mm_storel_epi64((__m128i*)(out + l), _mm_packus_epi16(_mm_packs_epi32(qlo, qhi), _mm_setzero_si128()));
            }
        }
    }
    if (act_nonzero) { long long nz = 0; for (int i = 0; i < 2 * L1; ++i) nz += (h_i8[i] != 0); *act_nonzero += nz; }
    const int total_in = 2 * L1;
    float h2[NNUE_DENSE_MAX];
    // L2, output-major weights, four outputs per pass sharing each block of
    // activations (L2 is a multiple of 8, 2*L1 of 64).
    for (int o = 0; o < L2; o += 4) {
        const int8_t* w = &t.l2_w[static_cast<size_t>(o) * total_in];
        __m128i a0 = _mm_setzero_si128(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < total_in; i += 16) {
            const __m128i a = _mm_loadu_si128((const __m128i*)(h_i8 + i));
            a0 = dpbusd128(a0, a, _mm_loadu_si128((const __m128i*)(w + i)));
            a1 = dpbusd128(a1, a, _mm_loadu_si128((const __m128i*)(w + total_in + i)));
            a2 = dpbusd128(a2, a, _mm_loadu_si128((const __m128i*)(w + 2 * total_in + i)));
            a3 = dpbusd128(a3, a, _mm_loadu_si128((const __m128i*)(w + 3 * total_in + i)));
        }
        h2[o + 0] = clip01(bias_add(t.l2_b[o + 0], hsum128(a0), t.ics2[o + 0]));
        h2[o + 1] = clip01(bias_add(t.l2_b[o + 1], hsum128(a1), t.ics2[o + 1]));
        h2[o + 2] = clip01(bias_add(t.l2_b[o + 2], hsum128(a2), t.ics2[o + 2]));
        h2[o + 3] = clip01(bias_add(t.l2_b[o + 3], hsum128(a3), t.ics2[o + 3]));
    }
    uint8_t h2_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L2; ++o) h2_i8[o] = round_u8(h2[o] * 127.0f);
    float h3[NNUE_DENSE_MAX];
    for (int o = 0; o < L3; ++o)
        h3[o] = clip01(bias_add(t.l3_b[o], dot_i8_128(&t.l3_w[static_cast<size_t>(o) * L2], h2_i8, L2), t.ics3[o]));
    uint8_t h3_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L3; ++o) h3_i8[o] = round_u8(h3[o] * 127.0f);
    return bias_add(t.out_b, dot_i8_128(t.out_w, h3_i8, L3), t.icso);
#elif defined(LK_NEON)
    // SCReLU and quantization, 16 lanes a pass in 16-bit integer steps (screlu_neon)
    alignas(64) uint8_t h_i8[2 * NNUE_L1_MAX];
    for (int side = 0; side < 2; ++side) {
        const int16_t* acc = side == 0 ? acc_stm : acc_nstm;
        uint8_t* out = h_i8 + side * L1;
        int l = 0;
        if constexpr (REL) {
            const int16_t* r = side == 0 ? rel->stm : rel->nstm;
            const int16x8_t sh = vdupq_n_s16(int16_t(rel->rs));
            for (; l < relT; l += 16)
                vst1q_u8(out + l, screlu_neon_16(with_rel_128(acc + l, r + l, sh), with_rel_128(acc + l + 8, r + l + 8, sh)));
        }
        for (; l < L1; l += 16) vst1q_u8(out + l, screlu_neon_16(vld1q_s16(acc + l), vld1q_s16(acc + l + 8)));
    }
    if (act_nonzero) { long long nz = 0; for (int i = 0; i < 2 * L1; ++i) nz += (h_i8[i] != 0); *act_nonzero += nz; }
    // L2, N outputs a pass (L2Layout::Chunk32: the N of a chunk of 32 inputs lie side by side)
    uint8_t h2_i8[NNUE_DENSE_MAX];
    const auto l2 = [&]<int N>(int o) {
        int32x4_t s[N] = {};
        const int8_t* w = t.l2_w + 32 * o;
        for (int i = 0; i < 2 * L1; i += 32, w += 32 * L2) dot_rows(s, w, 32, h_i8 + i, 32);
        for (int k = 0; k < N; k += 8) tail8(h2_i8 + o + k, s + k, t.l2_b + o + k, t.ics2 + o + k);
    };
    int o = 0;
    for (; o + 16 <= L2; o += 16) l2.template operator()<16>(o);
    for (; o < L2; o += 8) l2.template operator()<8>(o);
    uint8_t h3_i8[NNUE_DENSE_MAX];
    for (o = 0; o < L3; o += 8) {
        int32x4_t s[8] = {};
        dot_rows(s, t.l3_w + o * L2, L2, h2_i8, L2);
        tail8(h3_i8 + o, s, t.l3_b + o, t.ics3 + o);
    }
    int32x4_t s[1] = {};
    dot_rows(s, t.out_w, L3, h3_i8, L3);
    return bias_add(t.out_b, vaddvq_s32(s[0]), t.icso);
#else
    // Portable int8 path: any other CPU.
    uint8_t h_i8[2 * NNUE_L1_MAX];
    for (int l = 0; l < L1; ++l) {
        float s  = *src(0, l)  * FT_WINV; float c  = s  < 0 ? 0 : (s  > 1 ? 1 : s);
        h_i8[l]        = round_u8(c * c * 127.0f);
        float s2 = *src(1, l) * FT_WINV; float c2 = s2 < 0 ? 0 : (s2 > 1 ? 1 : s2);
        h_i8[L1 + l]   = round_u8(c2 * c2 * 127.0f);
    }
    if (act_nonzero) { long long nz = 0; for (int i = 0; i < 2 * L1; ++i) nz += (h_i8[i] != 0); *act_nonzero += nz; }
    const int total_in = 2 * L1;
    float h2[NNUE_DENSE_MAX];
    for (int o = 0; o < L2; ++o) {
        int32_t acc = 0;
        const int8_t* w = &t.l2_w[static_cast<size_t>(o) * total_in];
        for (int i = 0; i < total_in; ++i) acc += w[i] * h_i8[i];
        float s = bias_add(t.l2_b[o], acc, t.ics2[o]);
        float c = s < 0 ? 0 : (s > 1 ? 1 : s);
        h2[o] = c * c;
    }
    uint8_t h2_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L2; ++o) h2_i8[o] = round_u8(h2[o] * 127.0f);
    float h3[NNUE_DENSE_MAX];
    for (int o = 0; o < L3; ++o) {
        int32_t acc = 0;
        const int8_t* w = &t.l3_w[static_cast<size_t>(o) * L2];
        for (int i = 0; i < L2; ++i) acc += w[i] * h2_i8[i];
        float s = bias_add(t.l3_b[o], acc, t.ics3[o]);
        float c = s < 0 ? 0 : (s > 1 ? 1 : s);
        h3[o] = c * c;
    }
    uint8_t h3_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L3; ++o) h3_i8[o] = round_u8(h3[o] * 127.0f);
    int32_t acc = 0;
    for (int i = 0; i < L3; ++i) acc += t.out_w[i] * h3_i8[i];
    return bias_add(t.out_b, acc, t.icso);
#endif
}

float forward_int8(const int16_t* acc_stm, const int16_t* acc_nstm, const TailView& t,
                   int L1, int L2, int L3, long long* act_nonzero) {
    return forward_int8_impl<false>(acc_stm, acc_nstm, nullptr, t, L1, L2, L3, act_nonzero);
}

float forward_int8_rel(const int16_t* acc_stm, const int16_t* acc_nstm, const RelLanes& rel, const TailView& t,
                       int L1, int L2, int L3, long long* act_nonzero) {
    return forward_int8_impl<true>(acc_stm, acc_nstm, &rel, t, L1, L2, L3, act_nonzero);
}

// ---- float L2/L3/out path (LNN1 nets) ----
float forward_float(const int16_t* acc_stm, const int16_t* acc_nstm, const TailView& t,
                    int L1, int L2, int L3) {
    float h[2 * NNUE_L1_MAX];
    float h2[NNUE_DENSE_MAX];
    float h3[NNUE_DENSE_MAX];
#if defined(LK_AVX2)
    const __m256 z = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), winv8 = _mm256_set1_ps(FT_WINV);
    for (int l = 0; l < L1; l += 8) {
        _mm256_storeu_ps(h + l,      screlu8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(acc_stm + l)))), winv8), z, one));
        _mm256_storeu_ps(h + L1 + l, screlu8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(acc_nstm + l)))), winv8), z, one));
    }
    for (int o = 0; o < L2; ++o) {
        const float* w = &t.l2_wf[o * 2 * L1];
        __m256 accv = _mm256_setzero_ps();
        for (int i = 0; i < 2 * L1; i += 8)
            accv = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(h + i), accv);
        h2[o] = clip01(hsum256(accv) + t.l2_b[o]);
    }
    // L3: SIMD dot products over L2 inputs.
    for (int o = 0; o < L3; ++o) {
        const float* w = &t.l3_wf[o * L2];
        __m256 accv = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= L2; i += 8)
            accv = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(h2 + i), accv);
        float s = hsum256(accv) + t.l3_b[o];
        for (; i < L2; ++i) s += w[i] * h2[i];
        h3[o] = clip01(s);
    }
#else
    for (int l = 0; l < L1; ++l) { h[l] = clip01(acc_stm[l] * FT_WINV); h[L1 + l] = clip01(acc_nstm[l] * FT_WINV); }
    for (int o = 0; o < L2; ++o) {
        float s = t.l2_b[o]; const float* w = &t.l2_wf[o * 2 * L1];
        for (int i = 0; i < 2 * L1; ++i) s += w[i] * h[i];
        h2[o] = clip01(s);
    }
    for (int o = 0; o < L3; ++o) {
        float s = t.l3_b[o]; const float* w = &t.l3_wf[o * L2];
        for (int i = 0; i < L2; ++i) s += w[i] * h2[i];
        h3[o] = clip01(s);
    }
#endif
    float ov = t.out_b;
    for (int i = 0; i < L3; ++i) ov += t.out_wf[i] * h3[i];
    return ov;
}

} // namespace

#if defined(LK_AVX512VNNI)
#define LK_L2_LAYOUT L2Layout::ByInput4
#define LK_L3_BATCHED true
#elif defined(LK_L2_PAIRS)
#define LK_L2_LAYOUT L2Layout::Pairs
#define LK_L3_BATCHED false
#elif defined(LK_AVX2) || defined(LK_NEON)
#define LK_L2_LAYOUT L2Layout::Chunk32
#define LK_L3_BATCHED false
#else
#define LK_L2_LAYOUT L2Layout::OutputMajor
#define LK_L3_BATCHED false
#endif

#if defined(LK_DISPATCH)
constinit const Kernels kernels = {
#else
constexpr Kernels kernels = {
#endif
    LK_NAME, LK_L2_LAYOUT, LK_L3_BATCHED, RELV_BLOCK,
    &refresh_lanes, &update_lanes, &refresh_cached,
    &forward_int8, &forward_float, &bias_add,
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
#undef LK_L2_PAIRS
#undef LK_L2_LAYOUT
#undef LK_L3_BATCHED
#undef RELV_BLOCK

#endif  // !LUMINEX_NNUE_DISPATCH || LK_NAMESPACE
