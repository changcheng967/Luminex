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
// Rows and accumulator lanes are bytes, LANE_ONE steps to the top of SCReLU's window, so a lane has a window of 256
// steps for its sum, and the network says where it lies. A lane is kept as the steps from the window's lower end
// (Windows). The updates wrap, and the network was trained with lanes that wrap in just this way (the option `bytes`
// of Luminex-NNUE's trainer): whatever a sum does, both read the same.
using Lane = uint8_t;
inline constexpr int LANE_ONE = 40;
struct Windows {
    int board, rel;   // how many steps the windows of the piece-square lanes and of the relation lanes reach below 0
};
// The activation of a lane c between 0 and LANE_ONE is c * c / 2^LANE_SHIFT to the nearest whole number, up to LANE_TOP
inline constexpr int LANE_SHIFT = LANE_ONE > 90 ? 7 : LANE_ONE > 63 ? 6 : LANE_ONE > 45 ? 5 : LANE_ONE > 32 ? 4 : 3;
inline constexpr int LANE_TOP = (LANE_ONE * LANE_ONE + (1 << (LANE_SHIFT - 1))) >> LANE_SHIFT;

// How a kernel set wants L2's int8 weights (2*L1 inputs x L2 outputs)
// arranged. The file stores them output-major.
enum class L2Layout : uint8_t {
    OutputMajor,   // as stored: row o holds output o's 2*L1 weights
    Chunk32,       // AVX2 with AVX-512 or AVX-VNNI, and NEON: per 32-input chunk, the L2 outputs' 32 weights each
    Groups,        // AVX2 alone and SSE4.1: 32-input chunks in groups (TailView::l2_slot), four outputs a pass
    ByInput4,      // AVX-512 VNNI with L2 = 16: per 4 inputs, the 16 outputs' 4 weights each
};

// One dense tail as the kernels read it, pointing into nnue.cpp's DenseTail:
// int8 weights in the layout the kernel set asked for (l2_by_input and
// l3_batched say which it got), float biases and the factors that scale each output's dot.
struct TailView {
    const int8_t* l2_w = nullptr;
    const int8_t* l3_w = nullptr;
    const int8_t* out_w = nullptr;
    const float* l2_b = nullptr;
    const float* l3_b = nullptr;
    // 1 / (s x 127) for each output of L2 and L3 (one scale per row), and for the output
    const float* ics2 = nullptr;
    const float* ics3 = nullptr;
    float icso = 1.0f;
    float out_b = 0.0f;
    bool l2_by_input = false;
    bool l3_batched = false;
    Windows windows = {};
    // Groups: where each 32-input chunk's slot begins in the activation bytes the kernel reads, and how many neighbouring
    // slots are a group, whose products may meet in one int16 sum (1, 2, 4 or 8, group_chunks)
    const uint16_t* l2_slot = nullptr;
    int l2_group = 1;
};

// One side of a child accumulator, from its parent's lanes and the feature
// rows its move changes: parent + add0 - sub0, then - sub1 and + add1 where
// given (a capture has sub1, castling both), in wrapping arithmetic.
struct DeltaRows {
    const Lane* parent;
    Lane* child;
    const Lane* add0;
    const Lane* sub0;
    const Lane* sub1;   // or nullptr
    const Lane* add1;   // or nullptr (only given with sub1)
};

// gen768t's relation lanes for the forward pass (docs/NNUE.md, V5-GEN768T section 3): lane l < T of each
// side is read as the sum of its piece-square lane and rel[l], each in its own window, and this sum does not wrap.
struct RelLanes {
    const Lane* stm;    // the side to move's relation lanes, T of them
    const Lane* nstm;   // the other side's
    int T;              // a multiple of 64, at most L1
};

// A kernel set. n is the lane count (L1, a multiple of 32).
struct Kernels {
    const char* name;      // the level: avx512vnni, avx512, avxvnni, avx2, base, dotprod
    L2Layout l2_layout;
    bool l3_batched;       // reads L3 interleaved for batched VNNI when L2 = 16 and L3 % 4 = 0
    // jobs[0..njobs) as DeltaRows describes
    void (*update_lanes)(const DeltaRows* jobs, int njobs, int n);
    // entry -= sub rows, entry += add rows in wrapping arithmetic, then
    // lanes = entry (the two may be the same)
    void (*refresh_cached)(Lane* entry, const Lane* const* sub, int nsub,
                           const Lane* const* add, int nadd, Lane* lanes, int n);
    // The forward pass from the side to move's and the other side's lanes: the
    // output before the x300 and rounding.
    float (*forward_int8)(const Lane* stm, const Lane* nstm, const TailView& t,
                          int L1, int L2, int L3);
    // b + d * s rounded once, as one FMA: how the int8 tail adds a layer's
    // bias to its integer dot d scaled by s. Exposed so nnuecheck can test the
    // base level's software version against hardware FMA.
    float (*bias_add)(float b, int32_t d, float s);
    // gen768t's relation lanes (T of them, a multiple of 64): child = parent + the
    // table's rows add[0..na) - its rows sub[0..ns), T weights a row, in wrapping arithmetic
    void (*rel_rows)(const Lane* parent, Lane* child, const Lane* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns, int T);
    // forward_int8 for an LNT8 net: lanes 0..T-1 read with the relation term
    // (RelLanes). A separate entry keeps the relation term out of the other
    // formats' forward pass.
    float (*forward_int8_rel)(const Lane* stm, const Lane* nstm, const RelLanes& rel, const TailView& t,
                              int L1, int L2, int L3);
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
static_assert(2 * NNUE_L1_MAX / 16 * 255 <= 32767, "the grouped L2 kernel's low-byte sums would not fit int16");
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

static_assert(LANE_TOP <= 128 && 2 * LANE_TOP * 127 <= 32767, "vpmaddubsw would saturate at the lanes' activations");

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
// The lanes are kept modulo 256: rows are added and subtracted with wrapping byte arithmetic at every level, so a lane
// does not depend on the order in which its rows came, nor on how it was reached, by moves or by a refresh.

// A vector of LANEV lanes and the steps the kernels below need, on every level with vectors. lanev_over is a - b, or 0
// where b is more. lanev_squares has c * c / 2^LANE_SHIFT to the nearest whole number for lanes c up to LANE_ONE, the
// even and the odd ones in 16 bits each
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
// Up to 47 steps the squares are looked up here, 16 of them in a table, since Zen 2 has one pipe for multiplies and the
// dense layer fills it. A byte whose top bit is set looks up 0, so each c speaks in its own table, but from 32 on also in
// the second one, and the third holds the difference
struct Squares { alignas(16) uint8_t of[3][16]; };
constexpr Squares lane_squares() {
    Squares t{};
    const auto square = [](int c) { return (c * c + (1 << (LANE_SHIFT - 1))) >> LANE_SHIFT; };
    for (int i = 0; i < 16; ++i) {
        t.of[0][i] = uint8_t(square(i));
        t.of[1][i] = uint8_t(square(16 + i));
        t.of[2][i] = uint8_t(square(32 + i) - square(16 + i));
    }
    return t;
}
constexpr Squares SQUARES = lane_squares();
inline LaneV lanev_squares(LaneV c) {
    if constexpr (LANE_ONE < 48) {
        const auto table = [](int k) { return _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)SQUARES.of[k])); };
        return _mm256_add_epi8(_mm256_add_epi8(_mm256_shuffle_epi8(table(0), _mm256_add_epi8(c, _mm256_set1_epi8(0x70))),
                                               _mm256_shuffle_epi8(table(1), _mm256_sub_epi8(c, _mm256_set1_epi8(16)))),
                               _mm256_shuffle_epi8(table(2), _mm256_sub_epi8(c, _mm256_set1_epi8(32))));
    }
    const LaneV byte = _mm256_set1_epi16(0xFF), half = _mm256_set1_epi16(1 << (LANE_SHIFT - 1));
    const LaneV even = _mm256_and_si256(c, byte), odd = _mm256_srli_epi16(c, 8);
    return _mm256_or_si256(_mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(even, even), half), LANE_SHIFT),
                           _mm256_andnot_si256(byte, _mm256_slli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(odd, odd), half), 8 - LANE_SHIFT)));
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
inline void delta_rows(const DeltaRows& rows, int n) {
    const auto [parent, child, add0, sub0, sub1, add1] = rows;
#if LANEV && !defined(LK_NEON)   // for NEON the compiler makes vectors of the plain loop
    for (int l = 0; l < n; l += LANEV) {
        LaneV v = lanev_sub(lanev_add(lanev_load(parent + l), lanev_load(add0 + l)), lanev_load(sub0 + l));
        if constexpr (S1) v = lanev_sub(v, lanev_load(sub1 + l));
        if constexpr (A1) v = lanev_add(v, lanev_load(add1 + l));
        lanev_store(child + l, v);
    }
#else
    for (int l = 0; l < n; ++l) {
        int v = parent[l] + add0[l] - sub0[l];
        if constexpr (S1) v -= sub1[l];
        if constexpr (A1) v += add1[l];
        child[l] = Lane(v);   // modulo 256, as the vectors wrap
    }
#endif
}

// ---- the table's entries ----
void update_lanes(const DeltaRows* jobs, int njobs, int n) {
    for (int j = 0; j < njobs; ++j) {
        if (jobs[j].add1) delta_rows<true, true>(jobs[j], n);
        else if (jobs[j].sub1) delta_rows<true, false>(jobs[j], n);
        else delta_rows<false, false>(jobs[j], n);
    }
}

#if LANEV
// R vectors of an entry's lanes from lane l, held in registers through every row of the refresh, so the entry is
// read and written once rather than once a row
template <int R>
inline void refresh_tile(Lane* entry, const Lane* const* sub, int nsub,
                         const Lane* const* add, int nadd, Lane* lanes, int l) {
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
#endif

// Lanes wrap, so the order of the rows does not matter.
void refresh_cached(Lane* entry, const Lane* const* sub, int nsub,
                    const Lane* const* add, int nadd, Lane* lanes, int n) {
#if LANEV
    // Vectors a tile. AVX2 adds a row from memory, so all its sixteen registers hold lanes. NEON has 32
#if (defined(LK_AVX2) && !defined(LK_AVX512)) || defined(LK_NEON)
    constexpr int R = 16;
#else
    constexpr int R = 8;
#endif
    int l = 0;
    for (; l + R * LANEV <= n; l += R * LANEV) refresh_tile<R>(entry, sub, nsub, add, nadd, lanes, l);
    for (; l < n; l += 64) refresh_tile<64 / LANEV>(entry, sub, nsub, add, nadd, lanes, l);   // L1 is a multiple of 64
#else
    for (int l = 0; l < n; ++l) {
        int v = entry[l];
        for (int i = 0; i < nsub; ++i) v -= sub[i][l];
        for (int i = 0; i < nadd; ++i) v += add[i][l];
        entry[l] = lanes[l] = Lane(v);
    }
#endif
}

#if LANEV
// R vectors of the relation lanes from lane l, held in registers through every row
template <int R>
inline void rel_tile(const Lane* parent, Lane* child, const Lane* table, const uint32_t* add, int na,
                     const uint32_t* sub, int ns, int T, int l) {
    LaneV a[R];
    for (int k = 0; k < R; ++k) a[k] = lanev_load(parent + l + LANEV * k);
    for (int i = 0; i < na; ++i) {
        const Lane* row = table + size_t(add[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) a[k] = lanev_add(a[k], lanev_load(row + LANEV * k));
    }
    for (int i = 0; i < ns; ++i) {
        const Lane* row = table + size_t(sub[i]) * size_t(T) + l;
        for (int k = 0; k < R; ++k) a[k] = lanev_sub(a[k], lanev_load(row + LANEV * k));
    }
    for (int k = 0; k < R; ++k) lanev_store(child + l + LANEV * k, a[k]);
}
#endif

// gen768t (LNT8 nets): child = parent + the add rows - the sub rows on the T relation lanes
void rel_rows(const Lane* parent, Lane* child, const Lane* table, const uint32_t* add, int na,
              const uint32_t* sub, int ns, int T) {
#if LANEV
    int l = 0;
    for (; l + 256 <= T; l += 256) rel_tile<256 / LANEV>(parent, child, table, add, na, sub, ns, T, l);
    for (; l < T; l += 64) rel_tile<64 / LANEV>(parent, child, table, add, na, sub, ns, T, l);
#else
    for (int l = 0; l < T; ++l) {
        int v = parent[l];
        for (int i = 0; i < na; ++i) v += table[size_t(add[i]) * size_t(T) + size_t(l)];
        for (int i = 0; i < ns; ++i) v -= table[size_t(sub[i]) * size_t(T) + size_t(l)];
        child[l] = Lane(v);
    }
#endif
}

// SCReLU and quantization in one pass, both sides' activation bytes, the side to move's first. REL:
// lanes 0..T-1 are read with their relation term, the sum of two lanes that each count from the lower end of a window.
// It passes 255 long before it reaches the window of SCReLU (load() checks that), so what it has above 255 is all that
// counts. T and L1 are multiples of 64 (load() checks both), so every vector lies on one side of T.
template <bool REL>
inline void activate(const Lane* acc_stm, const Lane* acc_nstm, [[maybe_unused]] const RelLanes* rel,
                     const TailView& t, int L1, uint8_t* out) {
    const int one = t.windows.board, two = one + t.windows.rel - 255;
    for (int side = 0; side < 2; ++side) {
        const Lane* acc = side == 0 ? acc_stm : acc_nstm;
        [[maybe_unused]] const Lane* r = !REL ? nullptr : side == 0 ? rel->stm : rel->nstm;
        const int T = REL ? rel->T : 0;
#if LANEV
        const LaneV top = lanev_set1(LANE_ONE), most = lanev_set1(255), below = lanev_set1(one), beside = lanev_set1(two);
        for (int l = 0; l < L1; l += LANEV) {
            const LaneV x = lanev_load(acc + l);
            const LaneV c = l < T ? lanev_over(lanev_over(x, lanev_sub(most, lanev_load(r + l))), beside) : lanev_over(x, below);
#if defined(LK_L2_GROUPS)
            uint8_t* const at = out + t.l2_slot[(side * L1 + l) / 32] + l % 32;   // the chunk's slot
#else
            uint8_t* const at = out + side * L1 + l;
#endif
            lanev_store(at, lanev_squares(lanev_min(c, top)));
        }
#else
        for (int l = 0; l < L1; ++l) {
            const int c = std::clamp(l < T ? acc[l] + r[l] - 255 - two : acc[l] - one, 0, LANE_ONE);
            out[side * L1 + l] = uint8_t((c * c + (1 << (LANE_SHIFT - 1))) >> LANE_SHIFT);
        }
#endif
    }
}

template <bool REL>
float forward_int8_impl(const Lane* acc_stm, const Lane* acc_nstm, [[maybe_unused]] const RelLanes* rel, const TailView& t,
                        int L1, int L2, int L3) {
    alignas(64) uint8_t h_i8[2 * NNUE_L1_MAX];
    activate<REL>(acc_stm, acc_nstm, rel, t, L1, h_i8);
#if defined(LK_AVX2)
    const __m256 sc127 = _mm256_set1_ps(127.0f);  // shared for quant8 (L3/out)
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
#elif defined(LK_L2_GROUPS)
    // L2 for AVX2 alone, the level Zen 2 runs, where vpmaddubsw and vpmaddwd share one pipe (FP0), so
    // vpmaddubsw is the loop's only multiply. A group of G chunks (G slots side by side) adds its products in int16, x:
    // group_chunks chose the groups so that the sum is exact for every output whatever the activations. Each output
    // keeps two int16 sums: lo, of the x's in wrapping
    // arithmetic, and hi, of their high bytes x >> 8 (in [-128, 127]). x - 256 (x >> 8) is x's low byte, in
    // [0, 255], so lo - 256 hi is the low bytes' sum, exact although lo wrapped: it lies in [0, 255 n] for n
    // terms, below 2^15 for n <= 128 (the static_assert at ACT_MAX), and hi stays within 128 n. The lane's
    // total is then 256 hi + (lo - 256 hi), widened once at the end. Four outputs a pass keep the eight sums
    // in registers. load()
    // admits only L1 a multiple of 32, so the activations came from the 32-lane loop above, which writes each
    // chunk to its slot.
    {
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
        const auto dots = [&]<int G>(std::integral_constant<int, G>) {
            const int8_t* w = t.l2_w;
            for (int q = 0; q < L2; q += 4) {
                __m256i lo0 = _mm256_setzero_si256(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                __m256i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
                for (const uint8_t* a = h_i8; a < h_i8 + 2 * L1; a += 32 * G, w += 128 * G) {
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
                // the four outputs' sums: two vphaddd levels, then the 128-bit halves added (outputs q to q + 3)
                const __m256i r = _mm256_hadd_epi32(_mm256_hadd_epi32(total(lo0, hi0), total(lo1, hi1)),
                                                    _mm256_hadd_epi32(total(lo2, hi2), total(lo3, hi3)));
                _mm_store_si128((__m128i*)(d + q), _mm_add_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
            }
        };
        by_group(t.l2_group, dots);
        for (int o = 0; o < L2; o += 8)
            tail8(_mm256_load_si256((const __m256i*)(d + o)), t.l2_b + o, t.ics2 + o, h2 + o);
    }
#else
    // AVX2 SF-style chunk L2 (chunk-major weights, reordered at load), eight outputs a pass (L2 is a multiple of 8).
    // With AVX-VNNI each chunk's dot is one VPDPBUSD.
    for (int q = 0; q < L2; q += 8) {
        __m256i sum[8];
        for (__m256i& s : sum) s = _mm256_setzero_si256();
        const int8_t* w = t.l2_w + 32 * q;
        for (int i = 0; i < 2 * L1; i += 32, w += 32 * L2) {
            const __m256i chunk = _mm256_loadu_si256((const __m256i*)(h_i8 + i));
            for (int o = 0; o < 8; ++o) sum[o] = dpbusd256(sum[o], chunk, _mm256_loadu_si256((const __m256i*)(w + 32 * o)));
        }
        // The eight outputs' sums in one register: two vphaddd levels leave, in each 128-bit half, four
        // outputs' sums over that half's lanes. The halves added give outputs 0-3, the second pair 4-7.
        const __m256i s0 = _mm256_hadd_epi32(_mm256_hadd_epi32(sum[0], sum[1]), _mm256_hadd_epi32(sum[2], sum[3]));
        const __m256i s1 = _mm256_hadd_epi32(_mm256_hadd_epi32(sum[4], sum[5]), _mm256_hadd_epi32(sum[6], sum[7]));
        const __m128i d0 = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
        const __m128i d1 = _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1));
        tail8(_mm256_inserti128_si256(_mm256_castsi128_si256(d0), d1, 1), t.l2_b + q, t.ics2 + q, h2 + q);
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
    // two halves.
    // L2 in groups of chunks, the AVX2 kernel's steps and its layout (its comment says why the int16 sums lo and hi are
    // exact): on these CPUs too pmaddubsw and pmaddwd share one port, so the loop does without pmaddwd. A chunk's two
    // halves add to the same sums, twice the terms a lane (the static_assert at ACT_MAX).
    const __m128i ones = _mm_set1_epi16(1);
    uint8_t h2_i8[NNUE_DENSE_MAX];
    {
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
        const auto dots = [&]<int G>(std::integral_constant<int, G>) {
            const int8_t* w = t.l2_w;
            for (int q = 0; q < L2; q += 4) {
                __m128i lo0 = _mm_setzero_si128(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                __m128i hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0;
                for (const uint8_t* a = h_i8; a < h_i8 + 2 * L1; a += 32 * G, w += 128 * G)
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
                tail4(h2_i8 + q, d, t.l2_b + q, t.ics2 + q);
            }
        };
        by_group(t.l2_group, dots);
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
    // x86-64 without SSE4.1: the dense dots in 16-byte blocks (SSSE3's pmaddubsw where the build has it, SSE2
    // widening otherwise), the rest as in the portable path.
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
    uint8_t h2_i8[NNUE_DENSE_MAX], h3_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L2; ++o) h2_i8[o] = round_u8(h2[o] * 127.0f);
    for (int o = 0; o < L3; ++o)
        h3_i8[o] = round_u8(clip01(bias_add(t.l3_b[o], dot_i8_128(t.l3_w + o * L2, h2_i8, L2), t.ics3[o])) * 127.0f);
    return bias_add(t.out_b, dot_i8_128(t.out_w, h3_i8, L3), t.icso);
#elif defined(LK_NEON)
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
    const auto dot = [](const int8_t* w, const uint8_t* a, int n) {
        int32_t sum = 0;
        for (int i = 0; i < n; ++i) sum += w[i] * a[i];
        return sum;
    };
    uint8_t h2_i8[NNUE_DENSE_MAX], h3_i8[NNUE_DENSE_MAX];
    for (int o = 0; o < L2; ++o)
        h2_i8[o] = round_u8(clip01(bias_add(t.l2_b[o], dot(t.l2_w + o * 2 * L1, h_i8, 2 * L1), t.ics2[o])) * 127.0f);
    for (int o = 0; o < L3; ++o)
        h3_i8[o] = round_u8(clip01(bias_add(t.l3_b[o], dot(t.l3_w + o * L2, h2_i8, L2), t.ics3[o])) * 127.0f);
    return bias_add(t.out_b, dot(t.out_w, h3_i8, L3), t.icso);
#endif
}

float forward_int8(const Lane* acc_stm, const Lane* acc_nstm, const TailView& t, int L1, int L2, int L3) {
    return forward_int8_impl<false>(acc_stm, acc_nstm, nullptr, t, L1, L2, L3);
}

float forward_int8_rel(const Lane* acc_stm, const Lane* acc_nstm, const RelLanes& rel, const TailView& t,
                       int L1, int L2, int L3) {
    return forward_int8_impl<true>(acc_stm, acc_nstm, &rel, t, L1, L2, L3);
}

} // namespace

#if defined(LK_AVX512VNNI)
#define LK_L2_LAYOUT L2Layout::ByInput4
#define LK_L3_BATCHED true
#elif defined(LK_L2_GROUPS)
#define LK_L2_LAYOUT L2Layout::Groups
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
    LK_NAME, LK_L2_LAYOUT, LK_L3_BATCHED,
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
#undef LK_L3_BATCHED
#undef LANEV

#endif  // !LUMINEX_NNUE_DISPATCH || LK_NAMESPACE
