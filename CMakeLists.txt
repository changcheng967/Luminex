cmake_minimum_required(VERSION 3.20)
# Single source of truth for the version: src/luminex.h (ENGINE_VERSION).
# Bump the version THERE only — CMake reads it so project(), installers, and
# the UCI id line can never disagree again (the v6.2.0 release shipped with
# binaries reporting 6.1.0 because the string lived in two places).
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/luminex.h" _LUX_HDR)
string(REGEX MATCH "ENGINE_VERSION = \"([0-9]+\\.[0-9]+\\.[0-9]+)\"" _LUX_VER "${_LUX_HDR}")
if(NOT CMAKE_MATCH_1)
    message(FATAL_ERROR "cannot parse ENGINE_VERSION from src/luminex.h")
endif()
# The oldest macOS the binary runs on. With no target, clang builds for the
# macOS it runs on, so v6.6.0's first macOS binary needed macOS 26, the
# runner's. 13.3 is the oldest that has what the engine uses: std::format
# (the UCI info lines) formats floating point through std::to_chars, which
# macOS ships from 13.3. Every Apple silicon Mac runs macOS 13. project()
# reads the target, so it comes first.
set(CMAKE_OSX_DEPLOYMENT_TARGET "13.3" CACHE STRING "Oldest macOS the binary runs on")
project(Luminex VERSION ${CMAKE_MATCH_1} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# One binary for every CPU of its architecture, as the releases ship for x86-64
# and for 64-bit ARM Linux: the engine compiled for the oldest CPU it runs on
# (x86-64-v2, or x86-64 with POPCNT under clang-cl, and Armv8-A on ARM), and the
# network kernels (src/nnue_kernels.h) compiled once per instruction-set level,
# each with its level's flags. At run time nnue.cpp uses the best level the CPU
# and its OS support (cpuid and xgetbv, or Linux's AT_HWCAP on ARM), or a lower
# one the SimdLevel option asks for. LUMINEX_MARCH and LUMINEX_MSVC_ARCH do not
# apply. Off, the default and OpenBench's build, the kernels are compiled into
# nnue.cpp for LUMINEX_MARCH and called directly.
option(LUMINEX_DISPATCH "One binary that picks its network kernels for the CPU at run time (x86-64, 64-bit ARM Linux)" OFF)
if(LUMINEX_DISPATCH)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(_lux_arm ON)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
        set(_lux_arm OFF)
    else()
        message(FATAL_ERROR "LUMINEX_DISPATCH builds for x86-64 and for 64-bit ARM Linux, not ${CMAKE_SYSTEM_NAME} on ${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "LUMINEX_DISPATCH needs GCC, Clang or clang-cl (-T ClangCL): the kernel files take GCC-style instruction-set flags")
    endif()
endif()

# One static file that needs nothing from the system, as the releases ship for
# 64-bit ARM Linux. Built with clang and LLVM's libc++ against musl, as on
# Alpine, it runs on every such Linux and on Android. It starts at
# luminex_start (src/main.cpp).
option(LUMINEX_STATIC "Link statically (64-bit ARM Linux with musl and libc++, as on Alpine)" OFF)
if(LUMINEX_STATIC AND NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$"))
    message(FATAL_ERROR "LUMINEX_STATIC builds for 64-bit ARM Linux, not ${CMAKE_SYSTEM_NAME} on ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# Detect CPU features
include(CheckCXXCompilerFlag)

# Helper: check if a compile flag works
function(try_add_flag flag)
    string(REPLACE "=" "_" flag_var ${flag})
    string(REPLACE "-" "_" flag_var ${flag_var})
    check_cxx_compiler_flag(${flag} HAS_${flag_var})
    if(HAS_${flag_var})
        add_compile_options(${flag})
    endif()
endfunction()

# The Microsoft C runtime marks fopen, fscanf and getenv deprecated in favour
# of its own _s variants, which no other platform has; the engine keeps the
# standard calls
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# The C and C++ runtime linked into the .exe (/MT), so it runs on a Windows
# without the Visual C++ Redistributable. v6.6.0's first Windows binaries
# needed it (MSVCP140, VCRUNTIME140 and VCRUNTIME140_1 DLLs). For clang-cl and
# for clang++ building for the MSVC ABI alike: CMake's default is the DLL.
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Compiler flags for maximum performance
if(MSVC)
    add_compile_options(/W4 /Zi)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(/Od /RTC1)
    else()
        # Aggressive optimization
        add_compile_options(/O2 /Ob2 /Ot /Oi /GL /GS-)
        add_link_options(/LTCG)
    endif()

    # Instruction set: an explicit level for the CPUs the binary is meant for.
    # This used to probe /arch:AVX512, then AVX2, then SSE4_2 and keep the newest
    # the compiler accepted, which tests the compiler rather than the target CPU.
    # The probe's HAS_ names never matched either, so every accepted flag was
    # added: MSVC kept the last valid one (AVX2) and clang-cl, whose last one
    # (SSE4_2) is not a valid x64 level, dropped them all and built for SSE2.
    # The release build is LUMINEX_DISPATCH, which takes no /arch.
    set(LUMINEX_MSVC_ARCH "AVX2" CACHE STRING "/arch level for MSVC and clang-cl: AVX512, AVX2 or SSE2 (the x64 default, no flag)")
    if(NOT LUMINEX_MSVC_ARCH MATCHES "^(AVX512|AVX2|SSE2)$")
        message(FATAL_ERROR "LUMINEX_MSVC_ARCH must be AVX512, AVX2 or SSE2, not '${LUMINEX_MSVC_ARCH}'")
    endif()
    if(LUMINEX_DISPATCH)
        # The x64 default (SSE2) with POPCNT, as the compatibility build ran:
        # MSVC emits popcnt for __popcnt64 at any level, clang-cl only with it.
        add_compile_options(-mpopcnt)
    elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Debug" AND NOT LUMINEX_MSVC_ARCH STREQUAL "SSE2")
        add_compile_options(/arch:${LUMINEX_MSVC_ARCH})
    endif()
else()
    # GCC/Clang
    add_compile_options(-Wall -Wextra)
    add_compile_options(-fno-fast-math -funroll-loops -fomit-frame-pointer -fno-strict-aliasing)

    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(-O0 -g)
    else()
        add_compile_options(-O3 -fno-exceptions -fno-rtti)

        # Instruction set. Local builds default to the build machine (native) and
        # CI to x86-64-v3 (AVX2 + BMI2); LUMINEX_MARCH overrides both for
        # portable binaries: a binary built on one machine and run on others
        # SIGILLs there if it was built native (a Hygon Zen-1 pod lacks AVX2).
        # The release builds are LUMINEX_DISPATCH: x86-64-v2 here, Armv8-A on ARM.
        # A -march in CMAKE_CXX_FLAGS cannot do this: the options added here
        # come later on the command line and win, which is how the v6.3.0
        # "SSE4.2" Linux binary came out byte-identical to the AVX2 one.
        # Apple silicon gets armv8.4-a: Apple clang accepts -march=native there
        # but builds without the dot-product extension, and every Apple silicon
        # Mac has Armv8.4 with it, which makes the network kernels faster.
        if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
            set(_lux_march_default "armv8.4-a")
        elseif(CI)
            set(_lux_march_default "x86-64-v3")
        else()
            set(_lux_march_default "native")
        endif()
        set(LUMINEX_MARCH "${_lux_march_default}" CACHE STRING "-march level (native, x86-64-v2, x86-64-v3, ...)")
        # The universal builds' engine runs on any x86-64-v2 CPU, or on any 64-bit
        # ARM one (Armv8-A), and their kernel files carry the higher levels (below).
        if(LUMINEX_DISPATCH AND _lux_arm)
            set(_lux_march "armv8-a")
        elseif(LUMINEX_DISPATCH)
            set(_lux_march "x86-64-v2")
        else()
            set(_lux_march "${LUMINEX_MARCH}")
        endif()
        try_add_flag(-march=${_lux_march})
        string(REPLACE "-" "_" _lux_march_ok "HAS__march_${_lux_march}")
        if(NOT ${_lux_march_ok} AND NOT _lux_march STREQUAL "native")
            message(FATAL_ERROR "the compiler rejects -march=${_lux_march}")
        endif()
        if(_lux_march STREQUAL "native")
            try_add_flag(-mtune=native)
        endif()

        # clang++ building for the MSVC ABI (Windows, Ninja) links with lld-link,
        # which runs clang's link-time optimization: Microsoft's linker reads no
        # LLVM bitcode. The flag check below links too, so it needs lld as well.
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
            add_link_options(-fuse-ld=lld)
            set(CMAKE_REQUIRED_LINK_OPTIONS -fuse-ld=lld)
        endif()

        # Link-time optimization (safe on GCC/Clang)
        try_add_flag(-flto)
        if(HAS__flto)
            add_link_options(-flto)
        endif()

        # clang on Linux: no PIE, linked by lld. clang 23 + lld + no PIE is the
        # fastest build measured, +25% game speed and +16-22% bench over gcc 14
        # on the molab SPRT workers (2026-11-17): a PIE reaches every table
        # through position-independent addressing. lld also links clang's LTO.
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
            try_add_flag(-fno-pie)
            if(NOT LUMINEX_STATIC)   # -static alone links no PIE
                add_link_options(-no-pie)
            endif()
            include(CheckLinkerFlag)
            check_linker_flag(CXX "-fuse-ld=lld" HAS_LLD)
            if(HAS_LLD)
                add_link_options(-fuse-ld=lld)
            endif()
        endif()
    endif()
endif()

# How clang lays out the hot code, which is larger than a processor's cache for
# code. A profile, from LUMINEX_PGO below or from OpenBench's client, tells it
# what is hot. Hot call sites are inlined no more than an inline hint allows
# (LLVM's default is 3000), which beat full PGO on every CPU of GitHub's runners
# measured. The blocks of a function follow the ext-TSP algorithm (Newell and
# Pupyrev 2020), which LLVM has and leaves off: more jumps fall through to the
# next block. Together 1.008 times as fast on the EPYC 7702. The compile takes
# both options, and so does the LTO link, where the linker is clang's.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND (HAS_LLD OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    foreach(_lux_layout -hot-callsite-threshold=325 -enable-ext-tsp-block-placement=1)
        add_compile_options("SHELL:-mllvm ${_lux_layout}")
        # The Windows build has no LTO link: clang-cl ignores /GL. clang++ for
        # the MSVC ABI (Ninja) links with lld-link, which takes an option as one
        # argument, -mllvm:<option>; in two it drops both with a warning
        if(CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC" AND NOT MSVC)
            add_link_options("LINKER:-mllvm:${_lux_layout}")
        elseif(NOT MSVC)
            add_link_options("LINKER:-mllvm,${_lux_layout}")
        endif()
    endforeach()
endif()

# Profile-guided optimization, as the release binaries are built (build.yml):
# "generate" builds an instrumented binary, whose runs (ci.sh pgo-train) write
# what they executed to LLVM_PROFILE_FILE; a .profdata file, llvm-profdata's
# merge of those runs, builds with that profile. Clang and clang-cl only.
# Empty, the default and OpenBench's build, builds without a profile.
set(LUMINEX_PGO "" CACHE STRING "Profile-guided optimization: empty (none), generate (an instrumented build) or a .profdata file")
if(LUMINEX_PGO)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "LUMINEX_PGO needs clang or clang-cl, not ${CMAKE_CXX_COMPILER_ID}")
    endif()
    if(LUMINEX_PGO STREQUAL "generate")
        add_compile_options(-fprofile-instr-generate)
        if(MSVC)
            # clang-cl names its profile runtime in every object; the linker
            # MSBuild runs looks for it only in its own folders
            execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=clang_rt.profile-x86_64.lib
                            OUTPUT_VARIABLE _lux_prof_rt OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(NOT IS_ABSOLUTE "${_lux_prof_rt}")
                message(FATAL_ERROR "LUMINEX_PGO: ${CMAKE_CXX_COMPILER} has no profile runtime (clang_rt.profile-x86_64.lib)")
            endif()
            get_filename_component(_lux_prof_rt_dir "${_lux_prof_rt}" DIRECTORY)
            add_link_options("/LIBPATH:${_lux_prof_rt_dir}")
        else()
            add_link_options(-fprofile-instr-generate)
        endif()
        message(STATUS "Instrumented build: every run writes its profile to LLVM_PROFILE_FILE")
    else()
        get_filename_component(_lux_prof "${LUMINEX_PGO}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        if(NOT EXISTS "${_lux_prof}")
            message(FATAL_ERROR "LUMINEX_PGO: ${_lux_prof} does not exist")
        endif()
        add_compile_options("-fprofile-instr-use=${_lux_prof}" -Wno-profile-instr-unprofiled
                            -Wno-profile-instr-out-of-date)
        message(STATUS "Profile-guided build with ${_lux_prof}")
    endif()
endif()

# The network: nnue.cpp, and in the universal build the kernels once per
# instruction-set level, best first, each with the flags of its level: the
# file written here for a level compiles src/nnue_kernels.h in that level's
# namespace (LK_NAMESPACE; LK_EXPECT is the level's index, which the kernels
# check against the level the flags give). They are compiled without LTO, so
# the link keeps each one's code for its own level, and without FMA
# contraction, so every level rounds alike (the bias adds are FMAs, written
# out: see src/nnue_kernels.h).
set(LUMINEX_NNUE_SOURCES src/nnue.cpp)
if(LUMINEX_DISPATCH)
    add_compile_definitions(LUMINEX_NNUE_DISPATCH)
    set(_lux_k_avx512vnni -march=x86-64-v4 -mavx512vnni)
    set(_lux_k_avx512 -march=x86-64-v4)
    set(_lux_k_avxvnni -march=x86-64-v3 -mavxvnni)
    set(_lux_k_avx2 -march=x86-64-v3)
    set(_lux_k_dotprod -march=armv8-a+dotprod)
    set(_lux_k_base "")   # the engine's own level
    if(MSVC)   # clang-cl
        # MSBuild passes /fp:precise, clang's -ffp-model=precise, which
        # contracts within a statement. -ffp-contract=off overrides that part
        # only, as meant, and clang would say so (-Woverriding-option). The
        # driver reads that warning flag only as itself, not through /clang:.
        set(_lux_k_common /clang:-ffp-contract=off -Wno-overriding-option)
    else()
        set(_lux_k_common -ffp-contract=off -fno-lto)
    endif()
    # Every level in the order of its index
    set(_lux_all_levels avx512vnni avx512 avxvnni avx2 base dotprod)
    if(_lux_arm)
        set(_lux_levels dotprod base)
    else()
        set(_lux_levels avx512vnni avx512 avxvnni avx2 base)
    endif()
    foreach(_lux_level IN LISTS _lux_levels)
        list(FIND _lux_all_levels ${_lux_level} _lux_id)
        set(_lux_src "${CMAKE_CURRENT_BINARY_DIR}/nnue_k_${_lux_level}.cpp")
        file(CONFIGURE OUTPUT "${_lux_src}" CONTENT
             "#define LK_NAMESPACE k_${_lux_level}\n#define LK_EXPECT ${_lux_id}\n#include \"nnue_kernels.h\"\n")
        set(_lux_opts ${_lux_k_${_lux_level}} ${_lux_k_common})
        list(APPEND LUMINEX_NNUE_SOURCES ${_lux_src})
        set_source_files_properties(${_lux_src} PROPERTIES COMPILE_OPTIONS "${_lux_opts}")
    endforeach()
    list(JOIN _lux_levels ", " _lux_level_names)
    message(STATUS "Universal build: network kernels for ${_lux_level_names}, chosen at run time")
endif()

# Source files: UCI, the opening book, main, the threads, the search, the
# endgame tables, the position, move generation, the hash table, the
# evaluations and the network.
set(SOURCES
    src/uci.cpp
    src/book.cpp
    src/main.cpp
    src/thread.cpp
    src/search.cpp
    src/tbprobe.cpp
    src/position.cpp
    src/movegen.cpp
    src/tt.cpp
    src/evaluation.cpp
    src/kpk.cpp
    ${LUMINEX_NNUE_SOURCES}
)
set(HEADERS
    src/luminex.h
    src/types.h
    src/bitboard.h
    src/position.h
    src/movegen.h
    src/largepages.h
    src/tt.h
    src/evaluate.h
    src/nnue.h
    src/search.h
    src/params.h
    src/thread.h
    src/uci.h
    src/book.h
    src/nnue_kernels.h
)

add_executable(luminex ${SOURCES} ${HEADERS})

target_include_directories(luminex PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# A network built into the binary, so it plays with NNUE on its own instead of
# needing the .nnue file beside it; the release builds carry the shipped net.
# The NNUEFile option still loads any other file. MSVC and clang-cl link it as
# a resource, GCC and Clang assemble it in (the end of src/nnue.cpp). Empty, the
# default, builds without one, as OpenBench's Makefile build does.
#
# The shipped network's name has one source: the file name of the network
# .github/scripts/ci.sh pins (its pin_url= line), the network's real name
# (luminex_<architecture>_<NN>..., as in docs/NNUE.md). CMake reads it here, so the
# default NNUEFile, the file ci.sh fetch-net saves, the name a build reports and
# the file a release attaches all follow a net swap with no other edit, and no
# build can name a network it does not carry.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/.github/scripts/ci.sh" _lux_url REGEX "^pin_url=")
string(REGEX REPLACE "^pin_url=.*/" "" LUMINEX_NET_NAME "${_lux_url}")
if(NOT LUMINEX_NET_NAME MATCHES "^luminex_[A-Za-z0-9_]+\\.nnue$")
    message(FATAL_ERROR "ci.sh's pin_url= line names no luminex_*.nnue network: '${_lux_url}'")
endif()
add_compile_definitions("LUMINEX_DEFAULT_NET=\"${LUMINEX_NET_NAME}\"")
set(LUMINEX_EMBED_NET "" CACHE FILEPATH "Network file to build into the binary (empty: none)")
option(LUMINEX_EMBED_PINNED "Build in the pinned network, net/<its real name> as ci.sh fetch-net saves it" OFF)
if(LUMINEX_EMBED_PINNED AND NOT LUMINEX_EMBED_NET)
    set(LUMINEX_EMBED_NET "net/${LUMINEX_NET_NAME}")
endif()
if(LUMINEX_EMBED_NET)
    get_filename_component(_lux_net "${LUMINEX_EMBED_NET}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${_lux_net}")
        message(FATAL_ERROR "LUMINEX_EMBED_NET: ${_lux_net} does not exist")
    endif()
    # The built-in network reports its own file name, whatever file is built in.
    get_filename_component(_lux_net_name "${_lux_net}" NAME)
    target_compile_definitions(luminex PRIVATE "LUMINEX_EMBED_NAME=\"${_lux_net_name}\"")
    if(MSVC)
        enable_language(RC)
        set(_lux_rc "${CMAKE_CURRENT_BINARY_DIR}/luminex_net.rc")
        file(CONFIGURE OUTPUT "${_lux_rc}" CONTENT "LUMINEX_NET RCDATA \"@_lux_net@\"\n" @ONLY)
        target_sources(luminex PRIVATE "${_lux_rc}")
        target_compile_definitions(luminex PRIVATE LUMINEX_EMBED_NET_RC)
        set_source_files_properties("${_lux_rc}" PROPERTIES OBJECT_DEPENDS "${_lux_net}")
    else()
        target_compile_definitions(luminex PRIVATE "LUMINEX_EMBED_NET_FILE=\"${_lux_net}\"")
        # .incbin is invisible to the compiler's dependency scan.
        set_source_files_properties(src/nnue.cpp PROPERTIES OBJECT_DEPENDS "${_lux_net}")
    endif()
    message(STATUS "Building in the network ${_lux_net}")
endif()

# A development build (the rolling luminex-dev pre-release that build.yml
# publishes from every push to main) names itself after its tag, as in
# "id name Luminex dev-20261112-d4774f1a", so a result can be traced to its
# commit. Empty, the default, keeps the version from src/luminex.h.
set(LUMINEX_BUILD_ID "" CACHE STRING "Development build name reported in place of the version (empty: the version)")
if(LUMINEX_BUILD_ID)
    if(NOT LUMINEX_BUILD_ID MATCHES "^[A-Za-z0-9._-]+$")
        message(FATAL_ERROR "LUMINEX_BUILD_ID: letters, digits, '.', '_' and '-' only")
    endif()
    target_compile_definitions(luminex PRIVATE "LUMINEX_BUILD_ID=\"${LUMINEX_BUILD_ID}\"")
    message(STATUS "Development build ${LUMINEX_BUILD_ID}")
endif()

# Optimize for the BUILD machine. The NNUE AVX-512/VNNI paths only compile in
# with the right -march level; measured +12% nps on Xeon 2.6GHz (688K -> 770K).
option(LUMINEX_NATIVE "Optimize for the build machine (-march=native)" OFF)
if(LUMINEX_NATIVE AND LUMINEX_DISPATCH)
    message(FATAL_ERROR "LUMINEX_NATIVE builds for this machine, LUMINEX_DISPATCH for every CPU of its architecture: choose one")
elseif(LUMINEX_NATIVE)
    target_compile_options(luminex PRIVATE -march=native)
endif()

# Platform specific libraries
if(WIN32)
    target_link_libraries(luminex PRIVATE)
endif()

# Link pthreads explicitly: glibc >= 2.34 folds it into libc so CI never
# noticed it was missing, but older sysroots (conda-forge toolchains target
# 2.28) keep it separate and std::thread fails at link time without this.
find_package(Threads REQUIRED)
target_link_libraries(luminex PRIVATE Threads::Threads)

# LUMINEX_STATIC, above. A static libc++ does not name libc++abi itself.
if(LUMINEX_STATIC)
    target_compile_definitions(luminex PRIVATE LUMINEX_STATIC)
    target_link_options(luminex PRIVATE -static "LINKER:-e,luminex_start")
    target_link_libraries(luminex PRIVATE c++abi)
endif()

# A crash prints the crashing thread's stack (std::stacktrace). Off in every
# release. libstdc++ keeps <stacktrace> in libstdc++exp (GCC 14 and later),
# while the MSVC runtime carries its own, for clang-cl and for clang++
# building for the MSVC ABI alike.
option(LUMINEX_STACKTRACE "Print a stack trace when the engine crashes (debugging aid)" OFF)
if(LUMINEX_STACKTRACE)
    target_compile_definitions(luminex PRIVATE LUMINEX_STACKTRACE)
    if(NOT MSVC AND NOT CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
        target_link_libraries(luminex PRIVATE stdc++exp)
    endif()
endif()
