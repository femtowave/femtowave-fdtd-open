#!/usr/bin/env bash
# Builds the v1 binaries. The build layout was chosen by measurement, not by preference.
#
#   One TU containing both scenes: bit-identical results, but PBC is +4.58% slower (fails gate P-b).
#   Separate compilation + link: bit-identical, -0.36% (within the 0.63% noise floor) => used.
#   => Separate compilation is required by gate P-b, not a style choice. Going back to one TU fails P-b.
#
# The other compile-time axis is precision. real_t is a single type shared by all scenes.
#   production profile (fp32): all scenes, selected at run time with --scene   -> bin/femtowave
#   fp64 profile (doc 86): all scenes, selected at run time with --scene       -> bin/femtowave_fp64
#     fp64 PBC is validated against the TMM thin-slab external reference (doc 66).
#   open-space validation profile (fp64, legacy layout, kept for existing acceptance tools) -> bin/femtowave_fp64_open
#
# Progress output: nvcc prints nothing while it compiles, so the script prints a line before each compile step and
# one line with the elapsed seconds ($SECONDS) when each program is finished. These echo lines do not change what
# is compiled or how.
set -e
CUDA=${CUDA:-/usr/local/cuda-12.6}
ARCH=${ARCH:--arch=sm_86}
OUT=${OUT:-bin}
mkdir -p "$OUT" obj

echo "femtowave build: $OUT/femtowave (fp32) and $OUT/femtowave_fp64, plus $OUT/femtowave_fp64_open for the acceptance tools"
echo "About 8 minutes on an RTX 3060 machine, longer when the machine is busy."
echo "nvcc prints nothing while it compiles; a step can be silent for a long time. That is normal."
echo

# Production always uses the fastest option that passes the accuracy gate:
#   -DFDTD_C32_FP32          chunked DFT GEMM in fp32 (SGEMM). Without it the chunked GEMM runs in fp64 (DGEMM),
#                            ~3x slower at nfreq=471 (doc 58 section 3). Gate: tools/verify_accuracy.sh.
#   -DFDTD_PRODUCTION_CHUNKED  the production binary defaults to the chunked DFT (T=1024 when it fits in memory)
#                            for every feature, including oblique incidence, rerun and CUDA Graph.
#                            FDTD_DFT_BACKEND=running still selects the running DFT.
#   The acceptance tools compile without these macros, so their default path (and the golden files) is unchanged.
# FDTD_PBC_EXTRA: PBC kernel flags for the production build: -DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS -DFDTD_PBC_MATPACK.
#   Validated bit-identical on Tesla V100 (jobs S1b, MG1c, MG6) and 6 % faster on the PBC step there, so they are the DEFAULT
#   when the build targets sm_70. On the RTX 3060 (sm_86) only HOIST_H is the default: there it alone is bit-identical
#   (5 PBC cases + verify_pbc golden and PLRC) and 5.4 % faster (3615 -> 3823 MCUPS), STCS adds nothing and MATPACK is 3 %
#   slower (jobs 454, 455). Every other architecture keeps an empty default until that card's own speed gate has been
#   measured. Set FDTD_PBC_EXTRA explicitly to override either way (FDTD_PBC_EXTRA="" = none;
#   FDTD_PBC_EXTRA="-DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS -DFDTD_PBC_MATPACK" = all three).
#   -DFDTD_PBC_SPLIT_CPML_DEFAULT (sm_70 only): a one-GPU, one-domain PBC run uses the CPML-specialized launches unless
#   FDTD_PBC_SPLIT_CPML=0 (byte-identical outputs; V100 long runs L32: 7-8 % less wall time; no gain on the RTX 3060,
#   job 469, so sm_86 keeps it off). Multi-GPU and multi-domain runs keep the full-domain launch.
PBC_EXTRA_V100="-DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS -DFDTD_PBC_MATPACK -DFDTD_PBC_SPLIT_CPML_DEFAULT"
if [ -n "${FDTD_PBC_EXTRA+x}" ]; then PBC_EXTRA=$FDTD_PBC_EXTRA
elif [[ "$ARCH" == *sm_70* ]]; then PBC_EXTRA=$PBC_EXTRA_V100
elif [[ "$ARCH" == *sm_86* ]]; then PBC_EXTRA="-DFDTD_PBC_HOIST_H"
else PBC_EXTRA=; fi
echo "[build] ARCH=$ARCH  PBC_EXTRA='${PBC_EXTRA}'"
FP32="-O3 $ARCH --use_fast_math -DFDTD_BUILD_FASTMATH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_C32_FP32 -DFDTD_PRODUCTION_CHUNKED $PBC_EXTRA -lcublas -I src"
FP64="-O3 $ARCH -std=c++17 -lcublas -I src"   # -std=c++17 explicit: scene_pbc.cu uses std::filesystem; gcc 9 defaults to C++14 (gcc 9 build host)
# pbc-oblique (doc 89): the Bloch oblique-incidence scene is built with the flags it was validated with
# (no --use_fast_math). It is compiled separately, so it does not affect the codegen of the other two scenes.
# The driver links it only when built with -DFDTD_SCENE_WITH_BLOCH.
BL32="-O3 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_SCENE_NO_MAIN"
BL64="-O3 $ARCH -std=c++17 -DFDTD_SCENE_NO_MAIN"
# waveguide (F2, docs/waveguide.md): like pbc-oblique, its own translation unit without --use_fast_math.
WG32="-O3 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_SCENE_NO_MAIN -I src"
WG64="-O3 $ARCH -std=c++17 -DFDTD_SCENE_NO_MAIN -I src"

T0=$SECONDS
echo "[1/3] production build (fp32, four scenes, --scene at run time)"
echo "      compiling src/scene_pbc.cu"
$CUDA/bin/nvcc $FP32 -DFDTD_SCENE_NO_MAIN  -c -o obj/pbc.o    src/scene_pbc.cu
echo "      compiling src/scene_openspace.cu"
$CUDA/bin/nvcc $FP32 -DFDTD_SCENE_NO_MAIN  -c -o obj/open.o   src/scene_openspace.cu
echo "      compiling src/scene_pbc_oblique.cu"
$CUDA/bin/nvcc $BL32                      -c -o obj/bloch.o  src/scene_pbc_oblique.cu
echo "      compiling src/scene_waveguide.cu"
$CUDA/bin/nvcc $WG32                      -c -o obj/wg.o     src/scene_waveguide.cu
echo "      compiling src/fdtd.cu (driver)"
$CUDA/bin/nvcc $FP32 -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -DFDTD_SCENE_WITH_WG -c -o obj/driver.o src/fdtd.cu
echo "      linking"
$CUDA/bin/nvcc $FP32 -o "$OUT/femtowave" obj/pbc.o obj/open.o obj/bloch.o obj/wg.o obj/driver.o
echo "[1/3] $OUT/femtowave built ($((SECONDS - T0)) s)"

T0=$SECONDS
echo "[2/3] fp64 build (four scenes, --scene at run time; compiled separately and linked, like production)"
echo "      compiling src/scene_pbc.cu"
$CUDA/bin/nvcc $FP64 -DFDTD_SCENE_NO_MAIN  -c -o obj/pbc64.o    src/scene_pbc.cu
echo "      compiling src/scene_openspace.cu"
$CUDA/bin/nvcc $FP64 -DFDTD_SCENE_NO_MAIN  -c -o obj/open64.o   src/scene_openspace.cu
echo "      compiling src/scene_pbc_oblique.cu"
$CUDA/bin/nvcc $BL64                      -c -o obj/bloch64.o  src/scene_pbc_oblique.cu
echo "      compiling src/scene_waveguide.cu"
$CUDA/bin/nvcc $WG64                      -c -o obj/wg64.o     src/scene_waveguide.cu
echo "      compiling src/fdtd.cu (driver)"
$CUDA/bin/nvcc $FP64 -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -DFDTD_SCENE_WITH_WG -c -o obj/driver64.o src/fdtd.cu
echo "      linking"
$CUDA/bin/nvcc $FP64 -o "$OUT/femtowave_fp64" obj/pbc64.o obj/open64.o obj/bloch64.o obj/wg64.o obj/driver64.o
echo "[2/3] $OUT/femtowave_fp64 built ($((SECONDS - T0)) s)"

T0=$SECONDS
echo "[3/3] open-space validation build (fp64, open-space only; existing acceptance tools use this name)"
echo "      compiling src/fdtd.cu"
$CUDA/bin/nvcc $FP64 -DFDTD_DEFAULT_SCENE_OPEN -DFDTD_SCENE_EXCLUDE_PBC -o "$OUT/femtowave_fp64_open" src/fdtd.cu
echo "[3/3] $OUT/femtowave_fp64_open built ($((SECONDS - T0)) s)"

echo
echo "Usage: $OUT/femtowave --scene pbc       <PBC flag-style arguments>"
echo "       $OUT/femtowave --scene pbc-oblique <oblique-incidence flags, see docs/pbc_oblique.md>"
echo "       $OUT/femtowave --scene openspace <nmax mat gridN nfreq radius>"
echo "       $OUT/femtowave_fp64 --scene pbc|openspace ...   (fp64, same arguments)"
echo
echo "Build complete ($SECONDS s in total). Next: examples/01_mie_sphere/run.sh a   (about 10 s on an RTX 3060)."
echo "Questions: femtowave250@gmail.com"
