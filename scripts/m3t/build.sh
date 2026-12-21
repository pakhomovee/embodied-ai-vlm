#!/bin/sh
set -eu
source_dir="$1"
build_dir="${2:-runs/m3t/build}"
if [ "$(uname -s)" = Darwin ]; then
    omp_prefix="$(brew --prefix libomp)"
    cmake -S scripts/m3t -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
        "-DM3T_SOURCE=$source_dir" \
        "-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp -I$omp_prefix/include" \
        -DOpenMP_CXX_LIB_NAMES=omp "-DOpenMP_omp_LIBRARY=$omp_prefix/lib/libomp.dylib"
else
    cmake -S scripts/m3t -B "$build_dir" -DCMAKE_BUILD_TYPE=Release "-DM3T_SOURCE=$source_dir"
fi
cmake --build "$build_dir" --parallel 6
