#!/usr/bin/env bash
# Builds karan's C/C++ library (see c/karan.h) into build/c: libkaran for the platform's oldest CPU, or
# `target-cpu`, beside the Mojo runtime libraries it loads, the header, a CMake package config
# (`karanConfig.cmake`), and a pkg-config file (`karan.pc`).
#
#     pixi run build-c [target-cpu]
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
out=$root/build/c
# The file is not c/karan.mojo, which would be a module of the package's own name importing itself.
BUNDLE_NAME=karan bash "$root/scripts/bundle.sh" --library "$root/c/karan_c.mojo" "$out" "$@"
cp "$root/c/karan.h" "$out/"

version=$(awk -F '"' '/^version = / { print $2; exit }' "$root/pixi.toml")
if [ "$(uname -s)" = Darwin ]; then
    libfile=libkaran.dylib
else
    libfile=libkaran.so
fi

cat > "$out/karanConfig.cmake" <<EOF
# CMake package configuration for karan (C/C++ library).
# Usage:
#   list(APPEND CMAKE_PREFIX_PATH "/path/to/karan-c")
#   find_package(karan REQUIRED)
#   target_link_libraries(my_tool PRIVATE karan::karan)
if(NOT TARGET karan::karan)
    add_library(karan::karan SHARED IMPORTED)
    set_target_properties(karan::karan PROPERTIES
        IMPORTED_LOCATION "\${CMAKE_CURRENT_LIST_DIR}/${libfile}"
        INTERFACE_INCLUDE_DIRECTORIES "\${CMAKE_CURRENT_LIST_DIR}"
        INTERFACE_LINK_OPTIONS "-Wl,-rpath,\${CMAKE_CURRENT_LIST_DIR}"
    )
endif()
set(karan_FOUND TRUE)
set(karan_VERSION "${version}")
EOF

cat > "$out/karan.pc" <<EOF
prefix=\${pcfiledir}
libdir=\${prefix}
includedir=\${prefix}

Name: karan
Description: Exact pairwise sequence alignment (C/C++ library)
Version: ${version}
Cflags: -I\${includedir}
Libs: -L\${libdir} -lkaran -Wl,-rpath,\${libdir}
EOF
