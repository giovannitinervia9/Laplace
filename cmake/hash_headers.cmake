# cmake -DSOURCE_DIR=<Laplace> -DSOURCES=<files> -DVERSION=<x.y.z> -DOUT=<file> -P hash_headers.cmake: writes in a header
# the version of Laplace and a hash of all its headers, those of src included, and of SOURCES, the sources that a library of compiled laws holds
# compiled. Such a library must share them with the program that loads it. The ends of the lines do not count.
file(GLOB_RECURSE files RELATIVE ${SOURCE_DIR} ${SOURCE_DIR}/include/laplace/*.hpp ${SOURCE_DIR}/src/*.hpp)
list(APPEND files ${SOURCES})
list(SORT files)
set(all "")
foreach(file IN LISTS files)
  file(READ ${SOURCE_DIR}/${file} text)
  string(REPLACE "\r" "" text "${text}")
  string(SHA256 hash "${text}")
  string(APPEND all "${file} ${hash}\n")
endforeach()
string(SHA256 hash "${all}")
string(SUBSTRING ${hash} 0 16 hash)
set(text "// Written by cmake/hash_headers.cmake.\n#pragma once\n#define LAPLACE_VERSION_TEXT \"${VERSION}\"\n#define LAPLACE_HEADERS_HASH \"${hash}\"\n")
file(CONFIGURE OUTPUT ${OUT} CONTENT "${text}" @ONLY)  # an unchanged file keeps its time
file(TOUCH ${OUT}.stamp)
