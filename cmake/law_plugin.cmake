# Libraries of compiled laws that a program loads while it runs (include/laplace/model/law_plugin.hpp).
#
# The tool: a target that puts the units of LAPLACE_LAW_UNITS, and the files of LAPLACE_LAW_PLUGIN_SOURCES, in one library.
#
#   cmake -S <Laplace> -B build -DLAPLACE_LAW_UNITS="negbin2-mixture4" <the options of the program's own build>
#   cmake --build build --target laplace_law_plugin          # build/laplace_laws.dll, or .so
#
# LAPLACE_LAW_UNITS=none leaves the files alone. The library holds its own copy of Kokkos and of Laplace.
set(LAPLACE_LAW_PLUGIN_SOURCES "" CACHE STRING "C++ files that enter compiled laws, for the target laplace_law_plugin")
set(LAPLACE_LAW_PLUGIN_NAME "laplace_laws" CACHE STRING "Name of the file that the target laplace_law_plugin makes")

# The sources of Laplace that a library of compiled laws holds compiled. Their text enters the hash that the library must
# share with the program that loads it, as the headers do, those of src included.
set(LAPLACE_LAW_LIBRARY_SOURCES src/model/compiled_forms.cpp src/model/distrib_catalogue.cpp
  src/model/ordinal_response.cpp src/model/link_value.cpp src/engine/build_row_model.cpp
  src/engine/information_of_rows.cpp
  src/model/law_plugin_entry.cpp src/process_end.cpp)
list(TRANSFORM LAPLACE_LAW_LIBRARY_SOURCES PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/ OUTPUT_VARIABLE laplace_law_library_files)

file(GLOB_RECURSE laplace_headers CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/include/laplace/*.hpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp)
set(laplace_headers_hash ${CMAKE_CURRENT_BINARY_DIR}/law_plugin/laplace_headers_hash.hpp)
add_custom_command(OUTPUT ${laplace_headers_hash}.stamp BYPRODUCTS ${laplace_headers_hash}
  COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR} "-DSOURCES=${LAPLACE_LAW_LIBRARY_SOURCES}"
    -DVERSION=${PROJECT_VERSION}
    -DOUT=${laplace_headers_hash} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/hash_headers.cmake
  DEPENDS ${laplace_headers} ${laplace_law_library_files} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/hash_headers.cmake
  COMMENT "Hashing the headers of Laplace" VERBATIM)
add_custom_target(laplace_headers_hash DEPENDS ${laplace_headers_hash}.stamp)

# The side of the program.
laplace_kokkos_sources(src/model/law_plugin.cpp src/model/law_unit_source.cpp src/model/read_law_library.cpp src/model/law_plugin_entry.cpp
  src/process_end.cpp src/model/check_law.cpp src/model/check_vector_law.cpp)
add_library(laplace_law_plugins STATIC src/model/law_plugin.cpp src/model/read_law_library.cpp src/model/open_library.cpp
  src/model/check_law.cpp src/model/check_vector_law.cpp
  src/model/law_unit_source.cpp)
add_library(Laplace::law_plugins ALIAS laplace_law_plugins)
target_include_directories(laplace_law_plugins PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(laplace_law_plugins PUBLIC laplace laplace_model PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(laplace_law_plugins laplace_headers_hash)

# The side of the library.
add_library(laplace_law_plugin_entry OBJECT EXCLUDE_FROM_ALL src/model/law_plugin_entry.cpp src/process_end.cpp)
target_include_directories(laplace_law_plugin_entry PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(laplace_law_plugin_entry PRIVATE laplace laplace_model)
add_dependencies(laplace_law_plugin_entry laplace_headers_hash)

# laplace_add_law_plugin(<target> <sources>...): a library of compiled laws from files that enter them with the macros of
# laplace/model/register_law.hpp or with enter_copula_form().
function(laplace_add_law_plugin target)
  set(files ${ARGN})
  list(FILTER files EXCLUDE REGEX "^\\$<")
  if(files)
    laplace_kokkos_sources(${files})
  endif()
  add_library(${target} MODULE ${ARGN} $<TARGET_OBJECTS:laplace_law_plugin_entry>)
  set_target_properties(${target} PROPERTIES PREFIX "")
  target_link_libraries(${target} PRIVATE Laplace::laplace Laplace::model Laplace::engine laplace_link_value Laplace::dense
    Laplace::sparse)
  if(WIN32)
    # the end of the process: src/process_end.cpp
    if(MINGW)
      target_link_options(${target} PRIVATE -Wl,-e,laplace_library_entry)
    else()
      target_link_options(${target} PRIVATE LINKER:/ENTRY:laplace_library_entry)
    endif()
  elseif(UNIX AND NOT APPLE)
    # its Kokkos and its Laplace must not be merged with those of the program
    target_compile_options(${target} PRIVATE -fvisibility=hidden $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
    target_link_options(${target} PRIVATE -Wl,--exclude-libs,ALL -Wl,-Bsymbolic
      -Wl,--version-script=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/model/law_plugin.map)
  endif()
endfunction()

set(laplace_plugin_parts ${LAPLACE_LAW_PLUGIN_SOURCES})
if(LAPLACE_LAW_UNIT_SOURCES)
  list(APPEND laplace_plugin_parts $<TARGET_OBJECTS:laplace_compiled_laws>)
endif()
if(laplace_plugin_parts)
  laplace_add_law_plugin(laplace_law_plugin ${laplace_plugin_parts})
  set_target_properties(laplace_law_plugin PROPERTIES EXCLUDE_FROM_ALL ON OUTPUT_NAME ${LAPLACE_LAW_PLUGIN_NAME})
endif()
