# The target laplace_law_kit: a directory, build/law_kit, with all that a compiler needs to make a library of compiled laws
# without the source tree and without CMake (docs/manual/pages/model_law_plugins.dox). It has the headers of Laplace and those
# of Kokkos and Boost that they include, the objects of cmake/law_plugin.cmake, and the arguments of the compiler.
if(Kokkos_ENABLE_CUDA OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  return()  # neither nvcc nor MSVC makes a library with one command
endif()
set(LAPLACE_LAW_KIT_LICENSES "" CACHE STRING "Files with the licences of Kokkos and Boost, copied in the kit of laplace_law_kit")

# The part of Laplace that a library of laws holds beside its entry functions; the compiled objects are those of the build.
add_library(laplace_law_library STATIC EXCLUDE_FROM_ALL
  "$<FILTER:$<TARGET_OBJECTS:laplace_model>,INCLUDE,/(compiled_forms|distrib_catalogue|ordinal_response)[.]cpp>"
  $<TARGET_OBJECTS:laplace_link_value>)
set_target_properties(laplace_law_library PROPERTIES LINKER_LANGUAGE CXX)

set(laplace_kit ${CMAKE_CURRENT_BINARY_DIR}/law_kit)
add_custom_command(OUTPUT ${laplace_kit}/compile_arguments
  COMMAND ${CMAKE_COMMAND} -DKIT=${laplace_kit} -DCOMPILER=${CMAKE_CXX_COMPILER} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    "-DINCLUDES=$<TARGET_PROPERTY:laplace,INTERFACE_INCLUDE_DIRECTORIES>;$<TARGET_PROPERTY:laplace,INTERFACE_SYSTEM_INCLUDE_DIRECTORIES>;$<TARGET_PROPERTY:Kokkos::kokkoscore,INTERFACE_INCLUDE_DIRECTORIES>;$<$<TARGET_EXISTS:Boost::headers>:$<TARGET_PROPERTY:Boost::headers,INTERFACE_INCLUDE_DIRECTORIES>>"
    "-DENTRY=$<TARGET_OBJECTS:laplace_law_plugin_entry>" -DLAWS=$<TARGET_FILE:laplace_law_library>
    -DKOKKOS=$<TARGET_FILE:Kokkos::kokkoscore> -DDEFINITIONS=$<$<NOT:$<BOOL:${LAPLACE_OWN_ELEMENTARY}>>:LAPLACE_PLATFORM_ELEMENTARY>
    "-DLICENSES=${LAPLACE_LAW_KIT_LICENSES}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_law_kit.cmake
  DEPENDS laplace_law_library laplace_law_plugin_entry $<TARGET_OBJECTS:laplace_law_plugin_entry> ${laplace_headers}
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_law_kit.cmake ${CMAKE_CURRENT_SOURCE_DIR}/src/model/law_plugin.map
  COMMENT "Writing the kit that compiles a law" VERBATIM)
add_custom_target(laplace_law_kit DEPENDS ${laplace_kit}/compile_arguments)
