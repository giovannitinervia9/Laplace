# The shared library of the C interface (include/laplace/c/laplace.h): laplace_cpu, or laplace_gpu when Kokkos has CUDA. The
# two have the same functions. Which laws it holds is LAPLACE_LAW_UNITS. It exports the functions of laplace.h and nothing
# else. On Linux every static library that it takes in must be position independent, Kokkos and SymEngine too.
set(laplace_c_sources src/c/catalogue.cpp src/c/data.cpp src/c/errors.cpp src/c/model.cpp src/c/query.cpp
  src/c/start.cpp src/c/tables.cpp src/process_end.cpp)
laplace_kokkos_sources(src/c/start.cpp src/process_end.cpp)
add_library(laplace_c SHARED ${laplace_c_sources})
if(Kokkos_ENABLE_CUDA)
  add_library(Laplace::gpu_library ALIAS laplace_c)
  set_target_properties(laplace_c PROPERTIES OUTPUT_NAME laplace_gpu CUDA_RESOLVE_DEVICE_SYMBOLS ON)
else()
  add_library(Laplace::cpu_library ALIAS laplace_c)
  set_target_properties(laplace_c PROPERTIES OUTPUT_NAME laplace_cpu)
endif()
target_include_directories(laplace_c INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(laplace_c PRIVATE Laplace::laplace Laplace::fit Laplace::model Laplace::catalogue Laplace::compiled_laws
  Laplace::law_plugins)
target_compile_definitions(laplace_c PRIVATE BOOST_ALL_NO_LIB LAPLACE_C_BUILD LAPLACE_LIBRARY_VERSION="${PROJECT_VERSION}")
if(TARGET laplace_formula)
  target_link_libraries(laplace_c PRIVATE laplace_formula)
  target_compile_definitions(laplace_c PRIVATE LAPLACE_C_HAS_FORMULA)
endif()
set_target_properties(laplace_c PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(WIN32)
  set_target_properties(laplace_c PROPERTIES PREFIX "")  # the same file name with gcc and MSVC
  if(MINGW)
    target_link_options(laplace_c PRIVATE -Wl,--exclude-all-symbols -Wl,-e,laplace_library_entry)
  else()
    target_link_options(laplace_c PRIVATE LINKER:/ENTRY:laplace_library_entry)
  endif()
elseif(UNIX AND NOT APPLE)
  # nodelete: the threads of OpenMP run code of the library, which must not be unloaded
  target_compile_options(laplace_c PRIVATE $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
  target_link_options(laplace_c PRIVATE -Wl,--exclude-libs,ALL -Wl,-z,nodelete
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/c/laplace.map)
  set_target_properties(laplace_c PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/c/laplace.map)
endif()
