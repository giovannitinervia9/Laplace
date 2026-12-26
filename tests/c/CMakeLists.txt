# The C interface, used as a C program uses it: each program is compiled as C99 and links the shared library alone. The
# programs and the library are in one directory, where Windows looks for it.
set_target_properties(laplace_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
find_package(Threads REQUIRED)
foreach(name IN ITEMS versions start start_environment errors data catalogue)
  set(t test_c_${name})
  add_executable(${t} ${t}.c)
  set_target_properties(${t} PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(${t} PRIVATE laplace_c)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${t} PRIVATE -Wall -Wextra -pedantic -Werror)
  endif()
  add_test(NAME laplace_${t} COMMAND ${t})
endforeach()
target_link_libraries(test_c_errors PRIVATE Threads::Threads)
target_compile_definitions(test_c_versions PRIVATE EXPECTED_VERSION="${PROJECT_VERSION}"
  EXPECTED_DEVICE=$<IF:$<BOOL:${Kokkos_ENABLE_CUDA}>,LAPLACE_GPU,LAPLACE_CPU>)
string(REPLACE ";" "," units "${LAPLACE_LAW_UNIT_NAMES}")
target_compile_definitions(test_c_catalogue PRIVATE EXPECTED_UNITS="${units}")
set_tests_properties(laplace_test_c_start_environment PROPERTIES ENVIRONMENT "KOKKOS_NUM_THREADS=many")

# a process that has started the library always ends, and with its own code
add_test(NAME laplace_test_c_exit COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:test_c_start>
  -P ${CMAKE_CURRENT_SOURCE_DIR}/check_exit.cmake)

# the header alone, as C++
add_library(laplace_c_header_cxx OBJECT header_is_cxx.cpp)
target_include_directories(laplace_c_header_cxx PRIVATE ${PROJECT_SOURCE_DIR}/include)

if(CMAKE_OBJDUMP OR CMAKE_NM)
  add_test(NAME laplace_test_c_exports COMMAND ${CMAKE_COMMAND} -DLIBRARY=$<TARGET_FILE:laplace_c>
    -DHEADER=${PROJECT_SOURCE_DIR}/include/laplace/c/laplace.h -DOBJDUMP=${CMAKE_OBJDUMP} -DNM=${CMAKE_NM}
    -DWINDOWS=${WIN32} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake)
endif()
