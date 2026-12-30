# The C interface, used as a C program uses it: each program is compiled as C99 and links the shared library alone. The
# programs and the library are in one directory, where Windows looks for it.
set_target_properties(laplace_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
find_package(Threads REQUIRED)
foreach(name IN ITEMS versions start start_environment errors data catalogue load_laws check progress query categories transformed_law threads change_threads save)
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
target_link_libraries(test_c_threads PRIVATE Threads::Threads $<$<BOOL:${UNIX}>:m>)
target_link_libraries(test_c_change_threads PRIVATE Threads::Threads $<$<BOOL:${UNIX}>:m>)
target_compile_definitions(test_c_change_threads PRIVATE PLUGIN_DIR="${LAPLACE_TEST_PLUGIN_DIR}/"
  PLUGIN_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")
add_dependencies(test_c_change_threads test_same_law)
target_compile_definitions(test_c_versions PRIVATE EXPECTED_VERSION="${PROJECT_VERSION}"
  EXPECTED_DEVICE=$<IF:$<BOOL:${Kokkos_ENABLE_CUDA}>,LAPLACE_GPU,LAPLACE_CPU>)
string(REPLACE ";" "," units "${LAPLACE_LAW_UNIT_NAMES}")
target_compile_definitions(test_c_catalogue PRIVATE EXPECTED_UNITS="${units}"
  $<$<TARGET_EXISTS:laplace_formula>:LAPLACE_C_HAS_FORMULA>)
set_tests_properties(laplace_test_c_start_environment PROPERTIES ENVIRONMENT "KOKKOS_NUM_THREADS=many")

# a start without a number of threads: 1, or the number that the user has written in the environment
add_test(NAME laplace_test_c_start_default COMMAND test_c_start 1)
set_tests_properties(laplace_test_c_start_default PROPERTIES
  ENVIRONMENT_MODIFICATION "KOKKOS_NUM_THREADS=unset:;OMP_NUM_THREADS=unset:")
if(Kokkos_ENABLE_OPENMP)
  add_test(NAME laplace_test_c_start_omp_threads COMMAND test_c_start 3)
  set_tests_properties(laplace_test_c_start_omp_threads PROPERTIES
    ENVIRONMENT_MODIFICATION "KOKKOS_NUM_THREADS=unset:;OMP_NUM_THREADS=set:3")
  add_test(NAME laplace_test_c_start_kokkos_threads COMMAND test_c_start 2)
  set_tests_properties(laplace_test_c_start_kokkos_threads PROPERTIES
    ENVIRONMENT "KOKKOS_NUM_THREADS=2;OMP_NUM_THREADS=3")
endif()

target_link_libraries(test_c_load_laws PRIVATE $<$<BOOL:${UNIX}>:m>)
target_compile_definitions(test_c_load_laws PRIVATE PLUGIN_DIR="${LAPLACE_TEST_PLUGIN_DIR}/"
  PLUGIN_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")
add_dependencies(test_c_load_laws test_same_law test_no_plugin test_other_build)

# the laws of categories are not in the default set: the test loads those that the library does not hold
set(sources)
foreach(unit IN ITEMS ordinal-plain multinomial-plain)
  if(NOT unit IN_LIST LAPLACE_LAW_UNIT_NAMES)
    laplace_law_unit_source(${unit} source)
    list(APPEND sources ${source})
  endif()
endforeach()
if(sources)
  laplace_add_law_plugin(test_category_laws ${sources})
  set_target_properties(test_category_laws PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LAPLACE_TEST_PLUGIN_DIR})
  add_dependencies(test_c_categories test_category_laws)
  target_compile_definitions(test_c_categories PRIVATE LAWS_FILE="$<TARGET_FILE:test_category_laws>")
endif()
target_link_libraries(test_c_categories PRIVATE $<$<BOOL:${UNIX}>:m>)

# nor is the law of a transformed variable
if(TARGET laplace_test_transformed_unit)
  laplace_add_law_plugin(test_transformed_law $<TARGET_OBJECTS:laplace_test_transformed_unit>)
  set_target_properties(test_transformed_law PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LAPLACE_TEST_PLUGIN_DIR})
  add_dependencies(test_c_transformed_law test_transformed_law)
  target_compile_definitions(test_c_transformed_law PRIVATE LAWS_FILE="$<TARGET_FILE:test_transformed_law>")
endif()
target_link_libraries(test_c_transformed_law PRIVATE $<$<BOOL:${UNIX}>:m>)

# the check of a law that a user wrote, in a process of its own: a right law, one with a wrong derivative of order 3, one
# whose derivative ends the process, one whose derivative never returns
set(law_checks ${CMAKE_CURRENT_SOURCE_DIR}/../model/law_checks)
add_executable(check_law_program ${law_checks}/check_program.c)
set_target_properties(check_law_program PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(check_law_program PRIVATE laplace_c)
set(step "step: the derivatives of order 3 of the log-density in the parameters")
function(add_check_of_law kind result expected limit)
  laplace_add_law_plugin(test_written_${kind} ${law_checks}/written_law.cpp)
  target_compile_definitions(test_written_${kind} PRIVATE LAPLACE_CHECK_LAWS ${ARGN})
  set_target_properties(test_written_${kind} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LAPLACE_TEST_PLUGIN_DIR})
  add_dependencies(check_law_program test_written_${kind})
  add_test(NAME laplace_test_law_check_${kind} COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:check_law_program>
    -DLIBRARY=$<TARGET_FILE:test_written_${kind}> -DRESULT=${result} "-DEXPECT=${expected}" -DLIMIT=${limit}
    -P ${law_checks}/check_process.cmake)
endfunction()
add_check_of_law(right 0 "passed: the density.*passed: the first derivatives of the mean and the variance" 100)
add_check_of_law(wrong 1 "${step} / (.* / )?code: 120.*`waiting_time`.*`mu`, `mu`, `mu`" 100 LAPLACE_TEST_WRONG)
add_check_of_law(ends 3 "${step} / $" 100 LAPLACE_TEST_ENDS)
add_check_of_law(endless timeout "${step} / $" 20 LAPLACE_TEST_ENDLESS)

# a process that has started the library always ends, and with its own code
add_test(NAME laplace_test_c_exit COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:test_c_start>
  -P ${CMAKE_CURRENT_SOURCE_DIR}/check_exit.cmake)

# the same fits by the C interface and by the C++ functions, in one program
laplace_kokkos_sources(test_c_against_cpp.cpp)
add_executable(test_c_against_cpp test_c_against_cpp.cpp)
set_target_properties(test_c_against_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(test_c_against_cpp PRIVATE laplace_c Laplace::fit Laplace::model Laplace::catalogue
  Laplace::compiled_laws Laplace::laplace)
add_test(NAME laplace_test_c_against_cpp COMMAND test_c_against_cpp)

if(WIN32)  # elsewhere the library stays in memory by a link option
  add_executable(test_c_unload test_c_unload.c)
  set_target_properties(test_c_unload PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_dependencies(test_c_unload laplace_c)
  add_test(NAME laplace_test_c_unload COMMAND test_c_unload $<TARGET_FILE:laplace_c>)
endif()

# the header alone, as C++
add_library(laplace_c_header_cxx OBJECT header_is_cxx.cpp)
target_include_directories(laplace_c_header_cxx PRIVATE ${PROJECT_SOURCE_DIR}/include)

if(CMAKE_OBJDUMP OR CMAKE_NM)
  add_test(NAME laplace_test_c_exports COMMAND ${CMAKE_COMMAND} -DLIBRARY=$<TARGET_FILE:laplace_c>
    -DHEADER=${PROJECT_SOURCE_DIR}/include/laplace/c/laplace.h -DOBJDUMP=${CMAKE_OBJDUMP} -DNM=${CMAKE_NM}
    -DWINDOWS=${WIN32} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake)
endif()
