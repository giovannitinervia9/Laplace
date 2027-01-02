cmake_minimum_required(VERSION 3.25)
project(Laplace VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # the static libraries go in shared ones too; without effect on Windows
endif()

# the shared library of the C interface takes its code from the static ones
if(LAPLACE_BUILD_SHARED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Kokkos 5: Serial and OpenMP with gcc, CUDA with MSVC + nvcc.
find_package(Kokkos 5 REQUIRED)

# With CUDA-enabled Kokkos, the sources that launch kernels are compiled by
# nvcc; Eigen code stays in translation units of its own, compiled as C++.
if(Kokkos_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # nvcc contracts a * b + c into an FMA by default, host compilers for x86-64
  # do not: with OFF, device results can differ from host results in the last bit.
  option(LAPLACE_CUDA_FMAD "Let nvcc contract multiply-adds into FMA" ON)
  if(NOT LAPLACE_CUDA_FMAD)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  endif()
  # Kokkos built with relocatable device code: every unit is compiled with
  # -rdc and joined by a device link. nvcc then compiles in about half the time
  # (the kernels measured 1.01 to 1.07 times slower). In one device program the
  # constants that ptxas generates for some kernels exceed the 64 KB bank, so
  # it does not generate them.
  if(Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE)
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xptxas --disable-optimizer-constants>")
  endif()
  # A call from device code to a host function (nvcc warning 20011) makes nvcc drop the rest of the kernel body
  # without an error at run time; it is an error here.
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=20011>")
endif()
function(laplace_kokkos_sources)
  if(Kokkos_ENABLE_CUDA)
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CUDA)
    # a unit that instantiates both routes of the row kernels for a list of distribs passes the 65279 sections
    # of a plain COFF object (MSVC's error C1128)
    if(MSVC)
      set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "-Xcompiler=/bigobj")
    endif()
  endif()
endfunction()

# The numerical layers are header-only, so that every per-observation
# function is compiled into the Kokkos kernels that call it, on host and device.
add_library(laplace INTERFACE)
add_library(Laplace::laplace ALIAS laplace)
target_include_directories(laplace INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(laplace INTERFACE Kokkos::kokkos)

# exp and log on the host: Laplace's own (default) or the platform's libm
option(LAPLACE_OWN_ELEMENTARY "Use Laplace's own exp and log on the host" ON)
if(NOT LAPLACE_OWN_ELEMENTARY)
  target_compile_definitions(laplace INTERFACE LAPLACE_PLATFORM_ELEMENTARY)
endif()

# Boost.Math (header-only, Boost Software License) for some special functions,
# on the host and on the GPU. Either a directory holding boost/ is given with
# LAPLACE_BOOST_INCLUDE, or an installed Boost is found with find_package.
set(LAPLACE_BOOST_INCLUDE "" CACHE PATH "Directory holding boost/ (Boost >= 1.90); empty: find_package(Boost)")
if(LAPLACE_BOOST_INCLUDE)
  if(NOT EXISTS "${LAPLACE_BOOST_INCLUDE}/boost/math/special_functions/gamma.hpp")
    message(FATAL_ERROR "Boost.Math not found in LAPLACE_BOOST_INCLUDE=${LAPLACE_BOOST_INCLUDE}")
  endif()
  target_include_directories(laplace SYSTEM INTERFACE ${LAPLACE_BOOST_INCLUDE})
else()
  find_package(Boost 1.90 REQUIRED CONFIG)
  target_link_libraries(laplace INTERFACE Boost::headers)
endif()

# Dense linear algebra (laplace::dense, include/laplace/dense/dense.hpp): a
# static library next to the header-only one. Its one source holds all the
# Eigen code and is compiled as C++ in every build, never by nvcc. Eigen
# (MPL2) comes from a directory holding Eigen/ given with LAPLACE_EIGEN_INCLUDE,
# or from an installed Eigen3 found with find_package.
set(LAPLACE_EIGEN_INCLUDE "" CACHE PATH "Directory holding Eigen/ (Eigen >= 3.4); empty: find_package(Eigen3)")
add_library(laplace_dense STATIC src/dense/eigen_backend.cpp)
add_library(Laplace::dense ALIAS laplace_dense)
target_include_directories(laplace_dense PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(laplace_dense INTERFACE laplace)
# MPL2-only parts of Eigen; one thread per decomposition, parallelism is the caller's
target_compile_definitions(laplace_dense PRIVATE EIGEN_MPL2_ONLY EIGEN_DONT_PARALLELIZE)
if(LAPLACE_EIGEN_INCLUDE)
  if(NOT EXISTS "${LAPLACE_EIGEN_INCLUDE}/Eigen/Dense")
    message(FATAL_ERROR "Eigen not found in LAPLACE_EIGEN_INCLUDE=${LAPLACE_EIGEN_INCLUDE}")
  endif()
  target_include_directories(laplace_dense SYSTEM PRIVATE ${LAPLACE_EIGEN_INCLUDE})
else()
  find_package(Eigen3 3.4 REQUIRED NO_MODULE)
  target_link_libraries(laplace_dense PRIVATE Eigen3::Eigen)
endif()

# Sparse linear algebra (laplace::sparse, include/laplace/sparse/sparse_ldlt.hpp):
# the same arrangement, one source with the Eigen code, never compiled by nvcc.
# The supernodal route (src/sparse/supernodal_ldlt.cpp) runs its dense blocks through one of two
# realizations of the dense kernels, chosen here: the environment's LAPACK and BLAS by their Fortran
# symbols (given by hand in LAPLACE_LAPACK_LIBRARIES, or found by find_package(LAPACK)), or kernels of
# our own on Eigen when no LAPACK is found.
set(LAPLACE_DENSE_KERNELS "auto" CACHE STRING "Dense kernels of the supernodal factorization: auto, lapack or eigen")
set_property(CACHE LAPLACE_DENSE_KERNELS PROPERTY STRINGS auto lapack eigen)
set(LAPLACE_LAPACK_LIBRARIES "" CACHE STRING "Libraries providing LAPACK and BLAS; empty: find_package(LAPACK)")
set(laplace_lapack_link "")
if(NOT LAPLACE_DENSE_KERNELS STREQUAL "eigen")
  if(LAPLACE_LAPACK_LIBRARIES)
    set(laplace_lapack_link ${LAPLACE_LAPACK_LIBRARIES})
  else()
    if(LAPLACE_DENSE_KERNELS STREQUAL "lapack")
      find_package(LAPACK REQUIRED)
    else()
      find_package(LAPACK QUIET)
    endif()
    if(LAPACK_FOUND)
      set(laplace_lapack_link LAPACK::LAPACK)
    endif()
  endif()
endif()
if(laplace_lapack_link)
  set(laplace_dense_kernels_source src/sparse/lapack_dense_kernels.cpp)
  message(STATUS "Laplace: dense kernels of the supernodal factorization from LAPACK (${laplace_lapack_link})")
else()
  set(laplace_dense_kernels_source src/sparse/eigen_dense_kernels.cpp)
  message(STATUS "Laplace: dense kernels of the supernodal factorization on Eigen (no LAPACK linked)")
endif()
# OpenMP is optional: without it the loops of the supernodal route run on one thread
# The dense root block on the device: cuSOLVER and cuBLAS through host C++ that the host compiler builds
# (src/sparse/cuda_dense_kernels.cpp), never nvcc. `auto`, the default, takes it in a CUDA build of
# Kokkos when the toolkit's cuSOLVER and cuBLAS are found, and builds host-only otherwise; `cuda` asks for
# it and fails without them; OFF leaves it out. The host realization above is compiled as well, for root
# blocks below the device threshold (256 columns) and for blocks that do not fit in the device memory.
set(LAPLACE_DENSE_KERNELS_DEVICE "auto" CACHE STRING "Dense root block on the device: auto, cuda or OFF")
set_property(CACHE LAPLACE_DENSE_KERNELS_DEVICE PROPERTY STRINGS auto cuda OFF)
set(laplace_dense_device_source "")
if(LAPLACE_DENSE_KERNELS_DEVICE STREQUAL "cuda")
  find_package(CUDAToolkit REQUIRED)
  set(laplace_dense_device_source src/sparse/cuda_dense_kernels.cpp)
elseif(LAPLACE_DENSE_KERNELS_DEVICE STREQUAL "auto")
  if(Kokkos_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(TARGET CUDA::cusolver AND TARGET CUDA::cublas)
      set(laplace_dense_device_source src/sparse/cuda_dense_kernels.cpp)
    else()
      message(STATUS "Laplace: CUDA build without the toolkit's cuSOLVER and cuBLAS: the dense root block stays on the host")
    endif()
  endif()
elseif(NOT LAPLACE_DENSE_KERNELS_DEVICE STREQUAL "OFF")
  message(FATAL_ERROR "LAPLACE_DENSE_KERNELS_DEVICE must be auto, cuda or OFF")
endif()
if(laplace_dense_device_source)
  message(STATUS "Laplace: the dense root block of the supernodal factorization on the device from 256 columns (cuSOLVER, cuBLAS)")
endif()
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  message(STATUS "Laplace: the supernodal factorization uses OpenMP")
else()
  message(STATUS "Laplace: no OpenMP, the supernodal factorization runs its loops on one thread")
endif()
if(MINGW AND OpenMP_CXX_FOUND AND LAPLACE_LAPACK_LIBRARIES)
  list(APPEND laplace_lapack_link gomp)  # the static OpenBLAS calls OpenMP, which the linker must meet after it
endif()
add_library(laplace_sparse STATIC src/sparse/eigen_sparse_backend.cpp src/sparse/supernodal_ldlt.cpp
  src/sparse/host_dense_root_block.cpp ${laplace_dense_kernels_source} ${laplace_dense_device_source})
add_library(Laplace::sparse ALIAS laplace_sparse)
target_include_directories(laplace_sparse PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_definitions(laplace_sparse PRIVATE EIGEN_MPL2_ONLY)
# one thread per Eigen decomposition, except in the Eigen dense kernels, whose products use OpenMP
set_source_files_properties(src/sparse/eigen_sparse_backend.cpp src/sparse/supernodal_ldlt.cpp
  PROPERTIES COMPILE_DEFINITIONS EIGEN_DONT_PARALLELIZE)
target_link_libraries(laplace_sparse PRIVATE ${laplace_lapack_link})
if(laplace_dense_device_source)
  target_compile_definitions(laplace_sparse PRIVATE LAPLACE_DENSE_KERNELS_DEVICE_CUDA)
  target_link_libraries(laplace_sparse PRIVATE CUDA::cusolver CUDA::cublas CUDA::cudart)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(laplace_sparse PRIVATE OpenMP::OpenMP_CXX)
endif()
if(LAPLACE_EIGEN_INCLUDE)
  target_include_directories(laplace_sparse SYSTEM PRIVATE ${LAPLACE_EIGEN_INCLUDE})
else()
  target_link_libraries(laplace_sparse PRIVATE Eigen3::Eigen)
endif()

# Formulas (laplace::formula, include/laplace/formula/compile_formula.hpp): an optional component, a static library whose
# one source differentiates a formula with SymEngine (MIT) on the host; it includes no Kokkos header and is never compiled
# by nvcc. SymEngine comes from an installation prefix given with LAPLACE_SYMENGINE_ROOT (built with INTEGER_CLASS=boostmp,
# so that no LGPL code is linked), or from find_package. `auto` builds the component when SymEngine is found, `ON`
# asks for it, `OFF` leaves it out; everything else builds without it.
set(LAPLACE_FORMULA "auto" CACHE STRING "Formula component, on SymEngine: auto, ON or OFF")
set_property(CACHE LAPLACE_FORMULA PROPERTY STRINGS auto ON OFF)
set(LAPLACE_SYMENGINE_ROOT "" CACHE PATH "Installation prefix of SymEngine; empty: find_package(SymEngine)")
if(LAPLACE_FORMULA)
  set(laplace_symengine_include "")
  set(laplace_symengine_libraries "")
  if(LAPLACE_SYMENGINE_ROOT)
    find_library(LAPLACE_SYMENGINE_LIBRARY symengine PATHS "${LAPLACE_SYMENGINE_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    set(laplace_symengine_include "${LAPLACE_SYMENGINE_ROOT}/include")
    set(laplace_symengine_libraries ${LAPLACE_SYMENGINE_LIBRARY})
  else()
    find_package(SymEngine CONFIG QUIET)
    if(SymEngine_FOUND)
      set(laplace_symengine_include ${SYMENGINE_INCLUDE_DIRS})
      set(laplace_symengine_libraries ${SYMENGINE_LIBRARIES})
    endif()
  endif()
  if(laplace_symengine_libraries)
    add_library(laplace_formula STATIC src/formula/compile_formula.cpp)
    add_library(Laplace::formula ALIAS laplace_formula)
    target_include_directories(laplace_formula PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
    target_include_directories(laplace_formula SYSTEM PRIVATE ${laplace_symengine_include} ${LAPLACE_BOOST_INCLUDE})
    target_link_libraries(laplace_formula INTERFACE laplace PRIVATE ${laplace_symengine_libraries})
    message(STATUS "Laplace: formula component with SymEngine (${laplace_symengine_libraries})")
  elseif(LAPLACE_FORMULA STREQUAL "auto")
    message(STATUS "Laplace: SymEngine not found, no formula component")
  else()
    message(FATAL_ERROR "LAPLACE_FORMULA=ON needs SymEngine: give LAPLACE_SYMENGINE_ROOT or an installed package")
  endif()
endif()

# The interface by names (laplace::model, include/laplace/model/): host C++ on the standard library and Boost.JSON, never compiled
# by nvcc.
add_library(laplace_model STATIC src/model/compiled_forms.cpp src/model/break_point_laws.cpp src/model/data_table.cpp
  src/model/description_text.cpp src/model/json_reader.cpp src/model/description_reader.cpp
  src/model/distrib_catalogue.cpp src/model/validate.cpp src/model/validate_law.cpp src/model/validate_terms.cpp
  src/model/validate_identify.cpp
  src/model/validate_data.cpp src/model/model_plan.cpp src/model/plan_counts.cpp src/model/plan_route.cpp
  src/model/plan_selection.cpp src/model/shared_rules.cpp src/model/ordinal_response.cpp
  src/model/result_table.cpp src/model/block_laws/describe_block_law.cpp)
add_library(Laplace::model ALIAS laplace_model)
target_include_directories(laplace_model PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# Boost.JSON, compiled inside json_reader.cpp: no library of Boost is linked
if(LAPLACE_BOOST_INCLUDE)
  target_include_directories(laplace_model SYSTEM PRIVATE ${LAPLACE_BOOST_INCLUDE})
else()
  target_link_libraries(laplace_model PRIVATE Boost::headers)
endif()
target_compile_definitions(laplace_model PRIVATE BOOST_ALL_NO_LIB)

# Every optimizer compiled once, on an objective behind virtual members (include/laplace/optimizers/chosen_optimizer.hpp).
laplace_kokkos_sources(src/optimizers/run_optimizer.cpp)
add_library(laplace_optimizers STATIC src/optimizers/run_optimizer.cpp)
add_library(Laplace::optimizers ALIAS laplace_optimizers)
target_link_libraries(laplace_optimizers PUBLIC laplace laplace_dense laplace_sparse)

# The marginal criterion and the inner fits on the table of operations per law (include/laplace/engine/law_operations.hpp),
# and the functions that build a row_model from its specification, compiled once for every law. The units instantiate Kokkos
# kernels of the engine, so a CUDA build compiles them with nvcc. They call the dense and the sparse linear algebra.
laplace_kokkos_sources(src/engine/law_criterion.cpp src/engine/build_row_model.cpp)
add_library(laplace_engine STATIC src/engine/law_criterion.cpp src/engine/build_row_model.cpp src/engine/information_of_rows.cpp)
add_library(Laplace::engine ALIAS laplace_engine)
target_link_libraries(laplace_engine PUBLIC laplace laplace_dense laplace_sparse laplace_optimizers)

# The laws of include/laplace/distrib/, entered in the catalogue of laplace::model when the program starts. An object
# library: its units are referenced by no name, so the linker would leave them out of a static library. A target must link
# Laplace::catalogue itself, since objects do not pass through another library.
laplace_kokkos_sources(src/model/catalogue/univariate_laws.cpp)
add_library(laplace_catalogue OBJECT src/model/catalogue/univariate_laws.cpp src/model/catalogue/vector_laws.cpp)
add_library(Laplace::catalogue ALIAS laplace_catalogue)
target_link_libraries(laplace_catalogue PUBLIC Laplace::laplace Laplace::model)

# From a description by names to the model of the engine (include/laplace/model/plain_lowering.hpp). A library of its own,
# because the engine's structures and the bases are in headers that include Kokkos, and Laplace::model is not to need it.
# It launches no kernel and names no law; the constraint of a smooth calls the dense linear algebra. The penalties of its
# blocks (include/laplace/model/penalty_lowering.hpp) are those of Laplace::block_laws.
laplace_kokkos_sources(src/model/lower_plain.cpp src/model/center_columns.cpp src/model/lower_nonlinear.cpp src/model/lower_recursion.cpp
  src/model/lower_latent.cpp src/model/lower_response.cpp src/model/lower_smooth.cpp src/model/link_value.cpp
  src/model/lower_penalties.cpp src/model/new_rows.cpp src/model/start_values.cpp
  src/model/lower_hyper_equation.cpp src/model/coefficient_names.cpp)
# The maps of a description as those of the engine: by itself, because a compiled law under a map reads it too.
add_library(laplace_link_value STATIC src/model/link_value.cpp)
target_link_libraries(laplace_link_value PUBLIC laplace laplace_model)
add_library(laplace_lowering STATIC src/model/lower_plain.cpp src/model/center_columns.cpp src/model/lower_nonlinear.cpp src/model/lower_recursion.cpp
  src/model/lower_latent.cpp src/model/lower_response.cpp src/model/lower_smooth.cpp
  src/model/lower_penalties.cpp src/model/new_rows.cpp src/model/start_values.cpp
  src/model/lower_hyper_equation.cpp src/model/coefficient_names.cpp)
add_library(Laplace::lowering ALIAS laplace_lowering)
target_link_libraries(laplace_lowering PUBLIC laplace laplace_model laplace_link_value laplace_block_laws laplace_dense)
if(TARGET laplace_formula)  # without it a formula or a curve is refused by name
  target_link_libraries(laplace_lowering PUBLIC laplace_formula)
  target_compile_definitions(laplace_lowering PRIVATE LAPLACE_MODEL_HAS_FORMULA)
endif()

# The laws of blocks of coefficients as compiled penalties (include/laplace/model/block_penalties.hpp). The units launch
# no kernel, but read the headers of the laws and of the engine, so a CUDA build compiles them with nvcc. The penalties
# over a matrix structure are one source compiled per law (0 to 3) and per group of structures (0 to 3, and 4
# for the two laws whose matrix is a precision).
set(laplace_block_law_sources src/model/block_laws/make_penalty_terms.cpp src/model/block_laws/block_values.cpp
  src/model/block_laws/gaussian_penalties.cpp src/model/block_laws/kinked_penalties.cpp
  src/model/block_laws/smooth_penalties.cpp src/model/block_laws/skewed_penalties.cpp
  src/model/block_laws/nonconvex_penalties.cpp src/model/block_laws/quadratic_penalty.cpp
  src/model/block_laws/matrix_factor.cpp src/model/block_laws/coupled_penalties.cpp
  src/model/block_laws/student_coupled_penalties.cpp)
laplace_kokkos_sources(${laplace_block_law_sources} src/model/block_laws/elliptical_penalties.cpp)
add_library(laplace_block_laws STATIC ${laplace_block_law_sources})
add_library(Laplace::block_laws ALIAS laplace_block_laws)
target_link_libraries(laplace_block_laws PUBLIC laplace laplace_model laplace_dense)
foreach(law RANGE 0 5)
  set(groups 0 1 2 3)
  if(law EQUAL 1 OR law EQUAL 3 OR law EQUAL 5)
    list(APPEND groups 4)
  endif()
  foreach(group IN LISTS groups)
    add_library(laplace_block_law_${law}_${group} OBJECT src/model/block_laws/elliptical_penalties.cpp)
    target_link_libraries(laplace_block_law_${law}_${group} PRIVATE laplace laplace_model)
    target_compile_definitions(laplace_block_law_${law}_${group} PRIVATE LAPLACE_BLOCK_LAW=${law}
      LAPLACE_BLOCK_GROUP=${group})
    target_sources(laplace_block_laws PRIVATE $<TARGET_OBJECTS:laplace_block_law_${law}_${group}>)
  endforeach()
endforeach()

# The compiled forms of the laws of the catalogue, entered as Laplace::catalogue enters them: one unit per law and form, by
# LAPLACE_LAW_UNITS. An object library of its own, since the units need Laplace::engine and take minutes to compile, which a
# program that only asks about the laws does not pay.
include(cmake/law_units.cmake)
if(LAPLACE_LAW_UNIT_SOURCES)
  laplace_kokkos_sources(${LAPLACE_LAW_UNIT_SOURCES})
  add_library(laplace_compiled_laws OBJECT EXCLUDE_FROM_ALL ${LAPLACE_LAW_UNIT_SOURCES})
  target_link_libraries(laplace_compiled_laws PUBLIC Laplace::engine Laplace::model laplace_link_value)
else()  # LAPLACE_LAW_UNITS=none
  add_library(laplace_compiled_laws INTERFACE)
  target_link_libraries(laplace_compiled_laws INTERFACE Laplace::engine Laplace::model)
endif()
add_library(Laplace::compiled_laws ALIAS laplace_compiled_laws)

# Compiled laws from a library that the program loads while it runs, and the target that makes one.
include(cmake/law_plugin.cmake)
# What compiles such a library without this source tree.
include(cmake/law_kit.cmake)

# From a description and its data to a fitted model (include/laplace/model/fit.hpp). It runs the engine on the table of
# operations per law and names no law: a program links also Laplace::catalogue and the units of the laws that it fits, such
# as Laplace::compiled_laws.
set(laplace_fit_sources src/model/fit.cpp src/model/fit_break_point.cpp src/model/fit_common_break_points.cpp
  src/model/fit_setup.cpp src/model/simulate_model.cpp
  src/model/component_starts.cpp src/model/component_ends.cpp
  src/model/fit_certificate.cpp src/model/fitted_tables.cpp src/model/fit_errors.cpp src/model/selection.cpp
  src/model/plan_tables.cpp
  src/model/category_probabilities.cpp
  src/model/after_fit/row_laws.cpp src/model/after_fit/row_gradients.cpp src/model/after_fit/response_transform.cpp
  src/model/after_fit/covariance.cpp src/model/after_fit/prediction.cpp
  src/model/after_fit/residuals.cpp src/model/after_fit/vector_residuals.cpp src/model/after_fit/simulation.cpp
  src/model/after_fit/term_curve.cpp src/model/after_fit/effects.cpp src/model/after_fit/correlations.cpp
  src/model/after_fit/degrees_of_freedom.cpp src/model/after_fit/profile.cpp src/model/after_fit/fit_comparison.cpp
  src/model/after_fit/effect_spread.cpp src/model/after_fit/equation_values.cpp src/model/after_fit/hyper_values.cpp
  src/model/after_fit/predictive_quantile.cpp src/model/after_fit/term_test.cpp
  src/model/after_fit/component_probabilities.cpp src/model/after_fit/transition_probabilities.cpp
  src/model/after_fit/common_places.cpp src/model/after_fit/confidence_intervals.cpp
  src/model/after_fit/break_point_test.cpp
  src/model/after_fit/term_band.cpp
  src/model/after_fit/working_residuals.cpp
  src/model/save/save_fit.cpp src/model/save/check_fitted_data.cpp)
laplace_kokkos_sources(${laplace_fit_sources})
add_library(laplace_fit STATIC ${laplace_fit_sources})
add_library(Laplace::fit ALIAS laplace_fit)
target_link_libraries(laplace_fit PUBLIC laplace_lowering laplace_engine laplace_dense)
if(LAPLACE_BOOST_INCLUDE)  # the headers of Boost.JSON, for save_fit.cpp
  target_include_directories(laplace_fit SYSTEM PRIVATE ${LAPLACE_BOOST_INCLUDE})
else()
  target_link_libraries(laplace_fit PRIVATE Boost::headers)
endif()
# Boost.JSON is compiled inside Laplace::model: without this MSVC asks the linker for the library of Boost
set_source_files_properties(src/model/save/save_fit.cpp src/model/save/check_fitted_data.cpp PROPERTIES
  COMPILE_DEFINITIONS BOOST_ALL_NO_LIB)

# The C interface as a shared library: laplace_cpu or laplace_gpu
option(LAPLACE_BUILD_SHARED "Build the shared library of the C interface" OFF)
if(LAPLACE_BUILD_SHARED)
  enable_language(C)  # of its tests
  include(cmake/shared_library.cmake)
endif()

option(LAPLACE_BUILD_BENCHMARKS "Build the measurement tools" ${PROJECT_IS_TOP_LEVEL})
if(LAPLACE_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

option(LAPLACE_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
if(LAPLACE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
