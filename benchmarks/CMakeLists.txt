# Measurement tools (accuracy and speed); not part of the test suite.

laplace_kokkos_sources(math_elementary.cpp math_special.cpp math_incomplete.cpp math_ibeta.cpp math_inverse.cpp math_normal.cpp math_gamma_deriv.cpp math_gamma_mixed.cpp math_gamma_ratio.cpp math_beta_deriv.cpp math_student.cpp math_owen.cpp math_bessel.cpp math_bessel_k.cpp math_faa.cpp math_quad.cpp math_dd.cpp math_rel.cpp math_stirling.cpp bijector_scalar.cpp distrib_generic.cpp pdmat_pilot.cpp bijector_coupled.cpp math_matrix_power.cpp pdmat_unstructured.cpp pdmat_toeplitz.cpp pdmat_factor_analytic.cpp pdmat_reduced_rank.cpp basis_bspline.cpp basis_cyclic_bspline.cpp basis_tensor.cpp distrib_negbin.cpp distrib_ibeta_cdf_generic.cpp distrib_poisson_mixture_cdf.cpp distrib_betabinom.cpp distrib_pig.cpp distrib_weibull.cpp distrib_beta.cpp distrib_vonmises_scale.cpp distrib_vonmises.cpp engine_reml_fit_discrete.cpp engine_scale.cpp engine_node_layer.cpp engine_box_cox.cpp math_gaussian_laplace_cumulants.cpp math_gaussian_laplace_ep.cpp distrib_generic_info_mean.cpp distrib_atom_window_grid.cpp engine_penalty_split.cpp engine_recursion.cpp engine_recursion_starts.cpp engine_recursion_path.cpp engine_recursion_outer.cpp engine_regime.cpp engine_common_break_points.cpp engine_latent_class.cpp)

add_executable(math_elementary math_elementary.cpp)
target_link_libraries(math_elementary PRIVATE Laplace::laplace)

add_executable(math_special math_special.cpp)
target_link_libraries(math_special PRIVATE Laplace::laplace)

add_executable(math_incomplete math_incomplete.cpp)
target_link_libraries(math_incomplete PRIVATE Laplace::laplace)

add_executable(math_ibeta math_ibeta.cpp)
target_link_libraries(math_ibeta PRIVATE Laplace::laplace)

add_executable(math_inverse math_inverse.cpp)
target_link_libraries(math_inverse PRIVATE Laplace::laplace)

add_executable(math_normal math_normal.cpp)
target_link_libraries(math_normal PRIVATE Laplace::laplace)

add_executable(math_gamma_deriv math_gamma_deriv.cpp)
target_link_libraries(math_gamma_deriv PRIVATE Laplace::laplace)

add_executable(math_gamma_mixed math_gamma_mixed.cpp)
target_link_libraries(math_gamma_mixed PRIVATE Laplace::laplace)
add_executable(math_gamma_ratio math_gamma_ratio.cpp)
target_link_libraries(math_gamma_ratio PRIVATE Laplace::laplace)

add_executable(math_beta_deriv math_beta_deriv.cpp)
target_link_libraries(math_beta_deriv PRIVATE Laplace::laplace)

add_executable(math_student math_student.cpp)
target_link_libraries(math_student PRIVATE Laplace::laplace)

add_executable(math_owen math_owen.cpp)
target_link_libraries(math_owen PRIVATE Laplace::laplace)

add_executable(math_bessel math_bessel.cpp)
target_link_libraries(math_bessel PRIVATE Laplace::laplace)

add_executable(math_bessel_k math_bessel_k.cpp)
target_link_libraries(math_bessel_k PRIVATE Laplace::laplace)

add_executable(math_faa math_faa.cpp)
target_link_libraries(math_faa PRIVATE Laplace::laplace)

add_executable(math_quad math_quad.cpp)
target_link_libraries(math_quad PRIVATE Laplace::laplace)

add_executable(math_dd math_dd.cpp)
target_link_libraries(math_dd PRIVATE Laplace::laplace)

laplace_kokkos_sources(math_polygamma_dd.cpp)
add_executable(math_polygamma_dd math_polygamma_dd.cpp)
target_link_libraries(math_polygamma_dd PRIVATE Laplace::laplace)

add_executable(math_rel math_rel.cpp)
target_link_libraries(math_rel PRIVATE Laplace::laplace)

add_executable(bijector_scalar bijector_scalar.cpp)
target_link_libraries(bijector_scalar PRIVATE Laplace::laplace)

add_executable(math_stirling math_stirling.cpp)
target_link_libraries(math_stirling PRIVATE Laplace::laplace)

laplace_kokkos_sources(math_dawson.cpp)
add_executable(math_dawson math_dawson.cpp)
target_link_libraries(math_dawson PRIVATE Laplace::laplace)

laplace_kokkos_sources(math_weighted_chi_square.cpp)
add_executable(math_weighted_chi_square math_weighted_chi_square.cpp)
target_link_libraries(math_weighted_chi_square PRIVATE Laplace::laplace)

laplace_kokkos_sources(math_gaussian_laplace.cpp)
add_executable(math_gaussian_laplace math_gaussian_laplace.cpp)
target_link_libraries(math_gaussian_laplace PRIVATE Laplace::laplace)

# the cumulants to order 7 of the Gaussian-lasso law: accuracy against tests/data/reference/gaussian_laplace_cumulants*.csv, cost
add_executable(math_gaussian_laplace_cumulants math_gaussian_laplace_cumulants.cpp)
target_link_libraries(math_gaussian_laplace_cumulants PRIVATE Laplace::laplace)

# Expectation Propagation for the Gaussian-lasso integral: accuracy against the exact route and an exact chain oracle, cost, the stopping floor
add_executable(math_gaussian_laplace_ep math_gaussian_laplace_ep.cpp)
target_link_libraries(math_gaussian_laplace_ep PRIVATE Laplace::laplace)

add_executable(distrib_generic distrib_generic.cpp)
target_link_libraries(distrib_generic PRIVATE Laplace::laplace)

add_executable(distrib_negbin distrib_negbin.cpp)
target_link_libraries(distrib_negbin PRIVATE Laplace::laplace)

# the generic sum for the parameter derivatives of the discrete cdf, against tests/data/reference/distrib_ibeta_cdf.csv
add_executable(distrib_ibeta_cdf_generic distrib_ibeta_cdf_generic.cpp)
target_link_libraries(distrib_ibeta_cdf_generic PRIVATE Laplace::laplace)

# the parameter derivatives of the cdf of negbin1, negbin2 and pig: quadrature over the mixing law against the
# generic sum, against tests/data/reference/distrib_poisson_mixture_cdf.csv (accuracy and ns per call)
add_executable(distrib_poisson_mixture_cdf distrib_poisson_mixture_cdf.cpp)
target_link_libraries(distrib_poisson_mixture_cdf PRIVATE Laplace::laplace)

# the generic sum of the expected information as the mean grows (poisson, negbin2), both forms
add_executable(distrib_generic_info_mean distrib_generic_info_mean.cpp)
target_link_libraries(distrib_generic_info_mean PRIVATE Laplace::laplace)
target_compile_definitions(distrib_generic_info_mean PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

# the expected information of atom mixtures and wide windows, one target per law, not built by default
# (each law costs about 12 minutes of CUDA compilation); build one by name, for example
# cmake --build <build dir> --target distrib_atom_window_grid_k9
foreach(kind RANGE 0 16)
  add_executable(distrib_atom_window_grid_k${kind} EXCLUDE_FROM_ALL distrib_atom_window_grid.cpp)
  target_link_libraries(distrib_atom_window_grid_k${kind} PRIVATE Laplace::laplace)
  target_compile_definitions(distrib_atom_window_grid_k${kind} PRIVATE AWG_KIND=${kind}
                             LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
endforeach()

add_executable(distrib_betabinom distrib_betabinom.cpp)
target_link_libraries(distrib_betabinom PRIVATE Laplace::laplace)

add_executable(distrib_pig distrib_pig.cpp)
target_link_libraries(distrib_pig PRIVATE Laplace::laplace)

add_executable(distrib_weibull distrib_weibull.cpp)
target_link_libraries(distrib_weibull PRIVATE Laplace::laplace)
target_compile_definitions(distrib_weibull PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

add_executable(distrib_beta distrib_beta.cpp)
target_link_libraries(distrib_beta PRIVATE Laplace::laplace)
target_compile_definitions(distrib_beta PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

add_executable(distrib_vonmises_scale distrib_vonmises_scale.cpp)
target_link_libraries(distrib_vonmises_scale PRIVATE Laplace::laplace)
target_compile_definitions(distrib_vonmises_scale PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

add_executable(distrib_vonmises distrib_vonmises.cpp)
target_link_libraries(distrib_vonmises PRIVATE Laplace::laplace)
target_compile_definitions(distrib_vonmises PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

add_executable(pdmat_pilot pdmat_pilot.cpp)
target_link_libraries(pdmat_pilot PRIVATE Laplace::laplace)

add_executable(bijector_coupled bijector_coupled.cpp)
target_link_libraries(bijector_coupled PRIVATE Laplace::laplace)

add_executable(math_matrix_power math_matrix_power.cpp)
target_link_libraries(math_matrix_power PRIVATE Laplace::laplace)

add_executable(pdmat_unstructured pdmat_unstructured.cpp)
target_link_libraries(pdmat_unstructured PRIVATE Laplace::laplace)

add_executable(pdmat_toeplitz pdmat_toeplitz.cpp)
target_link_libraries(pdmat_toeplitz PRIVATE Laplace::laplace)

add_executable(pdmat_factor_analytic pdmat_factor_analytic.cpp)
target_link_libraries(pdmat_factor_analytic PRIVATE Laplace::laplace)

add_executable(pdmat_reduced_rank pdmat_reduced_rank.cpp)
target_link_libraries(pdmat_reduced_rank PRIVATE Laplace::laplace)
laplace_kokkos_sources(pdmat_reduced_rank_dd.cpp)
add_executable(pdmat_reduced_rank_dd pdmat_reduced_rank_dd.cpp)
target_link_libraries(pdmat_reduced_rank_dd PRIVATE Laplace::laplace)
target_compile_definitions(pdmat_reduced_rank_dd PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

add_executable(basis_bspline basis_bspline.cpp)
target_link_libraries(basis_bspline PRIVATE Laplace::laplace)
add_executable(basis_cyclic_bspline basis_cyclic_bspline.cpp)
target_link_libraries(basis_cyclic_bspline PRIVATE Laplace::laplace)
add_executable(basis_tensor basis_tensor.cpp)
target_link_libraries(basis_tensor PRIVATE Laplace::laplace)

laplace_kokkos_sources(dense.cpp)
add_executable(dense dense.cpp)
target_link_libraries(dense PRIVATE Laplace::dense)
target_compile_definitions(dense PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

laplace_kokkos_sources(pdmat_weighted_sum.cpp)
add_executable(pdmat_weighted_sum pdmat_weighted_sum.cpp)
target_link_libraries(pdmat_weighted_sum PRIVATE Laplace::laplace Laplace::dense)
target_compile_definitions(pdmat_weighted_sum PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

laplace_kokkos_sources(pdmat_ws_state.cpp)
add_executable(pdmat_ws_state pdmat_ws_state.cpp)
target_link_libraries(pdmat_ws_state PRIVATE Laplace::laplace Laplace::dense)

laplace_kokkos_sources(optimizers_foundations.cpp)
add_executable(optimizers_foundations optimizers_foundations.cpp)
target_link_libraries(optimizers_foundations PRIVATE Laplace::dense)

laplace_kokkos_sources(optimizers_quasi_newton.cpp)
add_executable(optimizers_quasi_newton optimizers_quasi_newton.cpp)
target_link_libraries(optimizers_quasi_newton PRIVATE Laplace::laplace)

laplace_kokkos_sources(optimizers_second_order.cpp)
add_executable(optimizers_second_order optimizers_second_order.cpp)
target_link_libraries(optimizers_second_order PRIVATE Laplace::dense)

laplace_kokkos_sources(optimizers_fit_distrib.cpp)
add_executable(optimizers_fit_distrib optimizers_fit_distrib.cpp)
target_link_libraries(optimizers_fit_distrib PRIVATE Laplace::laplace Laplace::dense)
target_compile_definitions(optimizers_fit_distrib PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
laplace_kokkos_sources(optimizers_proximal.cpp)
add_executable(optimizers_proximal optimizers_proximal.cpp)
target_link_libraries(optimizers_proximal PRIVATE Laplace::laplace Laplace::dense)

laplace_kokkos_sources(distrib_mvgaussian.cpp)
add_executable(distrib_mvgaussian distrib_mvgaussian.cpp)
target_link_libraries(distrib_mvgaussian PRIVATE Laplace::laplace)
laplace_kokkos_sources(distrib_mvstudent_t.cpp)
add_executable(distrib_mvstudent_t distrib_mvstudent_t.cpp)
target_link_libraries(distrib_mvstudent_t PRIVATE Laplace::laplace)
laplace_kokkos_sources(distrib_mv_unit.cpp)
add_executable(distrib_mv_unit distrib_mv_unit.cpp)
target_link_libraries(distrib_mv_unit PRIVATE Laplace::laplace)
laplace_kokkos_sources(distrib_structured_unit.cpp)
add_executable(distrib_structured_unit distrib_structured_unit.cpp)
target_link_libraries(distrib_structured_unit PRIVATE Laplace::laplace)
laplace_kokkos_sources(distrib_copula_unit.cpp)
add_executable(distrib_copula_unit distrib_copula_unit.cpp)
target_link_libraries(distrib_copula_unit PRIVATE Laplace::laplace)

laplace_kokkos_sources(distrib_simplex.cpp)
add_executable(distrib_simplex distrib_simplex.cpp)
target_link_libraries(distrib_simplex PRIVATE Laplace::laplace)

laplace_kokkos_sources(pdmat_ws_dd.cpp)
add_executable(pdmat_ws_dd pdmat_ws_dd.cpp)
target_link_libraries(pdmat_ws_dd PRIVATE Laplace::laplace Laplace::dense)
target_compile_definitions(pdmat_ws_dd PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

laplace_kokkos_sources(distrib_mvgaussian_rank_deficient.cpp)
add_executable(distrib_mvgaussian_rank_deficient distrib_mvgaussian_rank_deficient.cpp)
target_link_libraries(distrib_mvgaussian_rank_deficient PRIVATE Laplace::laplace Laplace::dense)

laplace_kokkos_sources(optimizers_block_coordinate.cpp)
add_executable(optimizers_block_coordinate optimizers_block_coordinate.cpp)
target_link_libraries(optimizers_block_coordinate PRIVATE Laplace::laplace Laplace::dense)
laplace_kokkos_sources(optimizers_derivative_free.cpp)
add_executable(optimizers_derivative_free optimizers_derivative_free.cpp)
target_link_libraries(optimizers_derivative_free PRIVATE Laplace::laplace Laplace::dense)
laplace_kokkos_sources(optimizers_bundle.cpp)
add_executable(optimizers_bundle optimizers_bundle.cpp)
target_link_libraries(optimizers_bundle PRIVATE Laplace::laplace)
target_compile_definitions(optimizers_bundle PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")

laplace_kokkos_sources(optimizers_primal_dual.cpp)
add_executable(optimizers_primal_dual optimizers_primal_dual.cpp)
target_link_libraries(optimizers_primal_dual PRIVATE Laplace::laplace)

laplace_kokkos_sources(optimizers_first_order_vectors.cpp)
add_executable(optimizers_first_order_vectors optimizers_first_order_vectors.cpp)
target_link_libraries(optimizers_first_order_vectors PRIVATE Laplace::laplace)

add_executable(engine_reml_fit_discrete engine_reml_fit_discrete.cpp)
target_link_libraries(engine_reml_fit_discrete PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
# the scale of the engine with the number of groups (plan, section 7.13, step 0)
add_executable(engine_scale engine_scale.cpp)
target_link_libraries(engine_scale PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_node_layer engine_node_layer.cpp)
target_link_libraries(engine_node_layer PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_recursion engine_recursion.cpp)
target_link_libraries(engine_recursion PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
target_compile_definitions(engine_recursion PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
add_executable(engine_recursion_starts engine_recursion_starts.cpp)
target_link_libraries(engine_recursion_starts PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_recursion_path engine_recursion_path.cpp)
target_link_libraries(engine_recursion_path PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_recursion_outer engine_recursion_outer.cpp)
target_link_libraries(engine_recursion_outer PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_latent_class engine_latent_class.cpp)
target_link_libraries(engine_latent_class PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_regime engine_regime.cpp)
target_link_libraries(engine_regime PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(engine_box_cox engine_box_cox.cpp)
target_link_libraries(engine_box_cox PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
# the search of the break-points common to all the units: how often it ends at the lowest place, and its time
add_executable(engine_common_break_points engine_common_break_points.cpp)
target_link_libraries(engine_common_break_points PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
target_compile_definitions(engine_common_break_points PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
# the cost of the marginal criterion with multivariate Student priors on blocks of three and five
add_executable(engine_penalty_split engine_penalty_split.cpp)
target_link_libraries(engine_penalty_split PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
add_executable(sparse_selected_inverse_second sparse_selected_inverse_second.cpp)
target_link_libraries(sparse_selected_inverse_second PRIVATE Laplace::sparse)
if(TARGET laplace_formula)
  laplace_kokkos_sources(engine_inner_fit.cpp engine_reml_fit.cpp engine_outer_order5.cpp engine_kinked_cost.cpp
                         engine_formula_fit.cpp engine_formula_routes.cpp engine_unit_program_rows.cpp)
  # the engine's inner fit on the models of the prototypes
  add_executable(engine_inner_fit engine_inner_fit.cpp)
  target_link_libraries(engine_inner_fit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  add_executable(engine_reml_fit engine_reml_fit.cpp)
  target_link_libraries(engine_reml_fit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  add_executable(engine_outer_order5 engine_outer_order5.cpp)
  target_link_libraries(engine_outer_order5 PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  # the cost of the marginal criterion with kinked penalties, with and without the cubic correction, against the default path (k = 0 to 4)
  add_executable(engine_kinked_cost engine_kinked_cost.cpp)
  target_link_libraries(engine_kinked_cost PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  # a nonlinear mixed model fitted with its curve as a formula node
  add_executable(engine_formula_fit engine_formula_fit.cpp)
  target_link_libraries(engine_formula_fit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  add_executable(engine_formula_routes engine_formula_routes.cpp)
  target_link_libraries(engine_formula_routes PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
  # the rows that repay the compilation of a unit's program: one outer pass by the program and by the chain rule
  add_executable(engine_unit_program_rows engine_unit_program_rows.cpp)
  target_link_libraries(engine_unit_program_rows PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse Laplace::formula)
endif()
# whole fits with a vector response over a structured matrix
laplace_kokkos_sources(engine_score_fit.cpp)
add_executable(engine_score_fit engine_score_fit.cpp)
target_link_libraries(engine_score_fit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
laplace_kokkos_sources(engine_vector_fit.cpp)
add_executable(engine_vector_fit engine_vector_fit.cpp)
target_link_libraries(engine_vector_fit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
laplace_kokkos_sources(engine_vector_unit.cpp)
add_executable(engine_vector_unit engine_vector_unit.cpp)
target_link_libraries(engine_vector_unit PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
if(TARGET laplace_formula)
  target_link_libraries(engine_vector_unit PRIVATE Laplace::formula)
  target_compile_definitions(engine_vector_unit PRIVATE LAPLACE_BENCH_FORMULA)
endif()
laplace_kokkos_sources(engine_vector_censored.cpp)
add_executable(engine_vector_censored engine_vector_censored.cpp)
target_link_libraries(engine_vector_censored PRIVATE Laplace::laplace Laplace::engine Laplace::dense Laplace::sparse)
if(TARGET laplace_formula)
  target_link_libraries(engine_vector_censored PRIVATE Laplace::formula)
endif()
