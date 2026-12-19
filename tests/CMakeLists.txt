# doctest 2.4.11 (MIT), single header in third_party/doctest.
add_library(laplace_doctest INTERFACE)
target_include_directories(laplace_doctest SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

# One test executable; sources that launch Kokkos kernels are compiled by nvcc
# in the CUDA build. CTest runs the whole executable; single cases are chosen
# with doctest's own options (laplace_tests -tc="<name>").
set(LAPLACE_TEST_SOURCES
  core/test_config.cpp
  math/test_special.cpp
  math/test_ibeta.cpp
  math/test_inverse.cpp
  math/test_normal.cpp
  math/test_gamma_deriv.cpp
  math/test_gamma_mixed.cpp
  math/test_gamma_ratio.cpp
  math/test_beta_deriv.cpp
  math/test_student.cpp
  math/test_owen.cpp
  math/test_bessel.cpp
  math/test_bessel_k.cpp
  math/test_faa_di_bruno.cpp
  math/test_quadrature.cpp
  math/test_double_double.cpp
  math/test_polygamma_dd.cpp
  bijector/test_scalar.cpp
  bijector/test_affine.cpp
  bijector/test_shifted.cpp
  bijector/test_bounded.cpp
  bijector/test_power_softplus.cpp
  bijector/test_box_cox.cpp
  bijector/test_yeo_johnson.cpp
  bijector/param_common.cpp
  bijector/test_coupled.cpp
  bijector/test_pacf_ar.cpp
  math/test_exprel.cpp
  math/test_matrix_power.cpp
  math/test_log1prel.cpp
  math/test_stirling.cpp
  math/test_dawson.cpp
  math/test_mvnormal.cpp
  math/test_gaussian_laplace.cpp
  math/test_gaussian_laplace_cumulants.cpp
  math/test_gaussian_laplace_basin.cpp
  math/test_gaussian_laplace_ep.cpp
  math/test_gaussian_laplace_ep_response.cpp
  math/test_psi_remainder.cpp
  distrib/test_pilot.cpp
  distrib/test_generic.cpp
  distrib/test_gaussian2.cpp
  distrib/test_gaussian3.cpp
  distrib/test_cauchy.cpp
  distrib/test_logistic.cpp
  distrib/test_gumbel.cpp
  distrib/test_laplace2.cpp
  distrib/test_conditioning.cpp
  distrib/test_exponential.cpp
  distrib/test_chisq.cpp
  distrib/test_gamma2.cpp
  distrib/test_invgauss.cpp
  distrib/test_lognormal1.cpp
  distrib/test_lognormal2.cpp
  distrib/test_bernoulli.cpp
  distrib/test_binomial.cpp
  distrib/test_geometric.cpp
  distrib/test_negbin.cpp
  distrib/test_negbin_info.cpp
  distrib/test_betabinom.cpp
  distrib/test_betabinom_info.cpp
  distrib/test_generic_discrete_atoms.cpp
  distrib/test_generic_cdf_atoms.cpp
  distrib/test_generic_cdf_atoms_bb_adj.cpp
  distrib/test_generic_cdf_atoms_bb_infl.cpp
  distrib/test_generic_cdf_atoms_nb_adj.cpp
  distrib/test_generic_cdf_atoms_nb_infl.cpp
  distrib/test_generic_cdf_atoms_po_adj.cpp
  distrib/test_generic_cdf_atoms_po_infl.cpp
  distrib/test_generic_cdf_atoms_po_two.cpp
  distrib/test_atom_inflated_info.cpp
  distrib/test_atom_inflated_info_po1.cpp
  distrib/test_atom_inflated_info_po2.cpp
  distrib/test_atom_inflated_info_nb1.cpp
  distrib/test_atom_inflated_info_nb2.cpp
  distrib/test_atom_inflated_info_bb1.cpp
  distrib/test_atom_inflated_info_bb2.cpp
  distrib/test_removed_points_info.cpp
  distrib/test_removed_points_info_tpo.cpp
  distrib/test_removed_points_info_tnb.cpp
  distrib/test_removed_points_info_apo1.cpp
  distrib/test_removed_points_info_apo2.cpp
  distrib/test_removed_points_info_anb1.cpp
  distrib/test_removed_points_info_anb2.cpp
  distrib/test_atom_window_info_bb_ii.cpp
  distrib/test_atom_window_info_nb2_ai.cpp
  distrib/test_atom_window_info_nb2_trunc.cpp
  distrib/test_discrete_domain.cpp
  distrib/test_param_values.cpp
  distrib/test_y_free_terms.cpp
  distrib/test_generic_cdf_atom_edges.cpp
  distrib/test_start_data.cpp
  distrib/test_pig.cpp
  distrib/test_poisson_mixture_cdf_negbin2.cpp
  distrib/test_poisson_mixture_cdf_negbin1.cpp
  distrib/test_poisson_mixture_cdf_pig.cpp
  distrib/test_location_scale.cpp
  distrib/test_student_t.cpp
  distrib/test_enet.cpp
  distrib/test_skewnormal.cpp
  distrib/test_pseudohuber.cpp
  distrib/test_skewt.cpp
  distrib/test_weibull.cpp
  distrib/test_beta.cpp
  distrib/test_vonmises_scale.cpp
  distrib/test_vonmises.cpp
  distrib/test_atom_mixture.cpp
  distrib/test_truncated.cpp
  distrib/test_generic_atoms.cpp
  distrib/test_transformed.cpp
  distrib/test_fixed.cpp
  distrib/test_generic_prox.cpp
  distrib/test_mcp_scad.cpp
  distrib/test_mcp_scad_info.cpp
  distrib/test_mcp_scad_tails.cpp
  distrib/test_powerexp.cpp
  distrib/test_mvgaussian.cpp
  distrib/test_mvgaussian_rank_deficient.cpp
  distrib/test_mvgaussian_cdf.cpp
  penalty/test_distrib_penalty.cpp
  penalty/test_independent_product.cpp
  penalty/test_linear_map.cpp
  distrib/test_univariate_as_multivariate.cpp
  penalty/test_prox.cpp
  penalty/test_nonconvex.cpp
  penalty/test_power_prox.cpp
  penalty/test_kink_slope.cpp
  penalty/test_penalty_order5.cpp
  penalty/test_penalty_split.cpp
  distrib/test_mvstudent_t.cpp
  distrib/test_mvstudent_t_improper.cpp
  distrib/test_mvpowerexp.cpp
  distrib/test_shape_starts.cpp
  distrib/test_simplex.cpp
  math/test_chain_pair.cpp
  pdmat/test_pilot.cpp
  pdmat/test_unstructured.cpp
  pdmat/test_unit_diagonal_scaled.cpp
  pdmat/test_toeplitz.cpp
  pdmat/test_factor_analytic.cpp
  pdmat/test_reduced_rank.cpp
  pdmat/test_weighted_sum.cpp
  pdmat/test_params_from_matrix.cpp
  basis/test_bspline.cpp
  basis/test_cyclic_bspline.cpp
  basis/test_fourier.cpp
  basis/test_legendre.cpp
  basis/test_operator.cpp
  basis/test_transform.cpp
  basis/test_tensor.cpp
  dense/test_dense.cpp
  optimizers/test_optimizers.cpp
  optimizers/test_quasi_newton.cpp
  optimizers/test_conjugate_gradient.cpp
  optimizers/test_multistart.cpp
  optimizers/test_fit_distrib.cpp
  optimizers/test_fit_distrib_laws.cpp
  optimizers/test_fit_distrib_diagnostics.cpp
  optimizers/test_all_headers.cpp
  optimizers/test_second_order.cpp
  optimizers/test_block_coordinate.cpp
  optimizers/test_proximal.cpp
  optimizers/test_derivative_free.cpp
  optimizers/test_bundle.cpp
  optimizers/test_primal_dual.cpp
  optimizers/test_linear_map_fits.cpp
  optimizers/test_nonconvex_fits.cpp
  optimizers/test_first_order.cpp
  engine/test_row_kernels.cpp
  engine/test_discrete.cpp
  engine/test_unit_record.cpp
  engine/test_unit_accumulators.cpp
  engine/test_stack_frame_read.cpp
  engine/test_inner_fit.cpp
  engine/test_shared_block.cpp
  engine/test_coupled_pairs.cpp
  engine/test_marginal_criterion.cpp
  engine/test_kinked_criterion.cpp
  engine/test_kinked_ep.cpp
  engine/test_penalty_split_criterion.cpp
  engine/test_logistic_curve.cpp
  engine/test_recursion_step.cpp
  engine/test_recursion_crossed.cpp
  engine/test_recursion_score.cpp
  engine/test_recursion_score_t.cpp
  engine/test_recursion_score_gamma.cpp
  engine/test_recursion_score_poisson.cpp
  engine/test_recursion_score_generic.cpp
  engine/test_recursion_score_d34.cpp
  engine/test_recursion_outer.cpp
  engine/test_recursion_outer_t.cpp
  engine/test_recursion_outer_gamma.cpp
  engine/test_recursion_outer_poisson.cpp
  engine/test_recursion_outer4.cpp
  engine/test_recursion_outer4_t.cpp
  engine/test_recursion_outer4_gamma.cpp
  engine/test_recursion_outer4_poisson.cpp
  engine/test_recursion_outer_crossed.cpp
  engine/test_recursion_outer_route.cpp
  engine/test_recursion_outer_route_student.cpp
  engine/test_recursion_outer_route_poisson.cpp
  engine/test_recursion_start_level.cpp
  engine/test_recursion_gaspq.cpp
  engine/test_recursion_joint.cpp
  engine/test_recursion_joint_fit.cpp
  engine/test_recursion_joint_outer.cpp
  engine/test_recursion_joint_outer_criterion.cpp
  engine/test_recursion_joint_outer_dax.cpp
  engine/test_recursion_joint_score.cpp
  engine/test_recursion_gaspq_outer.cpp
  engine/test_coordinate_chart.cpp
  engine/test_recursion_gaspq_chart.cpp
  engine/test_recursion_criterion.cpp
  engine/test_recursion_starts.cpp
  engine/test_recursion_reference.cpp
  engine/test_recursion_differences.cpp
  engine/test_recursion_model.cpp
  engine/test_node_layer.cpp
  engine/test_smooth_runtime.cpp
  engine/test_box_cox_node.cpp
  engine/test_box_cox_response.cpp
  engine/test_node_types.cpp
  engine/test_smooth_of_value.cpp
  engine/test_order5.cpp
  engine/test_outer_order5.cpp
  sparse/test_selected_inverse.cpp
  sparse/test_supernodal_ldlt.cpp
)
laplace_kokkos_sources(main.cpp ${LAPLACE_TEST_SOURCES})
add_executable(laplace_tests main.cpp ${LAPLACE_TEST_SOURCES})
target_link_libraries(laplace_tests PRIVATE Laplace::laplace Laplace::dense Laplace::sparse laplace_doctest)
# reference values (tests/data/reference) and the shared measurement helpers (benchmarks/)
# The per-thread stack the CUDA build asks the driver for before the first kernel
# (tests/main.cpp says why; -DLAPLACE_TEST_CUDA_STACK=n to measure another value)
if(NOT DEFINED LAPLACE_TEST_CUDA_STACK)
  set(LAPLACE_TEST_CUDA_STACK 8192)
endif()
target_compile_definitions(laplace_tests PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference"
  LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK})
target_include_directories(laplace_tests PRIVATE ${PROJECT_SOURCE_DIR}/benchmarks)

# The kernel of the scalar-bijector check, one translation unit per total order
# K = 0..6 (bijector/param_order.cpp compiled seven times), so that nvcc
# compiles the seven parts in parallel: in one unit ptxas took 700 s.
laplace_kokkos_sources(bijector/param_order.cpp)
foreach(k RANGE 0 6)
  add_library(laplace_param_order_${k} OBJECT bijector/param_order.cpp)
  target_link_libraries(laplace_param_order_${k} PRIVATE Laplace::laplace laplace_doctest)
  target_compile_definitions(laplace_param_order_${k} PRIVATE LAPLACE_PARAM_ORDER=${k}
    LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
  target_include_directories(laplace_param_order_${k} PRIVATE ${PROJECT_SOURCE_DIR}/benchmarks)
  target_link_libraries(laplace_tests PRIVATE laplace_param_order_${k})
endforeach()

add_test(NAME laplace_tests COMMAND laplace_tests)
