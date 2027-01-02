# doctest 2.4.11 (MIT), single header in third_party/doctest.
add_library(laplace_doctest INTERFACE)
target_include_directories(laplace_doctest SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

# Three test executables built from one list: laplace_tests (every module but the engine),
# laplace_tests_engine (the engine but its recursion) and laplace_tests_recursion (the recursion,
# regime and chart tests). Windows refuses an executable image of about 2 GB, which the CUDA build
# of a single executable reached on 2026-12-21; for the same reason laplace_tests is two programs in a
# CUDA build since 2027-01-02, the second being laplace_tests_distrib. Sources that launch Kokkos kernels are compiled by
# nvcc in the CUDA build. CTest runs the three executables; single cases are chosen with doctest's
# own options (laplace_tests_engine -tc="<name>").
set(LAPLACE_TEST_SOURCES
  core/test_config.cpp
  core/test_kernel_lambda.cpp
  math/test_special.cpp
  math/test_ibeta.cpp
  math/test_inverse.cpp
  math/test_inverse_large.cpp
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
  math/test_gauss_hermite_points.cpp
  math/test_double_double.cpp
  math/test_polygamma_dd.cpp
  bijector/test_scalar.cpp
  bijector/test_scalar_exp.cpp
  bijector/test_affine.cpp
  bijector/test_shifted.cpp
  bijector/test_bounded.cpp
  bijector/test_power_softplus.cpp
  bijector/test_box_cox.cpp
  bijector/test_yeo_johnson.cpp
  bijector/test_log_odds_maps.cpp
  bijector/param_common.cpp
  bijector/test_coupled.cpp
  bijector/test_pacf_ar.cpp
  bijector/test_matrix_log_corr_bijector.cpp
  math/test_exprel.cpp
  math/test_matrix_power.cpp
  math/test_log1prel.cpp
  math/test_stirling.cpp
  math/test_dawson.cpp
  math/test_weighted_chi_square.cpp
  math/test_mvnormal.cpp
  math/test_mvnormal_near_singular.cpp
  math/test_mvn_narrow_rect.cpp
  math/test_gaussian_laplace.cpp
  math/test_gaussian_laplace_cumulants.cpp
  math/test_gaussian_laplace_basin.cpp
  math/test_gaussian_laplace_ep.cpp
  math/test_gaussian_laplace_ep_shift.cpp
  math/test_gaussian_laplace_ep_response.cpp
  math/test_psi_remainder.cpp
  distrib/test_pilot.cpp
  distrib/test_generic.cpp
  distrib/test_moments_real.cpp
  distrib/test_moments_positive.cpp
  distrib/test_moments_counts.cpp
  distrib/test_moments_student.cpp
  distrib/test_moments_wrappers.cpp
  distrib/test_moment_derivatives.cpp
  distrib/test_gaussian2.cpp
  distrib/test_gaussian3.cpp
  distrib/test_cauchy.cpp
  distrib/test_logistic.cpp
  distrib/test_gumbel.cpp
  distrib/test_log_gamma1.cpp distrib/test_log_weibull.cpp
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
  distrib/test_negbin1_small_shape.cpp
  distrib/test_negbin_info.cpp
  distrib/test_betabinom.cpp
  distrib/test_betabinom_info.cpp
  distrib/test_generic_discrete_atoms.cpp
  distrib/test_generic_cdf_atoms.cpp
  distrib/test_generic_cdf_atoms_bb_adj.cpp
  distrib/test_generic_cdf_atoms_bb_adj_k5.cpp
  distrib/test_generic_cdf_atoms_bb_adj_k6.cpp
  distrib/test_generic_cdf_atoms_bb_adj_host.cpp
  distrib/test_generic_cdf_atoms_bb_adj_host56.cpp
  distrib/test_generic_cdf_atoms_bb_infl.cpp
  distrib/test_generic_cdf_atoms_bb_infl_k5.cpp
  distrib/test_generic_cdf_atoms_bb_infl_k6.cpp
  distrib/test_generic_cdf_atoms_bb_infl_host.cpp
  distrib/test_generic_cdf_atoms_bb_infl_host56.cpp
  distrib/test_generic_cdf_atoms_nb_adj.cpp
  distrib/test_generic_cdf_atoms_nb_adj_k5.cpp
  distrib/test_generic_cdf_atoms_nb_adj_k6.cpp
  distrib/test_generic_cdf_atoms_nb_adj_host.cpp
  distrib/test_generic_cdf_atoms_nb_adj_host56.cpp
  distrib/test_generic_cdf_atoms_nb_infl.cpp
  distrib/test_generic_cdf_atoms_nb_infl_k5.cpp
  distrib/test_generic_cdf_atoms_nb_infl_k6.cpp
  distrib/test_generic_cdf_atoms_nb_infl_host.cpp
  distrib/test_generic_cdf_atoms_nb_infl_host56.cpp
  distrib/test_generic_cdf_atoms_po_adj.cpp
  distrib/test_generic_cdf_atoms_po_infl.cpp
  distrib/test_generic_cdf_atoms_po_two.cpp
  distrib/test_atom_inflated_info.cpp
  distrib/test_atom_inflated_info_po1.cpp
  distrib/test_atom_inflated_info_po2.cpp
  distrib/test_atom_inflated_info_nb1.cpp
  distrib/test_atom_inflated_info_nb1_k3.cpp
  distrib/test_atom_inflated_info_nb1_k4.cpp
  distrib/test_atom_inflated_info_nb2.cpp
  distrib/test_atom_inflated_info_nb2_k3.cpp
  distrib/test_atom_inflated_info_nb2_k4.cpp
  distrib/test_atom_inflated_info_bb1.cpp
  distrib/test_atom_inflated_info_bb1_k3.cpp
  distrib/test_atom_inflated_info_bb1_k4.cpp
  distrib/test_atom_inflated_info_bb2.cpp
  distrib/test_atom_inflated_info_bb2_k3.cpp
  distrib/test_atom_inflated_info_bb2_k4.cpp
  distrib/test_removed_points_info.cpp
  distrib/test_removed_points_info_tpo.cpp
  distrib/test_removed_points_info_tnb.cpp
  distrib/test_removed_points_info_tnb_k3.cpp
  distrib/test_removed_points_info_tnb_k4.cpp
  distrib/test_removed_points_info_tnb_k4g.cpp
  distrib/test_removed_points_info_apo1.cpp
  distrib/test_removed_points_info_apo2.cpp
  distrib/test_removed_points_info_anb1.cpp
  distrib/test_removed_points_info_anb1_k3.cpp
  distrib/test_removed_points_info_anb1_k4.cpp
  distrib/test_removed_points_info_anb1_k4g.cpp
  distrib/test_removed_points_info_anb2.cpp
  distrib/test_removed_points_info_anb2_k3.cpp
  distrib/test_removed_points_info_anb2_k4.cpp
  distrib/test_removed_points_info_anb2_k4g.cpp
  distrib/test_atom_window_info_bb_ii.cpp
  distrib/test_atom_window_info_nb2_ai.cpp
  distrib/test_atom_window_info_nb2_trunc.cpp
  distrib/test_discrete_domain.cpp
  distrib/test_param_values.cpp
  distrib/test_y_free_terms.cpp
  distrib/test_y_free_terms_o_tpo.cpp
  distrib/test_y_free_terms_o_tnb.cpp
  distrib/test_y_free_terms_o_tga.cpp
  distrib/test_y_free_terms_o_apo.cpp
  distrib/test_y_free_terms_o_inb.cpp
  distrib/test_y_free_terms_o_mpo.cpp
  distrib/test_y_free_terms_o_aga.cpp
  distrib/test_y_free_terms_i_tpo.cpp
  distrib/test_y_free_terms_i_tpo_h.cpp
  distrib/test_y_free_terms_i_tga.cpp
  distrib/test_y_free_terms_i_tga_h.cpp
  distrib/test_y_free_terms_i_apo.cpp
  distrib/test_y_free_terms_i_apo_h.cpp
  distrib/test_y_free_terms_i_mpo.cpp
  distrib/test_y_free_terms_i_mpo_h.cpp
  distrib/test_generic_cdf_atom_edges.cpp
  distrib/test_start_data.cpp
  distrib/test_pig.cpp
  distrib/test_poisson_mixture_cdf_negbin2.cpp
  distrib/test_poisson_mixture_cdf_negbin1.cpp
  distrib/test_poisson_mixture_cdf_pig.cpp
  distrib/test_count_ends.cpp
  distrib/test_count_draws.cpp
  distrib/test_generator_draws.cpp
  distrib/test_quantile_large_counts.cpp
  distrib/test_count_ends_derivatives.cpp distrib/test_mean_ends_values.cpp
  distrib/test_count_values.cpp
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
  distrib/test_atom_kept_mass.cpp
  distrib/test_atom_mixture_rng.cpp
  distrib/test_atom_renorm.cpp
  distrib/test_atom_tail_betabinom.cpp
  distrib/test_atom_tail_betabinom_two.cpp
  distrib/test_atom_tail_negbin2.cpp
  distrib/test_atom_tail_pig.cpp
  distrib/test_finite_mixture_gaussian.cpp
  distrib/test_finite_mixture_gamma.cpp
  distrib/test_finite_mixture_poisson.cpp
  distrib/test_finite_mixture_student.cpp
  distrib/test_finite_mixture_kernel.cpp
  distrib/test_truncated.cpp
  distrib/test_truncated_tails.cpp
  distrib/test_censored_gaussian1.cpp
  distrib/test_censored_truncated_gaussian1.cpp
  distrib/test_censored_truncated_gaussian1_orders46.cpp
  distrib/test_censored_gamma1.cpp
  distrib/test_censored_truncated_gamma1.cpp
  distrib/test_censored_truncated_gamma1_order2.cpp
  distrib/test_censored_truncated_gamma1_orders34.cpp
  distrib/test_censored_truncated_gamma1_order5.cpp
  distrib/test_censored_truncated_gamma1_order6.cpp
  distrib/test_censored_poisson.cpp
  distrib/test_censored_truncated_poisson.cpp
  distrib/test_censored_negbin2.cpp
  distrib/test_censored_negbin2_orders56.cpp
  distrib/test_censored_negbin2_window.cpp
  distrib/test_censored_negbin2_window_orders56.cpp
  distrib/test_window_form_gamma1.cpp
  distrib/test_window_form_gamma2.cpp
  distrib/test_window_form_gaussian2.cpp
  distrib/test_window_form_gaussian3.cpp
  distrib/test_window_form_lognormal1.cpp
  distrib/test_window_form_lognormal2.cpp
  distrib/test_window_form_student_t1.cpp
  distrib/test_window_form_student_t2.cpp
  distrib/test_window_form_exponential.cpp
  distrib/test_window_form_chisq.cpp
  distrib/test_window_form_weibull.cpp
  distrib/test_window_form_cauchy.cpp
  distrib/test_window_form_gumbel.cpp
  distrib/test_window_form_logistic.cpp
  distrib/test_window_form_laplace1.cpp
  distrib/test_window_form_laplace2.cpp
  distrib/test_window_form_beta.cpp
  distrib/test_window_form_invgauss.cpp
  distrib/test_window_form_pseudohuber.cpp
  distrib/test_window_form_skewnormal.cpp
  distrib/test_window_form_skewt.cpp
  distrib/test_window_form_bernoulli.cpp
  distrib/test_window_form_binomial.cpp
  distrib/test_window_form_geometric.cpp
  distrib/test_window_form_betabinom.cpp
  distrib/test_window_form_negbin1.cpp
  distrib/test_window_form_negbin2.cpp
  distrib/test_window_form_pig.cpp
  distrib/test_window_form_powerexp.cpp
  distrib/test_censored_negbin2_window_mass.cpp
  distrib/test_censored_truncated_negbin2.cpp
  distrib/test_censored_truncated_negbin2_order2.cpp
  distrib/test_censored_truncated_negbin2_orders34.cpp
  distrib/test_censored_truncated_negbin2_order5.cpp
  distrib/test_censored_truncated_negbin2_order6.cpp
  distrib/test_censored_compositions.cpp
  distrib/test_normal_score_gaussian_gamma.cpp
  distrib/test_normal_score_weibull_student.cpp
  distrib/test_student_score_gaussian_gamma.cpp
  distrib/test_student_score_weibull_student.cpp
  distrib/test_generic_atoms.cpp
  distrib/test_transformed.cpp
  distrib/test_transformed_mass.cpp
  distrib/test_transformed_mass_dk.cpp
  distrib/test_transformed_uses.cpp
  distrib/test_fixed.cpp
  distrib/test_generic_prox.cpp
  distrib/test_mcp_scad.cpp
  distrib/test_mcp_scad_info.cpp
  distrib/test_mcp_scad_tails.cpp
  distrib/test_powerexp.cpp
  distrib/test_powerexp_cdf.cpp
  distrib/test_mvgaussian.cpp
  distrib/test_mvgaussian_s0.cpp
  distrib/test_mvgaussian_s1.cpp
  distrib/test_mvgaussian_s2.cpp
  distrib/test_mvgaussian_s3.cpp
  distrib/test_mvgaussian_s4.cpp
  distrib/test_mvgaussian_s5.cpp
  distrib/test_mvgaussian_s6.cpp
  distrib/test_mvgaussian_rank_deficient.cpp
  distrib/test_mvgaussian_cdf.cpp
  penalty/test_distrib_penalty.cpp
  penalty/test_factor_penalty_vanishing.cpp
  penalty/test_independent_product.cpp
  penalty/test_linear_map.cpp
  distrib/test_univariate_as_multivariate.cpp
  penalty/test_prox.cpp
  penalty/test_nonconvex.cpp
  penalty/test_power_prox.cpp
  penalty/test_kink_slope.cpp
  penalty/test_penalty_order5.cpp
  penalty/test_penalty_split.cpp
  penalty/test_mvstudent_penalty.cpp
  penalty/test_normal_score_penalty.cpp
  penalty/test_coded_normal_score.cpp
  penalty/test_coded_normal_score_kernel.cpp
  penalty/test_coded_normal_score_laws_location.cpp
  penalty/test_coded_normal_score_laws_positive.cpp
  penalty/test_coded_normal_score_laws_shape.cpp
  penalty/test_student_score_penalty.cpp
  penalty/test_student_score_twins.cpp
  penalty/test_student_score_kernel.cpp
  distrib/test_mvstudent_t.cpp
  distrib/test_mvstudent_t_s0.cpp
  distrib/test_mvstudent_t_s1.cpp
  distrib/test_mvstudent_t_s2.cpp
  distrib/test_mvstudent_t_s3.cpp
  distrib/test_mvstudent_t_s4.cpp
  distrib/test_mvstudent_t_s5.cpp
  distrib/test_mvstudent_t_improper.cpp
  distrib/test_mvstudent_t_covariance.cpp
  distrib/test_mv_unit_gaussian1.cpp
  distrib/test_mv_unit_gaussian2.cpp
  distrib/test_mv_unit_student_t1.cpp
  distrib/test_mv_unit_student_t2.cpp
  distrib/test_mv_unit_multinomial.cpp
  distrib/test_multinomial_trials.cpp
  distrib/test_ordinal_cell.cpp
  distrib/test_ordinal_law.cpp
  distrib/test_mv_unit_ordinal.cpp
  distrib/test_mv_unit_ordinal_triples.cpp
  distrib/test_mv_unit_dirichlet.cpp
  distrib/test_structured_unit_student.cpp
  distrib/test_structured_unit_vanishing.cpp
  distrib/test_scaled_unit_gaussian.cpp
  distrib/test_scaled_unit_student.cpp
  distrib/test_scaled_inverse_unit.cpp
  distrib/test_unit_table_reuse.cpp
  distrib/test_mv_unit_triples_gaussian.cpp
  distrib/test_mv_unit_triples_student_t.cpp
  distrib/test_mv_unit_triples_simplex.cpp
  distrib/test_mv_unit_missing_gaussian.cpp
  distrib/test_mv_unit_missing_student_t.cpp
  distrib/test_mv_unit_censored.cpp
  distrib/test_mv_unit_powerexp1.cpp
  distrib/test_mv_unit_powerexp2.cpp
  distrib/test_mv_unit_powerexp_origin.cpp
  distrib/test_mv_unit_triples_powerexp.cpp
  distrib/test_scaled_unit_powerexp.cpp
  distrib/test_structured_unit_powerexp.cpp
  distrib/test_copula_unit_covariance.cpp
  distrib/test_copula_unit_precision.cpp
  distrib/test_copula_unit_missing.cpp
  distrib/test_copula_unit_censored.cpp
  distrib/test_copula_unit_binary.cpp
  distrib/test_copula_unit_interval.cpp
  distrib/test_copula_unit_count.cpp
  distrib/test_copula_unit_mixed.cpp
  distrib/test_copula_unit_inst_mixed_two.cpp
  distrib/test_copula_unit_inst_mixed_points.cpp
  distrib/test_copula_unit_inst_censored_mixed.cpp
  distrib/test_copula_unit_inst_continuous.cpp
  distrib/test_copula_unit_inst_binary_three.cpp
  distrib/test_copula_unit_inst_binary_two.cpp
  distrib/test_copula_unit_inst_count_one.cpp
  distrib/test_copula_unit_inst_counts.cpp
  distrib/test_copula_unit_inst_censored_two.cpp
  distrib/test_copula_unit_inst_censored_three.cpp
  distrib/test_copula_unit_inst_censored_same.cpp
  distrib/test_copula_unit_inst_censored_precision.cpp
  distrib/test_copula_unit_inst_censored_binary_three.cpp
  distrib/test_copula_unit_inst_censored_binary_two.cpp
  distrib/test_copula_unit_inst_censored_counts.cpp
  distrib/test_student_copula_unit_missing.cpp
  distrib/test_copula_law.cpp
  distrib/test_student_copula_unit_covariance.cpp
  distrib/test_student_copula_unit_precision.cpp
  distrib/test_lambda_rows_copula.cpp
  distrib/test_lambda_rows_scaled.cpp
  distrib/test_student_copula_law.cpp
  distrib/test_distrib_with_params.cpp
  distrib/test_mvpowerexp.cpp
  distrib/test_mvpowerexp_marginal.cpp
  distrib/test_mvpowerexp_s0.cpp
  distrib/test_mvpowerexp_s1.cpp
  distrib/test_mvpowerexp_s2.cpp
  distrib/test_mvpowerexp_s3.cpp
  distrib/test_mvpowerexp_s4.cpp
  distrib/test_mvpowerexp_s5.cpp
  distrib/test_shape_starts.cpp
  distrib/test_simplex.cpp
  math/test_chain_pair.cpp
  pdmat/test_pilot.cpp
  pdmat/test_unstructured.cpp
  pdmat/test_unit_diagonal_scaled.cpp
  pdmat/test_toeplitz.cpp
  pdmat/test_factor_analytic.cpp
  pdmat/test_factor_analytic_vanishing.cpp
  pdmat/test_reduced_rank.cpp
  pdmat/test_weighted_sum.cpp
  pdmat/test_unit_diagonal_inverse.cpp
  pdmat/test_unit_diagonal_inverse_graph.cpp
  pdmat/test_unit_diagonal_inverse_unstructured.cpp
  pdmat/test_unit_diagonal_inverse_scaled.cpp
  pdmat/test_unit_diagonal_inverse_scaled_graph.cpp
  pdmat/test_unit_diagonal_inverse_scaled_unstructured.cpp
  pdmat/test_graph.cpp
  pdmat/test_matrix_log_corr.cpp
  pdmat/test_log_cholesky_map.cpp
  pdmat/test_params_from_matrix.cpp
  pdmat/test_start_scales.cpp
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
  optimizers/test_newton_own_units.cpp
  optimizers/test_newton_component_step.cpp
  optimizers/test_newton_modified_step.cpp
  optimizers/test_conjugate_gradient.cpp
  optimizers/test_multistart.cpp
  optimizers/test_fit_distrib.cpp
  optimizers/test_fit_distrib_laws.cpp
  optimizers/test_fit_distrib_diagnostics.cpp
  optimizers/test_all_headers.cpp
  optimizers/test_second_order.cpp
  optimizers/test_block_coordinate.cpp
  optimizers/test_proximal.cpp
  optimizers/test_proximal_units.cpp
  optimizers/test_proximal_early_stop.cpp
  optimizers/test_derivative_free.cpp
  optimizers/test_bundle.cpp
  optimizers/test_primal_dual.cpp
  optimizers/test_linear_map_fits.cpp
  optimizers/test_nonconvex_fits.cpp
  optimizers/test_first_order.cpp
  optimizers/test_stop_request.cpp
  optimizers/test_run_optimizer.cpp
  engine/test_row_kernels.cpp
  engine/test_information_of_rows.cpp
  engine/test_row_space.cpp
  engine/test_discrete.cpp
  engine/test_penalty_design.cpp
  engine/test_penalty_design_criterion.cpp
  engine/test_penalty_design_erased.cpp
  engine/test_penalty_design_exact.cpp
  engine/test_penalty_design_score.cpp
  engine/test_normal_score_cache.cpp
  engine/test_normal_score_criterion_gaussian.cpp
  engine/test_normal_score_criterion_gamma.cpp
  engine/test_normal_score_criterion_student.cpp
  engine/test_quadrature_poisson.cpp
  engine/test_quadrature_general.cpp engine/test_quadrature_lower_mode.cpp engine/test_quadrature_far_points.cpp
  engine/test_coded_normal_score_criterion.cpp
  engine/test_student_score_criterion.cpp
  engine/test_student_score_limit.cpp
  engine/test_mixture_poisson.cpp
  engine/test_mixture_gaussian.cpp
  engine/test_mixture_criterion.cpp
  engine/test_engine_inst_gaussian_mixture.cpp
  engine/test_engine_inst_gaussian_mixture_outer45.cpp
  engine/test_regime_step.cpp
  engine/test_regime_inner.cpp
  engine/test_regime_outer.cpp
  engine/test_regime_criterion.cpp
  engine/test_regime_k_step.cpp
  engine/test_regime_k_inner.cpp
  engine/test_regime_predictor_count.cpp
  engine/test_regime_k_launch.cpp
  engine/test_regime_k_outer.cpp
  engine/test_regime_k_criterion.cpp
  engine/test_regime_k_directions.cpp
  engine/test_regime_stationary_map.cpp
  engine/test_regime_stationary_law.cpp
  engine/test_regime_stationary_outer.cpp
  engine/test_regime_no_response.cpp
  engine/test_recursion_no_response.cpp
  engine/test_regime_k_free_coefficients.cpp
  engine/test_regime_extreme_two.cpp
  engine/test_regime_extreme_three.cpp
  engine/test_regime_extreme_scalar.cpp
  engine/test_hidden_chain_list.cpp
  engine/test_hidden_chain_list_outer.cpp
  engine/test_latent_class_inner.cpp
  engine/test_latent_class_unit.cpp
  engine/test_latent_class_binomial.cpp
  engine/test_latent_class_outer.cpp
  engine/test_latent_class_criterion.cpp
  engine/test_latent_class_free_coefficients.cpp
  engine/test_latent_class_complete.cpp
  engine/test_latent_class_no_effects.cpp
  engine/test_latent_class_wide_inner.cpp
  engine/test_latent_class_wide_outer.cpp
  engine/test_latent_class_limits.cpp
  engine/test_latent_class_slots.cpp
  engine/test_unit_record.cpp
  engine/test_unit_law_continuous.cpp
  engine/test_unit_law_heavy_tails.cpp
  engine/test_unit_law_no_cdf.cpp
  engine/test_unit_law_counts.cpp
  engine/test_unit_law_binomials.cpp
  engine/test_unit_law_atoms.cpp
  engine/test_unit_law_mixture.cpp
  engine/test_unit_law_vector.cpp
  engine/test_unit_law_copula.cpp
  engine/test_unit_law_refusals.cpp
  engine/test_unit_law_derivatives_continuous.cpp
  engine/test_unit_law_derivatives_quadrature.cpp
  engine/test_unit_law_derivatives_counts.cpp
  engine/test_unit_law_derivatives_vector.cpp
  engine/test_censored_weibull_fit.cpp
  engine/test_censored_weibull_criterion.cpp
  engine/test_censored_gauss_fit.cpp
  engine/test_censored_powerexp_fit.cpp
  engine/test_censored_gauss_criterion.cpp
  engine/test_censored_poisson_fit.cpp
  engine/test_censored_poisson_criterion.cpp
  engine/test_vector_inst_mvgaussian1.cpp
  engine/test_vector_inst_mvgaussian2.cpp
  engine/test_vector_inst_mvstudent_t1.cpp
  engine/test_vector_inst_multinomial.cpp
  engine/test_vector_fit_iris.cpp
  engine/test_vector_fit_missing.cpp
  engine/test_vector_fit_censored.cpp
  engine/test_vector_criterion_censored.cpp
  engine/test_vector_kinked_censored.cpp
  engine/test_vector_fit_student_t.cpp
  engine/test_vector_fit_simplex.cpp
  engine/test_vector_criterion_scalar.cpp
  engine/test_vector_criterion_reml.cpp
  engine/test_vector_criterion_gaussian.cpp
  engine/test_vector_criterion_student_t.cpp
  engine/test_vector_criterion_powerexp.cpp
  engine/test_vector_powerexp_refusals.cpp
  engine/test_vector_criterion_multinomial.cpp
  engine/test_vector_multinomial_trials.cpp
  engine/test_scaled_unit_criterion.cpp
  engine/test_scaled_unit_criterion_blocks.cpp
  engine/test_vector_table_reuse.cpp
  engine/test_vector_cumulants.cpp
  engine/test_vector_kinked_scalar.cpp
  engine/test_vector_kinked_gaussian.cpp
  engine/test_vector_kinked_other.cpp
  engine/test_ordinal_inst.cpp
  engine/test_ordinal_inner.cpp
  engine/test_ordinal_criterion.cpp
  engine/test_ordinal_start.cpp
  engine/test_ordinal_kinked.cpp
  engine/test_copula_inst.cpp
  engine/test_copula_inst_gradient.cpp
  engine/test_copula_inst_observed.cpp
  engine/test_copula_inst_outer3.cpp
  engine/test_copula_inst_outer4.cpp
  engine/test_copula_inst_gaussian.cpp
  engine/test_copula_gaussian.cpp
  engine/test_copula_criterion.cpp
  engine/test_copula_fit.cpp
  engine/test_vector_no_expected.cpp
  engine/test_copula_start.cpp
  engine/test_student_copula_inst.cpp
  engine/test_student_copula_inst_outer3.cpp
  engine/test_student_copula_inst_outer4.cpp
  engine/test_student_copula_fit.cpp
  engine/test_copula_missing.cpp
  engine/test_copula_censored.cpp
  engine/test_copula_censored_criterion.cpp
  engine/test_censored_inst_copula_value.cpp
  engine/test_censored_inst_copula_gradient.cpp
  engine/test_censored_inst_copula_observed.cpp
  engine/test_censored_inst_copula_outer3.cpp
  engine/test_censored_inst_copula_outer4.cpp
  engine/test_censored_inst_mvg1_value.cpp
  engine/test_censored_inst_mvg1_gradient.cpp
  engine/test_censored_inst_mvg1_observed.cpp
  engine/test_censored_inst_mvg1_outer3.cpp
  engine/test_censored_inst_mvg1_outer4.cpp
  engine/test_censored_inst_mvg1_cumulants4.cpp
  engine/test_censored_inst_mvg1_cumulants5.cpp
  engine/test_censored_inst_mvg2_value.cpp
  engine/test_censored_inst_mvg2_gradient.cpp
  engine/test_censored_inst_mvg2_observed.cpp
  engine/test_censored_inst_mvg2_outer3.cpp
  engine/test_censored_inst_mvg2_outer4.cpp
  engine/test_censored_inst_mvg2_cumulants4.cpp
  engine/test_censored_inst_mvg2_cumulants5.cpp
  engine/test_copula_binary.cpp
  engine/test_copula_count.cpp
  engine/test_copula_inst_binary_value.cpp
  engine/test_copula_inst_binary_gradient.cpp
  engine/test_copula_inst_binary_observed.cpp
  engine/test_copula_inst_count_value.cpp
  engine/test_copula_inst_count_gradient.cpp
  engine/test_copula_inst_count_observed.cpp
  engine/test_vector_start.cpp
  engine/test_vector_start_scales.cpp
  engine/test_vector_start_scales_corr.cpp
  engine/test_vector_start_scales_factor.cpp
  engine/test_vector_modified_step.cpp
  engine/test_vector_smooth.cpp
  engine/test_engine_inst_censored_weibull.cpp
  engine/test_engine_inst_censored_weibull_outer4.cpp
  engine/test_engine_inst_censored_weibull_outer5.cpp
  engine/test_engine_inst_censored_gauss.cpp
  engine/test_engine_inst_censored_gauss_outer4.cpp
  engine/test_engine_inst_censored_gauss_outer5.cpp
  engine/test_engine_inst_censored_poisson.cpp
  engine/test_engine_inst_censored_poisson_outer4.cpp
  engine/test_engine_inst_censored_poisson_outer5.cpp
  engine/test_engine_inst_gaussian1.cpp
  engine/test_engine_inst_gaussian1_outer45.cpp
  engine/test_engine_inst_gaussian1_smooth.cpp
  engine/test_engine_inst_gaussian1_smooth_outer45.cpp
  engine/test_engine_inst_gamma1.cpp
  engine/test_engine_inst_gamma1_outer45.cpp
  engine/test_engine_inst_gamma1_smooth.cpp
  engine/test_engine_inst_gamma1_smooth_outer45.cpp
  engine/test_engine_inst_student_t1.cpp
  engine/test_engine_inst_student_t1_outer45.cpp
  engine/test_engine_inst_student_t1_smooth.cpp
  engine/test_engine_inst_student_t1_smooth_outer45.cpp
  engine/test_engine_inst_poisson.cpp
  engine/test_engine_inst_poisson_outer45.cpp
  engine/test_engine_inst_poisson_smooth.cpp
  engine/test_engine_inst_poisson_smooth_outer45.cpp
  engine/test_engine_inst_bernoulli.cpp
  engine/test_engine_inst_bernoulli_outer45.cpp
  engine/test_engine_inst_negbin2.cpp
  engine/test_engine_inst_negbin2_outer45.cpp
  engine/test_engine_inst_binomial.cpp
  engine/test_engine_inst_binomial_outer45.cpp
  engine/test_engine_inst_betabinom.cpp
  engine/test_engine_inst_betabinom_outer45.cpp
  engine/test_engine_inst_ztnb.cpp
  engine/test_engine_inst_ztnb_outer4.cpp
  engine/test_engine_inst_ztnb_outer4e.cpp
  engine/test_engine_inst_trunc_gauss.cpp
  engine/test_engine_inst_trunc_gauss_outer45.cpp
  engine/test_engine_inst_trunc_binom.cpp
  engine/test_engine_inst_trunc_binom_outer45.cpp
  engine/test_engine_inst_log_gamma.cpp
  engine/test_engine_inst_log_gamma_outer45.cpp
  engine/test_engine_inst_held_mean_gamma.cpp
  engine/test_engine_inst_held_mean_gamma_outer45.cpp
  engine/test_engine_inst_zero_gamma.cpp
  engine/test_engine_inst_zero_gamma_outer45.cpp
  engine/test_engine_inst_ls4.cpp
  engine/test_engine_inst_ls4_outer45.cpp
  engine/test_engine_inst_ls5.cpp
  engine/test_engine_inst_ls5_outer45.cpp
  engine/test_engine_inst_ls5_smooth.cpp
  engine/test_engine_inst_ls5_smooth_outer4.cpp
  engine/test_engine_inst_ls5_smooth_outer5.cpp
  engine/test_engine_inst_ls6.cpp
  engine/test_engine_inst_ls6_outer45.cpp
  engine/test_engine_inst_ls6_smooth.cpp
  engine/test_engine_inst_ls6_smooth_outer4.cpp
  engine/test_engine_inst_ls6_smooth_outer5.cpp
  engine/test_engine_inst_ls7.cpp
  engine/test_engine_inst_ls7_outer45.cpp
  engine/test_engine_inst_ls8.cpp
  engine/test_engine_inst_ls8_outer45.cpp
  engine/test_engine_inst_ls12.cpp
  engine/test_engine_inst_ls12_outer45.cpp
  engine/test_unit_accumulators.cpp
  engine/test_stack_frame_read.cpp
  engine/test_inner_fit.cpp
  engine/test_inner_fit_indefinite.cpp
  engine/test_shared_block.cpp
  engine/test_coupled_pairs.cpp
  engine/test_vector_rows.cpp
  engine/test_vector_outer.cpp
  engine/test_marginal_criterion.cpp
  engine/test_exponential_end.cpp
  engine/test_first_inner_search.cpp
  engine/test_kinked_criterion.cpp
  engine/test_kinked_ep.cpp
  engine/test_kinked_singular.cpp
  engine/test_kinked_collinear.cpp
  engine/test_kinked_unresolved_mode.cpp
  engine/test_prox_of_coordinate.cpp
  engine/test_penalty_split_criterion.cpp
  engine/test_recursion_step.cpp
  engine/test_recursion_crossed.cpp
  engine/test_recursion_score.cpp
  engine/test_recursion_score_t.cpp
  engine/test_recursion_score_gamma.cpp
  engine/test_recursion_score_poisson.cpp
  engine/test_recursion_score_generic.cpp
  engine/test_recursion_inst_student_inner.cpp
  engine/test_recursion_inst_student_outer.cpp
  engine/test_recursion_inst_skewnormal_inner.cpp
  engine/test_recursion_inst_skewnormal_inner_s1.cpp
  engine/test_recursion_inst_skewnormal_inner_s2.cpp
  engine/test_recursion_inst_skewnormal_inner_s3.cpp
  engine/test_recursion_inst_skewnormal_inner_s4.cpp
  engine/test_recursion_inst_skewnormal_inner_v1.cpp
  engine/test_recursion_inst_skewnormal_inner_v2.cpp
  engine/test_recursion_inst_skewnormal_inner_v3.cpp
  engine/test_recursion_inst_skewnormal_inner_v4.cpp
  engine/test_recursion_inst_gamma_inner.cpp
  engine/test_recursion_inst_gamma_outer.cpp
  engine/test_recursion_inst_poisson_inner.cpp
  engine/test_recursion_inst_poisson_outer.cpp
  engine/test_recursion_inst_negbin2_inner.cpp
  engine/test_recursion_inst_student_t1_inner.cpp
  engine/test_recursion_inst_student_t1_outer.cpp
  engine/test_recursion_inst_student_inner_s34.cpp
  engine/test_recursion_inst_student_inner_v12.cpp
  engine/test_recursion_inst_student_inner_v34.cpp
  engine/test_recursion_inst_gamma_inner_s34.cpp
  engine/test_recursion_inst_gamma_inner_v12.cpp
  engine/test_recursion_inst_gamma_inner_v34.cpp
  engine/test_recursion_inst_poisson_inner_s.cpp
  engine/test_recursion_inst_poisson_inner_v12.cpp
  engine/test_recursion_inst_poisson_inner_v34.cpp
  engine/test_recursion_inst_negbin2_inner_s34.cpp
  engine/test_recursion_inst_negbin2_inner_v12.cpp
  engine/test_recursion_inst_negbin2_inner_v34.cpp
  engine/test_recursion_inst_student_t1_inner_s34.cpp
  engine/test_recursion_inst_student_t1_inner_v12.cpp
  engine/test_recursion_inst_student_t1_inner_v34.cpp
  engine/test_recursion_inst_student_t1_inner_v56.cpp
  engine/test_recursion_inst_student_outer_s34.cpp
  engine/test_recursion_inst_student_outer_v1.cpp
  engine/test_recursion_inst_student_outer_v2.cpp
  engine/test_recursion_inst_student_outer_v3.cpp
  engine/test_recursion_inst_student_outer_v4.cpp
  engine/test_recursion_inst_gamma_outer_s34.cpp
  engine/test_recursion_inst_gamma_outer_v1.cpp
  engine/test_recursion_inst_gamma_outer_v2.cpp
  engine/test_recursion_inst_gamma_outer_v3.cpp
  engine/test_recursion_inst_gamma_outer_v4.cpp
  engine/test_recursion_inst_poisson_outer_s.cpp
  engine/test_recursion_inst_poisson_outer_v1.cpp
  engine/test_recursion_inst_poisson_outer_v2.cpp
  engine/test_recursion_inst_poisson_outer_v3.cpp
  engine/test_recursion_inst_poisson_outer_v4.cpp
  engine/test_recursion_inst_student_t1_outer_s34.cpp
  engine/test_recursion_inst_student_t1_outer_v1.cpp
  engine/test_recursion_inst_student_t1_outer_v2.cpp
  engine/test_recursion_inst_student_t1_outer_v3.cpp
  engine/test_recursion_inst_student_t1_outer_v4.cpp
  engine/test_recursion_inst_student_t1_outer_v5.cpp
  engine/test_recursion_inst_student_t1_outer_v6.cpp
  engine/test_recursion_inst_list_student_inner.cpp
  engine/test_recursion_inst_list_student_outer4.cpp
  engine/test_recursion_inst_list_student_outer5.cpp
  engine/test_recursion_inst_list_student_t1_inner.cpp
  engine/test_recursion_inst_list_student_t1_outer4.cpp
  engine/test_recursion_inst_list_student_t1_outer5.cpp
  engine/test_recursion_inst_regime2_inner.cpp
  engine/test_recursion_inst_regime2_inner_s.cpp
  engine/test_recursion_inst_regime2_inner_v234.cpp
  engine/test_recursion_inst_regime2_inner_v5.cpp
  engine/test_recursion_inst_regime2_list_inner.cpp
  engine/test_recursion_inst_regime2_list_outer4.cpp
  engine/test_recursion_inst_regime2_list_outer5.cpp
  engine/test_recursion_inst_regime2_outer.cpp
  engine/test_recursion_inst_regime2_outer_s.cpp
  engine/test_recursion_inst_regime2_outer_v2.cpp
  engine/test_recursion_inst_regime2_outer_v3.cpp
  engine/test_recursion_inst_regime2_outer_v4.cpp
  engine/test_recursion_inst_regime2_outer_v5.cpp
  engine/test_recursion_inst_regimek3_inner.cpp
  engine/test_recursion_inst_regimek3_inner_v45.cpp
  engine/test_recursion_inst_regimek3_inner_v67.cpp
  engine/test_recursion_inst_regimek3_inner_v8.cpp
  engine/test_recursion_inst_regimek3_list_inner.cpp
  engine/test_recursion_inst_regimek3_list_outer4.cpp
  engine/test_recursion_inst_regimek3_list_outer5.cpp
  engine/test_recursion_inst_regimek3_outer_v3.cpp
  engine/test_recursion_inst_regimek3_outer_v4.cpp
  engine/test_recursion_inst_regimek3_outer_v5.cpp
  engine/test_recursion_inst_regimek3_outer_v6.cpp
  engine/test_recursion_inst_regimek3_outer_v7.cpp
  engine/test_recursion_inst_regimek3_outer_v8.cpp
  engine/test_recursion_inst_regimek4_inner.cpp
  engine/test_recursion_inst_regimek4_inner_v56.cpp
  engine/test_recursion_inst_regimek4_inner_v78.cpp
  engine/test_recursion_inst_regimek4_list_inner.cpp
  engine/test_recursion_inst_regimek4_list_outer4.cpp
  engine/test_recursion_inst_regimek4_list_outer5.cpp
  engine/test_recursion_inst_regimek4_outer_v4.cpp
  engine/test_recursion_inst_regimek4_outer_v5.cpp
  engine/test_recursion_inst_regimek4_outer_v6.cpp
  engine/test_recursion_inst_regimek4_outer_v7.cpp
  engine/test_recursion_inst_regimek4_outer_v8.cpp
  engine/test_latent_class_inst_p2.cpp
  engine/test_latent_class_inst_p3.cpp
  engine/test_latent_class_inst_g2.cpp
  engine/test_latent_class_inst_g3.cpp
  engine/test_latent_class_inst_k5.cpp
  engine/test_latent_class_inst_outer_p2.cpp
  engine/test_latent_class_inst_outer_p3.cpp
  engine/test_latent_class_inst_outer_g2.cpp
  engine/test_latent_class_inst_outer_g3.cpp
  engine/test_latent_class_inst_outer_k5.cpp
  engine/test_latent_class_inst_list_outer5_p2.cpp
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
  engine/test_recursion_start_terms.cpp
  engine/test_recursion_start_terms_vector.cpp
  engine/test_recursion_gaspq.cpp
  engine/test_recursion_joint.cpp
  engine/test_recursion_joint_fit.cpp
  engine/test_recursion_joint_outer.cpp
  engine/test_recursion_joint_outer_criterion.cpp
  engine/test_recursion_joint_criterion_ref.cpp
  engine/test_recursion_joint_outer_dax.cpp
  engine/test_recursion_joint_score.cpp
  engine/test_recursion_gaspq_outer.cpp
  engine/test_coordinate_chart.cpp
  engine/test_recursion_gaspq_chart.cpp
  engine/test_recursion_coef_gaspq.cpp
  engine/test_recursion_coef_joint.cpp
  engine/test_recursion_coef_regime.cpp
  engine/test_recursion_coef_refusals.cpp
  engine/test_recursion_step_start_value.cpp
  engine/test_recursion_value_gaspq.cpp
  engine/test_recursion_value_joint.cpp
  engine/test_recursion_value_outer_gaspq.cpp
  engine/test_recursion_value_outer_joint.cpp
  engine/test_recursion_value_criterion.cpp
  engine/test_recursion_predictor_count.cpp
  engine/test_recursion_coef_outer_gaspq.cpp
  engine/test_recursion_coef_outer_joint.cpp
  engine/test_recursion_coef_outer_regime.cpp
  engine/test_recursion_coef_criterion.cpp
  engine/test_recursion_criterion.cpp
  engine/test_recursion_starts.cpp
  engine/test_recursion_reference.cpp
  engine/test_recursion_differences.cpp
  engine/test_recursion_model.cpp
  engine/test_node_layer.cpp
  engine/test_smooth_runtime.cpp
  engine/test_box_cox_node.cpp
  engine/test_box_cox_response.cpp
  engine/test_yeo_johnson_node.cpp
  engine/test_yeo_johnson_response.cpp
  engine/test_node_types.cpp
  engine/test_smooth_of_value.cpp
  engine/test_multi_smooth_outer.cpp
  engine/test_multi_smooth_criterion.cpp
  engine/test_break_point_histories.cpp
  engine/test_break_point_histories_gradient.cpp
  engine/test_break_point_weighted_points.cpp
  engine/test_break_point_subjects.cpp
  engine/test_break_point_fit.cpp
  engine/test_break_point_fit_control.cpp
  engine/test_break_point_information_points.cpp
  engine/test_break_point_interval.cpp
  engine/test_break_point_restricted.cpp
  engine/test_break_point_restricted_cases.cpp
  engine/test_break_point_restricted_points.cpp
  engine/test_break_point_standard_errors.cpp
  engine/test_break_point_positions.cpp
  engine/test_break_point_positions_cells.cpp
  engine/test_break_point_positions_second.cpp
  engine/test_break_point_positions_singular.cpp
  engine/test_break_point_positions_third.cpp
  engine/test_break_point_positions_fourth.cpp
  engine/test_break_point_panels.cpp
  engine/test_break_point_panels_fit.cpp
  engine/test_break_point_panels_orders.cpp
  engine/test_break_point_second_derivatives.cpp
  engine/test_break_point_second_derivatives_points.cpp
  engine/test_break_point_points_second.cpp
  engine/test_break_point_third_derivatives_points.cpp
  engine/test_break_point_interval_statistics.cpp
  engine/test_break_point_moments.cpp
  engine/test_break_point_effect_mean_derivatives.cpp
  engine/test_break_point_scan.cpp
  engine/test_break_point_scan_law.cpp
  engine/test_break_point_scan_copula.cpp
  engine/test_common_break_points.cpp
  engine/test_common_break_points_marginal.cpp
  engine/test_common_break_points_rules.cpp
  engine/test_common_break_points_law_table.cpp
  engine/test_counted_coordinate.cpp
  engine/test_common_break_points_counted.cpp
  engine/test_common_break_points_lowest.cpp
  engine/test_common_break_point_one_more.cpp
  engine/test_common_break_point_interval.cpp
  engine/test_common_break_point_interval_coverage.cpp
  engine/test_interval_request.cpp
  engine/test_fit_accessors.cpp
  engine/test_fit_accessors_kinked.cpp
  engine/test_radial_curvature.cpp
  engine/test_fit_report.cpp
  engine/test_free_directions.cpp
  engine/test_fit_counters.cpp
  engine/test_recursion_fit_report.cpp
  engine/test_stop_request_fit.cpp
  engine/test_predicted_start.cpp
  engine/test_hyperparameter_step.cpp
  engine/test_host_refusals.cpp
  engine/test_recursion_stop_request.cpp
  engine/test_criterion_empty_outer.cpp
  engine/test_curvature_derivative.cpp
  engine/test_held_pattern.cpp
  engine/test_held_criterion.cpp
  engine/test_outer_left_out.cpp
  engine/test_curvature_derivative_kinked.cpp
  engine/test_curvature_derivative_latent.cpp
  engine/test_curvature_derivative_vector.cpp
  engine/test_recursion_curvature_derivative.cpp
  engine/test_law_table_away.cpp
  engine/test_order5.cpp
  engine/test_outer_order5.cpp
  engine/test_law_table_smooth.cpp
  engine/test_law_table_response.cpp
  engine/test_law_table_censored.cpp
  engine/test_law_table_vector.cpp
  engine/test_law_table_kinked.cpp
  engine/test_law_table_latent.cpp
  engine/test_law_table_gas.cpp
  engine/test_law_table_regime.cpp
  engine/test_mvstudent_effects.cpp
  engine/test_unit_values_plain.cpp
  engine/test_unit_scores_plain.cpp
  engine/test_unit_values_nodes.cpp
  engine/test_unit_scores_nodes.cpp
  engine/test_unit_scores_response.cpp
  engine/test_unit_values_vector.cpp
  engine/test_unit_scores_vector.cpp
  engine/test_vector_wide.cpp
  engine/test_vector_wide_criterion.cpp
  engine/test_unit_values_latent.cpp
  engine/test_unit_scores_latent.cpp
  engine/test_unit_components.cpp
  engine/test_unit_values_recursion.cpp
  engine/test_unit_scores_gas.cpp
  engine/test_unit_scores_joint.cpp
  engine/test_unit_values_regime.cpp
  engine/test_unit_scores_regime.cpp
  engine/test_unit_states_two.cpp
  engine/test_unit_states_three.cpp
  engine/test_simulated_series.cpp
  engine/test_simulated_series_scores.cpp
  engine/test_simulated_chain.cpp
  engine/test_law_capabilities_values.cpp
  engine/test_law_capabilities_recursion.cpp
  engine/test_law_capabilities_smooth.cpp engine/test_positive_effects.cpp
  sparse/test_selected_inverse.cpp
  sparse/test_supernodal_ldlt.cpp
  sparse/test_pivot_ratio.cpp
  formula/test_primitives.cpp
)
if(TARGET laplace_formula)
  list(APPEND LAPLACE_TEST_SOURCES formula/test_program.cpp formula/test_compile_formula.cpp
  formula/test_substitute.cpp
    engine/test_formula_node.cpp engine/test_formula_node_outer.cpp engine/test_formula_node_criterion.cpp
    engine/test_latent_class_formula.cpp
    engine/test_nonlinear_models.cpp engine/test_nonlinear_models_node.cpp
    engine/test_nonlinear_start.cpp engine/test_nonlinear_start_effects.cpp engine/test_nonlinear_start_fit_gaussian.cpp engine/test_nonlinear_start_fit_other.cpp
    engine/test_copula_nodes.cpp engine/test_law_table_plain.cpp engine/test_law_table_formula.cpp engine/test_unit_values_formula.cpp engine/test_unit_scores_formula.cpp engine/test_unit_scores_vector_nodes.cpp engine/test_unit_scores_recursion_wide.cpp engine/test_unit_value_derivatives.cpp
    engine/test_formula_nested.cpp engine/test_formula_smooth.cpp engine/test_formula_program_rule.cpp
    engine/test_recursion_formula_node.cpp
    engine/test_recursion_state_formula.cpp engine/test_recursion_state_formula_outer.cpp
    engine/test_recursion_state_formula_criterion.cpp
    engine/test_recursion_wide.cpp engine/test_recursion_wide_outer.cpp engine/test_recursion_wide_regime.cpp
    engine/test_vector_formula.cpp engine/test_vector_formula_nested.cpp engine/test_vector_formula_smooth.cpp
    engine/test_vector_scalar_nodes.cpp engine/test_vector_criterion_nodes.cpp
    engine/test_vector_kinked_refusals.cpp)
endif()
laplace_kokkos_sources(main.cpp ${LAPLACE_TEST_SOURCES})
set(LAPLACE_RECURSION_REGEX "^engine/(test_recursion|test_regime|test_hidden_chain|test_coordinate_chart|test_law_table_gas|test_law_table_regime|test_law_capabilities_recursion|test_law_capabilities_smooth|test_unit_values_recursion|test_unit_values_regime|test_unit_states|test_unit_scores_gas|test_unit_scores_joint|test_unit_scores_regime|test_unit_scores_recursion|test_simulated_series|test_simulated_chain)")
set(laplace_tests_engine_sources ${LAPLACE_TEST_SOURCES})
list(FILTER laplace_tests_engine_sources INCLUDE REGEX "^engine/")
set(laplace_tests_recursion_sources ${laplace_tests_engine_sources})
list(FILTER laplace_tests_recursion_sources INCLUDE REGEX "${LAPLACE_RECURSION_REGEX}")
list(FILTER laplace_tests_engine_sources EXCLUDE REGEX "${LAPLACE_RECURSION_REGEX}")
# the row kernels the recursion tests read from the engine's instance units (engine_instances.hpp),
# compiled again for this executable
list(APPEND laplace_tests_recursion_sources engine/test_engine_inst_gaussian1.cpp
  engine/test_engine_inst_gaussian1_outer45.cpp engine/test_engine_inst_gamma1.cpp
  engine/test_engine_inst_gamma1_outer45.cpp engine/test_engine_inst_poisson.cpp
  engine/test_engine_inst_poisson_outer45.cpp engine/test_engine_inst_student_t1.cpp
  engine/test_engine_inst_student_t1_outer45.cpp engine/test_engine_inst_negbin2.cpp)
# the passes that a unit of LAPLACE_LAW_UNITS compiles come from it: poisson, and its two-state chain up to 4 linear predictors
if("poisson-recursion" IN_LIST LAPLACE_LAW_UNIT_NAMES)
  list(FILTER laplace_tests_recursion_sources EXCLUDE REGEX "inst_poisson_(inner|outer)_[sv]")
  list(APPEND laplace_tests_recursion_sources $<FILTER:$<TARGET_OBJECTS:laplace_compiled_laws>,INCLUDE,/poisson-recursion-pass>)
endif()
if("poisson-regime2" IN_LIST LAPLACE_LAW_UNIT_NAMES)
  list(FILTER laplace_tests_recursion_sources EXCLUDE REGEX "inst_regime2_(inner|outer)_(s|v2|v3|v4)")
  list(APPEND laplace_tests_recursion_sources $<FILTER:$<TARGET_OBJECTS:laplace_compiled_laws>,INCLUDE,/poisson-regime2-pass>)
endif()
set(laplace_tests_sources ${LAPLACE_TEST_SOURCES})
list(FILTER laplace_tests_sources EXCLUDE REGEX "^engine/")
set(laplace_kernel_tests laplace_tests laplace_tests_engine laplace_tests_recursion)
# In a CUDA build the files of distrib/ from test_mv on, in alphabetical order, are a program of their own: with them
# laplace_tests has an image of about 2 GB. LAPLACE_SPLIT_TESTS=ON does the same with gcc, to check that both link.
option(LAPLACE_SPLIT_TESTS "Build the second half of the tests of distrib as laplace_tests_distrib" ${Kokkos_ENABLE_CUDA})
if(LAPLACE_SPLIT_TESTS)
  foreach(f IN LISTS laplace_tests_sources)
    if(f MATCHES "^distrib/" AND NOT f STRLESS "distrib/test_mv")
      list(APPEND laplace_tests_distrib_sources ${f})
    endif()
  endforeach()
  list(REMOVE_ITEM laplace_tests_sources ${laplace_tests_distrib_sources})
  list(APPEND laplace_kernel_tests laplace_tests_distrib)
endif()
# The per-thread stack the CUDA build asks the driver for before the first kernel
# (tests/main.cpp says why; -DLAPLACE_TEST_CUDA_STACK=n to measure another value)
if(NOT DEFINED LAPLACE_TEST_CUDA_STACK)
  set(LAPLACE_TEST_CUDA_STACK 8192)
endif()
foreach(t IN LISTS laplace_kernel_tests)
  add_executable(${t} main.cpp ${${t}_sources})
  target_link_libraries(${t} PRIVATE Laplace::laplace Laplace::dense Laplace::sparse Laplace::optimizers laplace_doctest)
  # reference values (tests/data/reference) and the shared measurement helpers (benchmarks/)
  target_compile_definitions(${t} PRIVATE LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference"
    LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK})
  target_include_directories(${t} PRIVATE ${PROJECT_SOURCE_DIR}/benchmarks)
  add_test(NAME ${t} COMMAND ${t})
  if(Kokkos_ENABLE_CUDA)
    add_custom_command(TARGET ${t} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:${t}> -P ${CMAKE_CURRENT_SOURCE_DIR}/report_size.cmake VERBATIM)
  endif()
endforeach()
if(LAPLACE_SPLIT_TESTS)
  add_dependencies(laplace_tests laplace_tests_distrib)  # a script that builds laplace_tests builds both halves
endif()
# the rounding of the sums depends on the number of threads
foreach(threads IN ITEMS 4 8)
  add_test(NAME laplace_tests_engine_free_directions_${threads} COMMAND laplace_tests_engine --kokkos-num-threads=${threads} "-sf=*test_free_directions.cpp")
endforeach()

if(TARGET laplace_formula)
  foreach(t IN LISTS laplace_kernel_tests)
    target_link_libraries(${t} PRIVATE Laplace::formula)
    target_compile_definitions(${t} PRIVATE LAPLACE_TEST_HAS_FORMULA)
  endforeach()
endif()

# the criterion on the table of operations per law
target_link_libraries(laplace_tests_engine PRIVATE Laplace::engine)
target_link_libraries(laplace_tests_recursion PRIVATE Laplace::engine)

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

# laplace_tests_model: the interface by names (laplace::model). Its sources launch no kernel; Kokkos is linked for the
# main.cpp that the test executables share and for the units that read the headers of the laws and of the bijectors.
laplace_kokkos_sources(model/test_plan_law.cpp model/test_law_unit_source.cpp model/test_units_to_compile.cpp model/test_plan_tables.cpp
  model/test_plan_optimizers.cpp
  model/test_flat_block.cpp model/test_matrix_names.cpp
  model/test_shared_parts.cpp model/test_shares_reference.cpp model/test_shares_common_value.cpp
  model/test_ordinal_description.cpp model/test_ordinal_lowering.cpp
  model/test_coefficient_names.cpp model/test_catalogue_types.cpp model/test_catalogue_links.cpp
  model/test_catalogue_vector_types.cpp model/test_validate_limits.cpp
  model/test_lower_models.cpp model/test_lower_terms.cpp model/test_lower_smooths.cpp model/test_lower_shared_constant.cpp
  model/test_lower_smooth_options.cpp model/test_lower_smooth_ends.cpp model/test_lower_smooth_free_part.cpp
  model/test_lower_groupings.cpp model/test_lower_formulas.cpp model/test_lower_curves.cpp
  model/test_lower_value_smooths.cpp model/test_lower_recursion_models.cpp model/test_lower_recursion_terms.cpp model/test_recursion_start_equation.cpp
  model/test_lower_recursion_nodes.cpp model/test_lower_recursion_equations.cpp
  model/test_lower_response.cpp model/test_lower_response_models.cpp
  model/test_lower_copula.cpp model/test_lower_mixtures.cpp model/test_lower_hidden_states.cpp
  model/test_missing_in_series.cpp
  model/test_validate_identify.cpp model/test_plan_counts.cpp model/test_plan_lowered.cpp model/test_plan_latent.cpp
  model/test_plan_same_response.cpp model/test_yeo_johnson_response.cpp model/test_plan_same_terms.cpp model/test_plan_same_steps.cpp
  model/test_plan_recursion_equations.cpp
  model/test_plan_same_formulas.cpp model/test_plan_break_point.cpp model/test_plan_common_break_point.cpp model/test_shared_coefficients.cpp model/test_shared_smooth.cpp
  model/test_lower_break_point.cpp model/test_lower_common_break_point.cpp model/test_lower_break_point_columns.cpp
  model/test_lower_new_rows.cpp model/test_lower_new_rows_refused.cpp model/test_lower_new_rows_nodes.cpp
  model/test_lower_new_rows_latent.cpp
  model/test_penalties_effects.cpp model/test_penalties_terms.cpp model/test_penalties_levels.cpp
  model/test_penalties_refusals.cpp model/test_start_curves.cpp model/test_start_models.cpp model/test_start_copula.cpp
  model/test_penalties_equations.cpp model/test_penalties_equation_columns.cpp
  model/test_penalties_equation_levels.cpp model/test_penalties_equation_refusals.cpp
  model/test_block_mvgaussian.cpp model/test_block_mvgaussian2.cpp model/test_block_mvpowerexp.cpp
  model/test_block_mvpowerexp2.cpp model/test_block_mvstudent.cpp model/test_block_mvstudent2.cpp model/test_block_independent.cpp model/test_block_quadratic.cpp
  model/test_matrix_factor.cpp model/test_smooth_factors.cpp
  model/test_block_values.cpp model/test_block_coupled.cpp model/test_block_on_scores.cpp model/test_block_correlation_d1.cpp model/test_block_refusals.cpp
  model/test_gamma_effects_describe.cpp
  model/test_block_data_grid.cpp model/test_block_links.cpp model/test_copula_limit.cpp
  model/test_response_components.cpp)
add_executable(laplace_tests_model main.cpp
  model/test_data_table_columns.cpp model/test_data_table_matrices.cpp
  model/test_data_table_missing.cpp model/test_data_table_refusals.cpp
  model/test_description_models.cpp model/test_description_laws.cpp model/test_message_words.cpp
  model/test_error_data.cpp
  model/test_saved_members.cpp
  model/test_description_terms.cpp model/test_description_blocks.cpp
  model/test_description_reader.cpp model/test_description_reader_refusals.cpp model/test_coefficient_names.cpp
  model/test_catalogue_registry.cpp model/test_catalogue_forms_registry.cpp model/test_break_point_laws.cpp
  model/test_law_unit_source.cpp
  model/test_catalogue_types.cpp
  model/test_catalogue_links.cpp model/test_catalogue_described.cpp
  model/test_catalogue_vector.cpp model/test_catalogue_vector_types.cpp
  model/test_validate_models.cpp model/test_validate_law.cpp model/test_validate_terms.cpp
  model/test_validate_constants.cpp
  model/test_validate_smooth_options.cpp
  model/test_validate_definitions.cpp model/test_validate_data.cpp model/test_validate_limits.cpp
  model/test_validate_refusals.cpp model/test_lower_models.cpp model/test_lower_terms.cpp
  model/test_lower_shared_constant.cpp
  model/test_lower_smooths.cpp model/test_lower_smooth_options.cpp model/test_lower_smooth_ends.cpp model/test_lower_smooth_free_part.cpp
  model/test_lower_groupings.cpp
  model/test_lower_formulas.cpp model/test_lower_curves.cpp
  model/test_lower_value_smooths.cpp model/test_link_value.cpp
  model/test_lower_recursion_models.cpp model/test_lower_recursion_terms.cpp model/test_recursion_start_equation.cpp
  model/test_lower_recursion_nodes.cpp model/test_lower_recursion_equations.cpp
  model/test_lower_response.cpp model/test_lower_response_models.cpp
  model/test_lower_copula.cpp model/test_lower_mixtures.cpp model/test_lower_hidden_states.cpp
  model/test_missing_in_series.cpp
  model/test_validate_identify.cpp
  model/test_plan_models.cpp model/test_plan_law.cpp model/test_units_to_compile.cpp model/test_plan_counts.cpp
  model/test_plan_recursion.cpp model/test_plan_route.cpp model/test_plan_component_route.cpp model/test_plan_options.cpp
  model/test_plan_quadrature.cpp
  model/test_plan_lowered.cpp model/test_plan_latent.cpp model/test_plan_selection.cpp
  model/test_plan_same_response.cpp model/test_yeo_johnson_response.cpp model/test_plan_same_terms.cpp model/test_plan_same_steps.cpp
  model/test_plan_recursion_equations.cpp
  model/test_plan_same_formulas.cpp model/test_plan_break_point.cpp model/test_plan_common_break_point.cpp model/test_shared_coefficients.cpp model/test_shared_smooth.cpp
  model/test_lower_break_point.cpp model/test_lower_common_break_point.cpp model/test_lower_break_point_columns.cpp
  model/test_lower_new_rows.cpp model/test_lower_new_rows_refused.cpp model/test_lower_new_rows_nodes.cpp
  model/test_lower_new_rows_latent.cpp
  model/test_matrix_names.cpp model/test_shares_reference.cpp model/test_shared_parts.cpp model/test_flat_block.cpp model/test_plan_steps.cpp
  model/test_ordinal_description.cpp model/test_ordinal_lowering.cpp model/test_ordinal_refusals.cpp
  model/test_shares_common_value.cpp
  model/test_penalties_effects.cpp model/test_penalties_terms.cpp model/test_penalties_levels.cpp
  model/test_penalties_refusals.cpp model/test_start_curves.cpp model/test_start_models.cpp model/test_start_copula.cpp
  model/test_penalties_equations.cpp model/test_penalties_equation_columns.cpp
  model/test_penalties_equation_levels.cpp model/test_penalties_equation_refusals.cpp
  model/test_block_names.cpp model/test_block_refusals.cpp model/test_block_values.cpp model/test_block_coupled.cpp
  model/test_block_on_scores.cpp
  model/test_gamma_effects_describe.cpp
  model/test_block_correlation_d1.cpp model/test_block_data_grid.cpp model/test_block_links.cpp
  model/test_block_mvgaussian.cpp model/test_block_mvgaussian2.cpp model/test_block_mvpowerexp.cpp
  model/test_block_mvpowerexp2.cpp model/test_block_mvstudent.cpp model/test_block_mvstudent2.cpp model/test_block_independent.cpp model/test_block_quadratic.cpp
  model/test_matrix_factor.cpp model/test_smooth_factors.cpp
  model/test_copula_discrete_law.cpp model/test_copula_limit.cpp model/test_response_components.cpp)
target_link_libraries(laplace_tests_model PRIVATE Laplace::laplace Laplace::engine Laplace::block_laws Laplace::model Laplace::lowering
  Laplace::catalogue laplace_doctest)
target_compile_definitions(laplace_tests_model PRIVATE LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK}
  LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference"
  LAPLACE_TEST_MODEL_DIR="${PROJECT_SOURCE_DIR}/tests/data/model")
if(TARGET laplace_formula)
  target_compile_definitions(laplace_tests_model PRIVATE LAPLACE_TEST_HAS_FORMULA)
endif()
add_test(NAME laplace_tests_model COMMAND laplace_tests_model)
# the units whose source test_law_unit_source.cpp compares: none of these files is compiled
set(laplace_compared_units ${LAPLACE_LAW_UNITS_broad} bernoulli-inflated poisson-inflated6 gamma1-adjusted6 poisson-mixture6 poisson-latent6 poisson-regime4)
list(FILTER laplace_compared_units EXCLUDE REGEX "-breakpoint$")
foreach(law IN LISTS LAPLACE_LAWS_CONTINUOUS)
  if(NOT law STREQUAL "vonmises")
    list(APPEND laplace_compared_units ${law}-truncated ${law}-transformed)
  endif()
endforeach()
foreach(law IN LISTS LAPLACE_LAWS_WITH_STRUCTURE)
  foreach(kind IN ITEMS unstructured scaled scaledidentity diagonal factor scaledar1 scaledcompound scaledtoeplitz scaledgraph)
    list(APPEND laplace_compared_units ${law}-${kind})
  endforeach()
endforeach()
list(APPEND laplace_compared_units mvstudent2-scaledinversegraph mvpowerexp2-scaledinversegraph)
foreach(correlation IN ITEMS unstructured ar1 compound_symmetry toeplitz graph inversegraph)
  list(APPEND laplace_compared_units gaussian_copula-${correlation}-gaussian1-gamma1 student_copula-${correlation}-beta)
endforeach()
list(APPEND laplace_compared_units gaussian_copula-unstructured-gaussian1-poisson-bernoulli gaussian_copula-ar1-geometric-negbin1-negbin2-pig
  censored_gaussian_copula-unstructured-gamma1-weibull censored_gaussian_copula-ar1-gaussian1-poisson
  censored_gaussian_copula-inversegraph-gaussian1-bernoulli gaussian_copula-ar1-gamma1_adjusted-poisson_inflated2-student_t1_adjusted
  censored_gaussian_copula-unstructured-beta_adjusted6-gaussian1)
list(REMOVE_DUPLICATES laplace_compared_units)
foreach(unit IN LISTS laplace_compared_units)
  laplace_law_unit_source(${unit} written)
endforeach()
list(JOIN laplace_compared_units "\n" names)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/law_units/names.txt CONTENT "${names}\n" @ONLY)
target_link_libraries(laplace_tests_model PRIVATE Laplace::law_plugins)
target_compile_definitions(laplace_tests_model PRIVATE LAPLACE_TEST_LAW_UNITS="${CMAKE_CURRENT_BINARY_DIR}/law_units")

# laplace_tests_with_units(<list> "<units>" <file>...) adds test files to a list. Without one of the units in
# LAPLACE_LAW_UNITS it records them among the files left out, which the end of this file prints and counts.
function(laplace_tests_with_units list units)
  set(missing ${units})
  list(REMOVE_ITEM missing "" ${LAPLACE_LAW_UNIT_NAMES})
  if(NOT missing)
    set(${list} ${${list}} ${ARGN} PARENT_SCOPE)
    return()
  endif()
  list(JOIN missing ", " missing)
  foreach(file IN LISTS ARGN)
    set_property(DIRECTORY APPEND PROPERTY laplace_test_files_left_out "${file} needs ${missing}")
  endforeach()
endfunction()

# laplace_tests_laws: the compiled forms of the catalogue of laws, against the direct lists of the engine. An executable of
# its own, since it needs the units of LAPLACE_LAW_UNITS, which take minutes. A test is named with the units that it fits and
# is left out without them; the test of the lookup is always there.
set(laplace_tests_laws_sources model/test_catalogue_forms_lookup.cpp)
foreach(test "plain_continuous:gamma1-plain,student_t1-plain" "plain_counts:poisson-plain,negbin2-plain"
    "plain_shares:bernoulli-plain,binomial-plain" "gaussian1:gaussian1-plain"
    "gaussian1_smooth:gaussian1-smooth" "gaussian1_response:gaussian1-response"
    "atoms:poisson-inflated,gamma1-adjusted" "mixture:poisson-mixture2,poisson-latent2" "recursion:poisson-recursion"
    "regime:poisson-regime2" "regime_rows:poisson-regime2" "regime_outer:poisson-regime2" "vector:mvgaussian-scaled" "window_gaussian1:gaussian1-windowed"
    "window_gaussian1_open:gaussian1-windowed" "window_gaussian1_truncated:gaussian1-windowed"
    "window_poisson:poisson-windowed" "window_poisson_open:poisson-windowed" "window_poisson_truncated:poisson-windowed"
    "window_binomial_truncated:binomial-windowed"
    "held_gaussian1:gaussian1-plain,gaussian1-windowed" "held_gamma1:gamma1-adjusted")
  string(REGEX MATCH "^([^:]+):(.*)$" matched ${test})
  set(name ${CMAKE_MATCH_1})
  string(REPLACE "," ";" units ${CMAKE_MATCH_2})
  laplace_tests_with_units(laplace_tests_laws_sources "${units}" model/test_catalogue_forms_${name}.cpp)
endforeach()
if(LAPLACE_LAW_UNITS MATCHES "^(default|broad|tests)$")  # it compiles a copula of its own, which has no unit
  list(APPEND laplace_tests_laws_sources model/test_catalogue_forms_copula.cpp)
else()
  set_property(DIRECTORY APPEND PROPERTY laplace_test_files_left_out "model/test_catalogue_forms_copula.cpp needs a set: default, broad or tests")
endif()
laplace_kokkos_sources(${laplace_tests_laws_sources})
string(REPLACE ";" "," LAPLACE_TEST_LAW_UNITS "${LAPLACE_LAW_UNIT_NAMES}")
set_source_files_properties(model/test_catalogue_forms_lookup.cpp PROPERTIES COMPILE_DEFINITIONS
  "LAPLACE_TEST_LAW_UNITS=\"${LAPLACE_TEST_LAW_UNITS}\";$<$<STREQUAL:${LAPLACE_LAW_UNITS},default>:LAPLACE_TEST_DEFAULT_LAW_UNITS>;$<$<STREQUAL:${LAPLACE_LAW_UNITS},tests>:LAPLACE_TEST_LAW_UNITS_OF_TESTS>")
add_executable(laplace_tests_laws main.cpp ${laplace_tests_laws_sources})
target_link_libraries(laplace_tests_laws PRIVATE Laplace::laplace Laplace::dense Laplace::sparse Laplace::engine
  Laplace::model Laplace::lowering Laplace::catalogue Laplace::compiled_laws laplace_doctest)
# the shared headers of the engine's tests declare kernels that units of the other executables define: compiled here instead
target_compile_definitions(laplace_tests_laws PRIVATE LAPLACE_TEST_NO_EXTERN_INSTANCES
  LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK} LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
add_test(NAME laplace_tests_laws COMMAND laplace_tests_laws)

# laplace_tests_fit: fit() on small models, against the engine run by hand. An executable of its own, since it needs the
# compiled forms of gaussian1 and gamma1; without them there is none.
if("gaussian1-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES AND "gamma1-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)
  set(laplace_tests_fit_sources model/test_fit_linear.cpp model/test_fit_additive.cpp model/test_fit_crossed.cpp
    model/test_fit_lasso.cpp model/test_fit_starts.cpp model/test_fit_certificate.cpp model/test_fit_infinite.cpp
    model/test_fit_progress.cpp
    model/test_fit_tables.cpp model/test_fit_errors.cpp model/test_fit_flat_smooth.cpp model/test_fit_flat_block.cpp model/test_fit_flat_surface.cpp
    model/test_fit_component_own_start.cpp
    model/test_fit_factor_boundary.cpp
    model/test_after_fit_covariance.cpp model/test_after_fit_prediction.cpp model/test_after_fit_scales.cpp
    model/test_fit_smooth_options.cpp model/test_fit_smooth_by_factor.cpp model/test_fit_smooth_free_part.cpp
    model/test_two_coordinate_correlations.cpp
    model/test_fit_hyper_equation_twin.cpp model/test_fit_hyper_equation_closed.cpp
    model/test_fit_hyper_equation_coupled.cpp model/test_fit_hyper_equation_vanished.cpp
    model/test_fit_hyper_equation_end.cpp model/test_fit_hyper_equation_setup.cpp
    model/test_after_hyper_equation.cpp model/test_after_hyper_equation_predict.cpp
    model/test_after_fit_term_curve.cpp model/test_after_fit_effects.cpp model/test_after_fit_correlations.cpp
    model/test_after_fit_effect_spread_table.cpp
    model/test_after_hyper_equation_compare.cpp
    model/test_value_smooth_curve.cpp
    model/test_inference_degrees.cpp model/test_inference_group_degrees.cpp model/test_inference_level_degrees.cpp
    model/test_inference_profile.cpp model/test_inference_profile_refusals.cpp
    model/test_inference_profile_likelihood.cpp
    model/test_confidence_intervals.cpp model/test_confidence_intervals_criterion.cpp model/test_confidence_intervals_boundary.cpp
    model/test_joint_covariance.cpp model/test_linear_combinations.cpp model/test_hyper_equation_combinations.cpp
    model/test_prediction_errors.cpp
    model/test_fit_comparison.cpp
    model/test_fit_comparison_structures.cpp
    model/test_term_tests.cpp
    model/test_save_tables.cpp model/test_save_structures.cpp model/test_save_damaged.cpp model/test_save_files.cpp
    model/test_save_effect_laws.cpp
    model/test_fit_optimizers_plateau.cpp model/test_fit_exponential_ends.cpp
    model/test_fit_plateau.cpp model/test_fit_vanishing_mode.cpp model/test_fit_units.cpp model/test_fit_shared_coefficients.cpp
    model/test_fit_student_effects.cpp model/test_fit_quadrature.cpp model/test_fit_quadrature_two.cpp model/test_fit_quadrature_modes.cpp model/test_fit_coupled_effects.cpp model/test_fit_student_coupling.cpp model/test_fit_coupled_kinds.cpp model/test_after_fit_coupled_effects.cpp
    model/test_gamma_effects_fit.cpp model/test_gamma_effects_equation.cpp model/test_gamma_effects_draws.cpp
    model/test_fit_known_precision.cpp model/test_gamma_effects_links.cpp model/test_gamma_effects_mean.cpp
    model/test_fit_flat_matrix.cpp
    model/test_positive_effects_fit.cpp model/test_positive_effects_after.cpp model/test_positive_effects_limits.cpp
    model/test_positive_effects_refusals.cpp model/test_positive_effects_points.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "mvgaussian-scaled" model/test_after_fit_vector.cpp model/test_fit_shared_smooth.cpp)
  list(APPEND laplace_tests_fit_sources model/test_after_fit_missing.cpp)
  if(NOT "mvgaussian-unstructured" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    set_source_files_properties(model/test_after_fit_missing.cpp PROPERTIES COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_MVGAUSSIAN)
  endif()
  list(APPEND laplace_tests_fit_sources model/test_after_fit_kinds_laws.cpp)  # it compiles the laws that are not in the set
  foreach(law IN ITEMS vonmises dirichlet)
    if(NOT "${law}-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)
      string(TOUPPER ${law} name)
      set_property(SOURCE model/test_after_fit_kinds_laws.cpp APPEND PROPERTY COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_${name})
    endif()
  endforeach()
  list(APPEND laplace_tests_fit_sources model/test_fit_shares.cpp)
  if(NOT "multinomial-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)  # not in the default set: the test compiles its own
    set_source_files_properties(model/test_fit_shares.cpp PROPERTIES COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_MULTINOMIAL)
  endif()
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-plain;poisson-plain" model/test_fit_optimizers_outer.cpp
      model/test_fit_optimizers_routes.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-recursion;poisson-regime2" model/test_fit_optimizers_series.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-breakpoint" model/test_fit_optimizers_break_points.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-plain" model/test_selection_closed_form.cpp model/test_selection_marginal.cpp
      model/test_selection_parts.cpp model/test_selection_grid.cpp model/test_selection_refusals.cpp model/test_selection_after.cpp
      model/test_selection_information.cpp model/test_selection_left_out.cpp model/test_selection_singular.cpp model/test_selection_units.cpp
      model/test_centered_columns.cpp model/test_centered_columns_cases.cpp
      model/test_centered_columns_after.cpp model/test_selection_centered.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-plain;poisson-recursion;poisson-regime2"
    model/test_simulation_recursion.cpp model/test_simulation_hidden_states.cpp model/test_simulation_series_refits.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-plain;bernoulli-plain" model/test_prediction_averaged.cpp model/test_prediction_averaged_laws.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-smooth" model/test_fit_value_smooth.cpp model/test_fit_outer_step.cpp
      model/test_fit_curve_start.cpp)
  if(TARGET laplace_formula)
    laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-smooth" model/test_prediction_errors_nodes.cpp model/test_fit_curves.cpp
      model/test_fit_predicted_start.cpp model/test_fit_value_smooth_by.cpp)
    laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-smooth;mvgaussian-scaled" model/test_fit_shared_constant.cpp)
  endif()
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-mixture2;poisson-latent2;poisson-regime2"
      model/test_fit_components.cpp model/test_fit_component_starts.cpp
      model/test_fit_latent_smooths.cpp
      model/test_fit_component_equations.cpp model/test_fit_component_shares.cpp model/test_after_fit_components.cpp
      model/test_inference_components.cpp model/test_selection_components.cpp
      model/test_save_components.cpp model/test_component_probabilities.cpp
      model/test_transition_probabilities.cpp model/test_fit_component_shared_starts.cpp)
  if("gaussian1-mixture2" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    set_source_files_properties(model/test_fit_component_equations.cpp PROPERTIES COMPILE_DEFINITIONS LAPLACE_TEST_HAS_GAUSSIAN_MIXTURE)
  else()
    set_property(DIRECTORY APPEND PROPERTY laplace_test_files_left_out
      "a case of model/test_fit_component_equations.cpp needs gaussian1-mixture2")
  endif()
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-plain;poisson-plain" model/test_fit_common_break_point_slope.cpp model/test_fit_common_break_point_jump.cpp
      model/test_fit_common_break_point_beside.cpp model/test_fit_common_break_point_states.cpp
      model/test_common_break_point_intervals.cpp model/test_common_break_point_other_intervals.cpp
      model/test_common_break_point_two_terms.cpp model/test_term_band.cpp
      model/test_break_point_test.cpp model/test_least_values_of_segments.cpp
      model/test_fit_common_break_point_oracle.cpp)
  set(units gaussian1-windowed gaussian1-response binomial-plain poisson-plain poisson-inflated poisson-mixture2 poisson-latent2
    mvgaussian-scaled)
  laplace_tests_with_units(laplace_tests_fit_sources "${units}" model/test_after_fit_quantities.cpp model/test_after_fit_residuals.cpp
      model/test_residuals_latent_classes.cpp
      model/test_working_residuals.cpp
      model/test_after_fit_simulation.cpp model/test_after_fit_kinds.cpp model/test_made_up_response.cpp
      model/test_simulate_model.cpp model/test_simulation_effect_laws.cpp model/test_simulation_coupled_effects.cpp)
  if(NOT "gaussian1-latent2" IN_LIST LAPLACE_LAW_UNIT_NAMES)  # not in the default set: the test compiles its own
    set_source_files_properties(model/test_residuals_latent_classes.cpp PROPERTIES COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_LATENT)
  endif()
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-breakpoint" model/test_fit_break_point.cpp model/test_fit_break_point_states.cpp model/test_fit_break_point_far_start.cpp
      model/test_fit_break_point_twin.cpp model/test_fit_break_point_new_rows.cpp model/test_fit_break_point_restricted.cpp
      model/test_fit_break_point_comparison.cpp model/test_fit_break_point_intervals.cpp model/test_fit_break_point_restricted_two.cpp
      model/test_fit_break_point_subject_errors.cpp model/test_save_break_points.cpp
      model/test_prediction_errors_break_points.cpp model/test_term_sum.cpp)
  foreach(law IN ITEMS gaussian1 poisson gamma1 student_t1 negbin2 binomial bernoulli)
    laplace_tests_with_units(laplace_tests_fit_sources "${law}-breakpoint;${law}-plain" model/test_fit_break_point_${law}.cpp)
  endforeach()
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-recursion" model/test_fit_stop.cpp model/test_fit_recursion_start.cpp
      model/test_fit_recursion_equations.cpp model/test_fit_recursion_equations_start.cpp
      model/test_fit_reported_point.cpp
      model/test_fit_recursion_comparison.cpp model/test_fit_recursion_stalled.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-recursion" model/test_fit_recursion_equations_levels.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-recursion;poisson-regime2" model/test_fit_missing_in_series.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-mixture3;poisson-regime3;gaussian1-mixture2" model/test_fit_three_components.cpp model/test_fit_component_ends.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "mvgaussian-scaled;mvgaussian2-scaled;mvgaussian-diagonal;mvstudent-scaled;mvpowerexp-scaled"
    model/test_residuals_vector.cpp)
  # the laws of a vector: a test is named with the units that it fits and is left out without them
  foreach(test "common_scale:mvgaussian-scaled" "shared_curve:mvgaussian-scaledidentity" "identity:mvgaussian-scaledidentity,mvstudent-scaledidentity,mvgaussian-scaled"
      "precision:mvgaussian2-unstructured,mvgaussian2-scaled,mvstudent2-scaled,mvstudent-scaled,mvgaussian-unstructured"
      "powerexp:mvpowerexp-scaled,mvpowerexp2-scaled,mvgaussian-scaled"
      "structures:mvgaussian-diagonal,mvgaussian-factor,mvgaussian-scaledar1,mvgaussian-scaledcompound,mvgaussian-scaledtoeplitz,mvgaussian-scaledgraph")
    string(REGEX MATCH "^([^:]+):(.*)$" matched ${test})
    set(name ${CMAKE_MATCH_1})
    string(REPLACE "," ";" units ${CMAKE_MATCH_2})
    laplace_tests_with_units(laplace_tests_fit_sources "${units}" model/test_fit_vector_${name}.cpp)
  endforeach()
  if(LAPLACE_LAW_UNITS MATCHES "^(default|broad|tests)$")  # it compiles a copula of its own, which has no unit
    list(APPEND laplace_tests_fit_sources model/test_fit_copula_graph.cpp)
  else()
    set_property(DIRECTORY APPEND PROPERTY laplace_test_files_left_out "model/test_fit_copula_graph.cpp needs a set: default, broad or tests")
  endif()
  list(APPEND laplace_tests_fit_sources model/test_fit_shared_curve.cpp model/test_ordinal_oracle.cpp model/test_ordinal_crossing.cpp
    model/test_ordinal_predictions.cpp)
  if(NOT "ordinal-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    list(APPEND laplace_tests_fit_sources model/test_ordinal_inst.cpp)
  endif()
  laplace_tests_with_units(laplace_tests_fit_sources "mvgaussian-scaled;poisson-mixture2" model/test_prediction_errors_laws.cpp)
  set(units student_t1-plain gamma1-adjusted poisson-plain)
  laplace_tests_with_units(laplace_tests_fit_sources "${units}" model/test_prediction_errors_response.cpp)
  if(NOT "gumbel-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    set_property(SOURCE model/test_prediction_errors_response.cpp APPEND PROPERTY COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_GUMBEL)
  endif()
  if(NOT "gaussian1-mixture2" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    set_property(SOURCE model/test_prediction_errors_response.cpp APPEND PROPERTY COMPILE_DEFINITIONS LAPLACE_TEST_ENTER_GAUSSIAN_MIXTURE2)
  endif()
  list(APPEND laplace_tests_fit_sources model/test_predictive_quantile.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-plain" model/test_predictive_quantile_fit.cpp model/test_fit_free_direction.cpp model/test_fit_direction_left_out.cpp)
  list(APPEND laplace_tests_fit_sources model/test_fit_transformed.cpp)
  list(APPEND laplace_tests_fit_sources model/test_fit_held_components.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-smooth;gaussian1-response;gaussian1-recursion" model/test_fit_held_forms.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "mvgaussian-scaled;mvgaussian2-scaled;mvstudent-scaled;mvpowerexp-scaled" model/test_fit_held_vector.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "gaussian1-response" model/test_fit_box_cox.cpp model/test_yeo_johnson_after_fit.cpp
    model/test_response_transform_after_fit.cpp)
  list(APPEND laplace_tests_fit_sources model/test_fit_points_of_mass.cpp model/test_inference_shares.cpp)
  list(APPEND laplace_tests_fit_sources model/test_graph_response_density.cpp model/test_fit_graph_response.cpp
    model/test_fit_graph_copula.cpp model/test_fit_graph_effects.cpp)
  laplace_tests_with_units(laplace_tests_fit_sources "poisson-inflated;gamma1-adjusted" model/test_fit_mass_links.cpp)
  foreach(unit IN ITEMS poisson-inflated2 poisson-adjusted2 beta-adjusted2 gamma1-adjusted6
      poisson-mixture2 poisson-mixture3
      gamma1-mixture2 gamma1-latent2 gamma1-regime2 gaussian1-truncated
      mvgaussian2-scaledinversegraph mvstudent2-scaledinversegraph mvpowerexp2-scaledinversegraph
      gaussian_copula-graph-gaussian1-gamma1 gaussian_copula-inversegraph-gaussian1-gamma1
      student_copula-graph-gaussian1-gamma1 student_copula-inversegraph-gaussian1-gamma1
      gaussian_copula-unstructured-gaussian1-poisson-bernoulli
      censored_gaussian_copula-unstructured-gaussian1-geometric-poisson
      gaussian_copula-unstructured-gaussian1-gamma1_adjusted-gaussian1_adjusted2
      censored_gaussian_copula-unstructured-gaussian1-gamma1_adjusted)  # those not in the set
    if(NOT unit IN_LIST LAPLACE_LAW_UNIT_NAMES)
      laplace_law_unit_source(${unit} written)
      list(APPEND laplace_tests_fit_sources ${written})
    endif()
  endforeach()
  list(APPEND laplace_tests_fit_sources model/test_fit_copula_count.cpp model/test_after_fit_copula.cpp model/test_residuals_copula.cpp
    model/test_fit_copula_points.cpp)
  if("poisson-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES AND "bernoulli-plain" IN_LIST LAPLACE_LAW_UNIT_NAMES)
    list(APPEND laplace_tests_fit_sources model/test_fit_copula_margins.cpp)
  endif()
  set(units gaussian1-windowed poisson-windowed poisson-plain)
  list(REMOVE_ITEM units ${LAPLACE_LAW_UNIT_NAMES})
  if(NOT units)
    list(APPEND laplace_tests_fit_sources model/test_fit_copula_censored.cpp)
  endif()
  laplace_kokkos_sources(${laplace_tests_fit_sources})
  add_executable(laplace_tests_fit main.cpp model/test_plan_tables.cpp model/test_plan_optimizers.cpp ${laplace_tests_fit_sources})
  target_link_libraries(laplace_tests_fit PRIVATE Laplace::fit Laplace::model Laplace::catalogue Laplace::compiled_laws
    laplace_doctest)
  target_compile_definitions(laplace_tests_fit PRIVATE LAPLACE_TEST_NO_EXTERN_INSTANCES
    LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK} LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference")
  if(TARGET laplace_formula)
    target_compile_definitions(laplace_tests_fit PRIVATE LAPLACE_TEST_HAS_FORMULA)
  endif()
  add_test(NAME laplace_tests_fit COMMAND laplace_tests_fit)
  foreach(threads IN ITEMS 4 8)
    add_test(NAME laplace_tests_fit_free_direction_${threads} COMMAND laplace_tests_fit --kokkos-num-threads=${threads} "-sf=*test_fit_free_direction.cpp,*test_fit_direction_left_out.cpp")
  endforeach()
else()
  set_property(DIRECTORY APPEND PROPERTY laplace_test_files_left_out "laplace_tests_fit, all its files, needs gaussian1-plain, gamma1-plain")
endif()
# gaussian1-transformed is in no set: it is compiled once for laplace_tests_fit and for the library of tests/c
if(NOT "gaussian1-transformed" IN_LIST LAPLACE_LAW_UNIT_NAMES)
  laplace_law_unit_source(gaussian1-transformed laplace_test_transformed)
  laplace_kokkos_sources(${laplace_test_transformed})
  add_library(laplace_test_transformed_unit OBJECT EXCLUDE_FROM_ALL ${laplace_test_transformed})
  target_link_libraries(laplace_test_transformed_unit PRIVATE Laplace::laplace Laplace::model)
  if(TARGET laplace_tests_fit)
    target_sources(laplace_tests_fit PRIVATE $<TARGET_OBJECTS:laplace_test_transformed_unit>)
  endif()
endif()

# laplace_tests_law_plugin: compiled laws from a second shared library. An executable of its own without compiled laws, and
# the libraries that it loads, in one directory: two units of cmake/law_units.cmake, one of them alone, and four that are
# refused.
set(LAPLACE_TEST_PLUGIN_DIR ${CMAKE_CURRENT_BINARY_DIR}/law_plugins)
laplace_law_unit_source(exponential-plain laplace_test_exponential)
laplace_law_unit_source(student_copula-unstructured-gaussian1-gamma1 laplace_test_copula)
laplace_kokkos_sources(${laplace_test_exponential})
add_library(laplace_test_exponential_unit OBJECT ${laplace_test_exponential})
target_link_libraries(laplace_test_exponential_unit PRIVATE Laplace::laplace Laplace::model)
laplace_add_law_plugin(test_laws ${laplace_test_copula} $<TARGET_OBJECTS:laplace_test_exponential_unit>)
laplace_add_law_plugin(test_same_law $<TARGET_OBJECTS:laplace_test_exponential_unit>)
if(CMAKE_STRIP)
  add_custom_command(TARGET test_same_law POST_BUILD
    COMMAND ${CMAKE_STRIP} -s -o ${LAPLACE_TEST_PLUGIN_DIR}/test_stripped${CMAKE_SHARED_MODULE_SUFFIX}
      $<TARGET_FILE:test_same_law>)
endif()
laplace_add_law_plugin(test_no_law)
laplace_add_law_plugin(test_unknown_law model/law_plugins/unknown_law.cpp)
set(laplace_tests_law_plugin_sources model/test_law_plugin.cpp model/test_read_law_library.cpp
  model/test_law_plugin_fit.cpp model/law_plugin_list_fit.cpp model/test_check_law_line.cpp
  model/test_check_law_positive.cpp model/test_check_law_shapes.cpp model/test_check_law_counts.cpp
  model/test_check_law_student.cpp model/test_check_law_lognormal.cpp
  model/test_check_law_wrong.cpp model/test_check_law_vector.cpp)
laplace_kokkos_sources(model/law_plugins/other_build.cpp ${laplace_tests_law_plugin_sources})
add_library(test_other_build MODULE model/law_plugins/other_build.cpp)
target_include_directories(test_other_build PRIVATE ${PROJECT_BINARY_DIR})
target_compile_definitions(test_other_build PRIVATE LAPLACE_TEST_PLUGIN_DIR="${LAPLACE_TEST_PLUGIN_DIR}")
target_link_libraries(test_other_build PRIVATE Laplace::laplace)
add_dependencies(test_other_build laplace_headers_hash)
add_library(test_no_plugin MODULE model/law_plugins/no_plugin.cpp)
set(laplace_test_plugins test_laws test_same_law test_no_law test_unknown_law test_other_build test_no_plugin)
set_target_properties(${laplace_test_plugins} PROPERTIES PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY ${LAPLACE_TEST_PLUGIN_DIR})
add_executable(laplace_tests_law_plugin main.cpp ${laplace_tests_law_plugin_sources})
target_include_directories(laplace_tests_law_plugin PRIVATE ${PROJECT_BINARY_DIR})
target_link_libraries(laplace_tests_law_plugin PRIVATE Laplace::laplace Laplace::dense Laplace::sparse Laplace::engine
  Laplace::model Laplace::fit Laplace::law_plugins Laplace::catalogue laplace_doctest)
add_dependencies(laplace_tests_law_plugin ${laplace_test_plugins} laplace_headers_hash)
target_compile_definitions(laplace_tests_law_plugin PRIVATE LAPLACE_TEST_NO_EXTERN_INSTANCES
  LAPLACE_TEST_CUDA_STACK=${LAPLACE_TEST_CUDA_STACK} LAPLACE_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/tests/data/reference"
  LAPLACE_TEST_PLUGIN_DIR="${LAPLACE_TEST_PLUGIN_DIR}" LAPLACE_TEST_PLUGIN_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}"
  LAPLACE_TEST_PROGRAM="$<TARGET_FILE:laplace_tests_law_plugin>")
if(CMAKE_STRIP)
  target_compile_definitions(laplace_tests_law_plugin PRIVATE LAPLACE_TEST_HAS_STRIPPED)
endif()
add_test(NAME laplace_tests_law_plugin COMMAND laplace_tests_law_plugin)
# the hash that a library of laws must share with the program sees each source that the library holds compiled
add_test(NAME laplace_test_law_library_hash COMMAND ${CMAKE_COMMAND} "-DSOURCES=${LAPLACE_LAW_LIBRARY_SOURCES}"
  -DHASH=${PROJECT_SOURCE_DIR}/cmake/hash_headers.cmake -DOUT=${CMAKE_CURRENT_BINARY_DIR}/law_library_hash
  -P ${CMAKE_CURRENT_SOURCE_DIR}/model/law_plugins/check_hash.cmake)

# A process whose Kokkos nobody finalizes ends after it used a law of a library, and with its own code. The host library
# starts Kokkos and keeps it alive as the library of the C interface does.
laplace_kokkos_sources(model/law_plugins/endless_host.cpp)
add_library(laplace_test_endless_host SHARED model/law_plugins/endless_host.cpp ${PROJECT_SOURCE_DIR}/src/process_end.cpp)
target_link_libraries(laplace_test_endless_host PRIVATE Laplace::fit Laplace::law_plugins Laplace::model Laplace::catalogue
  Laplace::laplace)
add_dependencies(laplace_test_endless_host test_same_law)
set_target_properties(laplace_test_endless_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
if(WIN32)
  # the end of the process: src/process_end.cpp
  if(MINGW)
    target_link_options(laplace_test_endless_host PRIVATE -Wl,-e,laplace_library_entry)
  else()
    target_link_options(laplace_test_endless_host PRIVATE LINKER:/ENTRY:laplace_library_entry)
  endif()
endif()
add_executable(laplace_test_endless_program model/law_plugins/endless_program.cpp)
target_link_libraries(laplace_test_endless_program PRIVATE laplace_test_endless_host)
target_compile_definitions(laplace_test_endless_program PRIVATE
  LAPLACE_TEST_PLUGIN="${LAPLACE_TEST_PLUGIN_DIR}/test_same_law${CMAKE_SHARED_MODULE_SUFFIX}")
set_target_properties(laplace_test_endless_program PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME laplace_test_law_plugin_exit COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:laplace_test_endless_program>
  -P ${CMAKE_CURRENT_SOURCE_DIR}/c/check_exit.cmake)

# A library made from the kit alone, by one command of the compiler, and a fit with it.
if(TARGET laplace_law_kit)
  add_executable(laplace_test_write_unit model/law_plugins/write_unit.cpp)
  target_link_libraries(laplace_test_write_unit PRIVATE Laplace::law_plugins)
  add_dependencies(laplace_test_write_unit laplace_law_kit)
  add_test(NAME laplace_test_law_kit COMMAND ${CMAKE_COMMAND} -DKIT=${PROJECT_BINARY_DIR}/law_kit
    -DCOMPILER=${CMAKE_CXX_COMPILER} -DWRITE_UNIT=$<TARGET_FILE:laplace_test_write_unit>
    -DPROGRAM=$<TARGET_FILE:laplace_test_endless_program> -DOUT=${CMAKE_CURRENT_BINARY_DIR}/law_kit_test
    -DSUFFIX=${CMAKE_SHARED_MODULE_SUFFIX} -P ${CMAKE_CURRENT_SOURCE_DIR}/model/law_plugins/check_law_kit.cmake)
  set_tests_properties(laplace_test_law_kit PROPERTIES LABELS slow)  # it compiles a law, about a minute
endif()

if(LAPLACE_BUILD_SHARED)
  add_subdirectory(c)
endif()

# The test files of the model that are left out because LAPLACE_LAW_UNITS lacks a unit, and those that no list above names.
# The files that need SymEngine are not counted without it. The last line is always printed: 0 with LAPLACE_LAW_UNITS=tests.
get_property(left_out DIRECTORY PROPERTY laplace_test_files_left_out)
if(TARGET laplace_formula AND TARGET laplace_tests_fit)
  set(named ${left_out})
  foreach(program IN ITEMS laplace_tests_model laplace_tests_laws laplace_tests_fit laplace_tests_law_plugin)
    get_target_property(sources ${program} SOURCES)
    list(APPEND named ${sources})
  endforeach()
  file(GLOB files RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS model/test_*.cpp)
  foreach(file IN LISTS files)
    if(NOT "${named}" MATCHES "${file}")
      list(APPEND left_out "${file} is in no list of tests/CMakeLists.txt")
    endif()
  endforeach()
endif()
foreach(file IN LISTS left_out)
  message(STATUS "Laplace: test left out: ${file}")
endforeach()
list(LENGTH left_out count)
message(STATUS "Laplace: test files left out for missing law units: ${count}")
