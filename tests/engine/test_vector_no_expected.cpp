// The inner fit with a multivariate distrib that declares no expected information (elliptical_copula_distrib): where
// the observed information has no factor the observed one is kept, and the expected one is refused where it is asked
// for.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "copula_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace lb = laplace::bijector;

using copula_test_inst::copula_law;
using copula_test_inst::corr;
using copula_list = le::distrib_list<copula_law>;

constexpr double bound_point = 2e-15;

lo::optimizer_vector to_vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

le::pointwise_node make_log_link(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  return nd;
}

// Coordinates: mu; log sigma; log mean of the gamma; log dispersion of the gamma; coordinate of the correlation.
le::row_model_spec copula_spec(int n, int G) {
  const copula_law law(corr(2), {0, 1});
  std::vector<double> y(static_cast<std::size_t>(n) * 2);
  std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));
  const double par[5] = {0.2, 1.0, 1.5, 0.5, 0.2};
  for (int i = 0; i < n; ++i)
    law.rng(par, 2026122641ULL, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(i) * 2], w.data());

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 5;
  if (G > 0) {
    s.n_groups = G;
    s.group_width = 1;
    s.group.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) s.group[static_cast<std::size_t>(i)] = i % G;
  }
  for (int r = 0; r < 5; ++r) s.design.push_back(le::design_column(r, one, r));
  if (G > 0) s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {make_log_link(1), make_log_link(2), make_log_link(3)};
  s.param_value = {0, 5, 6, 7, 4};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

}  // namespace

TEST_CASE("engine vector: a copula converges from a start where the observed information has no factor") {
  const le::row_model_spec s = copula_spec(200, 0);
  const le::row_model m = le::build_row_model(s, 5, 8);

  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const std::vector<double> near = {0.2, 0.0, std::log(1.5), std::log(0.5), 0.2};
  const std::vector<double> far = {6.0, 0.0, std::log(1.5), std::log(0.5), 0.2};

  {
    le::row_model_objective<copula_list, lo::dense_curvature_matrix> obs(m, {}, {}, le::row_curvature::observed);
    lo::optimizer_vector g("g", 5);
    lo::dense_curvature_matrix H("H", 5, 5);
    (void)obs.value_gradient_curvature(to_vec(far), g, H);
    CHECK(H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0) < 0.0);
  }

  le::row_model_objective<copula_list, lo::sparse_curvature_matrix> o(m, {});
  const auto r = le::fit_inner(o, to_vec(far), nt).optimizer;
  const auto counts = o.counts();
  const auto rn = le::fit_inner(o, to_vec(near), nt).optimizer;

  REQUIRE(lo::optimizer_succeeded(r.status));
  REQUIRE(lo::optimizer_succeeded(rn.status));
  CHECK(counts.expected_unavailable > 0);
  CHECK(counts.expected_fallbacks == 0);

  double worst = 0.0;
  for (int j = 0; j < 5; ++j)
    worst = std::max(worst, std::abs(r.point(j) - rn.point(j)) / (1.0 + std::abs(rn.point(j))));

  MESSAGE("copula fit from indefinite start: ", r.iterations, " iterations, expected_unavailable ",
          counts.expected_unavailable, ", worst ", worst);
  CHECK(worst <= bound_point);
}

TEST_CASE("engine vector: a copula refuses the expected information before any fit") {
  const le::row_model_spec s = copula_spec(12, 3);
  const le::row_model m = le::build_row_model(s, 5, 8);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};

  {
    std::string message;
    try {
      (void)le::row_model_objective<copula_list, lo::sparse_curvature_matrix>(m, {}, {}, le::row_curvature::expected);
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    INFO(message);
    CHECK(message.find("has no expected information") != std::string::npos);
  }

  {
    const std::vector<double> x0 = {0.2, 0.0, std::log(1.5), std::log(0.5), 0.2, 0.0, 0.0, 0.0};
    lo::newton_optimizer<> nt;
    le::laplace_marginal_criterion<copula_list> crit(m, pen, hyper, {}, {}, x0, nt);
    std::string message;
    try {
      crit.set_determinant_information(le::marginal_determinant_information::expected);
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    INFO(message);
    CHECK(message.find("has no expected information") != std::string::npos);
    CHECK(crit.counts().inner_fits == 0);
  }

  {
    const int N = m.n_coordinates();
    const int I = m.view.information_size;
    const std::vector<double> x0 = {0.2, 0.0, std::log(1.5), std::log(0.5), 0.2, 0.0, 0.0, 0.0};
    Kokkos::View<double*, le::row_model_view::mem> x("x", N);
    auto hx = Kokkos::create_mirror_view(x);
    for (int j = 0; j < N; ++j) hx(j) = x0[static_cast<std::size_t>(j)];
    Kokkos::deep_copy(x, hx);

    Kokkos::View<double*, le::row_model_view::mem> Hi_buf("Hi", I);
    Kokkos::deep_copy(Hi_buf, 0.0);
    const le::outer_information_view Hi = Hi_buf;

    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V_buf("V", N, 1);
    Kokkos::deep_copy(V_buf, 0.0);
    const le::outer_matrix_view V = V_buf;

    {
      le::row_assembly a;
      std::string message;
      try {
        le::assemble_row_model<copula_list>(m, x, le::row_quantity::expected_information, a);
      } catch (const std::invalid_argument& e) {
        message = e.what();
      }
      INFO(message);
      CHECK(message.find("has no expected information") != std::string::npos);
    }

    {
      std::vector<double> out;
      std::string message;
      try {
        le::assemble_outer_row_model<copula_list>(m, 3, x, Hi, V, 0, out,
                                                  le::marginal_determinant_information::expected);
      } catch (const std::invalid_argument& e) {
        message = e.what();
      }
      INFO(message);
      CHECK(message.find("has no expected information") != std::string::npos);
    }
  }
}
