// Models of a Gaussian response with 4 and 8 components and a free correlation: 14 and 44 parameters. The second needs
// the memory of row_model_view::has_wide_layer, for its parameters, its predictors and its 9 nodes.
#pragma once

#include "copula_instances.hpp"
#include "vector_unit_common.hpp"

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/unit_values.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace vector_wide_test {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
using copula_test_inst::corr;
using law_type = copula_test_inst::scaled_gaussian;
using laws = le::distrib_list<law_type>;
using vector_unit_test::vector_case;

inline law_type make_law(int d) {
  return law_type(laplace::pdmat::unit_diagonal_scaled_pdmat<corr>(corr(d)));
}

// Every parameter has an intercept; the first mean has an explanatory variable; one effect of each of 5 groups enters the
// first two means, the first logarithm of a scale and the last parameter of the correlation. The first `n_links`
// parameters are the hyperbolic sine of their predictors.
inline vector_case<law_type> make_model(int d, int n, int n_links) {
  using vector_unit_test::rand_normal;
  using vector_unit_test::rand_uniform;
  std::mt19937_64 rng(2026122500ULL + static_cast<unsigned>(d));
  const int P = 2 * d + d * (d - 1) / 2, G = 5;
  vector_case<law_type> c;
  c.name = std::to_string(d) + " components";
  c.law = make_law(d);
  le::row_model_spec& s = c.spec;
  s.n_predictors = P;
  s.response_dimension = d;
  s.n_global = P + 1;
  s.n_groups = G;
  s.group_width = 1;
  std::vector<double> one(n, 1.0), t(n), effect(G);
  for (double& e : effect) e = 0.4 * rand_normal(rng);
  for (int i = 0; i < n; ++i) {
    s.group.push_back(i % G);
    t[i] = rand_uniform(rng, -1.0, 1.0);
    const double common = rand_normal(rng);
    for (int j = 0; j < d; ++j)
      s.y.push_back((j == 0 ? 0.5 * t[i] : 0.0) + (j < 2 ? effect[i % G] : 0.1 * j) + 0.5 * common +
                    (0.7 + 0.05 * j) * rand_normal(rng));
  }
  for (int r = 0; r < P; ++r) s.design.push_back(le::design_column(r, one, r));
  s.design.push_back(le::design_column(0, t, P));
  for (const int r : {0, 1, d, P - 1}) s.design.push_back(le::design_group_effect(s, r, one, 0));
  for (int r = 0; r < P; ++r) s.param_value.push_back(r < n_links ? P + r : r);
  for (int r = 0; r < n_links; ++r)
    s.nodes.push_back(vector_unit_test::make_link_node(r, lb::scalar_bijector{lb::scalar_bijector_map::asinh}));
  s.distrib_instance = le::make_row_distrib_instance(c.law);
  c.model = le::build_row_model(s, P, 8);
  c.x.resize(c.model.n_coordinates());
  for (double& v : c.x) v = rand_uniform(rng, -0.25, 0.25);
  return c;
}

struct wide_storage {
  wide_storage() { le::detail_scratch::force_wide_layer = true; }
  ~wide_storage() { le::detail_scratch::force_wide_layer = false; }
};

// Value, gradient, information and the outer passes of a case in the two storages, compared to the last bit. A
// contribution of each block is the same number in both; the order of the sums changes with the threads.
template <class D>
void check_storages(const vector_case<D>& c) {
  using vector_unit_test::run_vector_outer;
  using vector_unit_test::run_vector_rows;
  CAPTURE(c.name);
  const int P = static_cast<int>(c.spec.param_value.size());
  REQUIRE_FALSE(c.model.view.has_wide_layer);
  le::row_model w;
  {
    const wide_storage force;
    w = le::build_row_model(c.spec, P, 8);
  }
  REQUIRE(w.view.has_wide_layer);
  const double rounding = Kokkos::DefaultExecutionSpace().concurrency() == 1 ? 0.0 : 1e-13;
  const auto same = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double scale = 0.0, largest = 0.0;
    for (std::size_t q = 0; q < a.size(); ++q)
      scale = std::max(scale, std::abs(a[q])), largest = std::max(largest, std::abs(a[q] - b[q]));
    CHECK(a.size() == b.size());
    CHECK(largest <= rounding * scale);
  };
  constexpr auto observed = le::row_quantity::observed_information;
  const auto a = run_vector_rows<D, observed>(c.model, c.law, c.x);
  const auto b = run_vector_rows<D, observed>(w, c.law, c.x);
  same({a.value}, {b.value}), same(a.gradient, b.gradient), same(a.information, b.information);
  same({run_vector_rows<D, le::row_quantity::value>(c.model, c.law, c.x).value},
       {run_vector_rows<D, le::row_quantity::value>(w, c.law, c.x).value});
  // the walks of the values alone: the laws of the units and the check of the formulas at a start
  le::row_model c_law = c.model;
  c_law.distrib = w.distrib = 0;
  c_law.distrib_instance = w.distrib_instance = le::make_row_distrib_instance(c.law);
  CHECK(le::row_model_unit_law_values<le::distrib_list<D>>(c_law, c.x).parameters ==
        le::row_model_unit_law_values<le::distrib_list<D>>(w, c.x).parameters);
  if (w.view.formulas != nullptr) {
    Kokkos::View<double*, le::row_model_view::mem> xd("x", c.x.size());
    auto hx = Kokkos::create_mirror_view(xd);
    for (std::size_t j = 0; j < c.x.size(); ++j) hx(j) = c.x[j];
    Kokkos::deep_copy(xd, hx);
    CHECK(le::detail_inner_start::first_nonfinite_formula(w.view, xd) == -1);
    hx(0) = std::numeric_limits<double>::quiet_NaN();
    Kokkos::deep_copy(xd, hx);
    CHECK(le::detail_inner_start::first_nonfinite_formula(w.view, xd) ==
          le::detail_inner_start::first_nonfinite_formula(c.model.view, xd));
  }
  const std::vector<double> hi(c.model.view.information_size, 0.3), V(c.x.begin(), c.x.end());
  same(run_vector_outer<D, 3>(c.model, c.law, c.x, hi, V, 0), run_vector_outer<D, 3>(w, c.law, c.x, hi, V, 0));
  same(run_vector_outer<D, 4>(c.model, c.law, c.x, hi, V, 1), run_vector_outer<D, 4>(w, c.law, c.x, hi, V, 1));
}

}  // namespace vector_wide_test
