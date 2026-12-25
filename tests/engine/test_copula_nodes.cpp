// Finite-difference check of the elliptical copula row and outer passes when
// the correlation parameter is given by a formula reading an earlier link node.
#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>

#include "copula_instances.hpp"
#include "vector_unit_checks.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
using copula_test_inst::copula_law;
using copula_test_inst::corr;
using namespace vector_unit_test;

constexpr double bound_fd = 1e-8;
constexpr double bound_exact = 1e-13;

}  // namespace

TEST_CASE("engine copula: correlation parameter through a formula of an earlier node FD") {
  std::mt19937_64 rng(2026122321ULL);
  constexpr int d = 2, P = 5, R = 5, n = 30, G = 5;

  vector_case<copula_law> c;
  c.name = "copula_nodes";
  c.law = copula_law(corr(2), {1, 2});

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  const double par_sim[P] = {std::exp(0.5), std::exp(-0.8), std::exp(0.4), std::exp(0.4), 0.3};
  std::vector<double> ws(static_cast<std::size_t>(c.law.rng_scratch_size()));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    c.law.rng(par_sim, 2026122321ULL, static_cast<std::uint64_t>(i),
              s.y.data() + static_cast<std::size_t>(i) * d, ws.data());
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  // Nodes 0 to 3 (values 5 to 8): log links of predictors 0 to 3.
  for (int r = 0; r < 4; ++r) {
    s.nodes.push_back(make_link_node(r, lb::scalar_bijector{lb::scalar_bijector_map::log}));
  }
  // Node 4 (value 9): eta depends on the gamma mean, read from node 0.
  const int ve = le::add_formula_node(s, "r + 0.3 * log(m)", {{"r", 4}, {"m", 5}});
  s.param_value = {5, 6, 7, 8, ve};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  // a parameter read by a formula has no start from the data
  std::string start_message;
  try {
    (void)le::row_model_start_value<le::distrib_list<copula_law>>(c.model);
  } catch (const std::invalid_argument& e) {
    start_message = e.what();
  }
  CHECK(start_message.find("(a formula) has no start from the data") != std::string::npos);

  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122322ULL, bound_fd, bound_exact);
}
