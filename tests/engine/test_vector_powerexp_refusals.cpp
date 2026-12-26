// Refusals and boundary behaviour of the multivariate power exponential in the
// engine: missing response components and a unit whose observation coincides
// with its location.
#include "vector_fit_common.hpp"

#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;

using mvpe1_t = ld::mvpowerexp1_distrib<log_chol>;
using mvpe2_t = ld::mvpowerexp2_distrib<log_chol>;

template <class D>
le::row_model intercept_model(const std::vector<double>& y, int d, int P, const D& law, int index) {
  const int n = static_cast<int>(y.size()) / d;
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = index;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P;
  for (int r = 0; r < P; ++r) {
    s.design.push_back(le::design_column(r, std::vector<double>(n, 1.0), r));
    s.param_value.push_back(r);
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P, 8);
}

template <class D>
void check_refused(const char* name, const std::vector<double>& y, int d, int P, const D& law) {
  const le::row_model m = intercept_model(y, d, P, law, 0);
  std::vector<double> x0(static_cast<std::size_t>(P), 0.0);
  x0[static_cast<std::size_t>(P - 1)] = 1.0;
  std::string message;
  try {
    le::row_model_objective<le::distrib_list<D>, lo::sparse_curvature_matrix> o(m, {});
    o.value(vec(x0));
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(std::string(name), ": ", message);
  CHECK(message.find("missing component") != std::string::npos);
}

}  // namespace

TEST_CASE("engine vector: the multivariate power exponential refuses a missing component") {
  const std::vector<double> y = {0.2, -0.3, 0.5, std::nan(""), -0.1, 0.4};
  check_refused("mvpowerexp1", y, 2, 6, mvpe1_t(log_chol(2)));
  check_refused("mvpowerexp2", y, 2, 6, mvpe2_t(log_chol(2)));
}

// The observed information has no factor at the start, and the distrib has no expected one to take its place.
TEST_CASE("engine vector: a power exponential converges from a start far from the data") {
  constexpr int n = 200;
  constexpr int d = 2;
  constexpr int P = 6;
  engine_test::rng r(2026122633ULL);
  std::vector<double> y(static_cast<std::size_t>(n) * d);
  for (double& v : y) v = r.norm();
  const le::row_model m = intercept_model(y, d, P, mvpe1_t(log_chol(d)), 0);
  le::row_model_objective<le::distrib_list<mvpe1_t>, lo::sparse_curvature_matrix> o(m, {});
  const auto far = le::fit_inner(o, vec({4.0, 0.0, 0.0, 0.0, 0.0, 1.0}), tight()).optimizer;
  const auto counts = o.counts();
  const auto near = le::fit_inner(o, vec({0.0, 0.0, 0.0, 0.0, 0.0, 1.0}), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(far.status));
  REQUIRE(lo::optimizer_succeeded(near.status));
  CHECK(counts.expected_unavailable > 0);
  CHECK(counts.expected_fallbacks == 0);
  double worst = 0.0;
  for (int j = 0; j < P; ++j)
    worst = std::fmax(worst, std::fabs(far.point(j) - near.point(j)) / (1.0 + std::fabs(near.point(j))));
  MESSAGE("mvpowerexp1 from far: ", far.iterations, " iterations, expected_unavailable ", counts.expected_unavailable,
          ", worst ", worst);
  CHECK(worst <= 3e-14);
}

TEST_CASE("engine vector: a power exponential unit at its location") {
  constexpr int n = 40;
  constexpr int d = 2;
  constexpr int P = 6;
  engine_test::rng r(2026122632ULL);
  std::vector<double> y(static_cast<std::size_t>(n) * d);
  for (double& v : y) v = r.norm();
  y[0] = 0.3;
  y[1] = -0.2;

  const le::row_model m = intercept_model(y, d, P, mvpe1_t(log_chol(d)), 0);
  le::row_model_objective<le::distrib_list<mvpe1_t>> o(m, {});
  lo::optimizer_vector g("g", P);
  lo::dense_curvature_matrix H("H", P, P);

  const std::vector<double> x08 = {0.3, -0.2, 0.0, 0.0, 0.0, 0.8};
  const double v08 = o.value_gradient_curvature(vec(x08), g, H);
  CHECK(std::isfinite(v08));
  bool g08_finite = true;
  for (int j = 0; j < P; ++j) g08_finite = g08_finite && std::isfinite(g(j));
  CHECK(g08_finite);
  bool H08_all_finite = true;
  for (int i = 0; i < P; ++i)
    for (int j = 0; j < P; ++j) H08_all_finite = H08_all_finite && std::isfinite(H(i, j));
  CHECK_FALSE(H08_all_finite);

  const std::vector<double> x12 = {0.3, -0.2, 0.0, 0.0, 0.0, 1.2};
  const double v12 = o.value_gradient_curvature(vec(x12), g, H);
  CHECK(std::isfinite(v12));
  bool g12_finite = true;
  for (int j = 0; j < P; ++j) g12_finite = g12_finite && std::isfinite(g(j));
  CHECK(g12_finite);
  bool H12_all_finite = true;
  for (int i = 0; i < P; ++i)
    for (int j = 0; j < P; ++j) H12_all_finite = H12_all_finite && std::isfinite(H(i, j));
  CHECK(H12_all_finite);

  bool returned = false;
  bool threw_invalid = false;
  try {
    const auto rep = le::fit_inner(o, vec(x08), tight()).optimizer;
    returned = true;
    MESSAGE("mvpowerexp1 at location (b = 0.8): status ", static_cast<int>(rep.status), ", iterations ", rep.iterations,
            ", value ", rep.value);
    if (lo::optimizer_succeeded(rep.status)) CHECK(std::isfinite(rep.value));
  } catch (const std::invalid_argument& e) {
    threw_invalid = true;
    MESSAGE("mvpowerexp1 at location (b = 0.8): threw std::invalid_argument: ", std::string(e.what()));
  }
  const bool handled = returned || threw_invalid;
  CHECK(handled);
}
