// Parameter derivatives of unit_means_and_variances on vector laws against fourth-order central differences,
// including infinite-variance Student t units, per-unit multinomial trials, and NaN propagation.
#include <doctest/doctest.h>

#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/distrib/ordinal.hpp>
#include <laplace/engine/unit_law_operations.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using matrix = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;

const std::vector<double> asym_matrix{1.44, 0.52, 0.81, -0.35, 0.18, 0.36};

std::vector<double> matrix_params(const matrix& s, std::vector<double> extra = {}) {
  std::vector<double> par{1.1, -1.7, 0.4};
  par.resize(3 + static_cast<std::size_t>(s.n_params()));
  s.params_from_matrix(asym_matrix.data(), par.data() + 3);
  par.insert(par.end(), extra.begin(), extra.end());
  return par;
}

double diff_step(double p) { return p == 0.0 ? 1e-3 : 1e-3 * std::min(std::fabs(p), 1.0); }

// Checks unit_mean_and_variance_derivatives against fourth-order central differences of unit_means_and_variances,
// plus a unit with a NaN parameter that leaves the other units untouched.
void check_vector_derivatives(const std::string& name, const le::unit_law_operations& ops,
                              const le::row_distrib_instance& law, int d, const std::vector<double>& par,
                              const std::vector<double>& data_one = {}, double bound = 1e-8) {
  const int P = static_cast<int>(par.size());
  const double nan = std::numeric_limits<double>::quiet_NaN();

  le::unit_law_rows u;
  u.n_units = 3;
  for (int i = 0; i < 3; ++i) {
    u.parameters.insert(u.parameters.end(), par.begin(), par.end());
    if (!data_one.empty()) u.data.insert(u.data.end(), data_one.begin(), data_one.end());
  }
  u.parameters[static_cast<std::size_t>(P)] = nan;

  const auto dm = ops.unit_mean_and_variance_derivatives(law, u);
  const auto m0 = ops.unit_means_and_variances(law, u);
  const std::size_t row_stride = static_cast<std::size_t>(2 * d * P);
  REQUIRE(dm.size() == 3 * row_stride);
  REQUIRE(m0.size() == static_cast<std::size_t>(3 * 2 * d));

  // unit 1 has a NaN parameter and gives NaN everywhere; unit 2 matches unit 0
  for (std::size_t k = 0; k < row_stride; ++k) {
    CHECK(std::isnan(dm[row_stride + k]));
    CHECK(dm[2 * row_stride + k] == dm[k]);
  }

  // fourth-order central differences on unit 0
  le::unit_law_rows one;
  one.n_units = 1;
  one.parameters = par;
  one.data = data_one;
  std::vector<double> diff(row_stride, 0.0);
  std::vector<double> h_vec(static_cast<std::size_t>(P));
  for (int j = 0; j < P; ++j) {
    const double h = diff_step(par[static_cast<std::size_t>(j)]);
    h_vec[static_cast<std::size_t>(j)] = h;
    auto eval = [&](double delta) {
      le::unit_law_rows shifted = one;
      shifted.parameters[static_cast<std::size_t>(j)] += delta;
      return ops.unit_means_and_variances(law, shifted);
    };
    const auto mp1 = eval(h), mm1 = eval(-h), mp2 = eval(2.0 * h), mm2 = eval(-2.0 * h);
    for (int q = 0; q < 2 * d; ++q) {
      const auto qu = static_cast<std::size_t>(q);
      diff[static_cast<std::size_t>(q * P + j)] = (8.0 * (mp1[qu] - mm1[qu]) - (mp2[qu] - mm2[qu])) / (12.0 * h);
    }
  }

  double worst = 0.0;
  for (int q = 0; q < 2 * d; ++q) {
    double max_d = 0.0;
    for (int j = 0; j < P; ++j) max_d = std::max(max_d, std::fabs(diff[static_cast<std::size_t>(q * P + j)]));
    const double g = m0[static_cast<std::size_t>(q)];
    for (int j = 0; j < P; ++j) {
      const std::size_t idx = static_cast<std::size_t>(q * P + j);
      const double got = dm[idx], want = diff[idx];
      INFO("name = ", name, ", q = ", q, ", j = ", j, ", got = ", got, ", diff = ", want);
      REQUIRE(std::isfinite(got));
      REQUIRE(std::isfinite(want));
      const double scale = max_d + 1e-13 * std::fabs(g) / h_vec[static_cast<std::size_t>(j)];
      const double err = scale > 0.0 ? std::fabs(got - want) / scale : std::fabs(got - want);
      worst = std::max(worst, err);
    }
  }
  MESSAGE(name << " difference " << worst);
  CHECK(worst <= bound);
}

// Student t unit with nu = 1.8: finite mean derivatives (identity in mu, 0 elsewhere),
// variance derivatives in the matrix and nu not finite.
void check_student_infinite_variance(const le::unit_law_operations& ops, const le::row_distrib_instance& law,
                                     const std::vector<double>& par_nu18, int d) {
  const int P = static_cast<int>(par_nu18.size());
  le::unit_law_rows u;
  u.n_units = 1;
  u.parameters = par_nu18;
  const auto dm = ops.unit_mean_and_variance_derivatives(law, u);
  REQUIRE(dm.size() == static_cast<std::size_t>(2 * d * P));
  for (int k = 0; k < d; ++k) {
    for (int j = 0; j < P; ++j) CHECK(dm[static_cast<std::size_t>(k * P + j)] == (j == k ? 1.0 : 0.0));
    for (int j = 0; j < d; ++j) CHECK(dm[static_cast<std::size_t>((d + k) * P + j)] == 0.0);
    for (int j = d; j < P; ++j) CHECK_FALSE(std::isfinite(dm[static_cast<std::size_t>((d + k) * P + j)]));
  }
}

}  // namespace

TEST_CASE("engine unit law derivatives: mvgaussian1 and mvgaussian2") {
  const matrix s(3);
  const auto par = matrix_params(s);
  check_vector_derivatives("mvgaussian1", le::unit_law_operations_on<ld::mvgaussian1_distrib<matrix>>(),
                           le::make_row_distrib_instance(ld::mvgaussian1_distrib<matrix>(s)), 3, par);
  check_vector_derivatives("mvgaussian2", le::unit_law_operations_on<ld::mvgaussian2_distrib<matrix>>(),
                           le::make_row_distrib_instance(ld::mvgaussian2_distrib<matrix>(s)), 3, par);
}

TEST_CASE("engine unit law derivatives: mvstudent_t1 and mvstudent_t2") {
  const matrix s(3);
  const auto par = matrix_params(s, {5.5});
  const auto par18 = matrix_params(s, {1.8});

  const auto& ops1 = le::unit_law_operations_on<ld::mvstudent_t1_distrib<matrix>>();
  const auto law1 = le::make_row_distrib_instance(ld::mvstudent_t1_distrib<matrix>(s));
  check_vector_derivatives("mvstudent_t1", ops1, law1, 3, par);
  check_student_infinite_variance(ops1, law1, par18, 3);

  const auto& ops2 = le::unit_law_operations_on<ld::mvstudent_t2_distrib<matrix>>();
  const auto law2 = le::make_row_distrib_instance(ld::mvstudent_t2_distrib<matrix>(s));
  check_vector_derivatives("mvstudent_t2", ops2, law2, 3, par);
  check_student_infinite_variance(ops2, law2, par18, 3);
}

TEST_CASE("engine unit law derivatives: mvpowerexp1 and mvpowerexp2") {
  const matrix s(3);
  const auto par = matrix_params(s, {0.7});
  check_vector_derivatives("mvpowerexp1", le::unit_law_operations_on<ld::mvpowerexp1_distrib<matrix>>(),
                           le::make_row_distrib_instance(ld::mvpowerexp1_distrib<matrix>(s)), 3, par);
  check_vector_derivatives("mvpowerexp2", le::unit_law_operations_on<ld::mvpowerexp2_distrib<matrix>>(),
                           le::make_row_distrib_instance(ld::mvpowerexp2_distrib<matrix>(s)), 3, par);
}

TEST_CASE("engine unit law derivatives: dirichlet") {
  const std::vector<double> par{-0.4, 0.7, 0.2, 6.5};
  check_vector_derivatives("dirichlet", le::unit_law_operations_on<ld::dirichlet_distrib>(),
                           le::make_row_distrib_instance(ld::dirichlet_distrib(4)), 4, par);
}

TEST_CASE("engine unit law derivatives: multinomial") {
  const std::vector<double> par{-0.5, 0.8, 0.1};
  const auto& ops = le::unit_law_operations_on<ld::multinomial_distrib>();
  check_vector_derivatives("multinomial size=7", ops, le::make_row_distrib_instance(ld::multinomial_distrib(4, 7.0)),
                           4, par);

  const auto law_var = le::make_row_distrib_instance(ld::multinomial_distrib(4, 0.0));
  check_vector_derivatives("multinomial size=0", ops, law_var, 4, par, {5.0});

  // unit with 0 trials has 0 derivatives; unit with NaN trials has NaN derivatives
  const double nan = std::numeric_limits<double>::quiet_NaN();
  le::unit_law_rows u;
  u.n_units = 3;
  for (int i = 0; i < 3; ++i) u.parameters.insert(u.parameters.end(), par.begin(), par.end());
  u.data = {0.0, 9.0, nan};
  const auto dm = ops.unit_mean_and_variance_derivatives(law_var, u);
  const std::size_t stride = 2 * 4 * 3;
  REQUIRE(dm.size() == 3 * stride);
  for (std::size_t k = 0; k < stride; ++k) {
    CHECK(dm[k] == 0.0);
    CHECK(std::isfinite(dm[stride + k]));
    CHECK(std::isnan(dm[2 * stride + k]));
  }
}

TEST_CASE("engine unit law derivatives: ordinal") {
  const std::vector<double> par{-0.9, 0.2, 1.3};
  const auto& ops = le::unit_law_operations_on<ld::ordinal_distrib>();
  for (const auto comp :
       {ld::ordinal_comparison::cumulative, ld::ordinal_comparison::adjacent, ld::ordinal_comparison::sequential}) {
    const ld::ordinal_distrib law(4, comp, laplace::bijector::scalar_bijector_map::logit, false, 7.0);
    check_vector_derivatives("ordinal", ops, le::make_row_distrib_instance(law), 4, par);
  }
}
