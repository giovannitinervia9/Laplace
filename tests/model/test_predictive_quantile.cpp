// The quantiles of a law whose parameters have a Gaussian law on the scale of their links: against mpmath values
// (tools/reference/model_predictive_quantile.py), the closed form of a Gaussian response with a known standard deviation, and
// the plain quantiles where nothing is uncertain.
#include <doctest/doctest.h>

#include "../../src/model/after_fit/predictive_quantile.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/unit_law_operations.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lm = laplace::model;
using lm::detail_fit::numbers;
using lm::detail_fit::predictive_quantiles;
using lm::detail_fit::predictive_quantiles_of;
using lm::detail_fit::uncertain_laws;

namespace {

constexpr double infinite = std::numeric_limits<double>::infinity();

struct parameter_kind {
  lm::map_description link = lm::identity_map();
  double lower = -infinite, upper = infinite;
};
const parameter_kind real{}, positive{lm::map_description{"log", {}}, 0.0, infinite};

// One row: the centres and the covariance on the scale of the links.
struct uncertain_row {
  numbers centre, covariance;
};

template <class D>
uncertain_laws laws_of(const D& law, const std::vector<parameter_kind>& kinds, const std::vector<uncertain_row>& rows) {
  uncertain_laws out{.operations = &le::unit_law_operations_on<D>(), .law = le::make_row_distrib_instance(law)};
  out.units.n_units = static_cast<int>(rows.size());
  for (const parameter_kind& k : kinds) {
    out.link.push_back(k.link), out.lower.push_back(k.lower), out.upper.push_back(k.upper);
    out.value.emplace_back();
  }
  for (const uncertain_row& r : rows) {
    for (std::size_t j = 0; j < kinds.size(); ++j) {
      out.value[j].push_back(r.centre[j]);
      out.units.parameters.push_back(lm::link_value(kinds[j].link, r.centre[j]).value);
    }
    out.covariance.insert(out.covariance.end(), r.covariance.begin(), r.covariance.end());
  }
  return out;
}

numbers diagonal(const numbers& variances) {
  const std::size_t n = variances.size();
  numbers v(n * n, 0.0);
  for (std::size_t j = 0; j < n; ++j) v[j * n + j] = variances[j];
  return v;
}

void check_error(const std::string& what, double error, double bound) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-50s %.3g\n", what.c_str(), error);
  CAPTURE(what);
  CHECK(error <= bound);
}

// The rows of a case in the reference file. A bound of 0: the quantile is a whole number.
template <class D>
void check_case(const std::string& name, const D& law, const std::vector<parameter_kind>& kinds, const uncertain_row& row,
                double bound) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_predictive_quantile.csv");
  REQUIRE(in.good());
  const uncertain_laws laws = laws_of(law, kinds, {row});
  int found = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind(name + ",", 0) != 0) continue;
    const std::size_t comma = line.find(',', name.size() + 1);
    const double p = std::strtod(line.c_str() + name.size() + 1, nullptr), q = std::strtod(line.c_str() + comma + 1, nullptr);
    const predictive_quantiles got = predictive_quantiles_of(laws, p);
    CAPTURE(name);
    CAPTURE(p);
    CHECK(got.because[0].empty());
    if (bound == 0.0 || q == 0.0) CHECK(got.value[0] == q);
    else check_error(name + " at " + std::to_string(p), std::fabs(got.value[0] - q) / std::fmax(1.0, std::fabs(q)), bound);
    ++found;
  }
  CHECK(found >= 2);
}

const numbers gamma_covariance{0.01, 0.005, 0.005, 0.04};
const uncertain_row gamma_row{{std::log(2.0), std::log(0.5)}, gamma_covariance};

}  // namespace

TEST_CASE("predictive quantiles: against high-precision integrals") {
  check_case("gaussian", ld::gaussian1_distrib{}, {real, positive}, {{1.5, std::log(0.8)}, {0.04, 0.01, 0.01, 0.0225}}, 1e-7);
  check_case("gamma", ld::gamma1_distrib{}, {positive, positive}, gamma_row, 1e-9);
  check_case("poisson", ld::poisson_distrib{}, {positive}, {{std::log(3.7)}, {0.09}}, 0.0);
  check_case("poisson_wide", ld::poisson_distrib{}, {positive}, {{std::log(250.0)}, {1.0}}, 0.0);
  check_case("adjusted_gamma", ld::zero_adjusted(ld::gamma1_distrib{1.0, 1.0}, 0.0), {positive, positive, real},
             {{gamma_row.centre[0], gamma_row.centre[1], -1.4}, {0.01, 0.005, 0.0, 0.005, 0.04, 0.0, 0.0, 0.0, 0.09}}, 1e-8);
  check_case("mixture", ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>{}, {real, positive, real, positive, real},
             {{0.0, 0.0, 3.0, -0.5, 0.3}, diagonal({0.01, 0.0225, 0.01, 0.0225, 0.04})}, 1e-5);
}

TEST_CASE("predictive quantiles: a Gaussian response with a known standard deviation") {
  std::vector<uncertain_row> rows;
  const numbers errors{0.01, 0.3, 1.0, 10.0, 100.0};
  for (const double s : errors) rows.push_back({{0.7, 0.0}, diagonal({s * s, 0.0})});
  const uncertain_laws laws = laws_of(ld::gaussian1_distrib{}, {real, positive}, rows);
  for (const double p : {1e-10, 0.025, 0.5, 0.975, 1.0 - 1e-10}) {
    const predictive_quantiles got = predictive_quantiles_of(laws, p);
    for (std::size_t i = 0; i < errors.size(); ++i) {
      const double scale = std::sqrt(1.0 + errors[i] * errors[i]);
      check_error("error " + std::to_string(errors[i]) + " at " + std::to_string(p),
                  std::fabs(got.value[i] - 0.7 - scale * laplace::math::Phi_inv(p)) / scale, 1e-7);
    }
  }
}

TEST_CASE("predictive quantiles: nothing uncertain gives the quantile of the law") {
  const auto check = [](const auto& law, const std::vector<parameter_kind>& kinds, const numbers& centre) {
    const uncertain_laws laws = laws_of(law, kinds, {{centre, numbers(centre.size() * centre.size(), 0.0)}});
    for (const double p : {0.0, 1e-10, 0.025, 0.5, 0.999, 1.0})
      CHECK(predictive_quantiles_of(laws, p).value == laws.operations->unit_quantiles(laws.law, laws.units, {p}));
  };
  check(ld::gaussian1_distrib{}, {real, positive}, {1.5, -0.2});
  check(ld::gamma1_distrib{}, {positive, positive}, {0.7, -0.7});
  check(ld::poisson_distrib{}, {positive}, {1.3});
  check(ld::zero_adjusted(ld::gamma1_distrib{1.0, 1.0}, 0.0), {positive, positive, real}, {0.7, -0.7, -1.4});

  // at 0 and 1 the ends of the support, also where the parameters are uncertain
  const uncertain_laws poisson = laws_of(ld::poisson_distrib{}, {positive}, {{{1.3}, {0.1}}});
  CHECK(predictive_quantiles_of(poisson, 0.0).value[0] == 0.0);
  CHECK(predictive_quantiles_of(poisson, 1.0).value[0] == infinite);
}

TEST_CASE("predictive quantiles: rows without one") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // a standard deviation without a link, close enough to zero for its uncertainty to pass it in the second row
  const parameter_kind plain_scale{lm::identity_map(), 0.0, infinite};
  const uncertain_laws laws = laws_of(ld::gaussian1_distrib{}, {real, plain_scale},
                                      {{{0.0, 1.0}, {0.01, nan, nan, 0.01}},
                                       {{0.0, 1.0}, diagonal({0.01, 0.25})},
                                       {{0.0, 1.0}, diagonal({0.01, 0.0001})}});
  const predictive_quantiles got = predictive_quantiles_of(laws, 0.9);
  CHECK(std::isnan(got.value[0]));
  CHECK(got.because[0].empty());
  CHECK(std::isnan(got.value[1]));
  CHECK(got.because[1].find("domain") != std::string::npos);
  CHECK(std::isfinite(got.value[2]));
  CHECK(got.because[2].empty());

  const uncertain_laws wild = laws_of(ld::gamma1_distrib{}, {positive, positive}, {{{0.0, 0.0}, diagonal({400.0, 400.0})}});
  const predictive_quantiles none = predictive_quantiles_of(wild, 0.9);
  CHECK((std::isnan(none.value[0]) ? !none.because[0].empty() : none.because[0].empty()));
}

TEST_CASE("predictive quantiles: a Poisson response known to be from 1 to 10") {
  const double centre = std::log(3.7), error = 0.3;
  uncertain_laws laws = laws_of(ld::poisson_distrib{}, {positive}, {{{centre}, {error * error}}});
  laws.units.window = {0.0, 10.0};
  numbers cdf(11, 0.0);  // E[F(k)], from the definition
  double total = 0.0;
  for (int i = -160; i <= 160; ++i) {
    const double z = i / 16.0, mean = std::exp(centre + error * z), w = std::exp(-0.5 * z * z);
    numbers mass(11, 0.0);
    double term = 1.0, sum = 0.0;
    for (std::size_t k = 1; k <= 10; ++k) term *= mean / static_cast<double>(k), sum += term, mass[k] = sum;
    for (std::size_t k = 1; k <= 10; ++k) cdf[k] += w * mass[k] / sum;
    total += w;
  }
  for (const double p : {0.025, 0.5, 0.975}) {
    std::size_t k = 1;
    while (cdf[k] / total < p) ++k;
    CHECK(predictive_quantiles_of(laws, p).value[0] == static_cast<double>(k));
  }
}

TEST_CASE("predictive quantiles: many rows together are the rows one by one") {
  std::vector<uncertain_row> rows;
  for (int i = 0; i < 40; ++i) {
    const double a = 0.02 + 0.01 * i, b = 0.3 - 0.005 * i, rho = 0.04 * (i - 20);
    rows.push_back({{0.1 * i - 2.0, 0.5 - 0.05 * i}, {a * a, rho * a * b, rho * a * b, b * b}});
  }
  const predictive_quantiles together = predictive_quantiles_of(laws_of(ld::gamma1_distrib{}, {positive, positive}, rows), 0.975);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    CAPTURE(i);
    CHECK(std::isfinite(together.value[i]));
    CHECK(predictive_quantiles_of(laws_of(ld::gamma1_distrib{}, {positive, positive}, {rows[i]}), 0.975).value[0] ==
          together.value[i]);
  }
}

TEST_CASE("predictive quantiles: a covariance of lower rank") {
  const auto at = [](double rho) {
    const double v = 0.05 * 0.05;
    return predictive_quantiles_of(
               laws_of(ld::gaussian1_distrib{}, {real, positive}, {{{0.0, 0.0}, {v, rho * v, rho * v, v}}}), 0.975)
        .value[0];
  };
  CHECK(std::isfinite(at(1.0)));
  CHECK(std::fabs(at(1.0 - 1e-15) - at(1.0)) <= 1e-6);
}
