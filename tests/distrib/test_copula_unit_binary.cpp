// Reference, probability-sum and host-check tests for Gaussian copulas with binary components.
#include "copula_unit_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_copula_censored.csv";
using corr = lp::unstructured_corr_pdmat;

using bin_one = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib,
                                              ld::bernoulli_distrib, ld::gamma1_distrib>;
using bin_two = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::bernoulli_distrib, ld::gamma1_distrib>;
using bin_only = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::bernoulli_distrib>;

const bin_one one_law(corr(3), {0, 1, 2});
const bin_two two_law(corr(3), {0, 1, 0});

// Units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_binary[6] = {4, 4, 10, 30, 30, 50};
constexpr double bound_binary_two[6] = {4, 6, 12, 10, 16, 60};
constexpr double bound_binary_cens[6] = {4, 6, 20, 60, 120, 500};

const double inf = std::numeric_limits<double>::infinity();
const double nan_ = std::numeric_limits<double>::quiet_NaN();

}  // namespace

TEST_CASE("copula unit binary: reference against mpmath, plain and censored") {
  copula_unit_test::check_copula_cases(one_law, "binary", "cov", bound_binary, file, true);
  copula_unit_test::check_copula_cases(two_law, "binary_two", "cov", bound_binary_two, file, true);
  copula_unit_test::check_copula_cases(ld::mv_censored_distrib<bin_one>(one_law), "binary", "cov", bound_binary, file);
  copula_unit_test::check_copula_cases(ld::mv_censored_distrib<bin_two>(two_law), "binary_two", "cov", bound_binary_two,
                                       file);
  copula_unit_test::check_copula_cases(ld::mv_censored_distrib<bin_two>(two_law), "binary_cens", "cov",
                                       bound_binary_cens, file);
}

TEST_CASE("copula unit binary: three Bernoulli components sum to 1 with marginal means mu_k") {
  const bin_only law(corr(3), {0, 0, 0});
  const double mu[3] = {0.3, 0.55, 0.8};
  const double par[6] = {mu[0], mu[1], mu[2], 0.4, -0.3, 0.6};
  std::vector<double> w(law.state_size());
  const auto st = law.theta_state(nullptr, w.data());

  double total = 0.0;
  double marg[3] = {0.0, 0.0, 0.0};
  for (int mask = 0; mask < 8; ++mask) {
    const double y[3] = {static_cast<double>((mask >> 0) & 1), static_cast<double>((mask >> 1) & 1),
                         static_cast<double>((mask >> 2) & 1)};
    const double p = std::exp(law.logpdf(st, y, par));
    total += p;
    for (int k = 0; k < 3; ++k)
      if (y[k] == 1.0) marg[k] += p;
  }
  CHECK(std::fabs(total - 1.0) <= 1e-13);
  for (int k = 0; k < 3; ++k) CHECK(std::fabs(marg[k] - mu[k]) <= 1e-13);
}

TEST_CASE("copula unit binary: invalid values and NaN without may_miss give -inf") {
  const bin_only law(corr(3), {0, 0, 0});
  const double par[6] = {0.3, 0.55, 0.8, 0.4, -0.3, 0.6};
  std::vector<double> w(law.state_size());
  const auto st = law.theta_state(nullptr, w.data());

  const double y_half[3] = {0.5, 0.0, 1.0};
  const double y_two[3] = {2.0, 0.0, 1.0};
  const double y_nan[3] = {nan_, 0.0, 1.0};
  CHECK(law.logpdf(st, y_half, par) == -inf);
  CHECK(law.logpdf(st, y_two, par) == -inf);
  CHECK(law.logpdf(st, y_nan, par) == -inf);
}

TEST_CASE("copula unit binary: host checks, discrete refusal and logpdf_dy_dk") {
  const bin_only law3(corr(3), {0, 0, 0});
  const bin_only law4(corr(4), {0, 0, 0, 0});
  auto message = [](const bin_only& law, const std::vector<double>& r, int size) {
    try {
      law.check_records(static_cast<int>(r.size()) / size, size, r.data(), nullptr);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  CHECK(message(law3, {0.0, 1.0, 0.0, 0.5, 1.0, 0.0}, 3).find("not one of the component's law") != std::string::npos);
  CHECK(message(law4, {0.0, 1.0, 0.0, 1.0}, 4)
            .find("has 4 components known on one side only, censored or binary; at most 3 are admitted") !=
        std::string::npos);
  CHECK(message(law3, {0.0, 1.0, 0.0, nan_, 1.0, 0.0}, 3) == "");

  using po_cop = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::poisson_distrib, ld::gaussian1_distrib>;
  std::string msg;
  try {
    const po_cop bad(corr(2), {0, 1});
    (void)bad;
  } catch (const std::invalid_argument& e) {
    msg = e.what();
  }
  CHECK(msg.find("more than two values") != std::string::npos);

  const double par[6] = {0.3, 0.55, 0.8, 0.4, -0.3, 0.6};
  const double y[3] = {0.0, 1.0, 1.0};
  std::vector<double> st_w(law3.state_size()), sc_w(law3.scratch_size()), out(3, 0.0);
  CHECK_FALSE(law3.template logpdf_dy_dk<1, 0>(law3.theta_state(nullptr, st_w.data()), y, par, nullptr, out.data(),
                                               sc_w.data()));
}
