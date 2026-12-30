// Consistency checks of distributions with planted mistakes (laplace::model::check_law).
#include "check_law_common.hpp"

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/model_error.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>

namespace check_law_wrong_test {

enum class mistake {
  none,
  constant,
  derivative,
  response,
  information,
  information_derivative,
  cumulative,
  cumulative_derivative,
  quantile,
  mean,
  variance_derivative,
  draws
};

struct wrong_gaussian {
  double mu = 0.0;
  double sigma = 1.0;
  mistake wrong = mistake::none;
  int order = 0;
  double factor = 1.0;

  static constexpr ld::distrib_kind kind = ld::gaussian1_distrib::kind;
  static constexpr int n_params = ld::gaussian1_distrib::n_params;
  static constexpr int y_regularity = ld::gaussian1_distrib::y_regularity;
  static constexpr ld::distrib_param_info params[2] = {ld::gaussian1_distrib::params[0],
                                                       ld::gaussian1_distrib::params[1]};

  LAPLACE_HD ld::gaussian1_distrib right() const { return {mu, sigma}; }
  LAPLACE_HD ld::gaussian1_distrib cum_law() const {
    return {mu, wrong == mistake::cumulative ? 1.1 * sigma : sigma};
  }

  LAPLACE_HD double logpdf(double y) const {
    return right().logpdf(y) + (wrong == mistake::constant ? 0.1 : 0.0);
  }

  template <int K>
  LAPLACE_HD ld::sym_tensor<2, K> logpdf_dk(double y) const {
    ld::sym_tensor<2, K> t = right().template logpdf_dk<K>(y);
    if (wrong == mistake::derivative && K == order) t[K] *= factor;
    return t;
  }

  LAPLACE_HD ld::sym_tensor<2, 1> logpdf_d1(double y) const { return logpdf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<2, 2> logpdf_d2(double y) const { return logpdf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<2, 3> logpdf_d3(double y) const { return logpdf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<2, 4> logpdf_d4(double y) const { return logpdf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<2, 5> logpdf_d5(double y) const { return logpdf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<2, 6> logpdf_d6(double y) const { return logpdf_dk<6>(y); }

  template <int J, int K>
  LAPLACE_HD ld::sym_tensor<2, K> logpdf_dy_dk(double y) const {
    ld::sym_tensor<2, K> t = right().template logpdf_dy_dk<J, K>(y);
    if (wrong == mistake::response && J >= 1 && K == 0 && J + K == order) t[0] *= factor;
    return t;
  }

  LAPLACE_HD ld::sym_tensor<2, 2> expected_info() const {
    ld::sym_tensor<2, 2> t = right().expected_info();
    if (wrong == mistake::information) t[2] *= factor;
    return t;
  }

  template <int K>
  LAPLACE_HD ld::expected_info_tensor<2, K> expected_info_dk() const {
    ld::expected_info_tensor<2, K> t = right().template expected_info_dk<K>();
    if (wrong == mistake::information_derivative && K == order) t.pair[2][K] *= factor;
    return t;
  }

  LAPLACE_HD ld::expected_info_tensor<2, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  LAPLACE_HD ld::expected_info_tensor<2, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  LAPLACE_HD ld::expected_info_tensor<2, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  LAPLACE_HD ld::expected_info_tensor<2, 4> expected_info_d4() const { return expected_info_dk<4>(); }

  LAPLACE_HD double cdf(double y) const { return cum_law().cdf(y); }
  LAPLACE_HD double ccdf(double y) const { return cum_law().ccdf(y); }
  LAPLACE_HD double log_cdf(double y) const { return cum_law().log_cdf(y); }
  LAPLACE_HD double log_ccdf(double y) const { return cum_law().log_ccdf(y); }

  LAPLACE_HD double quantile(double p) const {
    const ld::gaussian1_distrib d = wrong == mistake::quantile ? ld::gaussian1_distrib{mu, 1.1 * sigma} : right();
    return d.quantile(p);
  }

  template <int K>
  LAPLACE_HD ld::sym_tensor<2, K> log_cdf_dk(double y) const {
    ld::sym_tensor<2, K> t = right().template log_cdf_dk<K>(y);
    if (wrong == mistake::cumulative_derivative && K == order) t[0] *= factor;
    return t;
  }

  template <int K>
  LAPLACE_HD ld::sym_tensor<2, K> log_ccdf_dk(double y) const {
    return right().template log_ccdf_dk<K>(y);
  }

  LAPLACE_HD ld::sym_tensor<2, 1> log_cdf_d1(double y) const { return log_cdf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<2, 2> log_cdf_d2(double y) const { return log_cdf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<2, 3> log_cdf_d3(double y) const { return log_cdf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<2, 4> log_cdf_d4(double y) const { return log_cdf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<2, 5> log_cdf_d5(double y) const { return log_cdf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<2, 6> log_cdf_d6(double y) const { return log_cdf_dk<6>(y); }

  LAPLACE_HD ld::sym_tensor<2, 1> log_ccdf_d1(double y) const { return log_ccdf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<2, 2> log_ccdf_d2(double y) const { return log_ccdf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<2, 3> log_ccdf_d3(double y) const { return log_ccdf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<2, 4> log_ccdf_d4(double y) const { return log_ccdf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<2, 5> log_ccdf_d5(double y) const { return log_ccdf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<2, 6> log_ccdf_d6(double y) const { return log_ccdf_dk<6>(y); }

  LAPLACE_HD double support_lower() const { return right().support_lower(); }
  LAPLACE_HD double support_upper() const { return right().support_upper(); }
  LAPLACE_HD double center() const { return right().center(); }
  LAPLACE_HD double scale() const { return right().scale(); }

  LAPLACE_HD ld::distrib_mean_variance mean_and_variance() const {
    ld::distrib_mean_variance mv = right().mean_and_variance();
    if (wrong == mistake::mean) mv.mean += 0.01;
    return mv;
  }

  LAPLACE_HD ld::distrib_mean_variance_d1<2> mean_and_variance_d1() const {
    ld::distrib_mean_variance_d1<2> d = right().mean_and_variance_d1();
    if (wrong == mistake::variance_derivative) d.variance[1] *= factor;
    return d;
  }

  LAPLACE_HD ld::distrib_kinks param_kinks(int j, double y) const { return right().param_kinks(j, y); }
  LAPLACE_HD ld::distrib_kinks y_kinks() const { return right().y_kinks(); }

  LAPLACE_HD double rng(std::uint64_t seed, std::uint64_t index) const {
    ld::counter_uniform_source g{seed, index};
    const double s = wrong == mistake::draws ? 1.2 * sigma : sigma;
    return mu + s * laplace::math::Phi_inv(ld::open_unit_uniform(g));
  }

  LAPLACE_HD wrong_gaussian at_unit(const double* theta, const double*) const {
    return {theta[0], theta[1], wrong, order, factor};
  }
  std::array<double, 2> param_values() const { return {mu, sigma}; }
};

struct wrong_poisson {
  double mu = 1.0;
  mistake wrong = mistake::none;
  int order = 0;
  double factor = 1.0;

  static constexpr ld::distrib_kind kind = ld::poisson_distrib::kind;
  static constexpr int n_params = ld::poisson_distrib::n_params;
  static constexpr bool expected_info_support_free = ld::poisson_distrib::expected_info_support_free;
  static constexpr ld::distrib_param_info params[1] = {ld::poisson_distrib::params[0]};

  LAPLACE_HD ld::poisson_distrib right() const { return {mu}; }
  LAPLACE_HD ld::poisson_distrib cum_law() const {
    return {wrong == mistake::cumulative ? 1.1 * mu : mu};
  }

  LAPLACE_HD double logpmf(double y) const {
    return right().logpmf(y) - (wrong == mistake::constant ? 0.1 : 0.0);
  }

  template <int K>
  LAPLACE_HD ld::sym_tensor<1, K> logpmf_dk(double y) const {
    ld::sym_tensor<1, K> t = right().template logpmf_dk<K>(y);
    if (wrong == mistake::derivative && K == order) t[0] *= factor;
    return t;
  }

  LAPLACE_HD ld::sym_tensor<1, 1> logpmf_d1(double y) const { return logpmf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<1, 2> logpmf_d2(double y) const { return logpmf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<1, 3> logpmf_d3(double y) const { return logpmf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<1, 4> logpmf_d4(double y) const { return logpmf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<1, 5> logpmf_d5(double y) const { return logpmf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<1, 6> logpmf_d6(double y) const { return logpmf_dk<6>(y); }

  LAPLACE_HD ld::sym_tensor<1, 2> expected_info() const { return right().expected_info(); }

  template <int K>
  LAPLACE_HD ld::expected_info_tensor<1, K> expected_info_dk() const {
    return right().template expected_info_dk<K>();
  }

  LAPLACE_HD ld::expected_info_tensor<1, 1> expected_info_d1() const { return expected_info_dk<1>(); }
  LAPLACE_HD ld::expected_info_tensor<1, 2> expected_info_d2() const { return expected_info_dk<2>(); }
  LAPLACE_HD ld::expected_info_tensor<1, 3> expected_info_d3() const { return expected_info_dk<3>(); }
  LAPLACE_HD ld::expected_info_tensor<1, 4> expected_info_d4() const { return expected_info_dk<4>(); }

  LAPLACE_HD double cdf(double y) const { return cum_law().cdf(y); }
  LAPLACE_HD double ccdf(double y) const { return cum_law().ccdf(y); }
  LAPLACE_HD double log_cdf(double y) const { return cum_law().log_cdf(y); }
  LAPLACE_HD double log_ccdf(double y) const { return cum_law().log_ccdf(y); }

  template <int K>
  LAPLACE_HD ld::sym_tensor<1, K> log_cdf_dk(double y) const {
    return right().template log_cdf_dk<K>(y);
  }

  template <int K>
  LAPLACE_HD ld::sym_tensor<1, K> log_ccdf_dk(double y) const {
    return right().template log_ccdf_dk<K>(y);
  }

  LAPLACE_HD ld::sym_tensor<1, 1> log_cdf_d1(double y) const { return log_cdf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<1, 2> log_cdf_d2(double y) const { return log_cdf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<1, 3> log_cdf_d3(double y) const { return log_cdf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<1, 4> log_cdf_d4(double y) const { return log_cdf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<1, 5> log_cdf_d5(double y) const { return log_cdf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<1, 6> log_cdf_d6(double y) const { return log_cdf_dk<6>(y); }

  LAPLACE_HD ld::sym_tensor<1, 1> log_ccdf_d1(double y) const { return log_ccdf_dk<1>(y); }
  LAPLACE_HD ld::sym_tensor<1, 2> log_ccdf_d2(double y) const { return log_ccdf_dk<2>(y); }
  LAPLACE_HD ld::sym_tensor<1, 3> log_ccdf_d3(double y) const { return log_ccdf_dk<3>(y); }
  LAPLACE_HD ld::sym_tensor<1, 4> log_ccdf_d4(double y) const { return log_ccdf_dk<4>(y); }
  LAPLACE_HD ld::sym_tensor<1, 5> log_ccdf_d5(double y) const { return log_ccdf_dk<5>(y); }
  LAPLACE_HD ld::sym_tensor<1, 6> log_ccdf_d6(double y) const { return log_ccdf_dk<6>(y); }

  LAPLACE_HD double support_lower() const { return right().support_lower(); }
  LAPLACE_HD double support_upper() const { return right().support_upper(); }
  LAPLACE_HD double center() const { return right().center(); }
  LAPLACE_HD double scale() const { return right().scale(); }

  LAPLACE_HD ld::distrib_mean_variance mean_and_variance() const { return right().mean_and_variance(); }
  LAPLACE_HD ld::distrib_mean_variance_d1<1> mean_and_variance_d1() const { return right().mean_and_variance_d1(); }
  LAPLACE_HD ld::distrib_kinks param_kinks(int j, double y) const { return right().param_kinks(j, y); }

  LAPLACE_HD wrong_poisson at_unit(const double* theta, const double*) const {
    return {theta[0], wrong, order, factor};
  }
  std::array<double, 1> param_values() const { return {mu}; }
};

static_assert(std::is_trivially_copyable_v<wrong_gaussian>);
static_assert(std::is_trivially_copyable_v<wrong_poisson>);

template <class D>
std::string caught(const D& law, const std::string& check, const std::string& part) {
  std::string last_step;
  try {
    lm::check_law("tested", lm::checkable_law_of<D>(law),
                  [&](const std::string& name) { last_step = name; });
  } catch (const lm::model_error& error) {
    const std::string text = error.what();
    INFO(text);
    CHECK(error.code() == lm::model_error_code::law_check_failed);
    CHECK(text.find("`tested`") != std::string::npos);
    CHECK(text.find(check) != std::string::npos);
    CHECK(text.find(part) != std::string::npos);
    CHECK(last_step == check);
    return text;
  }
  FAIL("check_law did not fail; expected: " << check);
  return {};
}

}  // namespace check_law_wrong_test

using check_law_wrong_test::caught;
using check_law_wrong_test::mistake;
using check_law_wrong_test::wrong_gaussian;
using check_law_wrong_test::wrong_poisson;

TEST_CASE("check law: the law that carries no mistake") {
  check_right<wrong_gaussian>();
  check_right<wrong_poisson>("the quantiles; the first derivatives of the quantiles; the draws");
}

TEST_CASE("check law: wrong normalising constant") {
  caught(wrong_gaussian{0.0, 1.0, mistake::constant, 0, 1.0}, "the density", "must be 1");
  caught(wrong_poisson{1.0, mistake::constant, 0, 1.0}, "the probabilities", "must be 1");
}

TEST_CASE("check law: wrong parameter derivatives of the log-density") {
  for (int k = 1; k <= 6; ++k) {
    const std::string check = "the derivatives of order " + std::to_string(k) + " of the log-density in the parameters";
    for (double factor : {-1.0, 1.01}) {
      caught(wrong_gaussian{0.0, 1.0, mistake::derivative, k, factor}, check, "`sigma`");
      caught(wrong_poisson{1.0, mistake::derivative, k, factor}, check, "`mu`");
    }
  }
}

TEST_CASE("check law: wrong response derivatives of the log-density") {
  for (int t = 1; t <= 2; ++t) {
    const std::string check =
        "the derivatives of total order " + std::to_string(t) + " of the log-density, in the response too";
    caught(wrong_gaussian{0.0, 1.0, mistake::response, t, 1.01}, check, "the response");
  }
}

TEST_CASE("check law: wrong expected information and its derivatives") {
  caught(wrong_gaussian{0.0, 1.0, mistake::information, 0, 1.01}, "the expected information", "`sigma`");
  for (int k = 1; k <= 4; ++k) {
    const std::string check = "the derivatives of order " + std::to_string(k) + " of the expected information";
    caught(wrong_gaussian{0.0, 1.0, mistake::information_derivative, k, 1.01}, check, "`sigma`");
  }
}

TEST_CASE("check law: wrong cumulative function and its derivatives") {
  caught(wrong_gaussian{0.0, 1.0, mistake::cumulative, 0, 1.0}, "the cumulative function", "it");
  caught(wrong_poisson{1.0, mistake::cumulative, 0, 1.0}, "the cumulative function", "it");
  for (int k = 1; k <= 6; ++k) {
    const std::string check = "the derivatives of order " + std::to_string(k) +
                              " of the logarithms of the cumulative function and of its complement";
    caught(wrong_gaussian{0.0, 1.0, mistake::cumulative_derivative, k, 1.01}, check, "`mu`");
  }
}

TEST_CASE("check law: wrong quantiles, moments and draws") {
  struct item {
    mistake wrong;
    double factor;
    const char* check;
    const char* part;
  };
  const item items[] = {
      {mistake::quantile, 1.0, "the quantiles", "probability"},
      {mistake::mean, 1.0, "the mean and the variance", "mean"},
      {mistake::variance_derivative, 1.01, "the first derivatives of the mean and the variance", "`sigma`"},
      {mistake::draws, 1.0, "the draws", "20000 draws"},
  };
  for (const item& it : items) {
    caught(wrong_gaussian{0.0, 1.0, it.wrong, 0, it.factor}, it.check, it.part);
  }
}

TEST_CASE("check law: the text of a failure has the place and the two numbers") {
  const std::string text = caught(wrong_gaussian{0.0, 1.0, mistake::derivative, 2, -1.0},
                                  "the derivatives of order 2 of the log-density in the parameters", "`sigma`");
  INFO(text);
  CHECK(text.find("mu = 0") != std::string::npos);
  CHECK(text.find("sigma = 1") != std::string::npos);
  CHECK(text.find("response") != std::string::npos);
  CHECK(text.find("the differences of the function of one order less") != std::string::npos);
}
