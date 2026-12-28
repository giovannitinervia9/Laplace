// Every law with a closed mean_and_variance_d1() member against fourth-order central differences
// of mean_and_variance() and against the generic integral or sum route.
#include <doctest/doctest.h>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/generic_moments.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {

namespace ld = laplace::distrib;

// Hides mean_and_variance_d1() so distrib_mean_and_variance_d1() takes the integral or sum route.
template <class D>
struct by_integral : D {
  void mean_and_variance_d1() const = delete;
};

template <class D>
void check_one(const char* name, const D& d) {
  static_assert(ld::declares_mean_and_variance_d1<D>);
  static_assert(!ld::declares_mean_and_variance_d1<by_integral<D>>);
  constexpr int P = D::n_params;

  const auto got = d.mean_and_variance_d1();
  const auto integ = ld::distrib_mean_and_variance_d1(by_integral<D>{d});
  const std::array<double, P> p = ld::distrib_param_values(d);

  double diff_m[P], diff_v[P];
  for (int j = 0; j < P; ++j) {
    const double h = p[j] == 0.0 ? 1e-3 : 1e-3 * std::min(std::fabs(p[j]), 1.0);
    const auto eval = [&](double delta) {
      auto q = p;
      q[j] += delta;
      return ld::distrib_with_params(d, q.data()).mean_and_variance();
    };
    const auto p1 = eval(h), m1 = eval(-h), p2 = eval(2.0 * h), m2 = eval(-2.0 * h);
    diff_m[j] = (8.0 * (p1.mean - m1.mean) - (p2.mean - m2.mean)) / (12.0 * h);
    diff_v[j] = (8.0 * (p1.variance - m1.variance) - (p2.variance - m2.variance)) / (12.0 * h);
  }

  double scale_m = 0.0, scale_v = 0.0;
  for (int j = 0; j < P; ++j) {
    scale_m = std::max(scale_m, std::fabs(got.mean[j]));
    scale_v = std::max(scale_v, std::fabs(got.variance[j]));
  }
  for (int j = 0; j < P; ++j) {
    INFO("law = ", std::string(name), ", j = ", j);
    REQUIRE(std::isfinite(got.mean[j]));
    REQUIRE(std::isfinite(got.variance[j]));
    REQUIRE(std::isfinite(integ.mean[j]));
    REQUIRE(std::isfinite(integ.variance[j]));
    CHECK(std::fabs(got.mean[j] - diff_m[j]) <= 1e-9 * scale_m);
    CHECK(std::fabs(got.variance[j] - diff_v[j]) <= 1e-9 * scale_v);
    CHECK(std::fabs(got.mean[j] - integ.mean[j]) <= 1e-8 * scale_m);
    CHECK(std::fabs(got.variance[j] - integ.variance[j]) <= 1e-8 * scale_v);
  }
}

template <class D>
void check_pair(const char* name, const D& a, const D& b) {
  check_one(name, a);
  check_one(name, b);
}

}  // namespace

TEST_CASE("distrib moment derivatives: continuous") {
  check_pair("beta", ld::beta_distrib{0.3, 4.0}, ld::beta_distrib{0.75, 12.0});
  check_pair("chisq", ld::chisq_distrib{3.5}, ld::chisq_distrib{11.0});
  check_pair("exponential", ld::exponential_distrib{0.7}, ld::exponential_distrib{4.2});
  check_pair("gamma1", ld::gamma1_distrib{2.0, 0.3}, ld::gamma1_distrib{5.5, 1.4});
  check_pair("gamma2", ld::gamma2_distrib{2.0, 1.2}, ld::gamma2_distrib{4.5, 6.0});
  check_pair("gaussian1", ld::gaussian1_distrib{-1.2, 0.8}, ld::gaussian1_distrib{2.5, 1.9});
  check_pair("gaussian2", ld::gaussian2_distrib{-0.5, 0.64}, ld::gaussian2_distrib{3.0, 4.5});
  check_pair("gaussian3", ld::gaussian3_distrib{0.4, 1.5}, ld::gaussian3_distrib{-2.0, 0.4});
  check_pair("gumbel", ld::gumbel_distrib{0.5, 1.3}, ld::gumbel_distrib{-2.0, 0.6});
  check_pair("invgauss", ld::invgauss_distrib{1.8, 0.4}, ld::invgauss_distrib{3.5, 0.9});
  check_pair("laplace1", ld::laplace1_distrib{-0.7, 1.2}, ld::laplace1_distrib{2.1, 0.5});
  check_pair("laplace2", ld::laplace2_distrib{0.3, 0.8}, ld::laplace2_distrib{-1.5, 2.2});
  check_pair("logistic", ld::logistic_distrib{0.6, 1.1}, ld::logistic_distrib{-1.8, 0.7});
  check_pair("lognormal1", ld::lognormal1_distrib{0.3, 0.4}, ld::lognormal1_distrib{-0.5, 0.25});
  check_pair("lognormal2", ld::lognormal2_distrib{2.0, 0.8}, ld::lognormal2_distrib{0.7, 0.3});
  check_pair("powerexp", ld::powerexp_distrib{0.5, 1.3, 1.5}, ld::powerexp_distrib{-1.0, 0.8, 2.5});
  check_pair("pseudohuber", ld::pseudohuber_distrib{0.4, 1.2, 2.0}, ld::pseudohuber_distrib{-1.1, 0.7, 12.0});
  check_pair("skewnormal", ld::skewnormal_distrib{0.5, 1.4, -0.5}, ld::skewnormal_distrib{-1.2, 0.8, 0.6});
  check_pair("skewt", ld::skewt_distrib{0.5, 1.4, -0.8, 5.0}, ld::skewt_distrib{-1.0, 0.7, 3.0, 9.0});
  check_pair("student_t1", ld::student_t1_distrib{0.7, 1.5, 5.0}, ld::student_t1_distrib{-2.0, 0.9, 9.0});
  check_pair("student_t2", ld::student_t2_distrib{0.7, 1.5, 5.0}, ld::student_t2_distrib{-2.0, 0.9, 9.0});
}

TEST_CASE("distrib moment derivatives: counts") {
  check_pair("bernoulli", ld::bernoulli_distrib{0.25}, ld::bernoulli_distrib{0.7});
  check_pair("betabinom", ld::betabinom_distrib{0.3, 0.2, 12.0}, ld::betabinom_distrib{0.6, 0.15, 20.0});
  check_pair("binomial", ld::binomial_distrib{0.3, 12.0}, ld::binomial_distrib{0.7, 25.0});
  check_pair("geometric", ld::geometric_distrib{1.5}, ld::geometric_distrib{6.0});
  check_pair("negbin1", ld::negbin1_distrib{3.0, 0.8}, ld::negbin1_distrib{7.5, 2.0});
  check_pair("negbin2", ld::negbin2_distrib{3.5, 1.2}, ld::negbin2_distrib{8.0, 3.0});
  check_pair("poisson", ld::poisson_distrib{2.5}, ld::poisson_distrib{9.0});
}
