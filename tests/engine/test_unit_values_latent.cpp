// The laws of the units with a latent class per group: the components of each unit, the contribution of each group and
// the probabilities of its classes, against sums written on the host.
#include "latent_class_common.hpp"
#include "unit_values_common.hpp"

#include <algorithm>

TEST_CASE("engine unit values: a latent class per group") {
  using namespace unit_values_test;
  using latent_class_test::p2_mixture;
  const auto s = latent_class_test::latent_reference_spec("p2");
  const le::row_model m = le::build_row_model(s, 3);
  // classes far apart, whose probabilities are 0 and 1 to rounding, and classes close together
  for (const bool close : {false, true}) {
    const std::vector<double> x =
        padded(close ? std::vector{1.2, 0.35, 1.25, 0.35, 0.3} : std::vector{0.4, 0.3, 2.2, 0.4, 0.0}, m);
    const auto law = [&](int i, const double* eta) {
      const double mu0 = std::exp(eta[0]), mu1 = std::exp(eta[1]);
      const std::vector<double> l = {log_poisson(s.y[i], mu0), log_poisson(s.y[i], mu1)};
      return host_unit{{mu0, mu1, eta[2]}, log_mixture(l, eta + 2), l};
    };
    const auto v = check_units<latent_class_test::latent_list<p2_mixture>>("latent class", m, s, x, law, 1e-13);

    const int G = s.n_groups;
    REQUIRE(v.n_groups == G);
    REQUIRE(v.n_components == 2);
    const std::vector<double> eta = host_predictors(s, x);
    std::vector<double> A(2 * G, 0.0), F(G), p(2 * G);
    for (int i = 0; i < v.n_units; ++i) {
      const int g = s.group[i];
      for (int k = 0; k < 2; ++k) A[2 * g + k] += log_poisson(s.y[i], std::exp(eta[3 * i + k]));
    }
    for (int g = 0; g < G; ++g) {
      const double a = x[4], top = std::max(A[2 * g] + a, A[2 * g + 1]);  // the log-odds of class 0
      const double e0 = std::exp(A[2 * g] + a - top), e1 = std::exp(A[2 * g + 1] - top);
      F[g] = top + std::log(e0 + e1) - std::log1p(std::exp(a));
      p[2 * g] = e0 / (e0 + e1), p[2 * g + 1] = e1 / (e0 + e1);
    }
    check_error("latent class", "groups", error_of(v.group_log_density, F), 1e-13);
    check_error("latent class", "class probabilities", error_of(v.class_probability, p), 1e-12);
    if (close) CHECK(std::any_of(p.begin(), p.end(), [](double q) { return q > 0.1 && q < 0.9; }));

    // a response that no class can give: the probabilities of its group are not numbers
    auto outside = s;
    outside.y[5] = 2.5;
    const auto w = le::row_model_unit_law_values<latent_class_test::latent_list<p2_mixture>>(
        le::build_row_model(outside, 3), x);
    for (int g = 0; g < G; ++g) {
      CHECK((w.group_log_density[g] == -ld::distrib_infinity) == (g == s.group[5]));
      for (int k = 0; k < 2; ++k) CHECK(std::isnan(w.class_probability[2 * g + k]) == (g == s.group[5]));
    }

    // the kernel needs no list of its kind
    CHECK(le::row_model_unit_law_values<le::distrib_list<p2_mixture>>(m, x).log_density == v.log_density);
  }
}
