// The weights and the probabilities of the components of a finite mixture at every unit.
#include "mixture_common.hpp"
#include "unit_values_common.hpp"

TEST_CASE("engine unit components: a mixture of two Poisson laws") {
  using namespace unit_values_test;
  const auto s = mixture_test::poisson_mixture_spec(150, 10, 13u);
  const le::row_model m = le::build_row_model(s, 3);
  // ordinary means, then means so large that the density of every component is below the range of a double
  for (const bool far : {false, true}) {
    const std::vector<double> x = padded(far ? std::vector{7.0, 0.0, 7.0005, 0.0, -0.6}
                                             : std::vector{0.2, 0.4, 1.8, -0.3, -0.6}, m);
    const auto v = le::row_model_unit_law_values<le::distrib_list<mixture_test::poisson_mixture>>(m, x);
    std::vector<double> weight, probability, eta = host_predictors(s, x);
    for (int i = 0; i < v.n_units; ++i) {
      const double a = eta[3 * i + 2], w = 1.0 / (1.0 + std::exp(-a));
      const double l0 = log_poisson(s.y[i], std::exp(eta[3 * i])), l1 = log_poisson(s.y[i], std::exp(eta[3 * i + 1]));
      const double p = 1.0 / (1.0 + std::exp(l1 - l0 - a));
      if (far) CHECK(std::exp(l0) == 0.0);
      weight.insert(weight.end(), {w, 1.0 - w});
      probability.insert(probability.end(), {p, 1.0 - p});
    }
    const std::string name = far ? "far" : "ordinary";
    check_error(name, "weights", error_of(v.component_weight, weight), 1e-15);
    check_error(name, "probabilities", error_of(v.component_probability, probability), far ? 3e-13 : 1e-15);
    CHECK(v.state_probability.empty());
    CHECK(v.n_levels == 0);
  }
  // a response outside the support has probability 0 in both components, and neither can be named
  auto outside = s;
  outside.y[7] = 2.5;
  const auto v = le::row_model_unit_law_values<le::distrib_list<mixture_test::poisson_mixture>>(
      le::build_row_model(outside, 3), padded({0.2, 0.4, 1.8, -0.3, -0.6}, m));
  for (int i = 0; i < v.n_units; ++i) {
    CHECK((v.log_density[i] == -ld::distrib_infinity) == (i == 7));
    for (int k = 0; k < 2; ++k) CHECK(std::isnan(v.component_probability[2 * i + k]) == (i == 7));
  }
}
