// fit() with two latent classes that have a smooth each: 42 coefficients in a group, above the 32 slots that the
// engine's passes hold on the stack.
#include "fit_common.hpp"

using namespace fit_test;

TEST_CASE("fit: two latent classes with a smooth of 20 columns each") {
  et::rng r(61);
  numbers y, x;
  std::vector<int> g;
  labels names;
  const auto log_mean = [](int k, double u) { return k == 0 ? 0.5 + 0.6 * std::sin(6.0 * u) : 2.0 - 0.8 * u; };
  std::vector<int> drawn;
  for (int j = 0; j < 60; ++j) {
    names.push_back("g" + std::to_string(j));
    drawn.push_back(r.unif() < 0.4 ? 0 : 1);
    for (int i = 0; i < 10; ++i) {
      const double u = r.unif(), limit = std::exp(-std::exp(log_mean(drawn.back(), u)));
      double k = 0.0;
      for (double p = r.unif(); p > limit; p *= r.unif()) k += 1.0;
      y.push_back(k), x.push_back(u), g.push_back(j);
    }
  }
  lm::data_table t;
  t.add_column("count", y);
  t.add_column("x", x);
  t.add_factor("g", g, names);

  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = lm::intercept_term() + lm::smooth_term("x", {.dimension = 20});
  const lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::marginal_laplace,
                                            .starts = {{"mu[1]", "intercept", "intercept", 0.5},
                                                       {"mu[2]", "intercept", "intercept", 1.7}}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.coefficient_table().row_count() >= 3);
  const numbers mu[2] = {f.row_table().numbers("mu[1]"), f.row_table().numbers("mu[2]")};
  for (int k = 0; k < 2; ++k) {
    double squares = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double d = std::log(mu[k][i]) - log_mean(k, x[i]);
      squares += d * d;
    }
    const double error = std::sqrt(squares / static_cast<double>(y.size()));
    MESSAGE("class " << k + 1 << ": root mean square error of the log mean " << error);
    CHECK(error < 0.2);
  }
}
