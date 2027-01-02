// fit() with a parameter held in a law with components: a mixture, latent classes of a group and hidden states, against the
// same value as an offset, and the mixture against its density written out.
#include "held_common.hpp"

#include <numbers>

using namespace held_test;

namespace {

constexpr std::size_t n_rows = 240, n_groups = 40;
const double phi = 0.25;

// gamma rows with mean 1 or 6 and shape 4: the class changes by group in the first table, along the series in the second
struct two_means_data {
  numbers y, time;
  lm::data_table table;
  explicit two_means_data(bool series) {
    et::rng r(series ? 71 : 72);
    std::vector<int> group;
    labels names;
    int state = 0;
    for (std::size_t k = 0; k < n_groups; ++k) names.push_back("g" + std::to_string(k));
    for (std::size_t i = 0; i < n_rows; ++i) {
      const std::size_t per_group = n_rows / n_groups;
      if (series ? r.unif() < 0.15 : i % per_group == 0) state = series ? 1 - state : static_cast<int>(r.unif() < 0.4);
      double sum = 0.0;  // the sum of four exponentials
      for (int k = 0; k < 4; ++k) sum -= std::log(r.unif());
      y.push_back((state ? 6.0 : 1.0) * sum / 4.0);
      time.push_back(static_cast<double>(i));
      group.push_back(static_cast<int>(i / per_group));
    }
    table.add_column("y", y);
    table.add_column("time", time);
    table.add_factor("group", std::move(group), names);
  }
};

lm::model_description two_means() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gamma1"));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

const std::vector<held_parameter> held{{"phi", phi, std::log(phi)}};
const lm::fit_options likelihood{.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};

}  // namespace

TEST_CASE("fit: a mixture of two gamma laws with the dispersion held") {
  const two_means_data d(false);
  const held_fits f = compare_held("mixture, phi", two_means(), lm::named_distrib("gamma1").mixture(2), d.table, held, n_rows, likelihood);
  check_answers("mixture, phi", f, d.table, held, n_rows);
  // mean m and dispersion phi: the gamma law of shape 1/phi and scale m phi
  const double a = 1.0 / phi, m1 = constant(f.held, "mu[1]"), m2 = constant(f.held, "mu[2]");
  const double odds = std::exp(coefficient(f.held, "component_weight[1]", "intercept")), w = odds / (1.0 + odds);
  const auto density = [&](double y, double m) {
    return std::exp((a - 1.0) * std::log(y) - y / (m * phi) - a * std::log(m * phi) - std::lgamma(a));
  };
  double sum = 0.0;
  for (const double y : d.y) sum += std::log(w * density(y, m1) + (1.0 - w) * density(y, m2));
  check_close("mixture, phi, density written out", f.held.conditional_log_likelihood(), sum, 1e-12);
}

TEST_CASE("fit: latent classes of a group with the dispersion held") {
  const two_means_data d(false);
  const held_fits f = compare_held("classes, phi", two_means(), lm::named_distrib("gamma1").latent_classes(2, {.by = "group"}), d.table, held,
                                   n_rows, likelihood);
  check_answers("classes, phi", f, d.table, held, n_rows);
}

TEST_CASE("fit: two hidden states with the dispersion held") {
  const two_means_data d(true);
  const held_fits f = compare_held("states, phi", two_means(), lm::named_distrib("gamma1").hidden_states(2, {.order = "time"}), d.table, held,
                                   n_rows, likelihood);
  check_same_numbers("states, phi, residuals", f.held.residual_table(), f.offset.residual_table());
}
