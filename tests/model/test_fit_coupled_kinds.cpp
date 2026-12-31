// Two Gaussian effects joined by a coupling beside the kinds of model that the engine fits by another route: the fit is
// that of mvgaussian, which those kinds take already.
#include "coupled_effects_common.hpp"

#include <functional>

using namespace coupled_effects_test;

namespace {

using add_model = std::function<void(lm::model_description&, const lm::term_sum&)>;

// 30 groups of 10 rows, with an effect on the constant and one on x.
struct kinds_data {
  numbers y, y2, x, day, count, states, classes;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  kinds_data() {
    et::rng r(41);
    for (int k = 0; k < 30; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double n = r.norm(), a = 0.6 * n, b = 0.15 * n + 0.4 * r.norm();
      const double shift = k % 2 == 0 ? 0.0 : 4.0;
      double scale = 0.0;
      bool high = k % 2 == 0;
      for (int m = 0; m < 10; ++m) {
        const double xi = r.norm(), e = r.norm(), eta = a + b * xi;
        x.push_back(xi);
        g.push_back(k);
        day.push_back(m + 1.0);
        y.push_back(shift + eta + 0.5 * std::exp(scale) * e);
        y2.push_back(0.5 * eta + 0.4 * e + 0.5 * r.norm());
        count.push_back(std::floor(std::exp(0.7 + eta) + r.unif()));
        if (r.unif() < 0.2) high = !high;
        states.push_back(std::floor(std::exp(eta + (high ? 2.5 : 0.0)) + r.unif()));
        classes.push_back(std::floor(std::exp(0.6 * eta + (k % 3 == 0 ? 3.5 : 0.5)) + r.unif()));
        scale = 0.6 * scale + 0.15 * (e * e - 1.0);
      }
    }
    table.add_column("y", y);
    table.add_column("y2", y2);
    table.add_column("x", x);
    table.add_column("day", day);
    table.add_column("count", count);
    table.add_column("states", states);
    table.add_column("classes", classes);
    table.add_factor("g", g, groups);
  }
};

void check_pair(const char* kind, const add_model& add, const lm::fit_options& options = {}, bool hold_correlation = false) {
  CAPTURE(std::string(kind));
  const kinds_data d;
  const auto fit_with = [&](int mode) {
    lm::model_description m;
    auto u = m.effects("u", {.by = "g"});
    if (mode > 0) {
      u.coordinate("a", lm::named_distrib("gaussian1"));
      u.coordinate("b", lm::named_distrib("gaussian1"));
      if (mode == 1) {
        u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
      } else {
        u.joined_by(lm::student_coupling(lm::unstructured_correlation()));
        u.hyper("nu") = lm::hold_value(1e8);
      }
    } else {
      u.coordinate("a");
      u.coordinate("b");
      u.law(lm::mvgaussian_distrib());
    }
    if (hold_correlation) u.hyper("correlation") = lm::hold_value(0.5);
    add(m, u["a"] + u["b"] * lm::column("x"));
    return lm::fit(m, d.table, options);
  };
  const lm::fitted_model plain = fit_with(0), joined = fit_with(1);
  INFO(plain.certificate().reason);
  INFO(joined.certificate().reason);
  REQUIRE(plain.certificate().state == lm::certificate_state::converged);
  REQUIRE(joined.certificate().state == lm::certificate_state::converged);
  check_close("criterion", joined.criterion().value, plain.criterion().value, 1e-9);
  check_close("correlation", joined.correlation_table().numbers("estimate")[0], plain.correlation_table().numbers("estimate")[0], 1e-4);

  const lm::fitted_model joined_t = fit_with(2);
  INFO(joined_t.certificate().reason);
  REQUIRE(joined_t.certificate().state == lm::certificate_state::converged);
  check_close("criterion, Student t copula", joined_t.criterion().value, plain.criterion().value, 1e-6);
}

}  // namespace

TEST_CASE("fit: joined effects beside a score-driven recursion") {
  check_pair("recursion", [](lm::model_description& m, const lm::term_sum& effects) {
    m.response("states", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + effects + lm::score_driven_term({.order = "day", .series = "g"});
  });
}

TEST_CASE("fit: joined effects beside hidden states") {
  check_pair("hidden states", [](lm::model_description& m, const lm::term_sum& effects) {
    m.response("states", lm::named_distrib("poisson").hidden_states(2, {.order = "day", .series = "g"}));
    m.parameter("mu").per_component() = lm::intercept_term() + effects;
  }, {}, true);
}

TEST_CASE("fit: joined effects beside latent classes") {
  check_pair("latent classes", [](lm::model_description& m, const lm::term_sum& effects) {
    m.response("classes", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
    m.parameter("mu").per_component() = lm::intercept_term() + effects;
  });
}

TEST_CASE("fit: joined effects with a vector response") {
  check_pair("vector response", [](lm::model_description& m, const lm::term_sum& effects) {
    m.response({"y", "y2"}, lm::mvgaussian_distrib());
    m.parameter("y.mu") = lm::intercept_term() + effects;
    m.parameter("y2.mu") = lm::intercept_term();
  });
}

TEST_CASE("fit: joined effects with the expected information in the determinant") {
  lm::fit_options options;
  options.determinant_information = lm::information_kind::expected;
  check_pair("expected information", [](lm::model_description& m, const lm::term_sum& effects) {
    m.response("count", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + effects;
  }, options);
}
