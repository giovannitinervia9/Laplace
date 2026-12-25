// The starting values of fit(): those that the user gives, and that the answer follows the units of the data.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

struct grouped_data {
  numbers y, x;
  std::vector<int> g;
  explicit grouped_data(double sd) {
    et::rng r(29);
    numbers effect;
    for (int k = 0; k < 15; ++k) effect.push_back(sd * r.norm());
    for (int i = 0; i < 120; ++i) {
      g.push_back(i % 15), x.push_back(r.norm());
      y.push_back(2.0 + 0.5 * x.back() + effect[static_cast<std::size_t>(g.back())] + 0.4 * r.norm());
    }
  }
  lm::data_table table(double y_unit = 1.0, double x_unit = 1.0) const {
    numbers a = y, b = x;
    for (double& v : a) v *= y_unit;
    for (double& v : b) v *= x_unit;
    labels names;
    for (int k = 0; k < 15; ++k) names.push_back("g" + std::to_string(k));
    lm::data_table t;
    t.add_column("y", std::move(a));  // the table owns what is moved into it
    t.add_column("x", std::move(b));
    t.add_factor("g", g, names);
    return t;
  }
};

lm::model_description random_slope() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  return m;
}

}  // namespace

TEST_CASE("fit: the estimates follow a change of the units of the response and of a column") {
  const grouped_data d(0.8);
  const lm::fitted_model f = lm::fit(random_slope(), d.table()), g = lm::fit(random_slope(), d.table(1000.0, 1e-3));
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  CHECK(g.certificate().starts_tried == 1);
  CHECK(std::labs(g.certificate().criterion_search->iterations - f.certificate().criterion_search->iterations) <= 1);
  check_close("standard deviation of the levels", g.hyper_table().numbers("estimate")[0] / 1000.0,
              f.hyper_table().numbers("estimate")[0], 1e-5);
  check_close("slope", coefficient(g, "mu", "x") / 1e6, coefficient(f, "mu", "x"), 1e-6);
}

TEST_CASE("fit: the estimates of a fit are the starts of another") {
  const grouped_data d(0.8);
  const lm::fitted_model f = lm::fit(random_slope(), d.table());
  const std::vector<lm::start_value> starts = lm::start_from(f);
  CHECK(starts.size() == f.coefficient_table().row_count() + 1);
  const lm::fitted_model g = lm::fit(random_slope(), d.table(), {.starts = starts});
  CHECK(g.certificate().criterion_search->iterations <= 1);
  check_close("criterion", g.criterion().value, f.criterion().value, 1e-9);
}

TEST_CASE("fit: a start that names nothing, or something held, is refused") {
  const grouped_data d(0.8);
  const auto refused = [&](const lm::model_description& m, lm::start_value v) {
    return error_of([&] { lm::fit(m, d.table(), {.starts = {std::move(v)}}); });
  };
  const auto unknown = refused(random_slope(), {"mu", "linear(x)", "z", 1.0});
  CHECK(unknown.code() == code::unknown_name);
  CHECK(std::string(unknown.what()).find("`x`") != std::string::npos);
  CHECK(refused(random_slope(), {"mu", "random(g)", "sd[1]", -1.0}).code() == code::invalid_number);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x").hold("x", 0.5) + lm::random_term("g");
  CHECK(refused(m, {"mu", "linear(x)", "x", 1.0}).code() == code::contradictory_statement);
  const lm::fitted_model f = lm::fit(m, d.table());
  CHECK(f.coefficient_table().text("label")[1] == "x");
  CHECK(f.coefficient_table().text("held_because")[1] == "The description holds it.");
}
