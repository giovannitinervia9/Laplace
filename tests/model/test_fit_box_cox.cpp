// fit() of a Box-Cox response with a term that has a law, against the fit of the transform at the estimated exponent, which is
// a column of its own.
#include "fit_common.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

struct box_cox_data {
  numbers y, x;
  std::vector<int> group;
  labels names;
  lm::data_table table;

  box_cox_data() {
    constexpr int n = 80, groups = 8;
    et::rng r(53);
    numbers effect;
    for (int k = 0; k < groups; ++k) effect.push_back(0.4 * r.norm()), names.push_back("g" + std::to_string(k));
    for (int i = 0; i < n; ++i) {
      x.push_back(2.0 * r.unif() - 1.0);
      group.push_back(i % groups);
      const double z =
          3.0 + 0.5 * x.back() + 0.4 * std::sin(3.0 * x.back()) + effect[static_cast<std::size_t>(i % groups)] + 0.3 * r.norm();
      const double base = 1.0 + 0.5 * z;
      y.push_back(base * base);
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("group", group, names);
  }
};

lm::fitted_model fit_of(const lm::data_table& table, const lm::response_description& response, const lm::term_sum& mean) {
  lm::model_description m;
  m.response(response, lm::named_distrib("gaussian1"));
  m.parameter("mu") = mean;
  m.parameter("sigma").link(lm::log_map()) = lm::intercept_term().role(lm::on_criterion);
  if (response.kind == lm::response_kind::box_cox) m.parameter("exponent") = lm::intercept_term().role(lm::on_criterion);
  lm::fitted_model f = lm::fit(m, table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  return f;
}

void check_against_transform(const std::string& what, const box_cox_data& d, const lm::term_sum& mean) {
  const lm::fitted_model a = fit_of(d.table, lm::box_cox_response("y"), mean);
  const double power = constant(a, "exponent");
  CHECK(std::fabs(power) > 0.05);

  numbers z;
  z.reserve(d.y.size());
  double sum_log_y = 0.0;
  for (const double yi : d.y) {
    z.push_back((std::pow(yi, power) - 1.0) / power);
    sum_log_y += std::log(yi);
  }
  lm::data_table transformed;
  transformed.add_column("z", z);
  transformed.add_column("x", d.x);
  transformed.add_factor("group", d.group, d.names);

  const lm::fitted_model b = fit_of(transformed, "z", mean);
  check_close(what + ", criterion", a.criterion().value, b.criterion().value - (power - 1.0) * sum_log_y, 1e-12);
  check_close(what + ", sigma", constant(a, "sigma"), constant(b, "sigma"), 1e-6);
  check_close(what + ", hyperparameter", a.hyper_table().numbers("estimate")[0], b.hyper_table().numbers("estimate")[0], 1e-6);

  const auto mu_estimates = [](const lm::fitted_model& f) {
    const auto& t = f.coefficient_table();
    const auto& equations = t.text("equation");
    const numbers& estimates = t.numbers("estimate");
    numbers out;
    for (std::size_t j = 0; j < t.row_count(); ++j)
      if (equations[j] == "mu") out.push_back(estimates[j]);
    return out;
  };
  const numbers p = mu_estimates(a), q = mu_estimates(b);
  REQUIRE(p.size() == q.size());
  REQUIRE(p.size() > 5);
  for (std::size_t j = 0; j < p.size(); ++j) check_close(what + ", mu", p[j], q[j], 1e-6);
}

}  // namespace

TEST_CASE("fit: a Box-Cox response with a random intercept is the law on its transform") {
  const box_cox_data d;
  for (const auto role : {lm::on_criterion, lm::integrated}) {
    const std::string what = role == lm::on_criterion ? "ml" : "reml";
    check_against_transform(
        what, d, lm::intercept_term().role(role) + lm::linear_term("x").role(role) + lm::random_term("group"));
  }
}

TEST_CASE("fit: a Box-Cox response with a smooth is the law on its transform") {
  const box_cox_data d;
  for (const auto role : {lm::on_criterion, lm::integrated}) {
    const std::string what = role == lm::on_criterion ? "ml" : "reml";
    check_against_transform(what, d, lm::intercept_term().role(role) + lm::smooth_term("x", {.dimension = 8}));
  }
}

TEST_CASE("fit: a Box-Cox response with a random intercept and the default roles") {
  const box_cox_data d;
  lm::model_description m;
  m.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("group");
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(constant(f, "exponent") == doctest::Approx(0.5).epsilon(1.0));
}
