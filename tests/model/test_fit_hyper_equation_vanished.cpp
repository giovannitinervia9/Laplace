// Joined effects, one of which has a scale that goes to 0, beside an equation of a hyperparameter of the same block: the
// rule that holds the correlations of the effect that has gone, and the one that finds the ends of an equation.
#include "hyper_equation_fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace hyper_equation_test;

namespace {

lm::term_sum by_group() { return lm::linear_term("in_A") + lm::linear_term("in_B"); }

// 30 subjects of 6 rows in each of two groups. The residuals of a subject have no part along 1 and x, so nothing in the data
// asks for an effect on the slope of x, nor for one on the mean in a group with standard deviation 0.
struct no_slope_data {
  lm::data_table table;

  explicit no_slope_data(const numbers& sd_of_group) {
    constexpr std::size_t rows = 6;
    et::rng r(6);
    numbers y, x, in_a, in_b;
    std::vector<int> g;
    labels names;
    for (int k = 0; k < 60; ++k) {
      names.push_back("s" + std::to_string(k));
      const double effect = sd_of_group[k < 30 ? 0 : 1] * r.norm();
      numbers xs(rows), e(rows);
      for (std::size_t m = 0; m < rows; ++m) xs[m] = r.norm(), e[m] = 0.5 * r.norm();
      const auto take_out = [&](numbers& v, const numbers& d) {  // the part of v along d
        double vd = 0.0, dd = 0.0;
        for (std::size_t m = 0; m < rows; ++m) vd += v[m] * d[m], dd += d[m] * d[m];
        for (std::size_t m = 0; m < rows; ++m) v[m] -= vd / dd * d[m];
      };
      const numbers ones(rows, 1.0);
      take_out(xs, ones), take_out(e, ones), take_out(e, xs);
      for (std::size_t m = 0; m < rows; ++m) {
        y.push_back(1.0 + 0.5 * xs[m] + effect + e[m]), x.push_back(xs[m]), g.push_back(k);
        in_a.push_back(k < 30 ? 1.0 : 0.0), in_b.push_back(k < 30 ? 0.0 : 1.0);
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("in_A", std::move(in_a));
    table.add_column("in_B", std::move(in_b));
    table.add_factor("g", std::move(g), std::move(names));
  }
};

// An effect "a" on the mean and, with `both`, an effect "s" on the slope of x joined with it.
lm::model_description joined(bool both, const std::string& name, const lm::term_sum& equation,
                             const std::string& law = "gaussian1") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("gaussian1"));
  if (both) {
    u.coordinate("s", lm::named_distrib(law));
    u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  }
  if (!name.empty()) u.hyper(name) = equation;
  lm::term_sum mean = lm::intercept_term() + lm::linear_term("x") + u["a"];
  if (both) mean = mean + u["s"] * lm::column("x");
  m.parameter("mu") = mean;
  m.parameter("sigma") = lm::intercept_term();
  return m;
}

double value_of(const lm::fitted_model& f, const std::string& column, const std::string& name, const std::string& label) {
  const lm::result_table& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}, {"label", label}})];
}

std::string state_of(const lm::fitted_model& f, const std::string& name, const std::string& label) {
  const lm::result_table& t = f.hyper_table();
  return t.text("state")[row_of(t, {{"name", name}, {"label", label}})];
}

void print_fit(const char* name, const lm::fitted_model& f) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") == nullptr) return;
  std::printf("%s: criterion %.12g, %d iterations, %s\n", name, f.criterion().value,
              static_cast<int>(f.certificate().criterion_search->iterations), f.certificate().reason.c_str());
  const lm::result_table& t = f.hyper_table();
  for (std::size_t i = 0; i < t.row_count(); ++i)
    std::printf("  %s %s %.6g %.3g %s\n", t.text("name")[i].c_str(), t.text("label")[i].c_str(), t.numbers("free_estimate")[i],
                t.numbers("free_standard_error")[i], t.text("state")[i].c_str());
}

}  // namespace

TEST_CASE("equation of a hyperparameter: the correlation with an effect that goes to 0") {
  const no_slope_data d({0.6, 0.9});
  const lm::fitted_model f = lm::fit(joined(true, "correlation", by_group()), d.table);
  const lm::fitted_model without = lm::fit(joined(false, "", {}), d.table);
  print_fit("correlation by group", f);
  print_fit("without the effect", without);
  REQUIRE(without.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().reason.find("`s.sigma`") != std::string::npos);
  CHECK(f.certificate().reason.find("left at 0") != std::string::npos);
  check_close("criterion", f.criterion().value, without.criterion().value, 1e-7);
  for (const char* label : {"in_A", "in_B"}) {
    CHECK(value_of(f, "free_estimate", "correlation", label) == 0.0);
    CHECK(state_of(f, "correlation", label) == "boundary");
  }
  // left at 0, so without a variance, in a matrix and in a sum
  const lm::named_covariance all = f.covariance(lm::covariance_kind::with_criterion_uncertainty, {}, true);
  const std::size_t n = all.names.row_count();
  CHECK(std::isnan(all.values.back()));
  CHECK(std::isnan(f.linear_combinations({{{all.names.text("equation")[n - 1], all.names.text("term")[n - 1],
                                            all.names.text("name")[n - 1], 1.0, all.names.text("of_term")[n - 1],
                                            all.names.text("label")[n - 1]}}}).covariance[0]));
  const lm::result_table h = f.hyper_value_table();
  for (std::size_t i = 0; i < h.row_count(); ++i)
    if (h.text("name")[i] == "correlation") {
      CHECK(h.numbers("estimate")[i] == 0.0);
      CHECK(std::isnan(h.numbers("standard_error")[i]));
      CHECK(h.text("state")[i] == "boundary");
    }
}

TEST_CASE("equation of a hyperparameter: an end of the equation beside an effect that goes to 0") {
  const no_slope_data d({0.0, 0.9});
  const lm::fitted_model f = lm::fit(joined(true, "a.sigma", by_group()), d.table);
  const lm::fitted_model without = lm::fit(joined(false, "a.sigma", by_group()), d.table);
  print_fit("sigma by group", f);
  print_fit("without the effect", without);
  REQUIRE(without.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().reason.find("a.sigma for the levels `s0`") != std::string::npos);
  CHECK(f.certificate().reason.find("`s.sigma`") != std::string::npos);
  check_close("criterion", f.criterion().value, without.criterion().value, 1e-7);
  CHECK(state_of(f, "a.sigma", "in_A") == "infinite");
  CHECK(state_of(f, "a.sigma", "in_B") == "estimated");
  check_close("sigma of the other group", value_of(f, "free_estimate", "a.sigma", "in_B"),
              value_of(without, "free_estimate", "sigma", "in_B"), 1e-4);
  check_close("its error", value_of(f, "free_standard_error", "a.sigma", "in_B"),
              value_of(without, "free_standard_error", "sigma", "in_B"), 1e-3);
}

TEST_CASE("equation of a hyperparameter: a joined effect that goes to 0, with an equation on its own scale") {
  const no_slope_data d({0.6, 0.9});
  const lm::fitted_model without = lm::fit(joined(false, "", {}), d.table);
  REQUIRE(without.certificate().state == lm::certificate_state::converged);
  for (const char* law : {"gaussian1", "logistic", "student_t1"})
    for (const bool constant : {false, true}) {
      CAPTURE(law);
      CAPTURE(constant);
      const lm::fitted_model f =
          lm::fit(joined(true, "s.sigma", constant ? lm::intercept_term() + lm::linear_term("in_B") : by_group(), law), d.table);
      print_fit(law, f);
      REQUIRE(f.certificate().state == lm::certificate_state::boundary);
      CHECK(f.certificate().reason.find("left at 0") != std::string::npos);
      // The Laplace approximation of the integral of a logistic density alone is sqrt(pi) / 2, for each of the 60 subjects.
      const double own_error = std::string(law) == "logistic" ? 60.0 * std::log(2.0 / std::sqrt(std::numbers::pi)) : 0.0;
      check_close("criterion", f.criterion().value, without.criterion().value + own_error, 1e-6);
      const lm::result_table& h = f.hyper_table();
      for (std::size_t i = 0; i < h.row_count(); ++i) {
        if (h.text("name")[i] == "s.sigma") CHECK(h.text("state")[i] == "infinite");
        if (h.text("name")[i] == "correlation") {
          CHECK(h.numbers("estimate")[i] == 0.0);
          CHECK(h.text("state")[i] == "boundary");
        }
        if (h.text("name")[i] == "a.sigma")
          check_close("the scale of the other effect", h.numbers("free_estimate")[i],
                      value_of(without, "free_estimate", "sigma", ""), 1e-4);
      }
    }
}
