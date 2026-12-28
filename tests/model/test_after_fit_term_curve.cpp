// term_table(): the terms and the constant shown add up to the value of the equation, and the standard errors are those of
// the rows of the design with the covariances of the coefficients.
#include "after_fit_common.hpp"

#include <laplace/model/validate.hpp>

using namespace after_fit_test;

namespace {

const lm::prediction_request links{.quantities = {lm::predicted_link_values()}};

std::string term_with(const lm::fitted_model& f, const std::string& equation, const std::string& label) {
  return f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"equation", equation}, {"label", label}})];
}

// two factors, a surface, a curve for each level of a factor and one that multiplies a number
struct additive_data {
  numbers y, x, u, v, z;
  std::vector<int> g, h;
  lm::data_table table;
  additive_data() {
    et::rng r(52);
    for (int i = 0; i < 400; ++i) {
      x.push_back(r.unif()), u.push_back(r.unif()), v.push_back(r.unif()), z.push_back(r.norm());
      g.push_back(i % 3), h.push_back(i / 3 % 2);
      y.push_back(1.0 + 0.4 * g.back() + 0.5 * z.back() * x.back() + std::sin(6.0 * u.back()) * v.back() +
                  h.back() * std::cos(4.0 * x.back()) + 0.3 * r.norm());
    }
    table.add_column("y", y);
    add_grid(table, x.size());
  }
  // the first n rows, without the response
  void add_grid(lm::data_table& t, std::size_t n) const {
    const auto first = [n](const auto& all) { return std::vector(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n)); };
    t.add_column("x", first(x));
    t.add_column("u", first(u));
    t.add_column("v", first(v));
    t.add_column("z", first(z));
    t.add_factor("g", first(g), {"a", "b", "c"});
    t.add_factor("h", first(h), {"no", "yes"});
  }
};

}  // namespace

TEST_CASE("term_table: the terms and the constant add up, with the errors of the covariance") {
  const additive_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"z", "g"}) + lm::linear_term("h", {.coding = lm::factor_coding::sum}) +
                      lm::smooth_term("x", {.dimension = 7, .by = "h"}) + lm::smooth_term("x", {.dimension = 6, .by = "z"}) +
                      lm::tensor_smooth_term({"u", "v"}, {.margins = {{.dimension = 5}, {.dimension = 5}}});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  REQUIRE(f.data().centred.size() == 2);  // the constant and the coefficient of z
  constexpr std::size_t n = 12;
  lm::data_table grid;
  d.add_grid(grid, n);
  std::vector<std::int64_t> rows(n);
  for (std::size_t i = 0; i < n; ++i) rows[i] = static_cast<std::int64_t>(i);
  const lm::lowered_model low = lm::lower_new_rows(m, f.data().lowered, grid, rows);
  const lm::named_covariance c = f.covariance();
  const std::size_t size = c.names.row_count();

  numbers sum(n, coefficient(f, "mu", "intercept"));
  int curves = 0;
  for (const lm::lowered_term& t : low.terms) {
    if (t.equation != "mu" || std::holds_alternative<lm::intercept_content>(t.source->content)) continue;
    CAPTURE(t.term);
    const lm::result_table one = f.term_table("mu", t.term, grid);
    REQUIRE(one.row_count() == n);
    std::vector<numbers> w(n, numbers(size, 0.0));  // the coefficients of mu are the rows of the covariance, in order
    for (const auto& e : low.spec.design)
      for (std::size_t q = 0; q < e.value.size(); ++q)
        if (e.coefficient[q] >= t.first && e.coefficient[q] < t.first + t.count)
          w[q / static_cast<std::size_t>(e.width)][static_cast<std::size_t>(e.coefficient[q])] += e.value[q];
    for (std::size_t c = 0; c < 2; ++c)
      for (const auto& [j, mean] : f.data().centred[c].means)
        if (j >= t.first && j < t.first + t.count)
          for (std::size_t i = 0; i < n; ++i) w[i][static_cast<std::size_t>(j)] -= mean * (c == 0 ? 1.0 : d.z[i]);
    for (std::size_t i = 0; i < n; ++i) {
      double estimate = 0.0, variance = 0.0;
      for (std::size_t a = 0; a < size; ++a) {
        if (w[i][a] == 0.0) continue;
        estimate += w[i][a] * f.coefficient_table().numbers("estimate")[a];
        for (std::size_t b = 0; b < size; ++b)
          if (w[i][b] != 0.0) variance += w[i][a] * w[i][b] * c.values[a * size + b];
      }
      check_close("estimate", one.numbers("estimate")[i], estimate, 1e-14);
      check_close("standard error", one.numbers("standard_error")[i], std::sqrt(variance), 1e-14);
      sum[i] += one.numbers("estimate")[i];
    }
    ++curves;
  }
  CHECK(curves == 5);
  const lm::result_table whole = f.predict(grid, links);
  for (std::size_t i = 0; i < n; ++i) check_close("the sum of the terms", sum[i], whole.numbers("link(mu)")[i], 1e-14);
}

TEST_CASE("term_table: a smooth alone is centred, and coefficients on the criterion carry its uncertainty") {
  et::rng r(16);
  numbers y, x;
  for (int i = 0; i < 150; ++i) x.push_back(r.unif()), y.push_back(std::sin(5.0 * x.back()) + (0.2 + 0.3 * x.back()) * r.norm());
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8});
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  double mean = 0.0;
  const lm::result_table curve = f.term_table("mu", term_with(f, "mu", "basis[1]"), t);
  for (const double v : curve.numbers("estimate")) mean += v / 150.0;
  check_close("mean of the curve", mean, 0.0, 1e-14);

  const lm::result_table line = f.term_table("sigma", term_with(f, "sigma", "x"), t);
  for (std::size_t i = 0; i < 150; i += 30) {
    check_close("line", line.numbers("estimate")[i], x[i] * coefficient(f, "sigma", "x"), 1e-14);
    check_close("its standard error", line.numbers("standard_error")[i], x[i] * coefficient(f, "sigma", "x", "standard_error"), 1e-14);
  }
}

// With the variable mirrored the splines change places, so the function that is left out is another one.
TEST_CASE("term_table: a curve that multiplies a number is centred beside the coefficient of the number") {
  et::rng r(41);
  constexpr std::size_t n = 200;
  numbers y, x, mirrored, z;
  for (std::size_t i = 0; i < n; ++i) {
    x.push_back(r.unif()), mirrored.push_back(1.0 - x.back()), z.push_back(1.0 + r.norm());
    y.push_back(1.0 + (0.5 + std::sin(5.0 * x.back())) * z.back() + 0.3 * r.norm());
  }
  lm::data_table t, alone, twice;
  t.add_column("y", y);
  t.add_column("z", z);
  alone.add_column("z", numbers(n, 1.0));
  twice.add_column("z", numbers(n, 2.0));
  for (lm::data_table* one : {&t, &alone, &twice}) one->add_column("x", x), one->add_column("back", mirrored);
  const lm::smooth_options spline{.dimension = 8, .by = "z"};
  const lm::smooth_options periodic{.basis = lm::smooth_basis::cyclic, .dimension = 8, .period = 1.0, .origin = 0.0, .by = "z"};
  for (const lm::smooth_options& o : {spline, periodic}) {
    const auto fitted = [&](const char* variable) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::smooth_term(variable, o);
      return lm::fit(m, t, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-12});
    };
    const lm::fitted_model f = fitted("x"), g = fitted("back");
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    REQUIRE(g.certificate().state == lm::certificate_state::converged);
    for (const char* column : {"estimate", "standard_error"})
      check_close(std::string("coefficient of the number, ") + column, coefficient(g, "mu", "z", column),
                  coefficient(f, "mu", "z", column), 1e-9);
    const lm::result_table line = f.term_table("mu", term_with(f, "mu", "z"), twice);
    for (const char* column : {"estimate", "standard_error"})
      check_close(std::string("term of the number, ") + column, line.numbers(column)[0], 2.0 * coefficient(f, "mu", "z", column), 1e-12);
    const std::string term = term_with(f, "mu", "basis[1]");
    const lm::result_table a = f.term_table("mu", term, alone), b = g.term_table("mu", term_with(g, "mu", "basis[1]"), alone),
                           two = f.term_table("mu", term, twice);
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      mean += a.numbers("estimate")[i] / static_cast<double>(n);
      CHECK(a.numbers("standard_error")[i] > 0.01);  // no point has the error 0 of the function left out
      check_close("mirrored: curve", b.numbers("estimate")[i], a.numbers("estimate")[i], 1e-9);
      check_close("mirrored: standard error", b.numbers("standard_error")[i], a.numbers("standard_error")[i], 1e-9);
      check_close("twice the number", two.numbers("estimate")[i], 2.0 * a.numbers("estimate")[i], 1e-14);
      check_close("twice the number: standard error", two.numbers("standard_error")[i], 2.0 * a.numbers("standard_error")[i], 1e-13);
    }
    check_close("mean of the curve", mean, 0.0, 1e-13);
  }
}

TEST_CASE("term_table: a smooth of a value is read along its argument") {
  et::rng r(23);
  numbers y, dose;
  for (int i = 0; i < 200; ++i) {
    dose.push_back(r.unif());
    const double eta = 1.0 + 2.0 * dose.back();
    y.push_back(eta + std::exp(-1.0 + std::sin(2.5 * eta)) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("dose", dose);
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("dose"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::smooth_of_term(eta, {.dimension = 7, .range = lm::value_range{0.0, 4.0}});
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table at;
  at.add_column("dose", numbers{0.1, 0.5, 0.9, 3.0});  // the last one beyond the interval
  const lm::result_table p = f.predict(at, links);
  lm::data_table grid;
  grid.add_column("argument", p.numbers("link(mu)"));
  const std::string term = term_with(f, "sigma", "basis[1]");
  const lm::result_table curve = f.term_table("sigma", term, grid);
  for (std::size_t i = 0; i < 4; ++i) {
    check_close("curve", curve.numbers("estimate")[i], p.numbers("link(sigma)")[i], 1e-14);
    CHECK(curve.numbers("standard_error")[i] > 0.0);
  }
  CHECK(error_of([&] { (void)f.term_table("sigma", term, at); }).place().column == "argument");
}

TEST_CASE("term_table: what is refused, and a fit that has not converged has no errors") {
  const additive_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"z", "h"}) + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, d.table);
  const std::string term = term_with(f, "mu", "z"), effects = term_with(f, "mu", "g[a]");
  CHECK(error_of([&] { (void)f.term_table("nu", term, d.table); }).code() == code::unknown_name);
  CHECK(error_of([&] { (void)f.term_table("mu", "w", d.table); }).code() == code::unknown_name);
  CHECK(error_of([&] { (void)f.term_table("mu", effects, d.table); }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)f.term_table("mu", term_with(f, "mu", "intercept"), d.table); }).code() == code::not_applicable);
  lm::data_table grid;
  grid.add_column("z", numbers{0.0, 1.0});
  CHECK(error_of([&] { (void)f.term_table("mu", term, grid); }).code() == code::unknown_name);
  grid.add_factor("h", std::vector<int>{0, 1}, {"no", "maybe"});
  const auto level = error_of([&] { (void)f.term_table("mu", term, grid); });
  CHECK(level.code() == code::unknown_label);
  CHECK(level.place().row == 2);

  const lm::fitted_model stopped = lm::fit(m, d.table, {.outer_tolerance = 1e-14, .iteration_budget = 1});
  REQUIRE(stopped.certificate().state == lm::certificate_state::not_converged);
  const lm::result_table t = stopped.term_table("mu", term, d.table);
  CHECK(std::isfinite(t.numbers("estimate")[0]));
  CHECK(std::isnan(t.numbers("standard_error")[0]));
}

TEST_CASE("term_table: no conditional error for a curve whose constant is on the criterion") {
  et::rng r(16);
  numbers y, x;
  for (int i = 0; i < 150; ++i) x.push_back(r.unif()), y.push_back(std::sin(5.0 * x.back()) + (0.2 + 0.3 * x.back()) * r.norm());
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8});
  m.parameter("sigma") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 6}).role(lm::integrated);
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
  const lm::result_table known = f.term_table("sigma", term_with(f, "sigma", "basis[1]"), t, lm::covariance_kind::conditional);
  const lm::result_table joint = f.term_table("sigma", term_with(f, "sigma", "basis[1]"), t);
  const lm::result_table curve = f.term_table("mu", term_with(f, "mu", "basis[1]"), t, lm::covariance_kind::conditional);
  REQUIRE(known.row_count() == 150);
  for (std::size_t i = 0; i < 150; ++i) {
    CHECK(std::isfinite(known.numbers("estimate")[i]));
    CHECK(std::isnan(known.numbers("standard_error")[i]));
    CHECK(!known.text("no_error_because")[i].empty());
    CHECK(known.text("covariance")[i] == "conditional");
    CHECK(joint.numbers("standard_error")[i] > 0.0);
    CHECK(joint.text("no_error_because")[i].empty());
    CHECK(joint.text("covariance")[i] == "with_criterion_uncertainty");
    CHECK(curve.numbers("standard_error")[i] > 0.0);
    CHECK(curve.text("no_error_because")[i].empty());
  }
}
