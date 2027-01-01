// term_sum_table(): the sum of several terms of an equation against the predictor of predict() and against the covariance of
// the coefficients; and the curves of terms with a matrix.
#include "on_device.hpp"
#include "prediction_error_reference.hpp"

using namespace prediction_error_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

struct sum_data {
  lm::data_table table, grid;
  static void fill(lm::data_table& t, int n, unsigned seed, bool response) {
    et::rng r(seed);
    numbers y, x, z, both_columns;
    std::vector<int> h;
    for (int i = 0; i < n; ++i) {
      x.push_back(0.02 + 0.96 * r.unif()), z.push_back(r.norm()), h.push_back(i % 3);
      y.push_back(std::sin(5.0 * x.back()) + 0.5 * z.back() + 0.4 * h.back() + 0.3 * r.norm());
    }
    if (!response) x.front() = 0.02, z.front() = 0.0;
    numbers xz;
    for (std::size_t i = 0; i < x.size(); ++i) {
      xz.push_back(x[i] * z[i]);
      both_columns.push_back(z[i]), both_columns.push_back(xz.back());
    }
    // the table owns what is moved into it
    if (response) t.add_column("y", std::move(y));
    t.add_column("x", std::move(x)), t.add_column("z", std::move(z)), t.add_column("xz", std::move(xz));
    t.add_matrix("m", std::move(both_columns), n, 2, lm::matrix_order::row_major);
    t.add_factor("h", std::move(h), {"a", "b", "c"});
  }
  sum_data() { fill(table, 90, 12, true), fill(grid, 6, 13, false); }
};

// of the predictor of `mu`
void check_whole(const std::string& what, const lm::fitted_model& f, const labels& terms, const lm::data_table& grid,
                 lm::covariance_kind kind, double bound) {
  CAPTURE(what);
  const lm::result_table sum = f.term_sum_table("mu", terms, grid, kind);
  const lm::result_table p = f.predict(grid, {.quantities = {lm::predicted_link_values()}, .covariance = kind});
  double estimate = 0.0, error = 0.0;
  for (std::size_t i = 0; i < sum.row_count(); ++i) {
    CHECK(sum.numbers("standard_error")[i] > 0.0);
    estimate = std::fmax(estimate, relative(sum.numbers("estimate")[i], p.numbers("link(mu)")[i]));
    error = std::fmax(error, std::fabs(sum.numbers("standard_error")[i] / p.numbers("link(mu).standard_error")[i] - 1.0));
  }
  check_close(what + ", estimate", 1.0 + estimate, 1.0, bound);
  check_close(what + ", error", 1.0 + error, 1.0, bound);
}

}  // namespace

TEST_CASE("term_sum_table: a smooth, a line, a factor and a matrix") {
  const sum_data d;
  for (const auto role : {lm::integrated, lm::on_criterion}) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term().role(role) + lm::linear_term("h") + lm::linear_term("m") +
                        lm::smooth_term("x", {.dimension = 8});
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const std::string what = role == lm::integrated ? "constant integrated" : "constant on the criterion";
    for (const auto kind : {joint, conditional})
      check_whole(what + (kind == joint ? ", joint" : ", conditional"), f, {"smooth(x)", "intercept", "linear(h)", "linear(m)"},
                  d.grid, kind, 1e-11);
    const lm::result_table curve = f.term_table("mu", "smooth(x)", d.grid, conditional),
                           with_line = f.term_sum_table("mu", {"smooth(x)", "linear(m)"}, d.grid, conditional),
                           line = f.term_table("mu", "linear(m)", d.grid);
    CHECK(std::isnan(curve.numbers("standard_error")[0]) == (role == lm::on_criterion));
    CHECK(std::isnan(with_line.numbers("standard_error")[0]) == (role == lm::on_criterion));
    for (std::size_t i = 0; i < curve.row_count(); ++i)
      check_close("a smooth and a matrix", with_line.numbers("estimate")[i],
                  curve.numbers("estimate")[i] + line.numbers("estimate")[i], 1e-14);
  }
}

TEST_CASE("term_table: a matrix is the columns that it has") {
  const sum_data d;
  const auto fitted = [&](const lm::term_sum& columns) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + columns;
    return lm::fit(m, d.table, tight);
  };
  const lm::fitted_model matrix = fitted(lm::linear_term("m")), apart = fitted(lm::linear_term({"z", "xz"}));
  const lm::result_table a = matrix.term_table("mu", "linear(m)", d.grid), b = apart.term_table("mu", "linear(z, xz)", d.grid);
  for (std::size_t i = 0; i < a.row_count(); ++i) {
    check_close("estimate", a.numbers("estimate")[i], b.numbers("estimate")[i], 1e-12);
    check_close("error", a.numbers("standard_error")[i], b.numbers("standard_error")[i], 1e-12);
  }
  lm::data_table narrow;
  narrow.add_matrix("m", numbers{1.0, 2.0}, 2, 1, lm::matrix_order::row_major);
  CHECK(error_of([&] { (void)matrix.term_table("mu", "linear(m)", narrow); }).place().column == "m");
  CHECK(error_of([&] { (void)matrix.term_table("mu", "linear(m)", lm::data_table{}); }).code() == code::unknown_name);
}

TEST_CASE("term_table: the curve of a break-point whose position reads a matrix" * doctest::skip(on_device)) {
  et::rng r(311);
  numbers y, z, w;
  std::vector<int> id;
  labels names;
  for (int g = 0; g < 16; ++g) {
    names.push_back("s" + std::to_string(g + 1));
    const double sex = g % 2 == 0 ? 1.0 : -1.0, psi = 5.0 + 0.7 * sex + 0.5 * r.norm(), level = 1.0 + 0.5 * r.norm();
    for (int j = 0; j < 12; ++j) {
      z.push_back(10.0 * (j + r.unif()) / 12), id.push_back(g), w.push_back(sex);
      y.push_back(level + 0.2 * z.back() + 0.9 * std::max(z.back() - psi, 0.0) + 0.4 * r.norm());
    }
  }
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.points = 256, .max_points = 256, .tolerance = 10.0, .places = 3, .intervals = false};
  std::vector<lm::result_table> curves, sums;
  for (const bool matrix : {false, true}) {
    const auto with_sex = [&](lm::data_table& t, numbers v) {
      const auto rows = static_cast<std::int64_t>(v.size());
      if (matrix) t.add_matrix("sex", std::move(v), rows, 1, lm::matrix_order::row_major);
      else t.add_column("sex", std::move(v));
    };
    lm::data_table t;
    t.add_column("y", y), t.add_column("z", z), t.add_factor("id", id, names), with_sex(t, w);
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::random_term("id") +
                        lm::break_point_term("z", {.kind = lm::slope_change})
                            .position(lm::intercept_term() + lm::linear_term("sex") + lm::random_term("id"));
    const lm::fitted_model f = lm::fit(m, t, o);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    lm::data_table grid;
    grid.add_column("z", numbers{1.0, 7.5, 7.5, 12.0}), with_sex(grid, {1.0, 1.0, -1.0, -1.0});
    curves.push_back(f.term_table("mu", "break_point(z)", grid));
    sums.push_back(f.term_sum_table("mu", {"linear(z)", "break_point(z)"}, grid));
    // with the constant, the sum is the predictor of the average subject
    const lm::result_table whole = f.term_sum_table("mu", {"intercept", "linear(z)", "break_point(z)"}, grid);
    grid.add_factor("id", std::vector<int>{0, 0, 0, 0}, {"s1"});
    const lm::result_table p = f.predict(grid, {.quantities = {lm::predicted_link_values()}, .effects = lm::effect_reading::at_zero,
                                                .standard_errors = true});
    for (std::size_t i = 0; i < 4; ++i) {
      check_close("the average subject", whole.numbers("estimate")[i], p.numbers("link(mu)")[i], 1e-13);
      check_close("its error", whole.numbers("standard_error")[i], p.numbers("link(mu).standard_error")[i], 1e-12);
    }
    // on the curve of one subject: a sum of one term is that term, and with the line it has an error too
    const lm::result_table own = f.term_sum_table("mu", {"break_point(z)"}, grid), one = f.term_table("mu", "break_point(z)", grid);
    const lm::result_table line = f.term_sum_table("mu", {"linear(z)", "break_point(z)"}, grid);
    for (std::size_t i = 0; i < 4; ++i) {
      check_close("the subject", own.numbers("estimate")[i], one.numbers("estimate")[i], 1e-13);
      check_close("its error", own.numbers("standard_error")[i], one.numbers("standard_error")[i], 1e-12);
      CHECK(line.numbers("standard_error")[i] > 0.0);
      CHECK(line.text("no_error_because")[i].empty());
    }
  }
  CHECK(curves[0].numbers("estimate")[1] != curves[0].numbers("estimate")[2]);
  for (const auto* pair : {&curves, &sums})
    for (std::size_t i = 0; i < 4; ++i) {
      check_close("estimate", (*pair)[1].numbers("estimate")[i], (*pair)[0].numbers("estimate")[i], 1e-13);
      check_close("error", (*pair)[1].numbers("standard_error")[i], (*pair)[0].numbers("standard_error")[i], 1e-13);
    }
}

TEST_CASE("term_sum_table: what is refused") {
  const sum_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::random_term("h");
  const lm::fitted_model f = lm::fit(m, d.table);
  const auto refused = [&](const std::string& equation, const labels& terms) {
    return error_of([&] { (void)f.term_sum_table(equation, terms, d.grid); }).code();
  };
  CHECK(refused("mu", {}) == code::missing_statement);
  CHECK(refused("mu", {"linear(z)", "linear(z)"}) == code::duplicate_name);
  CHECK(refused("mu", {"linear(z)", "linear(x)"}) == code::unknown_name);
  CHECK(refused("sigma", {"intercept", "linear(z)"}) == code::unknown_name);  // of two equations
  CHECK(refused("mu", {"intercept"}) == code::not_applicable);
  const std::string effects = f.effect_table().text("term")[0];
  CHECK(refused("mu", {"linear(z)", effects}) == code::not_applicable);
}
