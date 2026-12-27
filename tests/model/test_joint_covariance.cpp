// The standard errors of the tables, by what they take as known: against covariance(), and the same whatever is on the
// criterion.
#include "after_fit_common.hpp"
#include "description_models.hpp"

#include <laplace/model/confidence_intervals.hpp>

using namespace after_fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
constexpr auto joint = lm::covariance_kind::with_criterion_uncertainty;
constexpr auto conditional = lm::covariance_kind::conditional;

struct mixed_data {
  lm::data_table table;
  mixed_data() {
    et::rng r(29);
    numbers y, x1, x2;
    std::vector<int> group;
    labels names;
    for (int k = 0; k < 8; ++k) {
      names.push_back("g" + std::to_string(k));
      for (int i = 0; i < k % 4 + 4; ++i) {
        x1.push_back(r.norm()), x2.push_back(r.norm() + 0.5 * x1.back()), group.push_back(k);
        y.push_back(1.0 + 0.8 * x1.back() - 0.4 * x2.back() + (0.3 * k - 1.0) + 0.7 * r.norm());
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x1", std::move(x1));
    table.add_column("x2", std::move(x2));
    table.add_factor("g", std::move(group), std::move(names));
  }
};

struct curve_data {
  lm::data_table table;
  curve_data() {
    et::rng r(31);
    numbers y, x, back;
    for (int i = 0; i < 120; ++i) {
      x.push_back(10.0 * r.unif()), back.push_back(10.0 - x.back());
      y.push_back(std::sin(x.back()) + 0.3 * r.norm());
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("back", std::move(back));
  }
};

void same_columns(const std::string& what, const lm::result_table& a, const lm::result_table& b, double bound) {
  REQUIRE(a.row_count() == b.row_count());
  for (std::size_t i = 0; i < a.row_count(); ++i) {
    CHECK(b.numbers("standard_error")[i] >= 0.0);
    check_close(what, a.numbers("standard_error")[i], b.numbers("standard_error")[i], bound);
  }
}

std::string term_of(const lm::fitted_model& f, const char* label) {
  return f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"equation", "mu"}, {"label", label}})];
}

}  // namespace

TEST_CASE("standard errors: the same whichever coefficients are on the criterion") {
  const mixed_data d;
  const auto model = [](lm::coordinate_role constant, lm::coordinate_role first, lm::coordinate_role second) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").hold("sigma", 0.7));
    m.parameter("mu") = lm::intercept_term().role(constant) + lm::linear_term({"x1", "x2"}).role("x1", first).role("x2", second) +
                        lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.9)}}});
    return m;
  };
  const lm::fitted_model none = lm::fit(model(lm::integrated, lm::integrated, lm::integrated), d.table, tight);
  const std::string linear = term_of(none, "x1");
  for (const lm::fitted_model& f : {lm::fit(model(lm::on_criterion, lm::on_criterion, lm::on_criterion), d.table, tight),
                                    lm::fit(model(lm::integrated, lm::on_criterion, lm::integrated), d.table, tight)}) {
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    same_columns("coefficients", f.coefficient_table(), none.coefficient_table(), 1e-13);
    same_columns("effects", f.effect_table(), none.effect_table(), 1e-13);
    same_columns("a linear term", f.term_table("mu", linear, d.table), none.term_table("mu", linear, d.table), 1e-13);
    // with the numbers on the criterion taken as known the effects are more certain
    CHECK(f.effect_table(conditional).numbers("standard_error")[0] < f.effect_table().numbers("standard_error")[0]);
  }
}

TEST_CASE("standard errors: every table has those of covariance() of its kind") {
  const mixed_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  for (const lm::covariance_kind kind : {joint, conditional}) {
    const std::string called = kind == joint ? "with_criterion_uncertainty" : "conditional";
    CAPTURE(called);
    const lm::result_table t = f.coefficient_table(kind), effects = f.effect_table(kind);
    const lm::named_covariance c = f.covariance(kind);
    const std::size_t n = c.names.row_count();
    REQUIRE(n == t.row_count() - (kind == conditional ? 1u : 0u));  // that of sigma is on the criterion
    for (std::size_t a = 0; a < n; ++a) {
      const std::size_t row = row_of(t, {{"equation", c.names.text("equation")[a]}, {"label", c.names.text("label")[a]}});
      check_close("a coefficient", t.numbers("standard_error")[row], std::sqrt(c.values[a * (n + 1)]), 1e-10);
    }
    for (const lm::result_table& one : {t, effects, f.constant_parameter_table(kind)})
      for (const std::string& text : one.text("covariance")) CHECK(text == called);
    for (std::size_t i = 0; i < effects.row_count(); ++i)
      CHECK(effects.numbers("standard_error")[i] ==
            t.numbers("standard_error")[row_of(t, {{"label", "g[" + effects.text("level")[i] + "]"}})]);
  }
  CHECK(f.coefficient_table().numbers("standard_error") == f.coefficient_table(joint).numbers("standard_error"));
  CHECK(f.effect_table().numbers("standard_error") == f.effect_table(joint).numbers("standard_error"));
  // sigma, the only constant, is on the criterion alone: the kinds agree
  CHECK(f.constant_parameter_table().numbers("standard_error") == f.constant_parameter_table(conditional).numbers("standard_error"));
}

TEST_CASE("standard errors: those of a curve do not depend on where its constant is, nor on the direction of the axis") {
  const curve_data d;
  const auto held = [](lm::coordinate_role constant, const char* column) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").hold("sigma", 0.3));
    m.parameter("mu") = lm::intercept_term().role(constant) +
                        lm::smooth_term(column, {.dimension = 10, .hyper = {{"lambda", lm::hold_value(2.0)}}});
    return m;
  };
  const auto curve = [&](const lm::model_description& m) {
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    return f.term_table("mu", term_of(f, "basis[1]"), d.table);
  };
  const lm::result_table reference = curve(held(lm::integrated, "x"));
  same_columns("constant on the criterion", curve(held(lm::on_criterion, "x")), reference, 1e-13);
  same_columns("the axis turned", curve(held(lm::integrated, "back")), reference, 1e-13);
  same_columns("both", curve(held(lm::on_criterion, "back")), reference, 1e-13);

  // the smoothness and sigma estimated, the constant integrated
  const auto free = [](const char* column) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::smooth_term(column, {.dimension = 10});
    return m;
  };
  same_columns("the axis turned, all estimated", curve(free("back")), curve(free("x")), 1e-8);
}

TEST_CASE("confidence_intervals: the covariance of a Wald interval is that of the tables, by default and by name") {
  const curve_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("x", {.dimension = 10});
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const auto width = [](const lm::result_table& t, std::size_t row) {
    return (t.numbers("upper")[row] - t.numbers("lower")[row]) / (2.0 * 1.959963984540054);
  };
  const lm::fitted_quantity basis{"mu", term_of(f, "basis[1]"), "basis[1]"};
  for (const lm::covariance_kind kind : {joint, conditional}) {
    lm::interval_request request{.statistic = lm::wald_statistic{.covariance = kind}};
    const lm::result_table t = f.coefficient_table(kind), all = lm::confidence_intervals(f, request);
    for (std::size_t j = 0; j < t.row_count(); ++j) check_close("a row", width(all, j), t.numbers("standard_error")[j], 1e-12);
    // the constant beside the curve is a sum of coordinates, one of them on the criterion
    const lm::result_table named = lm::confidence_intervals(f, d.table, {basis, {"mu", "intercept", "intercept"}}, request);
    check_close("a coefficient by name", width(named, 0), t.numbers("standard_error")[row_of(t, {{"label", "basis[1]"}})], 1e-12);
    check_close("the constant by name", width(named, 1), t.numbers("standard_error")[0], 1e-12);
    if (kind != joint) continue;
    const lm::result_table by_default = lm::confidence_intervals(f);
    CHECK(by_default.numbers("lower") == all.numbers("lower"));
    CHECK(by_default.text("covariance")[0] == "with_criterion_uncertainty");
    request.statistic = lm::wald_statistic{joint, lm::wald_reference::satterthwaite};
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, d.table, {basis}, request); }).code() == code::not_applicable);
  }
  const lm::result_table ratio = lm::confidence_intervals(f, d.table, {basis}, {.statistic = lm::lrt_statistic{}});
  CHECK(ratio.text("covariance")[0].empty());
}
