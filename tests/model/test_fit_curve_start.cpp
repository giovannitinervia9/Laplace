// fit() on a parameter that is a curve of a value with coefficients inside, mu = f(x + b w). The reference holds b at the points
// of a grid: each fit is then penalized least squares, without the search for a start that is tested here.
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <functional>

using namespace fit_test;

namespace {

const lm::fit_options penalized{.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
const lm::value_range interval{-1.6, 1.6};

// y = sin(4 (x + 0.5 w)) + 0.3 noise, and a column that is w less its mean
struct sine_data {
  lm::data_table table;
  numbers w;
  std::size_t rows = 120;
  sine_data() {
    et::rng r(81);
    numbers x, y;
    double mean = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
      x.push_back(2 * r.unif() - 1);
      w.push_back(2 * r.unif() - 1);
      y.push_back(std::sin(4.0 * (x.back() + 0.5 * w.back())) + 0.3 * r.norm());
      mean += w.back() / static_cast<double>(rows);
    }
    numbers centred = w;
    for (double& v : centred) v -= mean;
    table.add_column("x", std::move(x));
    table.add_column("w", numbers(w));
    table.add_column("centred", std::move(centred));
    table.add_column("y", std::move(y));
  }
};

lm::smooth_of_term_options curve_options(std::optional<double> lambda) {
  lm::smooth_of_term_options o{.dimension = 8, .range = interval};
  if (lambda) o.hyper = {{"lambda", lm::hold_value(*lambda)}};
  return o;
}

lm::model_description curve_model(const lm::term_sum& argument, bool sigma_held, std::optional<double> lambda) {
  lm::model_description m;
  const auto eta = m.value("eta", argument);
  m.response("y", sigma_held ? lm::named_distrib("gaussian1").hold("sigma", 0.3) : lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::smooth_of_term(eta, curve_options(lambda));
  return m;
}

void check_converged(const lm::fitted_model& f) {
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
}

using profile = std::function<lm::fitted_model(double)>;

// The point where the criterion of the fits with b held is lowest: a grid from -1.5 to 2, then golden section around its best point.
double lowest_of_profile(const profile& at) {
  double best = 0.0, lowest = HUGE_VAL;
  for (int k = -6; k <= 8; ++k)
    if (const double v = at(0.25 * k).criterion().value; v < lowest) lowest = v, best = 0.25 * k;
  const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
  double a = best - 0.25, d = best + 0.25, b = d - ratio * (d - a), c = a + ratio * (d - a);
  double vb = at(b).criterion().value, vc = at(c).criterion().value;
  while (d - a > 1e-7) {
    if (vb < vc) d = c, c = b, vc = vb, b = d - ratio * (d - a), vb = at(b).criterion().value;
    else a = b, b = c, vb = vc, c = a + ratio * (d - a), vc = at(c).criterion().value;
  }
  return 0.5 * (a + d);
}

}  // namespace

TEST_CASE("fit: a curve of x + b w ends at the best b of a grid") {
  const sine_data d;
  for (const bool sigma_held : {true, false}) {
    CAPTURE(sigma_held);
    const profile at = [&](double b) {
      return lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w").hold(b), sigma_held, 1.0), d.table, penalized);
    };
    const double b = lowest_of_profile(at);
    const lm::fitted_model reference = at(b);
    const lm::fitted_model f = lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w"), sigma_held, 1.0), d.table, penalized);
    check_converged(f);
    check_close("b", coefficient(f, "eta", "w"), b, 1e-6);
    check_close("criterion", f.criterion().value, reference.criterion().value, 1e-12);
    for (int j = 1; j <= 8; ++j) {
      const std::string label = "basis[" + std::to_string(j) + "]";
      check_close("coefficient of the curve", coefficient(f, "mu", label), coefficient(reference, "mu", label), 1e-5);
    }
  }
}

TEST_CASE("fit: the smoothing parameter of a curve of x + b w is estimated from the start that is found") {
  const sine_data d;
  const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
  for (const bool sigma_held : {true, false}) {
    CAPTURE(sigma_held);
    const lm::model_description m = curve_model(lm::offset_term("x") + lm::linear_term("w"), sigma_held, {});
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    check_converged(f);
    // from the curve fitted at the truth, b = 0.5
    const lm::fitted_model held =
        lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w").hold(0.5), sigma_held, 1.0), d.table, penalized);
    lm::fit_options from = tight;
    from.starts = {{"eta", "linear(w)", "w", 0.5}};
    const auto& c = held.coefficient_table();
    for (std::size_t i = 0; i < c.row_count(); ++i)
      if (c.text("equation")[i] != "eta")
        from.starts.push_back({c.text("equation")[i], c.text("term")[i], c.text("label")[i], c.numbers("estimate")[i]});
    const lm::fitted_model g = lm::fit(m, d.table, from);
    check_converged(g);
    check_close("criterion", f.criterion().value, g.criterion().value, 1e-10);
    check_close("b", coefficient(f, "eta", "w"), coefficient(g, "eta", "w"), 1e-6);
  }
}

TEST_CASE("fit: other ways to write the argument of a curve, and a start of its coefficient") {
  const sine_data d;
  const lm::fitted_model f = lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w"), true, 1.0), d.table, penalized);
  const double b = coefficient(f, "eta", "w");

  const lm::fitted_model one = lm::fit(curve_model(lm::linear_term("x").hold(1.0) + lm::linear_term("w"), true, 1.0), d.table, penalized);
  check_converged(one);
  check_close("x with a coefficient held at 1", coefficient(one, "eta", "w"), b, 1e-9);

  const lm::fitted_model centred = lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("centred"), true, 1.0), d.table, penalized);
  check_converged(centred);
  CHECK(std::abs(coefficient(centred, "eta", "centred") - 0.5) < 0.05);

  // the user's number is where the curve is fitted, and there are no others: the end is the maximum near it
  lm::fit_options o = penalized;
  o.starts = {{"eta", "linear(w)", "w", 0.3}};
  const lm::fitted_model near = lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w"), true, 1.0), d.table, o);
  check_converged(near);
  check_close("b from 0.3", coefficient(near, "eta", "w"), b, 1e-9);
  o.starts = {{"eta", "linear(w)", "w", -0.5}};
  const lm::fitted_model lower = lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w"), true, 1.0), d.table, o);
  check_converged(lower);
  CHECK(coefficient(lower, "eta", "w") < -0.5);
  CHECK(lower.criterion().value > f.criterion().value + 100.0);
}

TEST_CASE("fit: two coefficients inside a curve, in columns of different size") {
  et::rng r(7);
  numbers x, w, z, y;
  for (int i = 0; i < 200; ++i) {
    x.push_back(2 * r.unif() - 1);
    w.push_back(2 * r.unif() - 1);
    z.push_back(20 * r.unif());
    y.push_back(std::sin(3.0 * (x.back() + 0.5 * w.back() - 0.05 * (z.back() - 10))) + 0.3 * r.norm());
  }
  lm::data_table t;
  t.add_column("x", x), t.add_column("w", w), t.add_column("z", z), t.add_column("y", y);
  const auto at = [&](double b, double c) {
    return lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w").hold(b) + lm::linear_term("z").hold(c), false, 1.0), t, penalized)
        .criterion().value;
  };
  const lm::fitted_model f =
      lm::fit(curve_model(lm::offset_term("x") + lm::linear_term("w") + lm::linear_term("z"), false, 1.0), t, penalized);
  check_converged(f);
  const double b = coefficient(f, "eta", "w"), c = coefficient(f, "eta", "z"), v = f.criterion().value;
  check_close("the fit with both held there", at(b, c), v, 1e-12);
  for (const double e : {-1.0, 1.0}) {
    CHECK(at(b + 0.01 * e, c) > v);
    CHECK(at(b, c + 0.001 * e) > v);
  }
  for (int j = -4; j <= 4; ++j)
    for (int k = -4; k <= 4; ++k) {
      CAPTURE(j);
      CAPTURE(k);
      CHECK(at(0.25 * j, 0.025 * k) > v);
    }
}

TEST_CASE("fit: two curves, each of a value with a coefficient") {
  et::rng r(19);
  numbers x, w, z, v, y;
  for (int i = 0; i < 300; ++i) {
    for (numbers* c : {&x, &w, &z, &v}) c->push_back(2 * r.unif() - 1);
    y.push_back(std::sin(3.0 * (x.back() + 0.5 * w.back())) + std::cos(3.0 * (z.back() - 0.4 * v.back())) + 0.3 * r.norm());
  }
  lm::data_table t;
  t.add_column("x", x), t.add_column("w", w), t.add_column("z", z), t.add_column("v", v), t.add_column("y", y);
  const auto model = [](const lm::term_sum& first, const lm::term_sum& second) {
    lm::model_description m;
    const auto a = m.value("a", first), b = m.value("b", second);
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::smooth_of_term(a, curve_options(1.0)) + lm::smooth_of_term(b, curve_options(1.0));
    return m;
  };
  const lm::fitted_model f =
      lm::fit(model(lm::offset_term("x") + lm::linear_term("w"), lm::offset_term("z") + lm::linear_term("v")), t, penalized);
  check_converged(f);
  const double b = coefficient(f, "a", "w"), c = coefficient(f, "b", "v");
  CHECK(std::abs(b - 0.5) < 0.1);
  CHECK(std::abs(c + 0.4) < 0.1);
  const auto at = [&](double p, double q) {
    return lm::fit(model(lm::offset_term("x") + lm::linear_term("w").hold(p), lm::offset_term("z") + lm::linear_term("v").hold(q)), t, penalized)
        .criterion().value;
  };
  check_close("the fit with both held there", at(b, c), f.criterion().value, 1e-12);
  for (const double e : {-1.0, 1.0}) {
    CHECK(at(b + 0.01 * e, c) > f.criterion().value);
    CHECK(at(b, c + 0.01 * e) > f.criterion().value);
  }
}

TEST_CASE("fit: the start of the coefficients inside a curve is searched only where the rows say nothing of them") {
  const sine_data d;
  const auto setup_of = [&](const lm::model_description& m, const lm::fit_options& o) {
    return lm::detail_fit::prepare_fit(m, d.table, lm::check(m, d.table, o), o);
  };
  const auto place = [](const lm::detail_fit::fit_setup& s, const std::string& equation, const std::string& label) {
    for (std::size_t j = 0; j < s.lowered.coordinates.size(); ++j)
      if (s.lowered.coordinates[j].equation == equation && s.lowered.coordinates[j].label == label) return j;
    FAIL("no such coefficient");
    return std::size_t{0};
  };
  SUBCASE("the value feeds the mean too: the start is that of the law") {
    lm::model_description m;
    const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("w"));
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = eta;
    m.parameter("sigma") = lm::smooth_of_term(eta, curve_options({}));
    const auto s = setup_of(m, {});
    CHECK(s.starts == le::row_model_start_values<le::law_table>(s.model));
  }
  SUBCASE("a constant of the argument stays at zero, and the column beside it is searched") {
    const auto s = setup_of(curve_model(lm::intercept_term() + lm::offset_term("x") + lm::linear_term("w"), true, 1.0), penalized);
    CHECK(s.starts.front()[place(s, "eta", "intercept")] == 0.0);
    double largest = 0.0;
    for (const double v : d.w) largest = std::max(largest, std::abs(v));
    // an eighth of the interval for the largest size of the column, on the side of the truth
    CHECK(s.starts.front()[place(s, "eta", "w")] == doctest::Approx(0.125 * 3.2 / largest).epsilon(1e-12));
  }
  SUBCASE("a column far from zero moves the argument by no more than a quarter of the interval") {
    lm::data_table t = d.table;
    numbers far(d.rows);
    et::rng r(5);
    for (double& v : far) v = 1000.0 + r.unif();
    t.add_column("far", far);
    const lm::model_description m = curve_model(lm::offset_term("x") + lm::linear_term("far"), true, 1.0);
    const auto s = lm::detail_fit::prepare_fit(m, t, lm::check(m, t, penalized), penalized);
    CHECK(std::abs(s.starts.front()[place(s, "eta", "far")]) * *std::ranges::max_element(far) <= 0.25 * 3.2 * (1.0 + 1e-12));
  }
  SUBCASE("a flat curve of the user stays, and so do the coefficients inside it") {
    lm::fit_options o;
    for (int j = 1; j <= 8; ++j) o.starts.push_back({"mu", "smooth_of(eta)", "basis[" + std::to_string(j) + "]", 0.1});
    const auto s = setup_of(curve_model(lm::offset_term("x") + lm::linear_term("w"), true, {}), o);
    CHECK(s.starts.front()[place(s, "eta", "w")] == 0.0);
    for (int j = 1; j <= 8; ++j) CHECK(s.starts.front()[place(s, "mu", "basis[" + std::to_string(j) + "]")] == 0.1);
  }
}

TEST_CASE("fit: the levels of a factor inside a curve stay at zero while the start is searched") {
  constexpr int n = 400, count = 8;
  et::rng r(3);
  numbers x, w, y, effect;
  std::vector<std::int64_t> group;
  labels names;
  for (int k = 0; k < count; ++k) {
    effect.push_back(k == 0 ? 0.0 : 0.3 * r.norm());
    names.push_back("level " + std::to_string(k));
  }
  for (int i = 0; i < n; ++i) {
    x.push_back(2 * r.unif() - 1);
    w.push_back(2 * r.unif() - 1);
    group.push_back(i % count);
    y.push_back(std::sin(4.0 * (x.back() + 0.5 * w.back() + effect[static_cast<std::size_t>(i % count)])) + 0.3 * r.norm());
  }
  lm::data_table t;
  t.add_column("x", x), t.add_column("w", w), t.add_column("y", y), t.add_factor("group", group, names);
  const lm::model_description m = curve_model(lm::offset_term("x") + lm::linear_term("w") + lm::linear_term("group"), false, 1.0);
  const auto s = lm::detail_fit::prepare_fit(m, t, lm::check(m, t, penalized), penalized);
  int levels = 0;
  for (std::size_t j = 0; j < s.lowered.coordinates.size(); ++j) {
    const lm::lowered_coordinate& c = s.lowered.coordinates[j];
    if (c.equation != "eta") continue;
    if (c.label == "w") {
      CHECK(s.starts.front()[j] != 0.0);
    } else {
      CHECK(s.starts.front()[j] == 0.0);
      ++levels;
    }
  }
  CHECK(levels == count - 1);
  const lm::fitted_model f = lm::fit(m, t, penalized);
  check_converged(f);
  // from the truth: the curve fitted there, then everything free
  lm::fit_options from = penalized;
  from.starts = {{"eta", "linear(w)", "w", 0.5}};
  for (int k = 1; k < count; ++k)
    from.starts.push_back({"eta", "linear(group)", "group[" + names[static_cast<std::size_t>(k)] + "]", effect[static_cast<std::size_t>(k)]});
  const lm::fitted_model g = lm::fit(m, t, from);
  check_converged(g);
  check_close("criterion from the truth", f.criterion().value, g.criterion().value, 1e-10);
  check_close("b from the truth", coefficient(f, "eta", "w"), coefficient(g, "eta", "w"), 1e-6);
}

TEST_CASE("fit: the progress function stops the search for the start of a coefficient inside a curve") {
  const sine_data d;
  const lm::model_description m = curve_model(lm::offset_term("x") + lm::linear_term("w"), true, {});
  const lm::model_description one = curve_model(lm::offset_term("x") + lm::linear_term("w"), true, 1.0);
  // the calls before the first step of the criterion: the fits that compare starts make more than one search
  long before = 0;
  bool outer = false;
  const lm::fitted_model whole = lm::fit(m, d.table, {}, [&](const lm::fit_progress& p) {
    if (p.phase == lm::fit_phase::criterion_search) outer = true;
    if (!outer) before = p.coefficient_searches;
    return lm::fit_request::proceed;
  });
  check_converged(whole);
  CHECK(before >= 5);
  for (const bool marginal : {true, false}) {
    CAPTURE(marginal);
    for (const int last : {1, 3}) {
      CAPTURE(last);
      int calls = 0;
      const lm::fitted_model f = lm::fit(marginal ? m : one, d.table, marginal ? lm::fit_options{} : penalized, [&](const lm::fit_progress&) {
        return ++calls == last ? lm::fit_request::stop : lm::fit_request::proceed;
      });
      CHECK(calls == last);
      CHECK(f.certificate().stopped_by_request);
      CHECK(f.certificate().state == lm::certificate_state::not_converged);
    }
  }
  struct own_error : std::invalid_argument { using std::invalid_argument::invalid_argument; };
  CHECK_THROWS_AS(lm::fit(m, d.table, {}, [](const lm::fit_progress&) -> lm::fit_request { throw own_error("the user's"); }), own_error);
}
