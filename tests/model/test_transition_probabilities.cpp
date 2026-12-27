// The probabilities of the moves between hidden states on rows of data, against the logistic function of the coefficients, the
// delta method by hand and the likelihood of the series.
#include "after_fit_common.hpp"
#include "description_models.hpp"

#include <array>

using namespace after_fit_test;

namespace {

constexpr int length = 400;

double logistic(double v) { return 1.0 / (1.0 + std::exp(-v)); }
double poisson_mass(double y, double mu) { return std::exp(y * std::log(mu) - mu - std::lgamma(y + 1.0)); }

double drawn_count(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

// One series of two well separated states, with means 2 and exp(2). The move from the first state reads the z of the row that
// it leaves.
struct chain_data {
  numbers y, z, time;  // the table reads them where they are
  lm::data_table table;
  explicit chain_data(bool curved = false) {  // curved: both moves are a curve of z
    et::rng r(61);
    int state = 0;
    for (int i = 0; i < length; ++i) {
      z.push_back(std::sin(0.7 * i)), time.push_back(i);
      y.push_back(drawn_count(r, state == 0 ? 2.0 : std::exp(2.0)));
      const double curve = logistic(-0.5 + 2.0 * std::cos(3.0 * z.back()));
      if (r.unif() < (curved ? curve : state == 0 ? logistic(-1.0 + 1.2 * z.back()) : 0.3)) state = 1 - state;
    }
    table.add_column("y", y);
    table.add_column("z", z);
    table.add_column("time", time);
  }
};

lm::model_description chain_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::fit_options from_near() {
  return {.method = lm::fit_method::penalized_likelihood,
          .inner_tolerance = 1e-12,
          .starts = {{"mu[1]", "intercept", "intercept", 0.7}, {"mu[2]", "intercept", "intercept", 2.0}}};
}

// A chain of two states holds 4 linear predictors. For an equation of one move and a constant of the other the
// second mean is the exponential of the first.
lm::model_description one_equation_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  m.parameter("mu").component(1) = lm::intercept_term();
  m.parameter("mu").component(2) = m.parameter("mu").component(1).value();
  m.transition(1, 2) = lm::intercept_term() + lm::linear_term("z");
  return m;
}

lm::fit_options from_first_mean() {
  return {.method = lm::fit_method::penalized_likelihood,
          .inner_tolerance = 1e-12,
          .starts = {{"mu[1]", "intercept", "intercept", 0.7}}};
}

std::string move(int a, int b) { return "transition[" + std::to_string(a) + ", " + std::to_string(b) + "]"; }
std::string error_name(int a, int b) { return "standard_error(" + move(a, b) + ")"; }

// The fit of a chain whose two moves read one equation, which `write` makes on the description.
template <class Write>
lm::fitted_model fit_moves(const chain_data& d, Write write, lm::fit_method method = lm::fit_method::penalized_likelihood) {
  lm::model_description m = chain_model();
  const lm::term_sum shared = write(m);
  m.transition(1, 2) = shared;
  m.transition(2, 1) = shared;
  lm::fit_options options = from_near();
  options.method = method;
  const lm::fitted_model f = lm::fit(m, d.table, options);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

void check_same_moves(const chain_data& d, const lm::fitted_model& f, const lm::fitted_model& g, double bound) {
  for (const auto kind : {lm::covariance_kind::conditional, lm::covariance_kind::with_criterion_uncertainty}) {
    const lm::result_table p = f.transition_probability_table(d.table, kind), q = g.transition_probability_table(d.table, kind);
    double value = 0.0, error = 0.0;
    for (std::size_t i = 0; i < p.row_count(); ++i)
      for (const auto& [a, b] : {std::pair{1, 2}, std::pair{2, 1}}) {
        value = std::fmax(value, relative(p.numbers(move(a, b))[i], q.numbers(move(a, b))[i]));
        CHECK(std::isnan(p.numbers(error_name(a, b))[i]) == std::isnan(q.numbers(error_name(a, b))[i]));
        if (!std::isnan(q.numbers(error_name(a, b))[i]))
          error = std::fmax(error, std::fabs(p.numbers(error_name(a, b))[i] / q.numbers(error_name(a, b))[i] - 1.0));
      }
    check_close("probabilities", value, 0.0, bound);
    check_close("standard errors", error, 0.0, bound);
  }
}

}  // namespace

TEST_CASE("transition probabilities: an equation and a constant, at new rows and at those of the fit") {
  const chain_data d;
  const lm::fitted_model f = lm::fit(one_equation_model(), d.table, from_first_mean());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  lm::data_table more;  // the column of the equation alone
  const numbers z{-2.0, 0.0, 0.4, 3.0};
  more.add_column("z", z);
  const lm::result_table p = f.transition_probability_table(more);
  REQUIRE(p.row_count() == 4);
  labels names;
  for (const auto& c : p.columns()) names.push_back(c.name);
  CHECK(names == labels{move(1, 1), move(1, 2), move(2, 1), move(2, 2), error_name(1, 1), error_name(1, 2), error_name(2, 1),
                        error_name(2, 2)});

  const lm::named_covariance v = f.covariance(lm::covariance_kind::conditional);
  const std::size_t n = v.names.row_count();
  const auto place = [&](const std::string& equation, const std::string& label) {
    for (std::size_t j = 0; j < n; ++j)
      if (v.names.text("equation")[j] == equation && v.names.text("label")[j] == label) return j;
    FAIL("no coefficient " << label << " of " << equation);
    return n;
  };
  const std::size_t c = place(move(1, 2), "intercept"), s = place(move(1, 2), "z"), back = place(move(2, 1), "intercept");
  const double constant_12 = coefficient(f, move(1, 2), "intercept"), slope = coefficient(f, move(1, 2), "z");
  const double p21 = logistic(coefficient(f, move(2, 1), "intercept"));
  for (std::size_t i = 0; i < z.size(); ++i) {
    const double p12 = logistic(constant_12 + slope * z[i]);
    const double var = v.values[c * n + c] + 2.0 * z[i] * v.values[c * n + s] + z[i] * z[i] * v.values[s * n + s];
    check_close("move from 1 to 2", p.numbers(move(1, 2))[i], p12, 1e-14);
    check_close("staying in 1", p.numbers(move(1, 1))[i], 1.0 - p12, 1e-14);
    check_close("move from 2 to 1", p.numbers(move(2, 1))[i], p21, 1e-14);
    check_close("staying in 2", p.numbers(move(2, 2))[i], 1.0 - p21, 1e-14);
    check_close("standard error of the move from 1", p.numbers(error_name(1, 2))[i], p12 * (1.0 - p12) * std::sqrt(var), 1e-10);
    CHECK(p.numbers(error_name(1, 1))[i] == p.numbers(error_name(1, 2))[i]);
    check_close("standard error of the move from 2", p.numbers(error_name(2, 1))[i],
                p21 * (1.0 - p21) * std::sqrt(v.values[back * n + back]), 1e-10);
  }

  // the forward sum with the row of each time as the matrix of the move to the next one is the likelihood of the fit
  const lm::result_table own = f.transition_probability_table(d.table);
  REQUIRE(own.row_count() == static_cast<std::size_t>(length));
  const lm::result_table means = f.fitted_value_table();
  const std::array<double, 2> mu{means.numbers("mu[1]")[0], means.numbers("mu[2]")[0]};
  std::array<double, 2> state{0.5, 0.5};
  double log_likelihood = 0.0;
  for (std::size_t i = 0; i < static_cast<std::size_t>(length); ++i) {
    const double one = state[0] * poisson_mass(d.y[i], mu[0]), two = state[1] * poisson_mass(d.y[i], mu[1]);
    log_likelihood += std::log(one + two);
    state = {(one * own.numbers(move(1, 1))[i] + two * own.numbers(move(2, 1))[i]) / (one + two),
             (one * own.numbers(move(1, 2))[i] + two * own.numbers(move(2, 2))[i]) / (one + two)};
  }
  check_close("log-likelihood", f.conditional_log_likelihood(), log_likelihood, 1e-11);
}

TEST_CASE("transition probabilities: two moves that read one named value") {
  const chain_data d;
  lm::model_description m = chain_model();
  const auto shared = m.value("move", lm::intercept_term() + lm::linear_term("z"));
  m.transition(1, 2) = shared;
  m.transition(2, 1) = shared;
  const lm::fitted_model f = lm::fit(m, d.table, from_near());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table p = f.transition_probability_table(d.table);
  for (std::size_t i = 0; i < d.z.size(); i += 57) {
    const double moving = logistic(coefficient(f, "move", "intercept") + coefficient(f, "move", "z") * d.z[i]);
    for (const int a : {1, 2}) {
      check_close("move", p.numbers(move(a, 3 - a))[i], moving, 1e-14);
      check_close("staying", p.numbers(move(a, a))[i], 1.0 - moving, 1e-14);
    }
    CHECK(p.numbers(error_name(1, 2))[i] > 0.0);
    CHECK(p.numbers(error_name(1, 2))[i] == p.numbers(error_name(2, 1))[i]);
  }
}

TEST_CASE("transition probabilities: a sum of named values is the equation written with one") {
  const chain_data d;
  const lm::fitted_model one = fit_moves(d, [](lm::model_description& m) -> lm::term_sum {
    return m.value("move", lm::intercept_term() + lm::linear_term("z"));
  });
  CHECK(one.transition_probability_table(d.table).numbers(error_name(1, 2))[3] > 0.0);
  check_same_moves(d, fit_moves(d, [](lm::model_description& m) -> lm::term_sum {
    return m.value("a", lm::intercept_term()) + m.value("b", lm::linear_term("z"));
  }), one, 1e-8);
  // a value beside a term, and one inside another
  check_same_moves(d, fit_moves(d, [](lm::model_description& m) -> lm::term_sum {
    const auto inner = m.value("b", lm::linear_term("z"));
    return m.value("outer", lm::intercept_term() + inner);
  }), one, 1e-8);
}

TEST_CASE("transition probabilities: a smooth and the constant beside it in two values") {
  const chain_data d(true);
  const auto curve = [] { return lm::smooth_term("z", {.dimension = 6}); };
  const auto method = lm::fit_method::marginal_laplace;
  const lm::fitted_model one = fit_moves(d, [&](lm::model_description& m) -> lm::term_sum {
    return m.value("move", lm::intercept_term() + curve());
  }, method);
  check_same_moves(d, fit_moves(d, [&](lm::model_description& m) -> lm::term_sum {
    return m.value("a", lm::intercept_term()) + m.value("b", curve());
  }, method), one, 1e-5);
}

TEST_CASE("transition probabilities: a curve of both moves beside a slope of one") {
  const chain_data d(true);
  lm::model_description m = one_equation_model();
  const auto curve = m.value("curve", lm::smooth_term("z", {.dimension = 6, .penalty = lm::derivative_penalty(1)}));
  m.transition(1, 2) = lm::intercept_term() + curve;
  const auto slope = m.value("slope", lm::linear_term("z").role(lm::on_criterion));
  m.transition(2, 1) = lm::intercept_term() + slope + curve;
  lm::fit_options options = from_first_mean();
  options.method = lm::fit_method::marginal_laplace;
  const lm::fitted_model f = lm::fit(m, d.table, options);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  // alone the curve has no standard error beside the slope of the second move; the first move, a whole equation, has one
  CHECK(!f.term_table("curve", "smooth(z)", d.table, lm::covariance_kind::conditional).text("no_error_because").front().empty());
  const lm::result_table p = f.transition_probability_table(d.table, lm::covariance_kind::conditional);
  for (const auto& [a, b] : {std::pair{1, 2}, std::pair{2, 1}})
    for (const double e : p.numbers(error_name(a, b))) CHECK(e > 0.0);
}

TEST_CASE("transition probabilities: two moves with a constant each and one slope") {
  const chain_data d;
  lm::model_description m = one_equation_model();
  const auto slope = m.value("slope", lm::linear_term("z"));
  m.transition(1, 2) = lm::intercept_term() + slope;
  m.transition(2, 1) = lm::intercept_term() + slope;
  const lm::fitted_model f = lm::fit(m, d.table, from_first_mean());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table p = f.transition_probability_table(d.table, lm::covariance_kind::conditional);
  const lm::named_covariance v = f.covariance(lm::covariance_kind::conditional);
  const std::size_t n = v.names.row_count();
  const auto place = [&](const std::string& equation) {
    return static_cast<std::size_t>(std::ranges::find(v.names.text("equation"), equation) - v.names.text("equation").begin());
  };
  const std::size_t s = place("slope");
  REQUIRE(s < n);
  for (const int a : {1, 2}) {
    const std::size_t c = place(move(a, 3 - a));
    REQUIRE(c < n);
    for (const std::size_t i : {0u, 5u, 200u}) {
      const double z = d.z[i], moving = logistic(coefficient(f, move(a, 3 - a), "intercept") + coefficient(f, "slope", "z") * z);
      const double var = v.values[c * n + c] + 2.0 * z * v.values[c * n + s] + z * z * v.values[s * n + s];
      check_close("move", p.numbers(move(a, 3 - a))[i], moving, 1e-14);
      check_close("standard error", p.numbers(error_name(a, 3 - a))[i], moving * (1.0 - moving) * std::sqrt(var), 1e-10);
    }
  }
}

TEST_CASE("transition probabilities: constant moves have the numbers of the table of the constants") {
  const chain_data d;
  const lm::fitted_model f = lm::fit(chain_model(), d.table, from_near());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table more;
  const numbers anything{1.0, 2.0};
  more.add_column("anything", anything);
  const lm::result_table p = f.transition_probability_table(more, lm::covariance_kind::conditional);
  const lm::result_table constants = f.constant_parameter_table(lm::covariance_kind::conditional);
  REQUIRE(p.row_count() == 2);
  for (int a = 1; a <= 2; ++a)
    for (int b = 1; b <= 2; ++b) {
      const auto at = static_cast<std::size_t>(std::ranges::find(constants.text("parameter"), move(a, b)) - constants.text("parameter").begin());
      REQUIRE(at < constants.row_count());
      CHECK(p.numbers(move(a, b)) == numbers(2, constants.numbers("estimate")[at]));
      CHECK(p.numbers(error_name(a, b)) == numbers(2, constants.numbers("standard_error")[at]));
      CHECK(p.numbers(error_name(a, b))[0] > 0.0);
    }
}

TEST_CASE("transition probabilities: what is refused") {
  const chain_data d;
  const lm::fitted_model f = lm::fit(one_equation_model(), d.table, from_first_mean());
  lm::data_table without;
  const numbers time{1.0};
  without.add_column("time", time);
  CHECK(error_of([&] { (void)f.transition_probability_table(without); }).code() == code::unknown_name);

  lm::model_description m = one_equation_model();
  m.transition(1, 2) = lm::intercept_term() + lm::offset_term("z");
  const lm::fitted_model with_offset = lm::fit(m, d.table, from_first_mean());
  CHECK(error_of([&] { (void)with_offset.transition_probability_table(d.table); }).code() == code::not_applicable);

  const auto inside = m.value("inside", lm::offset_term("z"));  // in a value that the equation reads
  m.transition(1, 2) = lm::intercept_term() + inside;
  const lm::fitted_model with_value = lm::fit(m, d.table, from_first_mean());
  CHECK(error_of([&] { (void)with_value.transition_probability_table(d.table); }).code() == code::not_applicable);

  const linear_data plain_data(40);
  const lm::fitted_model plain = lm::fit(model_description_test::linear_regression(), plain_data.table);
  CHECK(error_of([&] { (void)plain.transition_probability_table(plain_data.table); }).code() == code::not_applicable);
}
