// lower_plain_model() on the forms of a response: censored rows, windows, constant bounds, points of mass, transformed and
// held laws, the Box-Cox transform, and what is refused.
#include <doctest/doctest.h>

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>

#include "lower_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace lower_test;
using validate_test::with_column;
using validate_test::with_law;
namespace ld = laplace::distrib;

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
double below(double x) { return std::nextafter(x, -inf); }
double above(double x) { return std::nextafter(x, inf); }

lm::data_table with_event(numbers event) { return with_column("event", std::move(event)); }

// y, entry, exit and upper of a windowed model whose law has no data of its own
void check_rows(const lm::lowered_model& m, const numbers& y, const numbers& entry, const numbers& exit, const numbers& upper) {
  CHECK(m.windowed);
  CHECK(m.spec.response_dimension == 1);
  CHECK(m.spec.y == y);
  CHECK(m.spec.data_column == std::vector<numbers>{entry, exit, upper});
  CHECK(m.spec.distrib_data == std::vector<int>{0, 1, 2});
}

// the sum of the log-densities of a prototype over the rows, read as the engine reads them
template <class D>
double log_likelihood(const D& law, const std::vector<double>& theta, const lm::lowered_model& m) {
  double sum = 0.0;
  for (std::size_t i = 0; i < m.spec.y.size(); ++i) {
    numbers fields;
    for (const int c : m.spec.distrib_data) fields.push_back(m.spec.data_column[c][i]);
    const auto unit = ld::distrib_at_unit(law, theta.data(), fields.data());
    if constexpr (D::kind == ld::distrib_kind::continuous)
      sum += unit.logpdf(m.spec.y[i]);
    else
      sum += unit.logpmf(m.spec.y[i]);
  }
  return sum;
}

}  // namespace

TEST_CASE("lowering: censored rows of a continuous law") {
  const auto t = with_event({1, 0, 1, 0, 1, 0});  // y is 1.5, 2, 0.5, 3, 2.5, 1
  const numbers no_entry(6, -inf), no_exit(6, inf), y{1.5, 2.0, 0.5, 3.0, 2.5, 1.0};
  const auto right = lowered(with_law(lm::right_censored_response("y", "event"), lm::named_distrib("weibull")), t);
  check_rows(right, y, no_entry, no_exit, {1.5, inf, 0.5, inf, 2.5, inf});
  CHECK(right.law == lm::named_distrib("weibull"));
  CHECK(right.decisions.empty());
  const auto left = lowered(with_law(lm::left_censored_response("y", "event"), lm::named_distrib("weibull")), t);
  check_rows(left, {1.5, -inf, 0.5, -inf, 2.5, -inf}, no_entry, no_exit, y);

  const auto ends = with_column("upper", {1.5, 2.5, 0.5, 4.0, 2.5, 1.0});
  const auto between = lowered(with_law(lm::interval_response("y", "upper"), lm::named_distrib("weibull")), ends);
  check_rows(between, y, no_entry, no_exit, {1.5, 2.5, 0.5, 4.0, 2.5, 1.0});
}

TEST_CASE("lowering: censored rows of a law on the whole numbers") {
  const auto t = with_event({0, 0, 1, 0, 1, 1});  // count is 0, 3, 1, 2, 5, 4
  const auto right = lowered(with_law(lm::right_censored_response("count", "event"), lm::named_distrib("poisson")), t);
  check_rows(right, {1, 4, 1, 3, 5, 4}, numbers(6, -inf), numbers(6, inf), {inf, inf, 1, inf, 5, 4});
  CHECK(decided(right, "", "", "A row whose event is 0 has a whole number larger than its time, the time excluded."));
  const auto t2 = with_event({1, 0, 1, 0, 1, 1});
  const auto left = lowered(with_law(lm::left_censored_response("count", "event"), lm::named_distrib("poisson")), t2);
  check_rows(left, {0, -inf, 1, -inf, 5, 4}, numbers(6, -inf), numbers(6, inf), {0, 2, 1, 1, 5, 4});
  CHECK(decided(left, "", "", "A row whose event is 0 has a whole number smaller than its time, the time excluded."));

  // a time between two whole numbers
  auto half = with_event({0, 0, 0, 0, 0, 0});
  half.add_column("time", numbers{0.5, 1.5, 2.5, 3.5, 4.5, 5.5});
  CHECK(lowered(with_law(lm::right_censored_response("time", "event"), lm::named_distrib("poisson")), half).spec.y ==
        numbers{1, 2, 3, 4, 5, 6});
  CHECK(lowered(with_law(lm::left_censored_response("time", "event"), lm::named_distrib("poisson")), half)
            .spec.data_column[2] == numbers{0, 1, 2, 3, 4, 5});

  // the size of a binomial stays the first of its data
  const auto binomial = lowered(
      with_law(lm::right_censored_response("count", "event").field("size", "size"), lm::named_distrib("binomial")), t);
  REQUIRE(binomial.spec.data_column.size() == 4);
  CHECK(binomial.spec.data_column[0] == numbers(6, 5.0));
  CHECK(binomial.spec.data_column[3] == numbers{inf, inf, 1, inf, 5, 4});
  CHECK(binomial.spec.distrib_data == std::vector<int>{0, 1, 2, 3});
}

TEST_CASE("lowering: a point of mass at the time of a censored row is not beyond it") {
  lm::data_table t = with_event({0, 1, 1, 0, 1, 1});
  t.add_column("time", numbers{0.0, 0.0, 0.5, 3.0, 2.5, 1.0});
  const auto right = lowered(
      with_law(lm::right_censored_response("time", "event"), lm::named_distrib("gamma1").adjusted_at(0)), t);
  CHECK(right.spec.y == numbers{above(0.0), 0.0, 0.5, 3.0, 2.5, 1.0});
  CHECK(right.spec.data_column[2] == numbers{inf, 0.0, 0.5, inf, 2.5, 1.0});
  // below 1 there are the beta law and the point at 0, not the one at 1
  lm::data_table s = with_event({0, 1, 1, 0, 1, 1});
  s.add_column("share", numbers{1.0, 0.0, 0.5, 0.25, 1.0, 0.75});
  const auto left = lowered(with_law(lm::left_censored_response("share", "event"),
                                     lm::named_distrib("beta").adjusted_at(0).adjusted_at(1)), s);
  CHECK(left.spec.y == numbers{-inf, 0.0, 0.5, -inf, 1.0, 0.75});
  CHECK(left.spec.data_column[2] == numbers{below(1.0), 0.0, 0.5, 0.25, 1.0, 0.75});
}

TEST_CASE("lowering: windows by row and constant bounds") {
  const numbers y{1.5, 2.0, 0.5, 3.0, 2.5, 1.0};
  auto t = with_column("start", {0.5, 0.5, 0.25, 1.0, 1.0, 0.75});
  t.add_column("stop", numbers{4, 5, 6, 7, 8, 9});
  const numbers start{0.5, 0.5, 0.25, 1.0, 1.0, 0.75}, stop{4, 5, 6, 7, 8, 9};
  const auto gamma = [] { return lm::named_distrib("gamma1"); };
  const auto observed = [] { return lm::column_response("y"); };
  check_rows(lowered(with_law(observed().entry("start"), gamma()), t), y, start, numbers(6, inf), y);
  check_rows(lowered(with_law(observed().exit("stop"), gamma()), t), y, numbers(6, -inf), stop, y);

  // the bounds of the law and those of the row: the narrower holds
  const auto both = lowered(with_law(observed().entry("start").exit("stop"), gamma().truncated({.above = 0.4, .to = 6.5})), t);
  check_rows(both, y, {0.5, 0.5, 0.4, 1.0, 1.0, 0.75}, {4, 5, 6, 6.5, 6.5, 6.5}, y);
  CHECK(both.law == gamma());
  CHECK(decided(both, "", "", "The constant bounds of the law are part of the window of each row."));
  const auto closed = lowered(with_law(observed().entry("start"), gamma().truncated({.from = 0.5, .below = 10.0})), t);
  check_rows(closed, y, {0.5, 0.5, below(0.5), 1.0, 1.0, 0.75}, numbers(6, below(10.0)), y);

  // a point of mass is added to the truncated law, which keeps its bounds
  const auto law = gamma().adjusted_at(0).truncated({.above = 0.1});
  const auto mass = lowered(with_law(observed().entry("start"), law), t);
  check_rows(mass, y, start, numbers(6, inf), y);
  CHECK(mass.law == law);
}

TEST_CASE("lowering: the properties that change no row stay in the law") {
  for (const lm::distrib_description& law :
       {lm::named_distrib("gamma1").truncated({.above = 0.1}), lm::named_distrib("gamma1").adjusted_at(0),
        lm::named_distrib("gamma1").transformed(lm::log_map()), lm::named_distrib("student_t1").hold("nu", 5.0)}) {
    const auto m = lowered(with_law("y", law));
    CHECK(m.law == law);
    CHECK(!m.windowed);
    CHECK(m.spec.data_column.empty());
    CHECK(m.spec.y == numbers{1.5, 2.0, 0.5, 3.0, 2.5, 1.0});
  }
  // the bounds of a transformed law are those of the response
  const auto t = with_event({1, 0, 1, 0, 1, 0});
  const auto m = lowered(with_law(lm::right_censored_response("y", "event"),
                                  lm::named_distrib("gamma1").transformed(lm::log_map()).truncated({.above = 0.25})), t);
  check_rows(m, {1.5, 2.0, 0.5, 3.0, 2.5, 1.0}, numbers(6, 0.25), numbers(6, inf), {1.5, inf, 0.5, inf, 2.5, inf});
  CHECK(m.law == lm::named_distrib("gamma1").transformed(lm::log_map()));
  // a held parameter is an offset, with the setting kept in the law
  const auto held = lowered(with_law(lm::right_censored_response("y", "event"),
                                     lm::named_distrib("student_t1").hold("nu", 5.0)), t);
  CHECK(held.parameters[2].held == 5.0);
  CHECK(held.spec.offset.at(2) == numbers(6, 5.0));
  CHECK(held.law == lm::named_distrib("student_t1").hold("nu", 5.0));
}

TEST_CASE("lowering: a response observed exactly in the windowed form") {
  const auto gauss = ld::censored(ld::unit_truncated(ld::gaussian1_distrib{0.0, 1.0}));
  const std::vector<double> theta{1.2, 0.8};
  auto plain = lowered(with_law("y", lm::named_distrib("gaussian1")));
  const double exact = log_likelihood(ld::gaussian1_distrib{0.0, 1.0}, theta, plain);
  lm::window_exact_response(plain);
  check_rows(plain, plain.spec.y, numbers(6, -inf), numbers(6, inf), plain.spec.y);
  CHECK(log_likelihood(gauss, theta, plain) == doctest::Approx(exact).epsilon(1e-15));

  auto cut = lowered(with_law("y", lm::named_distrib("gaussian1").truncated({.from = 0.5, .to = 3.0})));
  const double bounded = log_likelihood(ld::truncated(ld::gaussian1_distrib{0.0, 1.0}, 0.5, 3.0), theta, cut);
  lm::window_exact_response(cut);
  CHECK(!cut.law.truncation);
  CHECK(log_likelihood(gauss, theta, cut) == doctest::Approx(bounded).epsilon(1e-14));
  CHECK(std::fabs(bounded - exact) > 0.1);

  // whole numbers from 0 to 5, the first included
  auto counts = lowered(with_law("count", lm::named_distrib("poisson").truncated({.from = 0, .below = 6})));
  const double five = log_likelihood(ld::truncated(ld::poisson_distrib{1.0}, 0.0, 5.0), {2.5}, counts);
  lm::window_exact_response(counts);
  CHECK(log_likelihood(ld::censored(ld::unit_truncated(ld::poisson_distrib{1.0})), {2.5}, counts) ==
        doctest::Approx(five).epsilon(1e-14));

  CHECK_THROWS_AS(lm::window_exact_response(counts), std::invalid_argument);  // it has a window now
  auto transformed = lowered(with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1")));
  CHECK_THROWS_AS(lm::window_exact_response(transformed), std::invalid_argument);
}

TEST_CASE("lowering: the exponent of a Box-Cox response") {
  auto d = with_law(lm::box_cox_response("y"), lm::named_distrib("student_t1").hold("nu", 5.0));
  const auto constant = lowered(d);
  REQUIRE(constant.parameters.size() == 4);
  CHECK(constant.parameters[3] == lm::lowered_parameter{"exponent", lm::identity_map(), {}});
  CHECK(constant.spec.param_value.size() == 3);  // those of the law
  CHECK(constant.coordinates.back() == lm::lowered_coordinate{"exponent", "intercept", "intercept", {3}});
  CHECK(!constant.windowed);

  // with a link, the transform reads its node
  d.parameter("exponent").link(lm::log_map()) = lm::intercept_term() + lm::linear_term("x");
  const auto m = lowered(d);
  REQUIRE(m.spec.nodes.size() == 4);  // the links of sigma and of the exponent, then the transform
  CHECK(m.spec.nodes[1].input[0] == 3);
  CHECK(m.spec.nodes[2].input[0] == 5);
  CHECK(m.spec.nodes[3].input[0] == 5);
  CHECK(m.spec.response_value == 6);
  CHECK(m.spec.contribution_value == 7);

  // held through its constant
  lm::model_description h = with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  h.parameter("exponent") = lm::intercept_term().hold(0.5);
  CHECK(lowered(h).held == std::vector<lm::held_coordinate>{{2, 0.5}});
}

TEST_CASE("lowering: what a Box-Cox response cannot have") {
  const auto refused = [](lm::response_description r, lm::distrib_description law, const std::string& what) {
    check_refused(with_law(std::move(r), std::move(law)), code::unsupported_combination,
                  "a Box-Cox response with " + what + ": the law is that of the transform, whose scale moves with "
                  "`exponent`. Transform the column before the model, or leave the transform out",
                  with_column("start", numbers(6, 0.1)));
  };
  const auto gaussian1 = [] { return lm::named_distrib("gaussian1"); };
  refused(lm::box_cox_response("y").entry("start"), gaussian1(), "a limit of the observed values by row");
  refused(lm::box_cox_response("y"), gaussian1().truncated({.above = -20}), "a truncated law");
  refused(lm::box_cox_response("y"), gaussian1().adjusted_at(1), "a point of mass");
}
