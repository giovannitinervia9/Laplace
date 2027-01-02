// Responses observed in different ways and joined by a Gaussian copula: the description and its text, what validate()
// refuses, the lowered rows, and the limit of three discrete or censored values against the engine's own check.
#include "lower_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/pdmat/ar1.hpp>

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace lower_test;
using lm::column_response;
using lm::interval_response;
using lm::joint_response;
using lm::left_censored_response;
using lm::named_distrib;
using lm::right_censored_response;
using validate_test::check_error;
using validate_test::check_valid;
using validate_test::with_law;

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

// y, y2 and count of the small table, an event, an upper end and times for count
lm::data_table table() {
  lm::data_table t = small_table();
  t.add_column("died", numbers{1, 0, 1, 0, 1, 0});
  t.add_column("upper", numbers{1.5, 2.5, 0.5, 4.0, inf, 1.0});
  return t;
}

lm::distrib_description copula(std::vector<std::string> laws) {
  std::vector<lm::distrib_description> margins;
  for (const std::string& law : laws) margins.push_back(named_distrib(law));
  return lm::copula_distrib(std::move(margins), lm::ar1_correlation());
}

lm::model_description two(lm::response_description first, lm::response_description second,
                          std::vector<std::string> laws = {"gamma1", "gamma1"}) {
  return with_law(joint_response({std::move(first), std::move(second)}), copula(std::move(laws)));
}

}  // namespace

TEST_CASE("joint response: description and its text") {
  const lm::response_description r =
      joint_response({column_response("cost"), right_censored_response("time", "died"), interval_response("low", "high")});
  CHECK(r.kind == lm::response_kind::joint);
  CHECK(r.columns == labels{"cost", "time", "low"});
  CHECK(r.responses.size() == 3);
  // without a censored response it is a vector of columns, and one response is itself
  CHECK(joint_response({column_response("a"), column_response("b")}) == lm::response_description{"a", "b"});
  CHECK(joint_response({"a", "b"}) == lm::response_description{"a", "b"});
  CHECK(joint_response({right_censored_response("time", "died")}) == right_censored_response("time", "died"));

  const lm::model_description m = with_law(r, copula({"gamma1", "weibull", "gaussian1"}));
  const std::string text = lm::description_text(m);
  const lm::model_description back = lm::description_from_text(text);
  CHECK(back == m);
  CHECK(lm::description_text(back) == text);
  std::string flat;
  for (const char c : text)
    if (c != ' ' && c != '\n') flat += c;
  CHECK(flat.find(R"("response":{"kind":"joint","responses":[{"columns":["cost"]},{"kind":"right_censored","time":"time",)"
                  R"("event":"died"},{"kind":"interval","lower":"low","upper":"high"}],"distrib":)") != std::string::npos);
  CHECK(back != with_law(joint_response({column_response("cost"), left_censored_response("time", "died"),
                                         interval_response("low", "high")}),
                         copula({"gamma1", "weibull", "gaussian1"})));
}

TEST_CASE("joint response: names of the parameters and of the compiled form") {
  check_valid(two("y2", right_censored_response("y", "died")), table());
  check_valid(two(interval_response("y", "upper"), "count", {"gamma1", "poisson"}), table());
  lm::model_description m = two("y2", right_censored_response("y", "died"));
  m.parameter("y.mu") = lm::intercept_term() + lm::linear_term("x");
  check_valid(m, table());
  const lm::distrib_form form = lm::described_form(copula({"gamma1", "weibull"}), true);
  CHECK(lm::form_text(form) == "gaussian(ar1_correlation) of gamma1, weibull, windowed");
  CHECK(lm::law_unit_name("copula", form, {.rows = true}) == "censored_gaussian_copula-ar1-gamma1-weibull");
  lm::distrib_description student = copula({"gamma1", "weibull"});
  student.coupling = lm::student_coupling(lm::ar1_correlation());
  CHECK(lm::law_unit_name("copula", lm::described_form(student, true), {.rows = true}).empty());
}

TEST_CASE("joint response: what is refused without the data") {
  const auto t = table();
  const auto censored = right_censored_response("y", "died");
  lm::distrib_description student = copula({"gamma1", "gamma1"});
  student.coupling = lm::student_coupling(lm::ar1_correlation());
  CHECK(check_error(with_law(joint_response({"y2", censored}), student), t, code::not_applicable,
                    "response: `copula`: the response `y` is censored, and a Student t copula joins only values observed "
                    "exactly in this version. Take the Gaussian copula")
            .column == "y");
  check_error(two("y2", right_censored_response("y", "died").entry("z")), t, code::not_applicable,
              "response: `y` is limited to a window by the column `z`, which a response joined with others does not take in "
              "this version");
  check_error(two("y2", column_response("y").exit("z")), t, code::not_applicable,
              "response: `y` is limited to a window by the column `z`, which a response joined with others does not take in "
              "this version");
  check_error(two(lm::box_cox_response("y2"), censored), t, code::not_applicable,
              "response: `y2` has a Box-Cox transform, which a response joined with others does not take in this version");
  check_error(two(column_response("y2").field("size", "size"), censored), t, code::not_applicable,
              "response: `y2` has the field `size`, which a response joined with others does not take in this version");
  check_error(two("y2", censored, {"gamma1", "vonmises"}), t, code::not_applicable,
              "response: `vonmises` is the law of an angle: it is neither censored nor limited to a window");
  check_error(two(censored, column_response({"y2", "x", "z"})), t, code::length_mismatch,
              "response: a response joined with others is one column, or the two columns of a censored one, and response 2 has "
              "3 columns");
  check_error(two("y", censored), t, code::duplicate_name, "response: `copula`: the coordinate `y` is given twice");
  check_error(two("y2", right_censored_response("y", "nothing")), code::unknown_name,
              "response: the data have no column `nothing`; their columns are `count`, `one`, `of_g`, `size`, `g`, `h`, `single`, `y`, "
              "`y2`, `x` and 3 more");

  auto renamed = joint_response({"y2", censored});
  renamed.columns[1] = "t";
  check_error(with_law(renamed, copula({"gamma1", "gamma1"})), t, code::contradictory_statement,
              "response: a response joined with others has the name of its first column: response 2 is `y`, and the description "
              "calls it `t`");
  renamed.columns.pop_back();
  renamed.columns.push_back("y"), renamed.columns.push_back("z");
  check_error(with_law(renamed, copula({"gamma1", "gamma1", "gamma1"})), t, code::length_mismatch,
              "response: a response joined with others has one name: there are 2 responses and 3 names");

  const std::string one = "response: `copula` is the law of several responses, and only one is given";
  for (const lm::response_description& r :
       {censored, column_response("y"), interval_response("y", "upper"), lm::box_cox_response("y"), column_response("y").entry("z")})
    check_error(with_law(r, copula({"gamma1", "gamma1"})), t, code::length_mismatch, one);

  const std::string vector = " is the law of a vector, whose values cannot be censored, limited to a window or transformed in "
                             "this version";
  const std::string remedy = ". Take a Gaussian copula with `gaussian1` margins, which is the same law";
  const auto joined = joint_response({"y2", censored});
  const auto gaussian_law = [&](lm::structure_description s) { return with_law(joined, lm::mvgaussian_distrib(std::move(s))); };
  check_error(with_law(joined, lm::mvgaussian_distrib()), t, code::unsupported_combination,
              "response: `mvgaussian`" + vector + remedy);
  check_error(gaussian_law(lm::unstructured_structure()), t, code::unsupported_combination,
              "response: `mvgaussian`" + vector + remedy);
  check_error(gaussian_law(lm::scaled_structure(lm::ar1_correlation())), t, code::unsupported_combination,
              "response: `mvgaussian`" + vector + remedy);
  check_error(gaussian_law(lm::factor_structure(1)), t, code::unsupported_combination, "response: `mvgaussian`" + vector);
  check_error(with_law(joined, lm::mvstudent_distrib()), t, code::unsupported_combination, "response: `mvstudent`" + vector);
  check_error(with_law(joined, named_distrib("gamma1")), t, code::length_mismatch,
              "response: `gamma1` is the law of one number, and the response has 2 columns. Use the law of a vector, such as "
              "`copula`");
}

TEST_CASE("joint response: what is refused in the data") {
  lm::data_table t = small_table();
  t.add_column("died", numbers{1, 0, 1, 2, 1, 0});
  const auto place = check_error(two("y2", right_censored_response("y", "died")), t, code::invalid_number,
                                 "response `y`: the event must be 0 or 1, and column `died` is 2 at row 4");
  CHECK(place.column == "died");
  CHECK(place.row == 4);
  t = small_table();
  t.add_column("upper", numbers{1.5, 2.5, 0.5, 2.0, 2.5, 1.0});
  check_error(two("y2", interval_response("y", "upper")), t, code::bounds_out_of_order,
              "response `y`: the lower end of an interval is above the upper one, 3 and 2, at row 4");
  t.add_column("never", numbers(6, 0.0));
  check_error(two("x", left_censored_response("z", "never")), t, code::outside_support,
              "response `z`: no value of `gamma1` agrees with what is observed at row 2 (3 such rows); its values are numbers "
              "above 0");
  check_error(two("z", interval_response("y", "y")), t, code::outside_support,
              "response `z`: column `z` is -1 at row 2 (3 such rows), and the values of `gamma1` are numbers above 0");

  // half of a response
  t = small_table();
  t.add_column("died", numbers{1, 0, missing, 1, 1, 0});
  const auto half = check_error(two("y2", right_censored_response("y", "died")), t, code::missing_value,
                                "response: one of the two columns of `y` is missing at row 3. Give both, or neither where it "
                                "was not observed",
                                lm::missing_rule::keep_observed);
  CHECK(half.column == "y");
  CHECK(half.row == 3);
  CHECK(lm::validate(two("y2", right_censored_response("y", "died")), t, lm::missing_rule::drop_rows).size() == 5);

  // a censored value that says nothing is no value: a gamma variable is always above 0
  t = small_table();
  t.add_column("time", numbers(6, 0.0));
  t.add_column("never", numbers(6, 0.0));
  check_error(two("y2", right_censored_response("time", "never")), t, code::not_identified,
              "response: no row has a value of the column `time`. Leave the column out");
}

TEST_CASE("joint response: at most three discrete or censored values in a row") {
  lm::data_table t = table();
  for (const char* name : {"c1", "c2", "c3"}) t.add_column(name, numbers{0, 1, 2, 3, 1, 0});
  const auto model = [](lm::response_description last) {
    return with_law(joint_response({"c1", "c2", "c3", std::move(last)}), copula({"poisson", "poisson", "poisson", "gamma1"}));
  };
  const auto place = check_error(model(right_censored_response("y", "died")), t, code::capacity_exceeded,
                                 "response: 4 responses are discrete or censored, `c1`, `c2`, `c3` and `y`, at row 2 (3 such "
                                 "rows), and `copula` takes at most 3 in a row. Leave out one of these columns");
  CHECK(place.row == 2);
  CHECK(place.capacity.counted == "interval_responses");
  CHECK(place.capacity.needed == 4.0);
  CHECK(place.capacity.limit == 3.0);
  t.add_column("always", numbers(6, 1.0));
  check_valid(model(right_censored_response("y", "always")), t);
}

// every pair of a way to observe four responses and of values, in the checks and in the engine
TEST_CASE("joint response: the count of a row is that of the engine") {
  using law = laplace::distrib::mv_censored_distrib<laplace::distrib::elliptical_copula_distrib<
      laplace::distrib::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>, laplace::distrib::gamma1_distrib,
      laplace::distrib::poisson_distrib>>;
  const law engine(law::uncensored_type(laplace::pdmat::ar1_pdmat(4), {0, 1, 0, 1}));
  // ends of one response: exact, above, below, between, everywhere, above the start of the support
  const std::vector<std::pair<double, double>> ways = {{2, 2}, {2, inf}, {-inf, 2}, {1, 3}, {-inf, inf}, {0, inf}};
  const lm::model_description m =
      with_law(joint_response({interval_response("a1", "b1"), interval_response("a2", "b2"), interval_response("a3", "b3"),
                               interval_response("a4", "b4")}),
               copula({"gamma1", "poisson", "gamma1", "poisson"}));
  int refused = 0, taken = 0;
  for (std::size_t code4 = 0; code4 < 6 * 6 * 6 * 6; ++code4) {
    std::size_t rest = code4;
    std::vector<double> record(5 * 8, 2.0);  // five rows, of which the first is the one under test
    for (std::size_t i = 1; i < 5; ++i)      // the others have one response each, so that each is seen
      for (std::size_t k = 0; k < 4; ++k)
        if (k + 1 != i) record[i * 8 + k] = -inf, record[i * 8 + 4 + k] = inf;
    for (std::size_t k = 0; k < 4; ++k, rest /= 6) record[k] = ways[rest % 6].first, record[4 + k] = ways[rest % 6].second;
    lm::data_table t;
    for (std::size_t k = 0; k < 4; ++k) {
      numbers a, b;
      for (std::size_t i = 0; i < 5; ++i) a.push_back(record[i * 8 + k]), b.push_back(record[i * 8 + 4 + k]);
      t.add_column("a" + std::to_string(k + 1), std::move(a));
      t.add_column("b" + std::to_string(k + 1), std::move(b));
    }
    bool by_checks = false, by_engine = false;
    try {
      lm::validate(m, t);
    } catch (const lm::model_validation_error& e) {
      by_checks = true;
      if (e.code() != code::capacity_exceeded) FAIL_CHECK(e.what());
    }
    try {
      engine.check_records(5, 8, record.data(), nullptr);
    } catch (const std::invalid_argument&) {
      by_engine = true;
    }
    CAPTURE(code4);
    CHECK(by_checks == by_engine);
    (by_checks ? refused : taken) += 1;
  }
  CHECK(refused > 100);
  CHECK(taken > 100);
}

TEST_CASE("joint response: the lowered rows") {
  lm::data_table t = table();  // y 1.5 2 0.5 3 2.5 1, count 0 3 1 2 5 4, y2 .5 1 .25 2 1.5 3
  const lm::model_description m =
      with_law(joint_response({interval_response("y", "upper"), "y2", right_censored_response("count", "died")}),
               copula({"gamma1", "gamma1", "poisson"}));
  const lm::lowered_model low = lowered(m, t);
  CHECK(low.windowed);
  CHECK(low.spec.response_dimension == 3);
  CHECK(low.response_coordinates == labels{"y", "y2", "count"});
  CHECK(low.spec.y == numbers{1.5, 0.5, 0, 2.0, 1.0, 4, 0.5, 0.25, 1, 3.0, 2.0, 3, 2.5, 1.5, 5, 1.0, 3.0, 5});
  CHECK(low.spec.distrib_data == std::vector<int>{0, 1, 2});
  CHECK(low.spec.data_column == std::vector<numbers>{{1.5, 2.5, 0.5, 4.0, inf, 1.0},
                                                     {0.5, 1.0, 0.25, 2.0, 1.5, 3.0},
                                                     {0, inf, 1, inf, 5, inf}});
  CHECK(decided(low, "", "", "A row of `count` whose event is 0 has a whole number larger than its time, the time excluded."));

  // an exact response in the censored form: equal ends
  lm::lowered_model exact = lowered(with_law({"y", "count"}, copula({"gamma1", "poisson"})), t);
  CHECK_FALSE(exact.windowed);
  lm::window_exact_response(exact);
  CHECK(exact.windowed);
  CHECK(exact.spec.data_column == std::vector<numbers>{{1.5, 2.0, 0.5, 3.0, 2.5, 1.0}, {0, 3, 1, 2, 5, 4}});

  // new rows observe nothing
  lm::data_table grid;
  grid.add_column("x", numbers{1, 2});
  const lm::lowered_model fresh = lm::lower_new_rows(m, low, grid, {0, 1});
  CHECK(fresh.windowed);
  CHECK(fresh.spec.y == numbers(6, -inf));
  CHECK(fresh.spec.data_column == std::vector<numbers>(3, numbers(2, inf)));
}
