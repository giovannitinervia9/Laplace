// A smooth shared by several terms: the lowering, the counts and roles of the plan, the constant, the text, and what is
// refused.
#include "plan_same_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace plan_same_test;

namespace {

lm::model_description gaussian(lm::term_sum mu, lm::term_sum sigma) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  m.parameter("sigma") = std::move(sigma);
  return m;
}

const lm::term_sum one{lm::intercept_term()};

auto at = [](const char* column, lm::smooth_options o = {.dimension = 5}) {
  o.shared_curve = "f";
  return lm::smooth_term(column, std::move(o));
};

// `count` errors, one for each term that is at fault, all with this text
void refused(const lm::model_description& m, code expected, const std::string& text, std::size_t count = 1) {
  CAPTURE(text);
  const std::vector<std::string> found = refusals(m);
  CHECK(found.size() == count);
  for (const std::string& error : found) {
    CAPTURE(error);
    CHECK(error.starts_with(std::to_string(static_cast<int>(expected)) + ": "));
    CHECK(error.find(text) != std::string::npos);
  }
}

}  // namespace

TEST_CASE("shared smooth: the lowering has one curve") {
  const lm::data_table data = same_table();
  const lm::model_description m = gaussian(one + at("x"), one + at("z"));
  const lm::lowered_model low = lm::lower_plain_model(m, data, lm::validate(m, data));

  REQUIRE(low.smooths.size() == 1);
  const lm::lowered_smooth& s = low.smooths[0];
  CHECK(s.equation == "mu");
  REQUIRE(s.also_at.size() == 1);
  CHECK(s.also_at[0].equation == "sigma");
  CHECK(s.also_at[0].term == lm::term_identifier(at("z")));
  CHECK(s.also_at[0].column == "z");

  numbers x(static_cast<std::size_t>(data.rows())), z(static_cast<std::size_t>(data.rows()));
  data.read_column("x", x);
  data.read_column("z", z);
  const auto [x_min, x_max] = std::ranges::minmax(x);
  const auto [z_min, z_max] = std::ranges::minmax(z);
  const double lower = std::min(x_min, z_min), upper = std::max(x_max, z_max);
  REQUIRE(s.margins.size() == 1);
  CHECK(std::fabs(s.margins[0].lower - lower) <= 1e-14 * std::fmax(1.0, std::fabs(lower)));
  CHECK(std::fabs(s.margins[0].upper - upper) <= 1e-14 * std::fmax(1.0, std::fabs(upper)));

  int smooth_coordinates = 0;
  for (const lm::lowered_coordinate& c : low.coordinates) smooth_coordinates += c.term == s.term;
  CHECK(smooth_coordinates == s.columns);

  numbers sums(static_cast<std::size_t>(s.columns), 0.0);
  for (const laplace::engine::design_entries& d : low.spec.design)
    for (std::size_t k = 0; k < d.coefficient.size(); ++k) {
      const int c = d.coefficient[k];
      if (c >= s.first && c < s.first + s.columns) sums[static_cast<std::size_t>(c - s.first)] += d.value[k];
    }
  const double n_rows = static_cast<double>(2 * low.rows.size());
  for (std::size_t j = 0; j < sums.size(); ++j) {
    CAPTURE(j);
    CHECK(std::fabs(sums[j] / n_rows) < 1e-13);
  }
}

TEST_CASE("shared smooth: the plan counts the curve once") {
  const lm::model_description m = gaussian(one + at("x"), one + at("z"));
  check_same("shared curve", m);
  const lm::model_plan p = plan_of(m);
  CHECK(count_of(p, "numbers on the criterion") == 2);  // the constant of sigma and the smoothing parameter

  const lm::model_description on_crit = gaussian(one + at("x").role(lm::on_criterion), one + at("z").role(lm::on_criterion));
  const lm::model_plan p_crit = plan_of(on_crit);
  CHECK(count_of(p_crit, "numbers on the criterion") == 3);
  int free_flag = 0, free_label = 0;
  for (const lm::planned_term& t : p_crit.terms) {
    if (t.equation != "mu") continue;
    if (t.free_on_criterion) ++free_flag;
    if (t.role == lm::on_criterion && t.coefficients == labels{"free[1]"}) ++free_label;
  }
  CHECK(free_flag == 1);
  CHECK(free_label == 1);
}

TEST_CASE("shared smooth: the constant") {
  const lm::data_table data = same_table();
  const lm::model_description one_const = gaussian(one + at("x"), at("z"));
  const lm::lowered_model kept = lm::lower_plain_model(one_const, data, lm::validate(one_const, data));
  REQUIRE(kept.smooths.size() == 1);
  CHECK(kept.smooths[0].transform.empty());
  CHECK(kept.smooths[0].dropped_column < 0);

  const lm::model_description two_const = gaussian(one + at("x"), one + at("z"));
  const lm::lowered_model lost = lm::lower_plain_model(two_const, data, lm::validate(two_const, data));
  REQUIRE(lost.smooths.size() == 1);
  CHECK((!lost.smooths[0].transform.empty() || lost.smooths[0].dropped_column >= 0));
}

TEST_CASE("shared smooth: the text") {
  const std::string key = "\"shared_curve\"";
  const lm::model_description shared = gaussian(one + at("x"), one + at("z"));
  const lm::model_description plain = gaussian(one + lm::smooth_term("x", {.dimension = 5}), one);
  const std::string text = lm::description_text(shared);
  CHECK(text.find(key) != std::string::npos);
  CHECK(lm::description_text(plain).find(key) == std::string::npos);
  const lm::model_description back = lm::description_from_text(text);
  CHECK(lm::description_text(back) == text);
}

TEST_CASE("shared smooth: refusals") {
  refused(gaussian(one + at("x"), one), code::missing_statement, "only one smooth is the curve `f`");
  refused(gaussian(one + at("x"), one + at("z", {.dimension = 6})), code::contradictory_statement, "other options");
  refused(gaussian(one + at("x").role(lm::on_criterion), one + at("z")), code::contradictory_statement, "other options");
  refused(gaussian(one + at("x", {.dimension = 5, .by = "g"}), one + at("z", {.dimension = 5, .by = "g"})),
          code::unsupported_combination, "is not multiplied by a column", 2);
  refused(gaussian(one + at("x").hold("basis[1]", 0.0), one + at("z").hold("basis[1]", 0.0)),
          code::unsupported_combination, "are not held and take no role", 2);
}
