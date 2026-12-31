// The degrees of freedom of a smooth by a factor, level by level: against the row of the term, and against the same model
// with the curve of each level written as a term of its own, a smooth that an indicator multiplies.
#include "fit_common.hpp"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

// The largest error measured is in brackets.
constexpr double bound_sum = 1e-13;   // rows of a term against its row (4.5e-16)
constexpr double bound_apart = 1e-6;  // the two ways of writing the model, each fit where its search ends (2.3e-8)

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
const std::array<const char*, 3> counts = {"coefficients", "degrees_of_freedom", "corrected_degrees_of_freedom"};

struct level_data {
  numbers y, x, w;
  std::vector<int> g, h;
  labels names{"F", "M", "none"};
  std::array<numbers, 3> indicator;
  lm::data_table table;  // it reads the vectors above
  level_data() {
    et::rng r(73);
    for (int i = 0; i < 180; ++i) {
      const int level = i % 3;
      x.push_back(r.unif()), w.push_back(r.unif()), g.push_back(level), h.push_back((i / 3) % 6);
      const double curve = level == 0 ? std::sin(6.0 * x.back()) : level == 1 ? 1.5 * std::cos(9.0 * x.back()) : std::sin(8.0 * x.back());
      y.push_back(0.3 * level + curve * (1.0 + std::sin(5.0 * w.back())) + std::sin(6.0 * w.back()) +
                  0.15 * (h.back() - 2.5) + 0.3 * r.norm());
      for (int l = 0; l < 3; ++l) indicator[static_cast<std::size_t>(l)].push_back(l == level ? 1.0 : 0.0);
    }
    table.add_column("y", y), table.add_column("x", x), table.add_column("w", w);
    table.add_factor("g", g, names), table.add_factor("h", h, {"1", "2", "3", "4", "5", "6"});
    for (std::size_t l = 0; l < 3; ++l) table.add_column("is_" + names[l], indicator[l]);
  }
};

// maximum likelihood has the coefficients without a law on the criterion, restricted likelihood integrates them
lm::fitted_model fit_mean(lm::term_sum mean, const lm::data_table& t) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mean);
  lm::fitted_model f = lm::fit(m, t, tight);
  INFO(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}
lm::plain_term with_role(lm::plain_term t, bool ml) { return ml ? t.role(lm::on_criterion) : t.role(lm::integrated); }

// The rows of the levels of `term`, which add up to its row.
std::vector<std::size_t> level_rows(const lm::fitted_model& f, const std::string& term) {
  const lm::result_table by = f.degrees_of_freedom_by_column(), all = f.degrees_of_freedom_table();
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < by.row_count(); ++i)
    if (by.text("grouping")[i].empty() && by.text("equation")[i] == "mu" && by.text("term")[i] == term) rows.push_back(i);
  REQUIRE(rows.size() == 3);
  const std::size_t whole = row_of(all, {{"equation", "mu"}, {"term", term}});
  for (const char* c : counts) {
    double sum = 0.0;
    for (const std::size_t i : rows) sum += by.numbers(c)[i];
    CHECK(std::isfinite(sum));
    check_close(term + ", sum of " + c, sum, all.numbers(c)[whole], bound_sum);
  }
  CHECK(labels{by.text("column")[rows[0]], by.text("column")[rows[1]], by.text("column")[rows[2]]} == labels{"F", "M", "none"});
  return rows;
}

// The levels of the first smooth of `together` against the three smooths of `apart`.
void check_against_apart(const lm::fitted_model& together, const std::string& term, const lm::fitted_model& apart,
                         const std::string& before) {
  check_close("criterion", together.criterion().value, apart.criterion().value, 1e-11);
  const std::vector<std::size_t> rows = level_rows(together, term);
  const lm::result_table by = together.degrees_of_freedom_by_column(), all = apart.degrees_of_freedom_table();
  CHECK(apart.degrees_of_freedom_by_column().row_count() == 0);  // a number in `by`
  for (const std::size_t i : rows) {
    const std::size_t own = row_of(all, {{"equation", "mu"}, {"term", before + ", by = is_" + by.text("column")[i] + ")"}});
    for (const char* c : counts) check_close(term + ", " + c, by.numbers(c)[i], all.numbers(c)[own], bound_apart);
  }
}

}  // namespace

TEST_CASE("inference: the degrees of freedom of a smooth by a factor, for each level, are those of a smooth for each level") {
  const level_data d;
  for (const bool ml : {false, true}) {
    CAPTURE(ml);
    const auto curve = [&](const std::string& by) {
      return with_role(lm::smooth_term("x", {.dimension = 8, .penalty = lm::difference_penalty(2), .by = by}), ml);
    };
    const lm::fitted_model together =
        fit_mean(with_role(lm::intercept_term(), ml) + with_role(lm::linear_term("g"), ml) + curve("g"), d.table);
    const lm::fitted_model apart = fit_mean(with_role(lm::linear_term({"is_F", "is_M", "is_none"}), ml) + curve("is_F") +
                                                curve("is_M") + curve("is_none"), d.table);
    check_against_apart(together, "smooth(x, by = g)", apart, "smooth(x");
  }
}

TEST_CASE("inference: the degrees of freedom of a surface by a factor, for each level") {
  const level_data d;
  for (const bool ml : {false, true}) {
    CAPTURE(ml);
    const auto surface = [&](const std::string& by) {
      return with_role(lm::tensor_smooth_term({"x", "w"}, {.margins = {{.dimension = 5}, {.dimension = 4}}, .common_to_margins = true, .by = by}), ml);
    };
    const lm::fitted_model together =
        fit_mean(with_role(lm::intercept_term(), ml) + with_role(lm::linear_term("g"), ml) + surface("g"), d.table);
    const lm::fitted_model apart = fit_mean(with_role(lm::linear_term({"is_F", "is_M", "is_none"}), ml) + surface("is_F") +
                                                surface("is_M") + surface("is_none"), d.table);
    check_against_apart(together, "tensor_smooth(x, w, by = g)", apart, "tensor_smooth(x, w");
  }
}

TEST_CASE("inference: the rows of a grouping come first, and those of the levels have no grouping") {
  const level_data d;
  const lm::fitted_model f = fit_mean(lm::intercept_term() + lm::linear_term("g") + lm::smooth_term("w", {.dimension = 6}) +
                                          lm::smooth_term("x", {.dimension = 8, .by = "g", .common_to_levels = true}) + lm::random_term("h"),
                                      d.table);
  const lm::result_table t = f.degrees_of_freedom_by_column();
  CHECK(t.text("grouping") == labels{"h", "", "", ""});
  CHECK(t.text("column") == labels{"1", "F", "M", "none"});
  CHECK(t.text("equation") == labels{"mu", "mu", "mu", "mu"});
  CHECK(level_rows(f, "smooth(x, by = g)") == std::vector<std::size_t>{1, 2, 3});
  const lm::result_table all = f.degrees_of_freedom_table();
  const std::size_t effects = row_of(all, {{"equation", "mu"}, {"term", t.text("term")[0]}});
  for (const char* c : counts) check_close("effects", t.numbers(c)[0], all.numbers(c)[effects], bound_sum);
}
