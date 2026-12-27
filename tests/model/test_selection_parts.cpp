// Cross-validation: the parts of the data, the weights that leave a part out, and what only one part says.
#include "selection_common.hpp"

#include "../../src/model/selection.hpp"

#include <numeric>
#include <set>

using namespace selection_test;
namespace ld = laplace::model::detail_fit;

namespace {

constexpr int n = 48, p = 3;

// the level of row i: rows of one level are not all together, so the engine reads the rows in another order
int level_of(int i) { return i % 24 / 2; }

// y ~ X with effects of the 12 levels of g, and a factor whose second level has two rows
struct grouped_data {
  numbers y, x, w, z;
  std::vector<int> g, rare;
  grouped_data() {
    et::rng r(5);
    for (int i = 0; i < n; ++i) {
      g.push_back(level_of(i)), rare.push_back(i / 2 == 3), w.push_back(1.0 + i % 3), z.push_back(r.norm());
      double mean = 0.5 + 0.3 * (g.back() % 3);
      for (int j = 0; j < p; ++j) x.push_back(r.norm()), mean += (j == 0 ? 0.9 : 0.0) * x.back();
      y.push_back(mean + 0.6 * r.norm());
    }
  }
  // the rows for which `keep` is true
  template <class F>
  lm::data_table table(F&& keep) const {
    numbers yk, xk, wk, zk;
    std::vector<int> gk, rk;
    for (int i = 0; i < n; ++i) {
      if (!keep(i)) continue;
      const auto u = static_cast<std::size_t>(i);
      yk.push_back(y[u]), wk.push_back(w[u]), zk.push_back(z[u]), gk.push_back(g[u]), rk.push_back(rare[u]);
      for (int j = 0; j < p; ++j) xk.push_back(x[u * p + static_cast<std::size_t>(j)]);
    }
    lm::data_table t;
    labels names;
    for (int k = 0; k < 12; ++k) names.push_back("g" + std::to_string(k));
    const auto rows = static_cast<std::int64_t>(yk.size());
    t.add_column("y", std::move(yk)), t.add_column("w", std::move(wk)), t.add_column("z", std::move(zk));
    t.add_matrix("X", std::move(xk), rows, p, lm::matrix_order::row_major);
    t.add_factor("g", std::move(gk), names), t.add_factor("rare", std::move(rk), labels{"no", "yes"});
    return t;
  }
  lm::data_table table() const {
    return table([](int) { return true; });
  }
};

std::vector<std::int64_t> all_rows() {
  std::vector<std::int64_t> rows(n);
  std::iota(rows.begin(), rows.end(), std::int64_t{0});
  return rows;
}

}  // namespace

TEST_CASE("selection parts: every row is in one part, in sizes that differ by one at most") {
  const lm::data_table t = grouped_data().table();
  const auto parts = [&](const lm::selection_rule& rule, std::uint64_t seed) {
    return ld::data_parts(rule, t, all_rows(), seed);
  };
  const lm::selection_rule five = lm::cross_validation({.folds = 5});
  const std::vector<int> a = parts(five, 1);
  REQUIRE(a.size() == static_cast<std::size_t>(n));
  std::vector<int> size(5, 0);
  for (const int k : a) ++size.at(static_cast<std::size_t>(k));
  std::ranges::sort(size);
  CHECK(size == std::vector<int>{9, 9, 10, 10, 10});
  CHECK(parts(five, 1) == a);
  CHECK(parts(five, 2) != a);
  CHECK(!std::ranges::is_sorted(a));

  // levels are never divided, and are dealt out like rows
  const std::vector<int> b = parts(lm::cross_validation({.folds = 5, .by = "g"}), 1);
  std::vector<std::set<int>> levels(5);
  for (int i = 0; i < n; ++i) {
    CHECK(b[static_cast<std::size_t>(i)] == b[static_cast<std::size_t>(i % 24 / 2 * 2)]);
    levels.at(static_cast<std::size_t>(b[static_cast<std::size_t>(i)])).insert(level_of(i));
  }
  for (const auto& one : levels) CHECK((one.size() == 2 || one.size() == 3));
}

TEST_CASE("selection parts: a fit with weights zero is the fit to a table without those rows" * doctest::test_suite("slow")) {
  const grouped_data d;
  const lm::data_table whole = d.table();
  const auto model = [](lm::hyper_setting lambda) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = std::move(lambda)})) +
                        lm::random_term("g");
    m.weights("w");
    return m;
  };
  const numbers values = {12.0, 3.0};
  lm::fit_options o = by_rule(lm::cross_validation({.folds = 3, .by = "g"}));
  o.seed = 7;
  const lm::fitted_model f = lm::fit(model(lm::candidate_values(values)), whole, o);
  CHECK(f.selection()->seed == 7);
  const std::vector<int> part = ld::data_parts(*o.selection, whole, f.plan().rows, 7);
  lm::fit_options alone;
  alone.inner_tolerance = alone.outer_tolerance = 1e-12;
  for (std::size_t v = 0; v < values.size(); ++v) {
    double score = 0.0;
    for (int k = 0; k < 3; ++k) {
      const lm::fitted_model g = lm::fit(model(lm::hold_value(values[v])),
                                         d.table([&](int i) { return part[static_cast<std::size_t>(i)] != k; }), alone);
      const double sigma = constant(g, "sigma"), a = coefficient(g, "mu", "intercept");
      const numbers b = own_coefficients(g, p);
      for (int i = 0; i < n; ++i) {
        const auto u = static_cast<std::size_t>(i);
        if (part[u] != k) continue;
        double mean = a;  // the effect of a level left out is at the centre of its law, zero
        for (std::size_t j = 0; j < b.size(); ++j) mean += b[j] * d.x[u * p + j];
        const double e = (d.y[u] - mean) / sigma;
        score += d.w[u] * (std::log(2.0 * std::acos(-1.0)) + 2.0 * std::log(sigma) + e * e);
      }
    }
    check_close("score", f.selection_table().numbers("rule_value")[v], score, 1e-6);
  }
}

TEST_CASE("selection parts: a level whose rows are all in one part is refused by name") {
  const grouped_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("rare") +
                      lm::penalized_term("X", lm::lasso_law({.lambda = lm::candidate_values({3.0, 1.0})}));
  // the two rows of the level have the same level of g, so any parts by g keep them together
  const lm::model_error e =
      error_of([&] { (void)lm::fit(m, d.table(), by_rule(lm::cross_validation({.folds = 3, .by = "g"}))); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::not_identified);
  CHECK(std::string(e.what()).find("the coefficient `mu, linear(rare), rare[yes]`") != std::string::npos);
  CHECK(std::string(e.what()).find("without that part nothing estimates it") != std::string::npos);
}
