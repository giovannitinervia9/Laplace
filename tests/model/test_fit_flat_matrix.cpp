// Laws with a matrix of the data that is singular: what it leaves free may be in the rest of the model.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

// The matrix D'D of the first differences between consecutive coordinates, skipping pairs (i - 1, i) where i is in `starts`.
numbers chain(std::size_t n, const std::vector<std::size_t>& starts = {}) {
  numbers k(n * n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    if (std::ranges::find(starts, i) != starts.end()) continue;
    k[(i - 1) * n + (i - 1)] += 1.0;
    k[i * n + i] += 1.0;
    k[(i - 1) * n + i] -= 1.0;
    k[i * n + (i - 1)] -= 1.0;
  }
  return k;
}

struct coded {
  std::size_t n_levels;
  labels levels, columns;
  lm::data_table table;

  explicit coded(std::size_t n) : n_levels(n) {
    et::rng r(3);
    const std::size_t rows = n * 10;
    numbers y, half;
    std::vector<int> g;
    std::vector<numbers> indicators(n, numbers(rows, 0.0));
    for (std::size_t k = 0; k < n; ++k) {
      const std::string level(1, static_cast<char>('a' + k));
      levels.push_back(level);
      columns.push_back("g_" + level);
      const double effect = std::sin(static_cast<double>(k));
      for (std::size_t i = 0; i < 10; ++i) {
        const std::size_t row = k * 10 + i;
        g.push_back(static_cast<int>(k));
        indicators[k][row] = 1.0;
        half.push_back(k >= n / 2 ? 1.0 : 0.0);
        y.push_back(1.0 + effect + 0.5 * r.norm());
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("half", std::move(half));
    table.add_factor("g", std::move(g), levels);
    for (std::size_t k = 0; k < n; ++k) table.add_column(columns[k], std::move(indicators[k]));
  }

  void add(const std::string& name, numbers matrix, bool by_level = false) {
    const auto size = static_cast<std::int64_t>(n_levels);
    table.add_auxiliary_matrix(name, lm::dense_matrix(std::move(matrix), size, size, lm::matrix_order::row_major),
                               by_level ? levels : columns);
  }
};

lm::model_description model_a(const coded& d, const std::string& matrix, bool constant, const std::string& extra = "",
                              bool quadratic = false, bool hold_first = false) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const lm::distrib_description law =
      quadratic ? lm::quadratic_law(matrix) : lm::mvgaussian_distrib(lm::known_precision(matrix));
  auto term = lm::penalized_term(d.columns, law);
  if (hold_first) term.hold(d.columns.front(), 0.0);
  lm::term_sum mu = constant ? lm::intercept_term() + term : lm::term_sum(term);
  if (!extra.empty()) mu = std::move(mu) + lm::linear_term(extra);
  m.parameter("mu") = std::move(mu);
  return m;
}

lm::model_description model_b(const std::string& matrix, const std::string& extra = "") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.across_levels(lm::known_precision(matrix));
  u.hyper("sd") = lm::hold_value(0.5);  // the marginal criterion takes no law across the levels
  lm::term_sum mu = lm::intercept_term() + u[1];
  if (!extra.empty()) mu = std::move(mu) + lm::linear_term(extra);
  m.parameter("mu") = std::move(mu);
  return m;
}

const lm::fit_options held_numbers{.method = lm::fit_method::penalized_likelihood};

void check_refused(const lm::model_description& m, const lm::data_table& data, const std::string& text) {
  const lm::model_error e = error_of([&] { (void)lm::fit(m, data); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::not_identified);
  CHECK(std::string(e.what()).find(text) != std::string::npos);
}

bool has_decision(const lm::fitted_model& f, const std::string& text) {
  return std::ranges::any_of(f.lowering_decisions(),
                             [&](const lm::lowering_decision& d) { return d.text.find(text) != std::string::npos; });
}

}  // namespace

TEST_CASE("a known precision that leaves the constant free, beside a constant") {
  coded d(12);
  const numbers k = chain(12);
  d.add("K", k);
  const std::string text = "the matrix `K` of its law leaves free 1 combination of the coefficients";
  check_refused(model_a(d, "K", true), d.table, text);
  check_refused(model_a(d, "K", true, "", true), d.table, text);

  numbers weighted(12 * 12);
  for (std::size_t i = 0; i < 12; ++i) {
    const double wi = 1.0 + static_cast<double>(i) / 10.0;
    for (std::size_t j = 0; j < 12; ++j)
      weighted[i * 12 + j] = k[i * 12 + j] * wi * (1.0 + static_cast<double>(j) / 10.0);
  }
  d.add("W", std::move(weighted));
  CHECK(lm::fit(model_a(d, "W", true), d.table).certificate().state == lm::certificate_state::converged);
  CHECK(lm::fit(model_a(d, "K", false), d.table).certificate().state == lm::certificate_state::converged);
}

TEST_CASE("a proper matrix that is badly conditioned is not refused") {
  coded d(12);
  const numbers base = chain(12);
  int idx = 0;
  for (const double eps : {1e-2, 1e-6, 1e-10}) {
    CAPTURE(eps);
    numbers m = base;
    for (std::size_t i = 0; i < 12; ++i) m[i * 12 + i] += eps;
    const std::string name = "K" + std::to_string(idx++);
    d.add(name, std::move(m));
    REQUIRE_NOTHROW((void)lm::fit(model_a(d, name, true), d.table));
  }
}

TEST_CASE("a matrix with two components") {
  coded d(12);
  const numbers k = chain(12, {6});
  d.add("K", k);
  d.add("K_levels", k, true);
  check_refused(model_a(d, "K", true), d.table, "leaves free 2 combinations");
  CHECK(lm::fit(model_a(d, "K", false), d.table).certificate().state == lm::certificate_state::converged);
  check_refused(model_a(d, "K", false, "half"), d.table, "leaves free 2 combinations");

  const lm::fitted_model b1 = lm::fit(model_b("K_levels"), d.table, held_numbers);
  CHECK(b1.certificate().state == lm::certificate_state::converged);
  CHECK(has_decision(b1, "the effect of the level `a` is held at 0"));
  CHECK(b1.lowering_decisions().size() == 1);

  const lm::fitted_model b2 = lm::fit(model_b("K_levels", "half"), d.table, held_numbers);
  CHECK(b2.certificate().state == lm::certificate_state::converged);
  CHECK(has_decision(b2, "the effect of the level `a` is held at 0"));
  CHECK(has_decision(b2, "the effect of the level `g` is held at 0"));
  CHECK(b2.lowering_decisions().size() == 2);
}

TEST_CASE("a combination of the columns held") {
  coded d(12);
  d.add("K", chain(12));
  CHECK(lm::fit(model_a(d, "K", true, "", false, true), d.table).certificate().state == lm::certificate_state::converged);
}
