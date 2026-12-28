// with_made_up_response(): a response inside the support of each law, within the limits of the row, and with every category.
#include "fit_common.hpp"

#include "../../src/model/simulate_model.hpp"

#include <laplace/model/validate.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

constexpr std::size_t n_rows = 12;

lm::data_table base() {
  numbers x(n_rows);
  for (std::size_t i = 0; i < n_rows; ++i) x[i] = static_cast<double>(i) / 12.0;
  lm::data_table t;
  t.add_column("x", std::move(x));
  return t;
}

lm::data_table made(const lm::model_description& m, const lm::data_table& t) {
  lm::data_table out = lm::detail_fit::with_made_up_response(m.content(), t);
  CHECK_NOTHROW(lm::validate(m, out));
  return out;
}

numbers column(const lm::data_table& t, const std::string& name) {
  numbers out(static_cast<std::size_t>(t.rows()));
  t.read_column(name, out);
  return out;
}

}  // namespace

TEST_CASE("made-up response: one number is inside the values of its law") {
  const lm::data_table t = base();
  for (const std::string& name : labels{"gaussian1", "gamma1", "beta", "vonmises", "poisson", "geometric"}) {
    CAPTURE(name);
    lm::model_description m;
    m.response("y", lm::named_distrib(name));
    const lm::data_table out = made(m, t);
    const numbers y = column(out, "y");
    REQUIRE(y.size() == n_rows);
    for (const double v : y) {
      CHECK(std::isfinite(v));
      if (name == "beta") CHECK(v == 0.5);
    }
  }
}

TEST_CASE("made-up response: bounds, a transformation and points of mass") {
  const lm::data_table t = base();

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").truncated({.from = 100.0}));
    for (const double v : column(made(m, t), "y")) CHECK(v >= 100.0);
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1").truncated({.above = 2.0, .below = 3.0}));
    for (const double v : column(made(m, t), "y")) CHECK(v == 2.5);
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson").truncated({.from = 4.0}));
    for (const double v : column(made(m, t), "y")) CHECK(v == 4.0);
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson").inflated_at(0.0));
    for (const double v : column(made(m, t), "y")) CHECK(std::isfinite(v));
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1").adjusted_at(0.0));
    for (const double v : column(made(m, t), "y")) CHECK(std::isfinite(v));
  }
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").transformed(lm::exp_map()));
    for (const double v : column(made(m, t), "y")) CHECK(v > 0.0);
  }
}

TEST_CASE("made-up response: limits of the row") {
  {
    lm::data_table t = base();
    numbers a(n_rows), b(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) a[i] = static_cast<double>(i), b[i] = a[i] + 0.5;
    t.add_column("a", std::move(a));
    t.add_column("b", std::move(b));
    lm::model_description m;
    m.response(lm::column_response("y").entry("a").exit("b"), lm::named_distrib("gaussian1"));
    const numbers y = column(made(m, t), "y");
    for (std::size_t i = 0; i < n_rows; ++i) CHECK(y[i] == static_cast<double>(i) + 0.25);
  }
  {
    lm::data_table t = base();
    numbers a(n_rows), b(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) a[i] = static_cast<double>(i), b[i] = a[i] + 3.0;
    t.add_column("a", std::move(a));
    t.add_column("b", std::move(b));
    lm::model_description m;
    m.response(lm::column_response("y").entry("a").exit("b"), lm::named_distrib("poisson"));
    const numbers y = column(made(m, t), "y");
    for (std::size_t i = 0; i < n_rows; ++i) CHECK(y[i] == static_cast<double>(i) + 1.0);
  }
  {
    lm::data_table t = base();
    numbers a(n_rows), b(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) a[i] = static_cast<double>(i), b[i] = a[i] + 1.0;
    a[3] = 5.0;
    b[3] = 4.0;
    t.add_column("a", std::move(a));
    t.add_column("b", std::move(b));
    lm::model_description m;
    m.response(lm::column_response("y").entry("a").exit("b"), lm::named_distrib("gaussian1"));
    const lm::data_table out = lm::detail_fit::with_made_up_response(m.content(), t);
    CHECK_THROWS_AS(lm::validate(m, out), lm::model_error);
  }
}

TEST_CASE("made-up response: a binomial is within its trials") {
  lm::data_table t = base();
  numbers n(n_rows);
  for (std::size_t i = 0; i < n_rows; ++i) n[i] = static_cast<double>(i);
  t.add_column("n", numbers(n));
  lm::model_description m;
  m.response(lm::column_response("y").field("size", "n"), lm::named_distrib("binomial"));
  const numbers y = column(made(m, t), "y");
  REQUIRE(y.size() == n_rows);
  for (std::size_t i = 0; i < n_rows; ++i) {
    CHECK(y[i] >= 0.0);
    CHECK(y[i] <= n[i]);
  }
}

TEST_CASE("made-up response: a vector and a copula") {
  const lm::data_table t = base();
  {
    lm::model_description m;
    m.response({"y1", "y2"}, lm::mvgaussian_distrib());
    const lm::data_table out = made(m, t);
    for (const char* name : {"y1", "y2"}) {
      const numbers y = column(out, name);
      REQUIRE(y.size() == n_rows);
      for (const double v : y) CHECK(std::isfinite(v));
    }
  }
  {
    lm::model_description m;
    m.response({"y1", "y2"},
               lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("beta")},
                                  lm::unstructured_correlation()));
    const lm::data_table out = made(m, t);
    for (const double v : column(out, "y1")) CHECK(v > 0.0);
    for (const double v : column(out, "y2")) CHECK(v == 0.5);
  }
}

TEST_CASE("made-up response: shares") {
  lm::model_description m;
  m.response({"a", "b", "c"}, lm::dirichlet_distrib());
  const lm::data_table out = made(m, base());
  for (const char* name : {"a", "b", "c"}) {
    const numbers v = column(out, name);
    REQUIRE(v.size() == n_rows);
    for (const double x : v) CHECK(x == 1.0 / 3.0);
  }
}

TEST_CASE("made-up response: counts sum to their trials and every category has one") {
  lm::model_description m;
  m.response(lm::column_response({"a", "b", "c"}).field("size", "n"), lm::multinomial_distrib());
  {
    lm::data_table t = base();
    t.add_column("n", numbers(n_rows, 1.0));
    const lm::data_table out = made(m, t);
    for (const char* name : {"a", "b", "c"}) {
      double sum = 0.0;
      for (const double v : column(out, name)) sum += v;
      CHECK(sum == 4.0);
    }
  }
  {
    lm::data_table t = base();
    numbers n(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) n[i] = static_cast<double>(i);
    t.add_column("n", numbers(n));
    const lm::data_table out = made(m, t);
    const numbers a = column(out, "a"), b = column(out, "b"), c = column(out, "c");
    for (std::size_t i = 0; i < n_rows; ++i) CHECK(a[i] + b[i] + c[i] == n[i]);
  }
}

TEST_CASE("made-up response: categories in turn") {
  const labels pain_labels{"none", "mild", "severe"};
  lm::model_description m;
  m.response("pain", lm::ordinal_distrib());
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");

  {
    lm::data_table t = base();
    t.add_factor("pain", std::vector<int>(n_rows, 0), pain_labels);
    const lm::data_table out = made(m, t);
    std::vector<std::int32_t> codes(n_rows);
    out.read_codes("pain", codes);
    std::array<int, 3> counts{0, 0, 0};
    for (const std::int32_t c : codes) ++counts[static_cast<std::size_t>(c)];
    for (const int k : counts) CHECK(k == 4);
  }
  {
    lm::data_table t = base();
    t.add_factor("pain", std::vector<int>(n_rows, 0), pain_labels);
    numbers z(n_rows, 1.0);
    for (std::size_t i = 1; i < n_rows; i += 2) z[i] = std::numeric_limits<double>::quiet_NaN();
    t.add_column("z", std::move(z));
    const lm::data_table out = made(m, t);
    std::vector<std::int32_t> codes(n_rows);
    out.read_codes("pain", codes);
    std::array<int, 3> even_counts{0, 0, 0};
    for (std::size_t i = 0; i < n_rows; i += 2) ++even_counts[static_cast<std::size_t>(codes[i])];
    for (const int k : even_counts) CHECK(k == 2);
  }
  {
    lm::data_table small;
    small.add_column("x", numbers{0.0, 0.5});
    small.add_factor("pain", std::vector<int>{0, 0}, pain_labels);
    const lm::data_table out = lm::detail_fit::with_made_up_response(m.content(), small);
    CHECK_THROWS_AS(lm::validate(m, out), lm::model_error);
  }
  {
    const lm::data_table t = base();
    const lm::model_error e = error_of([&] { (void)lm::detail_fit::with_made_up_response(m.content(), t); });
    CHECK(e.code() == code::missing_statement);
    CHECK(std::string(e.what()).find("pain") != std::string::npos);
  }
  {
    lm::model_description multi;
    multi.response("pain", lm::multinomial_distrib());
    lm::data_table t = base();
    t.add_factor("pain", std::vector<int>(n_rows, 0), pain_labels);
    const lm::data_table out = made(multi, t);
    std::vector<std::int32_t> codes(n_rows);
    out.read_codes("pain", codes);
    std::array<int, 3> counts{0, 0, 0};
    for (const std::int32_t c : codes) ++counts[static_cast<std::size_t>(c)];
    for (const int k : counts) CHECK(k == 4);
  }
}

TEST_CASE("made-up response: the values that the data have are not read") {
  lm::data_table t = base();
  numbers bad(n_rows, -1.0);
  bad[0] = std::numeric_limits<double>::quiet_NaN();
  bad[1] = -5.0;
  t.add_column("y", std::move(bad));

  lm::model_description m;
  m.response("y", lm::named_distrib("gamma1"));
  const lm::data_table out = made(m, t);
  for (const double v : column(out, "y")) CHECK((std::isfinite(v) && v > 0.0));
  CHECK(column(out, "x") == column(t, "x"));

  const numbers kept = column(t, "y");
  CHECK(std::isnan(kept[0]));
  CHECK(kept[1] == -5.0);
}
