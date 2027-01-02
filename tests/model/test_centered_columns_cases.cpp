// Cases of penalized_term_options::centered: where it is a no-op, sparse matrices, row weights, missing rows, when
// centering is skipped, alongside a smooth, validation and JSON round-trip, and the memory limit.
#include "centered_columns_common.hpp"

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <limits>

using namespace centered_test;

namespace {

constexpr int n_rows = 150;

constexpr double sparse_bound = 1e-13;
constexpr double weights_bound = 1e-13;
constexpr double missing_bound = 1e-13;
constexpr double smooth_bound = 1e-13;

bool same_numbers(const numbers& a, const numbers& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    if (a[i] != b[i]) return false;
  }
  return true;
}

void check_identical(const lm::fitted_model& on, const lm::fitted_model& off) {
  REQUIRE(on.certificate().state == lm::certificate_state::converged);
  REQUIRE(off.certificate().state == lm::certificate_state::converged);
  CHECK(on.criterion().value == off.criterion().value);
  CHECK(same_numbers(on.coefficient_table().numbers("estimate"), off.coefficient_table().numbers("estimate")));
  CHECK(same_numbers(on.coefficient_table().numbers("standard_error"),
                     off.coefficient_table().numbers("standard_error")));
}

// Dense and sparse tables whose X has x_ij = 0 wherever x_ij < 0, so roughly half the entries are zero.
struct half_zero_data {
  numbers y, x_dense, sd;
  std::vector<std::int64_t> offsets, indices;
  numbers values;
  lm::data_table dense, sparse;

  half_zero_data(const half_zero_data&) = delete;
  half_zero_data& operator=(const half_zero_data&) = delete;

  explicit half_zero_data(int rows) : sd(static_cast<std::size_t>(p_columns), 0.0) {
    const shifted_data base(rows, 0.0, as_given);
    y = base.y;
    x_dense = base.x;
    const auto nrows = static_cast<std::size_t>(rows);
    const auto p = static_cast<std::size_t>(p_columns);
    offsets.reserve(nrows + 1);
    offsets.push_back(0);
    for (std::size_t i = 0; i < nrows; ++i) {
      for (std::size_t j = 0; j < p; ++j) {
        double& v = x_dense[i * p + j];
        if (v < 0.0) {
          v = 0.0;
        } else if (v != 0.0) {
          indices.push_back(static_cast<std::int64_t>(j));
          values.push_back(v);
        }
      }
      offsets.push_back(static_cast<std::int64_t>(values.size()));
    }
    for (std::size_t j = 0; j < p; ++j) {
      double mean = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) mean += x_dense[i * p + j];
      mean /= static_cast<double>(nrows);
      double sum_sq = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) {
        const double d = x_dense[i * p + j] - mean;
        sum_sq += d * d;
      }
      sd[j] = std::sqrt(sum_sq / static_cast<double>(nrows - 1));
    }
    dense.add_column("y", y);
    dense.add_matrix("X", x_dense, static_cast<std::int64_t>(rows), p_columns, lm::matrix_order::row_major);
    sparse.add_column("y", y);
    sparse.add_sparse_matrix("X", {lm::sparse_format::compressed_rows, static_cast<std::int64_t>(rows), p_columns,
                                   offsets, indices, values});
  }
};

bool has_decision_containing(const lm::fitted_model& f, const std::string& needle) {
  return std::ranges::any_of(f.lowering_decisions(),
                             [&](const lm::lowering_decision& d) { return d.text.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("centered columns cases: identical with option on and off where centering has no effect") {
  const half_zero_data d(n_rows);
  const auto check_both_tables = [&](const auto& build_model, const lm::fit_options& o) {
    for (const lm::data_table* table : {&d.dense, &d.sparse}) {
      const lm::fitted_model on = lm::fit(build_model(true), *table, o);
      const lm::fitted_model off = lm::fit(build_model(false), *table, o);
      check_identical(on, off);
    }
  };

  // Ridge in mu with the intercept integrated (default restricted likelihood).
  check_both_tables(
      [&](bool centered) {
        lm::model_description m;
        m.response("y", lm::named_distrib("gaussian1"));
        m.parameter("mu") =
            mu_intercept(false) + lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
        return m;
      },
      options());

  // Penalized likelihood with a ridge whose standard deviation is held, in mu and in sigma.
  lm::fit_options pl = options();
  pl.method = lm::fit_method::penalized_likelihood;
  check_both_tables(
      [&](bool centered) {
        lm::model_description m;
        m.response("y", lm::named_distrib("gaussian1"));
        m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::ridge_law({.sigma = lm::hold_value(0.5)}),
                                                                      {.weights = d.sd, .centered = centered});
        return m;
      },
      pl);
  check_both_tables(
      [&](bool centered) {
        lm::model_description m;
        m.response("y", lm::named_distrib("gaussian1"));
        m.parameter("mu") = lm::intercept_term();
        m.parameter("sigma") =
            lm::intercept_term() + lm::penalized_term("X", lm::ridge_law({.sigma = lm::hold_value(0.5)}),
                                                      {.weights = d.sd, .centered = centered});
        return m;
      },
      pl);
}

TEST_CASE("centered columns cases: sparse equals dense for a centered ridge in sigma") {
  const half_zero_data d(n_rows);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = mu_intercept(false);
  m.parameter("sigma") =
      lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = true});

  const lm::fitted_model f_dense = lm::fit(m, d.dense, options());
  const lm::fitted_model f_sparse = lm::fit(m, d.sparse, options());
  check_same(f_sparse, f_dense, "sigma", 0.0, sparse_bound);
  const bool ends_as_expected = std::ranges::any_of(f_sparse.lowering_decisions(), [](const lm::lowering_decision& dec) {
    return dec.text.ends_with("also where the matrix has no entry.");
  });
  CHECK(ends_as_expected);
}

TEST_CASE("centered columns cases: response weights keep shift invariance") {
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.weights("w");
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = true});
    return m;
  };
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f0 = lm::fit(build(d0.sd), d0.table, options());
  const lm::fitted_model f50 = lm::fit(build(d50.sd), d50.table, options());
  check_same(f50, f0, "sigma", 50.0, weights_bound);
}

TEST_CASE("centered columns cases: rows left out with drop_rows match the table without them") {
  constexpr std::size_t drop_y = 5;
  constexpr std::size_t drop_x = 12;
  const double none = std::numeric_limits<double>::quiet_NaN();

  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);

  numbers y_hole = d0.y, x0_hole = d0.x, x50_hole = d50.x;
  y_hole[drop_y] = none;
  x0_hole[drop_x * static_cast<std::size_t>(p_columns) + 1] = none;
  x50_hole[drop_x * static_cast<std::size_t>(p_columns) + 1] = none;

  numbers y_clean, x0_clean;
  for (std::size_t i = 0; i < static_cast<std::size_t>(n_rows); ++i) {
    if (i == drop_y || i == drop_x) continue;
    y_clean.push_back(d0.y[i]);
    for (std::size_t j = 0; j < static_cast<std::size_t>(p_columns); ++j) {
      x0_clean.push_back(d0.x[i * static_cast<std::size_t>(p_columns) + j]);
    }
  }
  const std::size_t n_clean = y_clean.size();
  numbers sd_clean(static_cast<std::size_t>(p_columns), 0.0);
  for (std::size_t j = 0; j < static_cast<std::size_t>(p_columns); ++j) {
    double mean = 0.0;
    for (std::size_t i = 0; i < n_clean; ++i) mean += x0_clean[i * static_cast<std::size_t>(p_columns) + j];
    mean /= static_cast<double>(n_clean);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n_clean; ++i) {
      const double diff = x0_clean[i * static_cast<std::size_t>(p_columns) + j] - mean;
      sum_sq += diff * diff;
    }
    sd_clean[j] = std::sqrt(sum_sq / static_cast<double>(n_clean - 1));
  }

  lm::data_table t0, t50, t_clean;
  t0.add_column("y", y_hole);
  t0.add_matrix("X", x0_hole, n_rows, p_columns, lm::matrix_order::row_major);
  t50.add_column("y", y_hole);
  t50.add_matrix("X", x50_hole, n_rows, p_columns, lm::matrix_order::row_major);
  t_clean.add_column("y", y_clean);
  t_clean.add_matrix("X", x0_clean, static_cast<std::int64_t>(n_clean), p_columns, lm::matrix_order::row_major);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = mu_intercept(false);
  m.parameter("sigma") =
      lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd_clean, .centered = true});

  lm::fit_options drop = options();
  drop.missing = lm::missing_rule::drop_rows;
  const lm::fitted_model f0 = lm::fit(m, t0, drop);
  const lm::fitted_model f50 = lm::fit(m, t50, drop);
  const lm::fitted_model f_clean = lm::fit(m, t_clean, options());

  check_same(f50, f0, "sigma", 50.0, missing_bound);
  check_same(f0, f_clean, "sigma", 0.0, missing_bound);
}

TEST_CASE("centered columns cases: not centered when the constant is held, absent or shared") {
  const shifted_data d(n_rows, 0.0, as_given);
  const lm::fit_options o = options();

  // Intercept of sigma held at -0.2.
  {
    const auto build = [&](bool centered) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = mu_intercept(false);
      m.parameter("sigma") = lm::intercept_term().hold(-0.2) +
                             lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::fitted_model on = lm::fit(build(true), d.table, o);
    const lm::fitted_model off = lm::fit(build(false), d.table, o);
    check_identical(on, off);
  }

  // No constant in the equation of sigma.
  {
    const auto build = [&](bool centered) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = mu_intercept(false);
      m.parameter("sigma") = lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::fitted_model on = lm::fit(build(true), d.table, o);
    const lm::fitted_model off = lm::fit(build(false), d.table, o);
    check_identical(on, off);
    CHECK_FALSE(has_decision_containing(on, "mean"));
  }

  // Intercept shared by name between mu and sigma, with the ridge only in sigma.
  {
    const auto build = [&](bool centered) {
      const auto shared = [] { return lm::intercept_term().share("intercept", "c"); };
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = shared();
      m.parameter("sigma") = shared() + lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::fitted_model on = lm::fit(build(true), d.table, o);
    const lm::fitted_model off = lm::fit(build(false), d.table, o);
    check_identical(on, off);
  }
}

TEST_CASE("centered columns cases: ridge in sigma alongside a smooth of z") {
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") = lm::intercept_term() + lm::smooth_term("z", {.dimension = 7}) +
                           lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = true});
    return m;
  };
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f0 = lm::fit(build(d0.sd), d0.table, options());
  const lm::fitted_model f50 = lm::fit(build(d50.sd), d50.table, options());
  check_same(f50, f0, "sigma", 50.0, smooth_bound);

  const lm::result_table smooth_curve = f50.term_table("sigma", "smooth(z)", d50.table);
  REQUIRE(smooth_curve.row_count() == static_cast<std::size_t>(n_rows));
  double smooth_mean = 0.0;
  for (const double v : smooth_curve.numbers("estimate")) smooth_mean += v / static_cast<double>(n_rows);
  check_close("mean of the smooth curve", smooth_mean, 0.0, smooth_bound);

  const lm::result_table pen_curve = f50.term_table("sigma", "penalized(X)", d50.table);
  REQUIRE(pen_curve.row_count() == static_cast<std::size_t>(n_rows));
  double b[p_columns];
  for (int j = 0; j < p_columns; ++j) b[j] = slope(f50, "sigma", j);
  for (std::size_t i = 0; i < static_cast<std::size_t>(n_rows); ++i) {
    double expected = 0.0;
    for (int j = 0; j < p_columns; ++j) {
      expected += d50.x[i * static_cast<std::size_t>(p_columns) + static_cast<std::size_t>(j)] * b[j];
    }
    check_close("penalized term value", pen_curve.numbers("estimate")[i], expected, smooth_bound);
  }
}

TEST_CASE("centered columns cases: validation refusal and JSON round-trip") {
  {
    lm::model_description bad;
    bad.response("y", lm::named_distrib("gaussian1"));
    bad.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.difference_order = 1, .centered = true});
    CHECK_THROWS_AS(lm::validate(bad), lm::model_validation_error);
  }

  const auto make = [](bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("sigma") = lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.centered = centered});
    return m;
  };
  const lm::model_description on = make(true);
  const std::string text_on = lm::description_text(on);
  CHECK(text_on.find("\"centered\"") != std::string::npos);
  CHECK(lm::description_from_text(text_on) == on);

  const lm::model_description off = make(false);
  const std::string text_off = lm::description_text(off);
  CHECK(text_off.find("\"centered\"") == std::string::npos);
  CHECK(lm::description_from_text(text_off) == off);
}

TEST_CASE("centered columns cases: memory limit refuses centering of a sparse matrix and accepts it uncentered") {
  const half_zero_data d(n_rows);
  const auto make = [&](bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
    return m;
  };
  lm::fit_options o;
  o.threads = 1;
  o.memory_limit = static_cast<std::uint64_t>(12 * n_rows * p_columns);

  const lm::model_error refused = error_of([&] { (void)lm::check(make(true), d.sparse, o); });
  CHECK(refused.code() == code::capacity_exceeded);
  CHECK(refused.sentence().find("penalized(X)") != std::string::npos);
  CHECK(refused.remedy().find("standardize = FALSE") != std::string::npos);

  CHECK_NOTHROW((void)lm::check(make(false), d.sparse, o));
}

TEST_CASE("centered columns cases: plan remarks when columns are not centered") {
  const shifted_data d(n_rows, 0.0, as_given);
  const lm::fit_options o = options();

  const auto count_code = [](const lm::model_plan& plan, const std::string& name) {
    return std::ranges::count(plan.remark_codes, name);
  };
  const auto has_none = [&](const lm::model_plan& plan) {
    return count_code(plan, "columns_not_centered_held_constant") == 0 &&
           count_code(plan, "columns_not_centered_start") == 0 &&
           count_code(plan, "columns_not_centered_shared_constant") == 0;
  };

  // Held constant in sigma.
  {
    const auto build = [&](bool centered) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = mu_intercept(false);
      m.parameter("sigma") = lm::intercept_term().hold(-0.2) +
                             lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::model_plan on = lm::check(build(true), d.table, o);
    CHECK(count_code(on, "columns_not_centered_held_constant") == 1);
    CHECK(count_code(on, "columns_not_centered_start") == 0);
    CHECK(count_code(on, "columns_not_centered_shared_constant") == 0);
    CHECK(has_none(lm::check(build(false), d.table, o)));
  }

  // Shared constant between mu and sigma, on the criterion, with the ridge only in sigma.
  {
    const auto build = [&](bool centered) {
      const auto shared = [] { return lm::intercept_term().share("intercept", "c"); };
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = shared();
      m.parameter("sigma") = shared() + lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::model_plan on = lm::check(build(true), d.table, o);
    CHECK(count_code(on, "columns_not_centered_shared_constant") == 1);
    CHECK(count_code(on, "columns_not_centered_held_constant") == 0);
    CHECK(count_code(on, "columns_not_centered_start") == 0);
    CHECK(has_none(lm::check(build(false), d.table, o)));
  }

  // Score-driven recursion in sigma with a given start, a free start and a stationary start.
  {
    struct recursion_form_guard {
      lm::distrib_registry saved = lm::distrib_catalogue();
      recursion_form_guard() {
        const lm::distrib_description law = lm::named_distrib("gaussian1");
        const lm::distrib_form plain = lm::described_form(law, false);
        const auto& entry = lm::distrib_catalogue().entry(law.name);
        const bool has_recursion = std::ranges::any_of(entry.forms, [&](const lm::distrib_compiled_form& f) {
          return f.form == plain && f.capabilities.rows && f.capabilities.score_recursion;
        });
        if (!has_recursion) {
          lm::distrib_compiled_form f;
          f.form = plain;
          f.capabilities = {.rows = true, .score_recursion = true};
          for (const lm::distrib_parameter& p : entry.parameters) f.law_parameters.push_back(p.name);
          lm::distrib_catalogue().add_form(law.name, std::move(f));
        }
      }
      ~recursion_form_guard() { lm::distrib_catalogue() = saved; }
      recursion_form_guard(const recursion_form_guard&) = delete;
      recursion_form_guard& operator=(const recursion_form_guard&) = delete;
    } guard;

    const auto build_term = [&](bool centered, lm::recursion_start start) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      m.parameter("mu") = mu_intercept(false);
      m.parameter("sigma") = lm::intercept_term() +
                             lm::score_driven_term({.order = "w", .start = std::move(start)}) +
                             lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    for (const lm::recursion_start& start : {lm::given_start("z"), lm::free_start(lm::intercept_term())}) {
      const lm::model_plan on = lm::check(build_term(true, start), d.table, o);
      CHECK(count_code(on, "columns_not_centered_start") == 1);
      CHECK(count_code(on, "columns_not_centered_held_constant") == 0);
      CHECK(count_code(on, "columns_not_centered_shared_constant") == 0);
      CHECK(has_none(lm::check(build_term(false, start), d.table, o)));
    }
    CHECK(has_none(lm::check(build_term(true, lm::stationary_start()), d.table, o)));

    const auto build_declared = [&](bool centered, lm::recursion_start start) {
      lm::model_description m;
      m.response("y", lm::named_distrib("gaussian1"));
      auto r = m.score_driven("f", {.order = "w"});
      r.start(std::move(start));
      r.level("sigma");
      m.parameter("mu") = mu_intercept(false);
      m.parameter("sigma") = lm::intercept_term() + r["sigma"] +
                             lm::penalized_term("X", lm::ridge_law(), {.weights = d.sd, .centered = centered});
      return m;
    };
    const lm::model_plan declared_on = lm::check(build_declared(true, lm::given_start("z")), d.table, o);
    CHECK(count_code(declared_on, "columns_not_centered_start") == 1);
    CHECK(count_code(declared_on, "columns_not_centered_held_constant") == 0);
    CHECK(count_code(declared_on, "columns_not_centered_shared_constant") == 0);
    CHECK(has_none(lm::check(build_declared(false, lm::given_start("z")), d.table, o)));
    CHECK(has_none(lm::check(build_declared(true, lm::stationary_start()), d.table, o)));
  }
}
