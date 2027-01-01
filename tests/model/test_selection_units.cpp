// Sparse selection paths in any units: shifting or scaling the columns, with weights equal to the column standard deviations
// and candidate rates from the data, gives the same path, the same choice and the same log-likelihoods.
#include "selection_common.hpp"

#include <cstdint>
#include <random>

using namespace selection_test;

namespace {

constexpr int p_columns = 6;
constexpr double noise_sd = 1.0;

constexpr double lasso_bound = 2e-9;
constexpr double elastic_net_bound = 2e-9;
constexpr double mcp_bound = 5e-12;
constexpr double scad_bound = 5e-12;
constexpr double two_equation_bound = 2e-8;
constexpr double random_bound = 1e-8;
constexpr double smooth_bound = 3e-9;

double uniform(std::mt19937& e) { return (static_cast<double>(e()) + 0.5) / 4294967296.0; }

double normal(std::mt19937& e) {
  const double u1 = uniform(e), u2 = uniform(e);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::acos(-1.0) * u2);
}

struct units {
  double shift;
  bool scaled;
};

struct base_data {
  int n = 0;
  int p = p_columns;
  numbers y, x, w;
  std::vector<std::int32_t> g;
  labels level_names;

  base_data(int rows, int levels = 0, bool with_smooth = false) : n(rows) {
    std::mt19937 e(20261231u);
    const double root_half = std::sqrt(0.5);
    y.resize(static_cast<std::size_t>(n));
    x.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(p));
    if (with_smooth) w.resize(static_cast<std::size_t>(n));
    if (levels > 0) {
      g.resize(static_cast<std::size_t>(n));
      for (int l = 0; l < levels; ++l) level_names.push_back("l" + std::to_string(l));
    }
    for (int i = 0; i < n; ++i) {
      const auto row = static_cast<std::size_t>(i);
      const double z0 = normal(e);
      for (int j = 0; j < p; ++j) x[row * static_cast<std::size_t>(p) + static_cast<std::size_t>(j)] = root_half * z0 + root_half * normal(e);
      double mean = 1.0 + x[row * static_cast<std::size_t>(p) + 0] - 0.5 * x[row * static_cast<std::size_t>(p) + 1] +
                    0.25 * x[row * static_cast<std::size_t>(p) + 2];
      if (with_smooth) {
        w[row] = uniform(e);
        mean += std::sin(6.0 * w[row]);
      }
      if (levels > 0) g[row] = static_cast<std::int32_t>(i % levels);
      y[row] = mean + noise_sd * normal(e);
    }
  }
};

// Keeps the transformed columns alive beside the data_table that points at them.
struct unit_data {
  numbers y, x, sd, w;
  std::vector<std::int32_t> g;
  lm::data_table table;

  unit_data(const unit_data&) = delete;
  unit_data& operator=(const unit_data&) = delete;

  unit_data(const base_data& base, units u) : y(base.y), x(base.x.size()), sd(static_cast<std::size_t>(base.p)), w(base.w), g(base.g) {
    const auto n = static_cast<std::size_t>(base.n);
    const auto p = static_cast<std::size_t>(base.p);
    for (std::size_t j = 0; j < p; ++j) {
      const double s = u.scaled ? std::pow(10.0, -3.0 + 6.0 * static_cast<double>(j) / static_cast<double>(p - 1)) : 1.0;
      const double shift = u.scaled ? 0.0 : u.shift;
      double mean = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double v = base.x[i * p + j] * s + shift;
        x[i * p + j] = v;
        mean += v;
      }
      mean /= static_cast<double>(n);
      double sum_sq = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double d = x[i * p + j] - mean;
        sum_sq += d * d;
      }
      sd[j] = std::sqrt(sum_sq / static_cast<double>(n - 1));
    }
    table.add_column("y", y);
    table.add_matrix("X", x, static_cast<std::int64_t>(n), static_cast<std::int64_t>(p), lm::matrix_order::row_major);
    if (!w.empty()) table.add_column("w", w);
    if (!g.empty()) table.add_factor("g", g, base.level_names);
  }
};

// With 1e4 added to the columns, rounding stops some fits before a tolerance of 1e-10, and beside a smooth term before 1e-8.
lm::fit_options unit_options(bool penalized_likelihood = false, double tolerance = 1e-8) {
  lm::fit_options o;
  o.inner_tolerance = o.outer_tolerance = tolerance;
  o.selection = lm::information_criterion("conditional_bic");
  if (penalized_likelihood) o.method = lm::fit_method::penalized_likelihood;
  return o;
}

void check_all_converged(const lm::fitted_model& f) {
  const lm::result_table& t = f.selection_table();
  REQUIRE(t.row_count() > 0);
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    CHECK(t.text("state")[i] == "converged");
  }
  for (const lm::certificate_event& e : f.certificate().events) CHECK(e.kind != lm::certificate_event_kind::points_left_out);
}

template <class BuildModel>
void check_in_any_units(const base_data& base, BuildModel&& build_model, const lm::fit_options& o, double bound) {
  const unit_data origin(base, {0.0, false});
  const lm::fitted_model f0 = lm::fit(build_model(origin.sd), origin.table, o);
  check_all_converged(f0);
  const std::size_t base_chosen = chosen_row(f0);
  const numbers& base_ll = f0.selection_table().numbers("log_likelihood");

  for (const units u : {units{100.0, false}, units{1e4, false}, units{0.0, true}}) {
    CAPTURE(u.shift);
    CAPTURE(u.scaled);
    const unit_data shifted(base, u);
    const lm::fitted_model f = lm::fit(build_model(shifted.sd), shifted.table, o);
    check_all_converged(f);
    CHECK(chosen_row(f) == base_chosen);
    const numbers& ll = f.selection_table().numbers("log_likelihood");
    REQUIRE(ll.size() == base_ll.size());
    for (std::size_t i = 0; i < ll.size(); ++i) {
      CAPTURE(i);
      check_close("log-likelihood", ll[i], base_ll[i], bound);
    }
  }
}

lm::hyper_setting data_rates(int count) { return lm::candidate_values(lm::grid_from_data(count, 1e-3)); }

}  // namespace

TEST_CASE("selection units: lasso") {
  const base_data base(80);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = data_rates(8)}), {.weights = sd});
    return m;
  };
  check_in_any_units(base, build, unit_options(), lasso_bound);
}

TEST_CASE("selection units: elastic net") {
  const base_data base(80);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() +
                        lm::penalized_term("X",
                                           lm::elastic_net_law({.lambda = data_rates(5),
                                                                .alpha = lm::candidate_values(numbers{0.3, 0.8})}),
                                           {.weights = sd});
    return m;
  };
  check_in_any_units(base, build, unit_options(), elastic_net_bound);
}

TEST_CASE("selection units: mcp") {
  const base_data base(80);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::intercept_term() +
        lm::penalized_term("X", lm::mcp_law({.lambda = data_rates(6), .gamma = lm::candidate_values(numbers{1.5, 3.0})}),
                           {.weights = sd});
    return m;
  };
  check_in_any_units(base, build, unit_options(true), mcp_bound);
}

TEST_CASE("selection units: scad") {
  const base_data base(80);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::intercept_term() +
        lm::penalized_term("X", lm::scad_law({.lambda = data_rates(6), .a = lm::candidate_values(numbers{2.5, 3.7})}),
                           {.weights = sd});
    return m;
  };
  check_in_any_units(base, build, unit_options(true), scad_bound);
}

// By penalized likelihood: the marginal criterion holds the intercept of sigma while it integrates the slopes, so its
// estimates depend on the origin of those columns.
TEST_CASE("selection units: lasso in mu and in sigma") {
  const base_data base(300);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = data_rates(4)}), {.weights = sd});
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = data_rates(4)}), {.weights = sd});
    return m;
  };
  check_in_any_units(base, build, unit_options(true), two_equation_bound);
}

TEST_CASE("selection units: lasso beside a random term") {
  const base_data base(80, 20);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() +
                        lm::penalized_term("X", lm::lasso_law({.lambda = data_rates(5)}), {.weights = sd}) +
                        lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.7)}}});
    return m;
  };
  check_in_any_units(base, build, unit_options(), random_bound);
}

TEST_CASE("selection units: lasso beside a smooth term") {
  const base_data base(80, 0, true);
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() +
                        lm::penalized_term("X", lm::lasso_law({.lambda = data_rates(5)}), {.weights = sd}) +
                        lm::smooth_term("w");
    return m;
  };
  check_in_any_units(base, build, unit_options(false, 1e-7), smooth_bound);
}
