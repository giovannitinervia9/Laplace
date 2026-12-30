// Free directions of an inner curvature under free_direction_rule::hold (engine/inner_curvature.hpp): collinear
// designs, a zero column, nearly collinear columns that remain determined, indefinite curvatures refused under both
// rules, and many groups with one free direction each. Host code: the kernels are launched by the library's functions.

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace engine_test;
using namespace fit_accessor_test;
using objective = le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix>;

le::row_model gaussian_columns(const std::vector<std::vector<double>>& columns, const std::vector<double>& y,
                               const std::vector<int>& group = {},
                               const std::vector<std::vector<double>>& group_columns = {}) {
  const int p = static_cast<int>(columns.size());
  const int n = static_cast<int>(y.size());
  const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = p + 1;
  s.y = y;
  for (int j = 0; j < p; ++j) s.design.push_back(le::design_column(0, columns[static_cast<std::size_t>(j)], j));
  s.design.push_back(le::design_column(1, ones, p));
  if (!group.empty() && !group_columns.empty()) {
    s.group = group;
    s.n_groups = *std::max_element(group.begin(), group.end()) + 1;
    s.group_width = static_cast<int>(group_columns.size());
    for (int k = 0; k < s.group_width; ++k)
      s.design.push_back(le::design_group_effect(s, 0, group_columns[static_cast<std::size_t>(k)], k));
  }
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return le::build_row_model(s, 2, 7);
}

void check_refused(objective& obj, const lo::optimizer_point& x, const std::vector<int>& held) {
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, x, held)), std::invalid_argument);
}

double group_centred_variance(const std::vector<double>& x, const std::vector<int>& group, int G) {
  std::vector<double> sum(static_cast<std::size_t>(G), 0.0);
  std::vector<int> count(static_cast<std::size_t>(G), 0);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::size_t g = static_cast<std::size_t>(group[i]);
    sum[g] += x[i];
    ++count[g];
  }
  double sxx = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::size_t g = static_cast<std::size_t>(group[i]);
    const double d = x[i] - sum[g] / static_cast<double>(count[g]);
    sxx += d * d;
  }
  return 1.0 / sxx;
}

}  // namespace

TEST_CASE("free directions: an intercept beside the effects of every group") {
  const int n = 60, G = 4;
  std::vector<double> ones(n, 1.0), x(n), y(n);
  std::vector<int> group(n);
  for (int i = 0; i < n; ++i) {
    x[i] = std::sin(1.7 * i);
    group[i] = (i * i + i / 3) % G;
    y[i] = 0.5 + 0.8 * x[i] + 0.3 * std::cos(2.9 * i);
  }
  const auto m = gaussian_columns({ones, x}, y, group, {ones});
  const int N = m.n_coordinates();
  const std::vector<int> held = {2};
  objective obj(m, {}, {}, le::row_curvature::observed, held);
  const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(N), 0.0));

  check_refused(obj, x0, held);
  le::factorized_inner_curvature<engine_distribs> at(obj, x0, held, le::free_direction_rule::hold);
  CHECK(at.undetermined() == std::vector<int>{0, 3, 4, 5, 6});

  const double exact_var = group_centred_variance(x, group, G);
  const double var1 = at.inverse_curvature_entry(1, 1);
  CHECK(std::abs(var1 - exact_var) <= 1e-12 * exact_var);
  CHECK(std::isinf(at.inverse_curvature_entry(0, 0)));
  CHECK(at.inverse_curvature_entry(0, 0) > 0.0);
  CHECK(std::isinf(at.inverse_curvature_entry(3, 3)));
  CHECK(at.inverse_curvature_entry(3, 3) > 0.0);

  std::vector<double> e1(static_cast<std::size_t>(N), 0.0);
  e1[1] = 1.0;
  CHECK(std::abs(at.inverse_curvature_times(e1)[1] - exact_var) <= 1e-12 * exact_var);

  std::vector<double> e0(static_cast<std::size_t>(N), 0.0);
  e0[0] = 1.0;
  for (double v : at.inverse_curvature_times(e0)) CHECK(std::isnan(v));

  CHECK_FALSE(at.is_held(0));
  CHECK(at.pivots().available);
  CHECK(at.pivots().smallest > 0.0);

  double total_df = 0.0;
  for (double d : at.degrees_of_freedom()) {
    CHECK(std::isfinite(d));
    total_df += d;
  }
  CHECK(std::abs(total_df - 5.0) <= 1e-10);
}

TEST_CASE("free directions: one column is the sum of two others, in every order") {
  const int n = 80;
  std::vector<double> a(n), b(n), z(n), s(n), y(n);
  for (int i = 0; i < n; ++i) {
    a[i] = std::sin(1.3 * i);
    b[i] = std::cos(0.7 * i);
    z[i] = std::sin(2.1 * i + 1.0);
    s[i] = a[i] + b[i];
    y[i] = 0.5 + 0.3 * a[i] - 0.2 * z[i];
  }

  const auto m_ref = gaussian_columns({a, b, z}, y);
  const std::vector<int> held_ref = {3};
  objective obj_ref(m_ref, {}, {}, le::row_curvature::observed, held_ref);
  const auto x0_ref = vec(std::vector<double>(static_cast<std::size_t>(m_ref.n_coordinates()), 0.0));
  le::factorized_inner_curvature<engine_distribs> ref(obj_ref, x0_ref, held_ref);
  const double ref_var = ref.inverse_curvature_entry(2, 2);

  const std::vector<std::vector<std::vector<double>>> designs = {
      {s, a, b, z},
      {a, s, b, z},
      {a, b, s, z},
  };
  const std::vector<int> held = {4};
  for (std::size_t pos = 0; pos < designs.size(); ++pos) {
    CAPTURE(pos);
    const auto m = gaussian_columns(designs[pos], y);
    objective obj(m, {}, {}, le::row_curvature::observed, held);
    const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));
    check_refused(obj, x0, held);
    le::factorized_inner_curvature<engine_distribs> at(obj, x0, held, le::free_direction_rule::hold);
    CHECK(at.undetermined() == std::vector<int>{0, 1, 2});
    const double var_z = at.inverse_curvature_entry(3, 3);
    CHECK(std::abs(var_z - ref_var) <= 1e-10 * ref_var);
  }
}

TEST_CASE("free directions: nearly collinear columns are determined") {
  const int n = 64;
  const double delta = std::ldexp(1.0, -13);
  std::vector<double> a(n), b(n), y(n);
  for (int i = 0; i < n; ++i) {
    const double ai = (i % 2 == 0) ? 1.0 : -1.0;
    const double ei = ((i / 2) % 2 == 0) ? 1.0 : -1.0;
    a[i] = ai;
    b[i] = ai + delta * ei;
    y[i] = 0.5 + 0.3 * ai;
  }
  const auto m = gaussian_columns({a, b}, y);
  const std::vector<int> held = {2};
  objective obj(m, {}, {}, le::row_curvature::observed, held);
  const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));

  const double exact_var_b = 1.0 / (64.0 * delta * delta);
  const double exact_var_a = (1.0 + delta * delta) / (64.0 * delta * delta);

  le::factorized_inner_curvature<engine_distribs> at_default(obj, x0, held);
  CHECK(at_default.undetermined().empty());
  CHECK(std::abs(at_default.inverse_curvature_entry(0, 0) - exact_var_a) <= 1e-6 * exact_var_a);
  CHECK(std::abs(at_default.inverse_curvature_entry(1, 1) - exact_var_b) <= 1e-6 * exact_var_b);

  le::factorized_inner_curvature<engine_distribs> at_hold(obj, x0, held, le::free_direction_rule::hold);
  CHECK(at_hold.undetermined().empty());
  CHECK(std::abs(at_hold.inverse_curvature_entry(0, 0) - exact_var_a) <= 1e-6 * exact_var_a);
  CHECK(std::abs(at_hold.inverse_curvature_entry(1, 1) - exact_var_b) <= 1e-6 * exact_var_b);
}

TEST_CASE("free directions: a column of zeros") {
  const int n = 60;
  std::vector<double> ones(n, 1.0), zeros(n, 0.0), y(n);
  for (int i = 0; i < n; ++i) y[i] = 0.5 + 0.3 * std::sin(1.3 * i);
  const auto m = gaussian_columns({ones, zeros}, y);
  const std::vector<int> held = {2};
  objective obj(m, {}, {}, le::row_curvature::observed, held);
  const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));

  check_refused(obj, x0, held);
  le::factorized_inner_curvature<engine_distribs> at(obj, x0, held, le::free_direction_rule::hold);
  CHECK(at.undetermined() == std::vector<int>{1});
  const double exact_var = 1.0 / static_cast<double>(n);
  CHECK(std::abs(at.inverse_curvature_entry(0, 0) - exact_var) <= 1e-14 * exact_var);
}

TEST_CASE("free directions: an indefinite curvature is refused by both rules") {
  const int n = 60;
  std::vector<double> ones(n, 1.0), y(n);
  for (int i = 0; i < n; ++i) y[i] = 10.0 + 0.1 * std::sin(static_cast<double>(i));
  const auto m = gaussian_columns({ones}, y);
  const std::vector<int> held;
  objective obj(m, {}, {}, le::row_curvature::observed, held);
  const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));

  check_refused(obj, x0, held);
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, x0, held, le::free_direction_rule::hold)),
                  std::invalid_argument);
}

TEST_CASE("free directions: one free direction in each of many groups") {
  const int G = 200, n = 6 * G;
  std::vector<double> ones(n, 1.0), x(n), t(n), y(n);
  std::vector<int> group(n);
  for (int i = 0; i < n; ++i) {
    group[i] = i / 6;
    x[i] = std::sin(1.7 * i);
    t[i] = 1.0 + static_cast<double>(group[i] % 7);
    y[i] = 0.5 + 0.4 * x[i] + 0.2 * std::cos(2.3 * i);
  }
  const auto m = gaussian_columns({x}, y, group, {ones, t});
  const std::vector<int> held = {1};
  objective obj(m, {}, {}, le::row_curvature::observed, held);
  const auto x0 = vec(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));

  le::factorized_inner_curvature<engine_distribs> at(obj, x0, held, le::free_direction_rule::hold);
  std::vector<int> expected_undetermined(static_cast<std::size_t>(2 * G));
  for (int k = 0; k < 2 * G; ++k) expected_undetermined[static_cast<std::size_t>(k)] = 2 + k;
  CHECK(at.undetermined() == expected_undetermined);

  const double exact_var = group_centred_variance(x, group, G);
  CHECK(std::abs(at.inverse_curvature_entry(0, 0) - exact_var) <= 1e-11 * exact_var);

  const auto measure = [](auto&& run) {
    double best = std::numeric_limits<double>::infinity();
    for (int rep = 0; rep < 5; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      run();
      const auto t1 = std::chrono::steady_clock::now();
      best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
  };
  const double sec_hold = measure([&] {
    le::factorized_inner_curvature<engine_distribs> c(obj, x0, held, le::free_direction_rule::hold);
    (void)c.pivots();
  });
  const auto m_det = gaussian_columns({x}, y, group, {ones});
  objective obj_det(m_det, {}, {}, le::row_curvature::observed, held);
  const auto x0_det = vec(std::vector<double>(static_cast<std::size_t>(m_det.n_coordinates()), 0.0));
  const double sec_det = measure([&] {
    le::factorized_inner_curvature<engine_distribs> c(obj_det, x0_det, held);
    (void)c.pivots();
  });
  MESSAGE("construction with hold: ", sec_hold, " s, determined model: ", sec_det, " s");
}
