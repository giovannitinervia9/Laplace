// Compares the sum by cells of a jump with the sum over every node.

#include <laplace/engine/break_point_positions_fourth.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_positions_cells_test {

constexpr double bound_value = 1e-12;  // measured 2.8e-13
constexpr double bound_gradient = 3e-9;  // measured 7.1e-10
constexpr double bound_second = 1e-10;  // measured 1.5e-11
constexpr double bound_third = 5e-9;  // measured 1.2e-9
constexpr double bound_fourth = 2e-10;  // measured 3.1e-11

constexpr int per_panel = 6;
constexpr int n_free = 5;
constexpr int n_repeated = 3;
constexpr double star_weights[n_repeated] = {0.5, -1.0, 0.3};

struct node_set {
  std::vector<double> x, log_weight;
  std::vector<int> interval;
};

struct case_data {
  std::string name;
  int K = 2;
  double z0 = 0.5;
  std::vector<double> z, y, variance, mean, covariance;
  std::vector<node_set> nodes;

  le::break_point_subject subject() const {
    le::break_point_subject u;
    u.kind = le::break_point_kind::jump;
    u.n_break_points = K;
    u.n_rows = static_cast<int>(z.size());
    u.z0 = z0;
    u.z = z.data();
    u.y = y.data();
    u.variance = variance.data();
    u.mean = mean.data();
    u.covariance = covariance.data();
    return u;
  }

  void fill_nodes(le::break_point_nodes out[2]) const {
    for (int k = 0; k < K; ++k) {
      const node_set& set = nodes[static_cast<std::size_t>(k)];
      out[k] = {static_cast<int>(set.x.size()), set.x.data(), set.log_weight.data(), set.interval.data()};
    }
  }
};

struct direction_data {
  std::vector<double> free_mean, free_cov, free_y, free_var;
  std::vector<double> rep_mean, rep_y;
  std::vector<double> both_mean, both_cov, both_y, both_var;
  std::vector<double> rep_zero_cov, rep_zero_var;
};

void build_nodes(case_data& c) {
  const int n = static_cast<int>(c.z.size());
  c.nodes.resize(static_cast<std::size_t>(c.K));
  for (int k = 0; k < c.K; ++k) {
    const int pos = 2 + k * 2 + 1;
    const double m = c.mean[static_cast<std::size_t>(pos)];
    const double sd = std::sqrt(c.covariance[static_cast<std::size_t>(le::detail::break_point_sym_index(pos, pos))]);
    const double lo = m - 10.0 * sd;
    const double hi = m + 10.0 * sd;
    const int count = le::break_point_node_count(c.z.data(), n, lo, hi, sd, per_panel);
    node_set& set = c.nodes[static_cast<std::size_t>(k)];
    set.x.resize(static_cast<std::size_t>(count));
    set.log_weight.resize(static_cast<std::size_t>(count));
    set.interval.resize(static_cast<std::size_t>(count));
    (void)le::break_point_make_nodes(c.z.data(), n, lo, hi, sd, per_panel, set.x.data(), set.log_weight.data(),
                                     set.interval.data());
  }
}

void fill_rows(case_data& c, const std::vector<double>& z) {
  c.z = z;
  const int n = static_cast<int>(z.size());
  c.y.resize(static_cast<std::size_t>(n));
  c.variance.resize(static_cast<std::size_t>(n));
  for (int j = 0; j < n; ++j) {
    c.y[static_cast<std::size_t>(j)] = 1.0 + 1.5 * (z[static_cast<std::size_t>(j)] > 0.33 ? 1.0 : 0.0) +
                                       (z[static_cast<std::size_t>(j)] > 0.7 ? 1.0 : 0.0) +
                                       0.2 * std::sin(7.0 * j + 1.0);
    c.variance[static_cast<std::size_t>(j)] = 0.04 * (1.0 + 0.1 * (j % 3));
  }
}

std::vector<double> make_correlated_cov(const std::vector<double>& sd, double rho) {
  const int p0 = static_cast<int>(sd.size());
  std::vector<double> cov(static_cast<std::size_t>(le::detail::break_point_packed_size(p0)), 0.0);
  for (int i = 0; i < p0; ++i)
    for (int j = 0; j <= i; ++j) {
      const double r = i == j ? 1.0 : rho;
      cov[static_cast<std::size_t>(le::detail::break_point_sym_index(i, j))] =
          r * sd[static_cast<std::size_t>(i)] * sd[static_cast<std::size_t>(j)];
    }
  return cov;
}

std::vector<case_data> make_cases() {
  std::vector<double> z_regular(12);
  for (int j = 0; j < 12; ++j) z_regular[static_cast<std::size_t>(j)] = static_cast<double>(j + 1) / 12.0;
  std::vector<double> z_ties(12);
  for (int j = 0; j < 12; ++j) z_ties[static_cast<std::size_t>(j)] = static_cast<double>(j / 2 + 1) / 6.0;

  const std::vector<double> base_mean = {1.0, 0.0, 1.5, 0.33, 1.0, 0.69};
  const std::vector<double> base_sd = {0.5, 0.3, 0.2, 0.05, 0.2, 0.08};
  const std::vector<double> corr_cov = make_correlated_cov(base_sd, 0.2);

  std::vector<double> diag_cov(static_cast<std::size_t>(le::detail::break_point_packed_size(6)), 0.0);
  for (int i = 0; i < 6; ++i)
    diag_cov[static_cast<std::size_t>(le::detail::break_point_sym_index(i, i))] =
        base_sd[static_cast<std::size_t>(i)] * base_sd[static_cast<std::size_t>(i)];
  diag_cov[static_cast<std::size_t>(le::detail::break_point_sym_index(5, 3))] = 0.3 * 0.05 * 0.08;

  std::vector<case_data> cases;

  // 1. Diagonal covariance except positions correlation 0.3.
  {
    case_data c;
    c.name = "1_diagonal";
    c.K = 2;
    fill_rows(c, z_regular);
    c.mean = base_mean;
    c.covariance = diag_cov;
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 2. All pairs correlated 0.2.
  {
    case_data c;
    c.name = "2_correlated";
    c.K = 2;
    fill_rows(c, z_regular);
    c.mean = base_mean;
    c.covariance = corr_cov;
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 3. Zero variances for slope and both changes.
  {
    case_data c;
    c.name = "3_zero_variances";
    c.K = 2;
    fill_rows(c, z_regular);
    c.mean = base_mean;
    c.covariance = diag_cov;
    c.covariance[static_cast<std::size_t>(le::detail::break_point_sym_index(1, 1))] = 0.0;
    c.covariance[static_cast<std::size_t>(le::detail::break_point_sym_index(2, 2))] = 0.0;
    c.covariance[static_cast<std::size_t>(le::detail::break_point_sym_index(4, 4))] = 0.0;
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 4. Ties in z.
  {
    case_data c;
    c.name = "4_ties";
    c.K = 2;
    fill_rows(c, z_ties);
    c.mean = base_mean;
    c.covariance = corr_cov;
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 5. Position means beyond the data.
  {
    case_data c;
    c.name = "5_beyond";
    c.K = 2;
    fill_rows(c, z_regular);
    c.mean = base_mean;
    c.mean[3] = 1.6;
    c.mean[5] = 1.9;
    c.covariance = corr_cov;
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 6. Position standard deviations 0.002 and 0.4.
  {
    case_data c;
    c.name = "6_skewed_sd";
    c.K = 2;
    fill_rows(c, z_regular);
    c.mean = base_mean;
    std::vector<double> sd = base_sd;
    sd[3] = 0.002;
    sd[5] = 0.4;
    c.covariance = make_correlated_cov(sd, 0.2);
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 7. K = 1, as 2 without the second jump.
  {
    case_data c;
    c.name = "7_one_jump";
    c.K = 1;
    fill_rows(c, z_regular);
    c.mean = {1.0, 0.0, 1.5, 0.33};
    c.covariance = make_correlated_cov({0.5, 0.3, 0.2, 0.05}, 0.2);
    build_nodes(c);
    cases.push_back(std::move(c));
  }
  // 8. K = 2, no rows, as 2.
  {
    case_data c;
    c.name = "8_no_rows";
    c.K = 2;
    c.mean = base_mean;
    c.covariance = corr_cov;
    build_nodes(c);
    cases.push_back(std::move(c));
  }

  return cases;
}

// Changes of the size of the law: a mean by its standard deviation, a covariance by the product of the two.
direction_data make_directions(const case_data& c, int n) {
  const int p0 = static_cast<int>(c.mean.size()), packed = le::detail::break_point_packed_size(p0);
  std::vector<double> sd, product(static_cast<std::size_t>(packed));
  for (int i = 0; i < p0; ++i) {
    const double v = c.covariance[static_cast<std::size_t>(le::detail::break_point_sym_index(i, i))];
    sd.push_back(v > 0.0 ? std::sqrt(v) : 0.1);
    for (int j = 0; j <= i; ++j)
      product[static_cast<std::size_t>(le::detail::break_point_sym_index(i, j))] = sd[static_cast<std::size_t>(i)] * sd[static_cast<std::size_t>(j)];
  }
  direction_data d;
  d.free_mean.resize(static_cast<std::size_t>(n_free * p0));
  d.free_cov.resize(static_cast<std::size_t>(n_free * packed));
  d.free_y.resize(static_cast<std::size_t>(n_free * n));
  d.free_var.resize(static_cast<std::size_t>(n_free * n));
  for (int i = 0; i < n_free; ++i) {
    for (int e = 0; e < p0; ++e)
      d.free_mean[static_cast<std::size_t>(i * p0 + e)] = sd[static_cast<std::size_t>(e)] * std::sin(1.0 + 3.0 * i + 5.0 * e);
    for (int e = 0; e < packed; ++e)
      d.free_cov[static_cast<std::size_t>(i * packed + e)] = 0.5 * product[static_cast<std::size_t>(e)] * std::cos(2.0 + 5.0 * i + 3.0 * e);
    for (int e = 0; e < n; ++e) {
      d.free_y[static_cast<std::size_t>(i * n + e)] = 0.3 * std::sin(4.0 + i + 7.0 * e);
      d.free_var[static_cast<std::size_t>(i * n + e)] = 0.01 * std::cos(1.0 + 2.0 * i + 5.0 * e);
    }
  }
  d.rep_mean.resize(static_cast<std::size_t>(n_repeated * p0));
  d.rep_y.resize(static_cast<std::size_t>(n_repeated * n));
  d.rep_zero_cov.assign(static_cast<std::size_t>(n_repeated * packed), 0.0);
  d.rep_zero_var.assign(static_cast<std::size_t>(n_repeated * n), 0.0);
  for (int k = 0; k < n_repeated; ++k) {
    const int i = k + 10;
    for (int e = 0; e < p0; ++e)
      d.rep_mean[static_cast<std::size_t>(k * p0 + e)] = sd[static_cast<std::size_t>(e)] * std::sin(1.0 + 3.0 * i + 5.0 * e);
    for (int e = 0; e < n; ++e) d.rep_y[static_cast<std::size_t>(k * n + e)] = 0.3 * std::sin(4.0 + i + 7.0 * e);
  }
  d.both_mean = d.free_mean;
  d.both_mean.insert(d.both_mean.end(), d.rep_mean.begin(), d.rep_mean.end());
  d.both_cov = d.free_cov;
  d.both_cov.insert(d.both_cov.end(), d.rep_zero_cov.begin(), d.rep_zero_cov.end());
  d.both_y = d.free_y;
  d.both_y.insert(d.both_y.end(), d.rep_y.begin(), d.rep_y.end());
  d.both_var = d.free_var;
  d.both_var.insert(d.both_var.end(), d.rep_zero_var.begin(), d.rep_zero_var.end());
  return d;
}

double relative_difference(const std::vector<double>& a, const std::vector<double>& reference) {
  REQUIRE(a.size() == reference.size());
  double d = 0.0, top = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) || std::isnan(reference[i])) return INFINITY;
    d = std::max(d, std::abs(a[i] - reference[i]));
    top = std::max(top, std::abs(reference[i]));
  }
  return top > 0.0 ? d / top : d;
}

double scalar_relative_difference(double a, double reference) {
  if (std::isnan(a) || std::isnan(reference)) return INFINITY;
  const double d = std::abs(a - reference);
  const double top = std::abs(reference);
  return top > 0.0 ? d / top : d;
}

struct gradient_storage {
  std::vector<double> mean, covariance, y, variance;
  gradient_storage(int p0, int n)
      : mean(static_cast<std::size_t>(p0), 0.0),
        covariance(static_cast<std::size_t>(le::detail::break_point_packed_size(p0)), 0.0),
        y(static_cast<std::size_t>(n), 0.0),
        variance(static_cast<std::size_t>(n), 0.0) {}
  le::break_point_gradient view() { return {mean.data(), covariance.data(), y.data(), variance.data()}; }
};

double gradient_difference(const gradient_storage& a, const gradient_storage& ref, bool with_rows) {
  double d = std::max(relative_difference(a.mean, ref.mean), relative_difference(a.covariance, ref.covariance));
  if (with_rows) {
    d = std::max(d, relative_difference(a.y, ref.y));
    d = std::max(d, relative_difference(a.variance, ref.variance));
  }
  return d;
}

template <bool WithRows>
void check_value_and_gradient(const case_data& c) {
  const std::string tag = WithRows ? "rows" : "order";
  const le::break_point_subject u = c.subject();
  le::break_point_nodes nodes[2];
  c.fill_nodes(nodes);
  const int p0 = static_cast<int>(c.mean.size()), n = u.n_rows;
  std::vector<double> work(le::break_point_positions_work_size(n), 0.0);

  const double v_nodes = le::detail::break_point_positions_value<WithRows, false>(u, nodes, per_panel, work.data());
  const double v_cells = le::detail::break_point_positions_value<WithRows, true>(u, nodes, per_panel, work.data());
  CHECK(std::isfinite(v_nodes));
  CHECK(std::isfinite(v_cells));
  // Without rows the value is the logarithm of a probability close to 1, so the difference is relative to 1 at least.
  const double dv = scalar_relative_difference(v_cells, v_nodes) * std::min(1.0, std::abs(v_nodes));
  MESSAGE(c.name << " " << tag << " value " << dv);
  CHECK(dv <= bound_value);

  gradient_storage g_nodes(p0, n), g_cells(p0, n);
  le::detail::break_point_positions_sums s_nodes, s_cells;
  const double vg_nodes =
      le::detail::break_point_positions_gradient<WithRows, false>(u, nodes, per_panel, work.data(), g_nodes.view(), s_nodes);
  const double vg_cells =
      le::detail::break_point_positions_gradient<WithRows, true>(u, nodes, per_panel, work.data(), g_cells.view(), s_cells);
  CHECK(std::isfinite(vg_nodes));
  CHECK(std::isfinite(vg_cells));
  const double dg = std::max(scalar_relative_difference(vg_cells, vg_nodes), gradient_difference(g_cells, g_nodes, WithRows));
  MESSAGE(c.name << " " << tag << " gradient " << dg);
  CHECK(dg <= bound_gradient);
}

template <bool WithRows>
void check_second(const case_data& c) {
  const std::string tag = WithRows ? "rows" : "order";
  const le::break_point_subject u = c.subject();
  le::break_point_nodes nodes[2];
  c.fill_nodes(nodes);
  const int p0 = static_cast<int>(c.mean.size()), n = u.n_rows;
  const direction_data dir = make_directions(c, n);
  const le::break_point_directions along{n_free, dir.free_mean.data(), dir.free_cov.data(), dir.free_y.data(), dir.free_var.data()};
  std::vector<double> work(le::break_point_positions_second_work_size(n, n_free), 0.0);
  std::vector<le::detail::break_point_positions_direction> d(static_cast<std::size_t>(n_free));
  gradient_storage g_nodes(p0, n), g_cells(p0, n);
  std::vector<double> sec_nodes(static_cast<std::size_t>(n_free * (n_free + 1) / 2), 0.0);
  std::vector<double> sec_cells(sec_nodes.size(), 0.0);

  const double v_nodes = le::detail::break_point_positions_second<WithRows, false>(u, nodes, per_panel, along, work.data(),
                                                                                   d.data(), g_nodes.view(), sec_nodes.data());
  const double v_cells = le::detail::break_point_positions_second<WithRows, true>(u, nodes, per_panel, along, work.data(),
                                                                                  d.data(), g_cells.view(), sec_cells.data());
  CHECK(std::isfinite(v_nodes));
  CHECK(std::isfinite(v_cells));
  const double ds = relative_difference(sec_cells, sec_nodes);
  MESSAGE(c.name << " " << tag << " second " << ds);
  CHECK(ds <= bound_second);
}

template <bool WithRows>
void check_third(const case_data& c) {
  const std::string tag = WithRows ? "rows" : "order";
  const le::break_point_subject u = c.subject();
  le::break_point_nodes nodes[2];
  c.fill_nodes(nodes);
  const int p0 = static_cast<int>(c.mean.size()), n = u.n_rows;
  const direction_data dir = make_directions(c, n);
  const le::break_point_directions rep_second{n_repeated, dir.rep_mean.data(), dir.rep_zero_cov.data(), dir.rep_y.data(),
                                              dir.rep_zero_var.data()};
  const le::break_point_directions rep{n_repeated, dir.rep_mean.data(), nullptr, dir.rep_y.data(), nullptr};

  std::vector<double> work(std::max(le::break_point_positions_second_work_size(n, n_repeated),
                                    le::break_point_positions_third_work_size(n, n_repeated)),
                           0.0);
  std::vector<le::detail::break_point_positions_direction> d2(static_cast<std::size_t>(n_repeated));
  gradient_storage grad(p0, n);
  std::vector<double> pairs(static_cast<std::size_t>(n_repeated * (n_repeated + 1) / 2), 0.0);
  const double value = le::detail::break_point_positions_second<WithRows, false>(u, nodes, per_panel, rep_second, work.data(),
                                                                                 d2.data(), grad.view(), pairs.data());
  CHECK(std::isfinite(value));

  double first[n_repeated] = {};
  double second_diag[n_repeated] = {};
  for (int k = 0; k < n_repeated; ++k) {
    for (int i = 0; i < p0; ++i)
      first[k] += grad.mean[static_cast<std::size_t>(i)] * dir.rep_mean[static_cast<std::size_t>(k * p0 + i)];
    for (int i = 0; WithRows && i < n; ++i)
      first[k] += grad.y[static_cast<std::size_t>(i)] * dir.rep_y[static_cast<std::size_t>(k * n + i)];
    second_diag[k] = pairs[static_cast<std::size_t>(k * (k + 1) / 2 + k)];
  }

  std::vector<le::detail::break_point_mean_direction> d3(static_cast<std::size_t>(n_repeated));
  for (const bool with_linear : {false, true}) {
    const double* linear = with_linear ? star_weights : nullptr;
    gradient_storage t_nodes(p0, n), t_cells(p0, n);
    le::detail::break_point_positions_third<WithRows, false>(u, nodes, per_panel, rep, value, first, second_diag,
                                                             work.data(), d3.data(), t_nodes.view(), linear);
    le::detail::break_point_positions_third<WithRows, true>(u, nodes, per_panel, rep, value, first, second_diag,
                                                            work.data(), d3.data(), t_cells.view(), linear);
    const double dt = gradient_difference(t_cells, t_nodes, WithRows);
    const std::string order = with_linear ? "third_linear" : "third";
    MESSAGE(c.name << " " << tag << " " << order << " " << dt);
    CHECK(dt <= bound_third);
  }
}

template <bool WithRows>
void check_fourth(const case_data& c) {
  const std::string tag = WithRows ? "rows" : "order";
  const le::break_point_subject u = c.subject();
  le::break_point_nodes nodes[2];
  c.fill_nodes(nodes);
  const int p0 = static_cast<int>(c.mean.size()), packed = le::detail::break_point_packed_size(p0), n = u.n_rows;
  const int all = n_free + n_repeated;
  const direction_data dir = make_directions(c, n);
  const le::break_point_directions both{all, dir.both_mean.data(), dir.both_cov.data(), dir.both_y.data(), dir.both_var.data()};

  std::vector<double> work(std::max(le::break_point_positions_second_work_size(n, all),
                                    le::break_point_positions_fourth_work_size(n, n_free, n_repeated)),
                           0.0);
  std::vector<le::detail::break_point_positions_direction> d2(static_cast<std::size_t>(all));
  gradient_storage grad(p0, n);
  std::vector<double> pairs(static_cast<std::size_t>(all * (all + 1) / 2), 0.0);
  const double value = le::detail::break_point_positions_second<WithRows, false>(u, nodes, per_panel, both, work.data(),
                                                                                 d2.data(), grad.view(), pairs.data());
  CHECK(std::isfinite(value));

  std::vector<double> first(static_cast<std::size_t>(all), 0.0);
  for (int k = 0; k < all; ++k) {
    for (int i = 0; i < p0; ++i)
      first[static_cast<std::size_t>(k)] += grad.mean[static_cast<std::size_t>(i)] * dir.both_mean[static_cast<std::size_t>(k * p0 + i)];
    for (int i = 0; i < packed; ++i)
      first[static_cast<std::size_t>(k)] +=
          grad.covariance[static_cast<std::size_t>(i)] * dir.both_cov[static_cast<std::size_t>(k * packed + i)];
    for (int i = 0; WithRows && i < n; ++i)
      first[static_cast<std::size_t>(k)] += grad.y[static_cast<std::size_t>(i)] * dir.both_y[static_cast<std::size_t>(k * n + i)] +
                                            grad.variance[static_cast<std::size_t>(i)] * dir.both_var[static_cast<std::size_t>(k * n + i)];
  }
  const auto pair = [&](int i, int j) { return pairs[static_cast<std::size_t>(i * (i + 1) / 2 + j)]; };
  std::vector<double> second_free(static_cast<std::size_t>(n_free * n_repeated), 0.0);
  std::vector<double> second(static_cast<std::size_t>(n_repeated * (n_repeated + 1) / 2), 0.0);
  for (int k = 0; k < n_repeated; ++k) {
    for (int i = 0; i < n_free; ++i) second_free[static_cast<std::size_t>(i * n_repeated + k)] = pair(n_free + k, i);
    for (int l = 0; l <= k; ++l) second[static_cast<std::size_t>(k * (k + 1) / 2 + l)] = pair(n_free + k, n_free + l);
  }

  le::break_point_fourth_input in;
  in.free = {n_free, dir.free_mean.data(), dir.free_cov.data(), dir.free_y.data(), dir.free_var.data()};
  in.repeated = {n_repeated, dir.rep_mean.data(), nullptr, dir.rep_y.data(), nullptr};
  in.value = value;
  in.first_free = first.data();
  in.first = first.data() + n_free;
  in.second_free = second_free.data();
  in.second = second.data();
  in.star = star_weights;

  const std::size_t n_third = static_cast<std::size_t>(n_free * n_repeated * (n_repeated + 1) / 2);
  const std::size_t n_pair = static_cast<std::size_t>(n_free * (n_free + 1) / 2);
  std::vector<double> third_nodes(n_third, 0.0), star_nodes(n_pair, 0.0), fourth_nodes(n_pair, 0.0);
  std::vector<double> third_cells(n_third, 0.0), star_cells(n_pair, 0.0), fourth_cells(n_pair, 0.0);
  const le::break_point_fourth_output out_nodes{third_nodes.data(), star_nodes.data(), fourth_nodes.data()};
  const le::break_point_fourth_output out_cells{third_cells.data(), star_cells.data(), fourth_cells.data()};
  const le::detail::break_point_fourth_work place =
      le::detail::break_point_fourth_place(work.data(), WithRows ? n : 0, n_free, n_repeated);

  le::detail::break_point_positions_fourth<WithRows, false>(u, nodes, per_panel, in, place, out_nodes);
  le::detail::break_point_positions_fourth<WithRows, true>(u, nodes, per_panel, in, place, out_cells);

  const double d_third = relative_difference(third_cells, third_nodes);
  const double d_star = relative_difference(star_cells, star_nodes);
  const double d_fourth = relative_difference(fourth_cells, fourth_nodes);
  const double df = std::max({d_third, d_star, d_fourth});
  MESSAGE(c.name << " " << tag << " fourth third=" << d_third << " star=" << d_star << " fourth=" << d_fourth << " max=" << df);
  CHECK(d_third <= bound_fourth);
  CHECK(d_star <= bound_fourth);
  CHECK(d_fourth <= bound_fourth);
}

}  // namespace break_point_positions_cells_test

using namespace break_point_positions_cells_test;

TEST_CASE("break_point_positions_cells: value and gradient") {
  const auto cases = make_cases();
  for (const auto& c : cases) {
    check_value_and_gradient<true>(c);
    if (c.K == 2) check_value_and_gradient<false>(c);
  }
}

TEST_CASE("break_point_positions_cells: second derivatives") {
  const auto cases = make_cases();
  for (const auto& c : cases) {
    check_second<true>(c);
    if (c.K == 2) check_second<false>(c);
  }
}

TEST_CASE("break_point_positions_cells: third derivatives") {
  const auto cases = make_cases();
  for (const auto& c : cases) {
    check_third<true>(c);
    if (c.K == 2) check_third<false>(c);
  }
}

TEST_CASE("break_point_positions_cells: fourth derivatives") {
  const auto cases = make_cases();
  for (const auto& c : cases) {
    check_fourth<true>(c);
    if (c.K == 2) check_fourth<false>(c);
  }
}
