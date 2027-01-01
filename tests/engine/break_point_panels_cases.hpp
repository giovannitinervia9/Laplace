#pragma once

// Simulated subjects and panel helpers for the tests of break-point position quadrature panels.

#include <laplace/engine/break_point_positions.hpp>
#include <laplace/engine/break_point_positions_fourth.hpp>
#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/math/normal.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace break_point_panels_test {

namespace le = laplace::engine;
namespace dt = laplace::engine::detail_break_point_subjects;

using numbers = std::vector<double>;

struct panel_case {
  std::string name;
  int kind = 0;
  int K = 0;
  double z0 = 0.0;
  numbers z;
  numbers y;
  numbers variance;
  numbers mean;
  numbers covariance;
};

// Simulates one subject with n rows on (0, 1] and K break-points of the given kind (0 slope, 1 jump, 2 both).
inline panel_case simulated(int kind, int K, bool random, int n, double ratio, int seed, bool close) {
  panel_case c;
  c.name = std::string(kind == 0 ? "slope" : kind == 1 ? "jump" : "both") + "_K" + std::to_string(K) +
           (random ? "_all" : "_pos") + "_r" + std::to_string(ratio) + "_s" + std::to_string(seed) +
           (close ? "_close" : "");
  c.kind = kind;
  c.K = K;
  c.z0 = 0.0;
  for (int j = 1; j <= n; ++j) {
    c.z.push_back(static_cast<double>(j) / static_cast<double>(n));
  }
  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  const double sd = 0.08;
  const double d = 5.0;
  const double sigma = d * ratio;
  const double r = random ? 1.0 : 0.0;
  const int nd = kind == 2 ? 2 : 1;
  numbers sds{0.3 * r, 0.3 * r};
  c.mean = {1.0, 0.0};
  double at[2] = {0.0, 0.0};
  double slope[2] = {0.0, 0.0};
  double jump[2] = {0.0, 0.0};
  const double b0 = 1.0 + 0.3 * r * normal();
  for (int k = 0; k < K; ++k) {
    const double where = K == 1 ? 0.5 : close ? (k ? 0.53 : 0.47) : (k ? 0.7 : 0.33);
    const double D = k ? -6.0 : d;
    const double change = D * (1.0 + 0.1 * r * normal());
    if (kind == 1) {
      slope[k] = 0.0;
      jump[k] = change;
    } else {
      slope[k] = change;
      jump[k] = kind == 2 ? 0.5 : 0.0;
    }
    c.mean.push_back(D);
    sds.push_back(0.1 * std::abs(D) * r);
    if (nd == 2) {
      c.mean.push_back(0.5);
      sds.push_back(0.1 * r);
    }
    c.mean.push_back(where);
    sds.push_back(sd);
    at[k] = close ? (k ? 0.512 : 0.5) : where + sd * normal();
  }
  const int p0 = static_cast<int>(c.mean.size());
  for (int i = 0; i < p0; ++i) {
    for (int j = 0; j <= i; ++j) {
      c.covariance.push_back((i == j ? 1.0 : 0.2) * sds[static_cast<std::size_t>(i)] * sds[static_cast<std::size_t>(j)]);
    }
  }
  for (const double x : c.z) {
    double y = b0;
    for (int k = 0; k < K; ++k) {
      y += slope[k] * std::max(x - at[k], 0.0) + (x > at[k] ? jump[k] : 0.0);
    }
    c.y.push_back(y + sigma * normal());
    c.variance.push_back(sigma * sigma);
  }
  return c;
}

inline le::break_point_subject view(const panel_case& c) {
  le::break_point_subject b;
  b.kind = static_cast<le::break_point_kind>(c.kind);
  b.n_break_points = c.K;
  b.n_rows = static_cast<int>(c.z.size());
  b.z0 = c.z0;
  b.z = c.z.data();
  b.y = c.y.data();
  b.variance = c.variance.data();
  b.mean = c.mean.data();
  b.covariance = c.covariance.data();
  return b;
}

struct panels {
  std::vector<dt::position_nodes> set;
  bool narrow = false;
  int per_panel = 0;
};

// Divides the range [mean - 10 sd, mean + 10 sd] of each position into panels cut at the rows and halved to limit.
inline panels divided(const panel_case& c, int per_panel, double limit) {
  const le::break_point_subject b = view(c);
  const int nd = le::break_point_effect_count(b.kind);
  panels out;
  out.set.resize(static_cast<std::size_t>(c.K));
  for (int k = 0; k < c.K; ++k) {
    const int i = 2 + (k + 1) * (nd + 1) - 1;
    const std::size_t diag = static_cast<std::size_t>(i * (i + 1) / 2 + i);
    const double sd = std::sqrt(c.covariance[diag]);
    out.set[static_cast<std::size_t>(k)].lo = c.mean[static_cast<std::size_t>(i)] - 10.0 * sd;
    out.set[static_cast<std::size_t>(k)].hi = c.mean[static_cast<std::size_t>(i)] + 10.0 * sd;
  }
  dt::panel_scratch scratch;
  out.narrow = dt::divide_panels(b, out.set, c.K == 2, per_panel, limit, scratch);
  out.per_panel = per_panel;
  return out;
}

struct choice {
  dt::panel_scratch scratch;
  le::break_point_nodes nodes[4];
};

// Fills nodes[0..K-1] from the panels and optionally chooses the pairs of panels to keep.
inline void choose(const panel_case& c, const panels& p, bool skip, choice& out) {
  for (int k = 0; k < 4; ++k) {
    out.nodes[k] = {};
  }
  for (int k = 0; k < c.K; ++k) {
    const auto& s = p.set[static_cast<std::size_t>(k)];
    out.nodes[k] = {static_cast<int>(s.x.size()), s.x.data(), s.log_weight.data(), s.interval.data(), nullptr};
  }
  if (skip) {
    (void)dt::choose_panels(view(c), out.nodes, c.K == 2, p.per_panel, dt::fine_panels.held_factor * dt::fine_panels.limit, 30.0,
                            le::detail::break_point_negligible, out.scratch, nullptr);
  } else {
    out.nodes[2] = out.nodes[0];
    out.nodes[3] = out.nodes[1];
  }
}

struct derivatives {
  double value = 0.0;
  numbers gradient;
  numbers second;
  numbers third;
  numbers star;
  numbers fourth;
};

// Evaluates orders 0 to 4 for the log-density of the rows (entry 0) and, for K = 2, the log-probability of the order (entry 1).
inline std::vector<derivatives> evaluate(const panel_case& c, const le::break_point_nodes* nodes, int per_panel, int seed) {
  constexpr int n_free = 3;
  constexpr int n_rep = 2;
  constexpr int all = n_free + n_rep;
  constexpr int n_third = n_free * 3;
  constexpr int n_pair = n_free * (n_free + 1) / 2;
  const int n = static_cast<int>(c.z.size());
  const int p0 = static_cast<int>(c.mean.size());
  const int packed = p0 * (p0 + 1) / 2;
  const double sigma = std::sqrt(c.variance[0]);

  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  const auto draw = [&](int size, double scale) {
    numbers v(static_cast<std::size_t>(size), 0.0);
    for (double& x : v) {
      x = scale * normal();
    }
    return v;
  };
  const auto join = [](const numbers& a, const numbers& b) {
    numbers v = a;
    v.insert(v.end(), b.begin(), b.end());
    return v;
  };

  const numbers along_mean = draw(n_free * p0, 0.05);
  const numbers twice_mean = draw(n_rep * p0, 0.05);
  const numbers along_cov = draw(n_free * packed, 1e-3);
  const numbers along_y = draw(n_free * n, sigma);
  const numbers twice_y = draw(n_rep * n, sigma);
  const numbers along_var = draw(n_free * n, 0.1 * sigma * sigma);

  const numbers both_mean = join(along_mean, twice_mean);
  const numbers both_cov = join(along_cov, numbers(static_cast<std::size_t>(n_rep * packed), 0.0));
  const numbers both_y = join(along_y, twice_y);
  const numbers both_var = join(along_var, numbers(static_cast<std::size_t>(n_rep * n), 0.0));

  const le::break_point_subject u = view(c);
  const le::break_point_directions both{all, both_mean.data(), both_cov.data(), both_y.data(), both_var.data()};
  const std::size_t work_size = std::max(le::break_point_positions_second_work_size(n, all),
                                         le::break_point_positions_fourth_work_size(n, n_free, n_rep));
  numbers work(work_size, 0.0);
  numbers gm(static_cast<std::size_t>(p0), 0.0);
  numbers gc(static_cast<std::size_t>(packed), 0.0);
  numbers gy(static_cast<std::size_t>(n), 0.0);
  numbers gv(static_cast<std::size_t>(n), 0.0);
  const le::break_point_gradient grad{gm.data(), gc.data(), gy.data(), gv.data()};

  const int n_entries = c.K == 2 ? 2 : 1;
  std::vector<derivatives> out(static_cast<std::size_t>(n_entries));
  for (int entry = 0; entry < n_entries; ++entry) {
    const bool rows = entry == 0;
    const le::break_point_nodes* at = rows ? nodes : nodes + 2;
    derivatives& d = out[static_cast<std::size_t>(entry)];
    d.second.assign(static_cast<std::size_t>(all * (all + 1) / 2), 0.0);
    d.value = rows ? le::break_point_positions_log_density_second(u, at, per_panel, both, work.data(), grad, d.second.data())
                   : le::break_point_positions_log_order_probability_second(u, at, per_panel, both, work.data(), grad, d.second.data());
    d.gradient = gm;
    d.gradient.insert(d.gradient.end(), gc.begin(), gc.end());

    double first[all] = {};
    for (int k = 0; k < all; ++k) {
      for (int i = 0; i < p0; ++i) {
        first[k] += grad.mean[i] * both.mean[k * p0 + i];
      }
      for (int i = 0; i < packed; ++i) {
        first[k] += grad.covariance[i] * both.covariance[k * packed + i];
      }
      if (rows) {
        for (int i = 0; i < n; ++i) {
          first[k] += grad.y[i] * both.y[k * n + i] + grad.variance[i] * both.variance[k * n + i];
        }
      }
    }
    const auto pair = [&](int i, int j) { return d.second[static_cast<std::size_t>(i * (i + 1) / 2 + j)]; };
    double second_free[n_free * n_rep] = {};
    double second_rep[3] = {};
    for (int k = 0; k < n_rep; ++k) {
      for (int i = 0; i < n_free; ++i) {
        second_free[i * n_rep + k] = pair(n_free + k, i);
      }
      for (int l = 0; l <= k; ++l) {
        second_rep[k * (k + 1) / 2 + l] = pair(n_free + k, n_free + l);
      }
    }
    const double star[n_rep] = {0.7, -1.3};
    le::break_point_fourth_input a;
    a.value = d.value;
    a.free = {n_free, both.mean, both.covariance, both.y, both.variance};
    a.repeated = {n_rep, both.mean + n_free * p0, nullptr, both.y + n_free * n, nullptr};
    a.first_free = first;
    a.first = first + n_free;
    a.second_free = second_free;
    a.second = second_rep;
    a.star = star;

    d.third.assign(static_cast<std::size_t>(n_third), 0.0);
    d.star.assign(static_cast<std::size_t>(n_pair), 0.0);
    d.fourth.assign(static_cast<std::size_t>(n_pair), 0.0);
    const le::break_point_fourth_output to{d.third.data(), d.star.data(), d.fourth.data()};
    if (rows) {
      le::break_point_positions_log_density_fourth(u, at, per_panel, a, work.data(), to);
    } else {
      le::break_point_positions_log_order_probability_fourth(u, at, per_panel, a, work.data(), to);
    }
  }
  return out;
}

// Largest difference, relative to the largest entry of the reference.
inline double worst(const numbers& a, const numbers& reference) {
  REQUIRE(a.size() == reference.size());
  double d = 0.0;
  double top = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double diff =
        std::isnan(a[i]) || std::isnan(reference[i]) ? std::numeric_limits<double>::infinity() : std::abs(a[i] - reference[i]);
    d = std::max(d, diff);
    top = std::max(top, std::abs(reference[i]));
  }
  return top > 0.0 ? d / top : d;
}

}  // namespace break_point_panels_test
