// Shared by test_window_form_*.cpp: a law with a window in every row, as the compiled form `windowed` reads an exact
// response, against the same law with constant bounds and, for an open window, against the law itself.
#pragma once

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace window_form_test {

namespace ld = laplace::distrib;

enum row_class { middle = 0, tail = 1, open_window = 2 };

struct window_row {
  std::vector<double> theta;  // P numbers
  double field = 0.0;         // the data field of D, unused when Q = 0
  double lower, upper;        // the constant bounds, both included; infinite for none
  double after, up_to;        // the window of the row, (after, up_to]
  double y;
  int cls;                    // a row_class
  // By how much the two laws differ without any rounding, for the value and the orders 1 to 5: the window of the row
  // begins at `after`, one double below the constant bound, so its probability is larger by the part e = g (lower - after),
  // where g is the density of the truncated law at its lower bound. The derivatives of e are e times those of exp(log g)
  // over g, whose size is at most the Bell polynomial of the largest derivatives of log g.
  double moved[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

template <int K = 1, class L>
void largest_derivatives(const L& law, double y, double (&m)[6]) {
  const auto t = ld::detail_generic::log_density_dk<K>(law, y);
  m[K] = 0.0;
  for (int c = 0; c < t.size; ++c) m[K] = std::fmax(m[K], std::fabs(t[c]));
  if constexpr (K < 5) largest_derivatives<K + 1>(law, y, m);
}

template <class D>
std::vector<window_row> window_rows(const std::vector<std::vector<double>>& thetas, double field) {
  const double none = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  struct level_spec {
    double lo_level;
    double hi_level;
    int cls;
  };
  const level_spec specs[] = {
      {0.2, 0.8, middle},
      {0.3, none, middle},
      {none, 0.7, middle},
      {0.0, 0.7, middle},
      {1.0 - 1e-6, none, tail},
      {none, 1e-6, tail},
      {1.0 - 1e-4, 1.0 - 1e-8, tail},
      {none, none, open_window},
  };

  struct bound_spec {
    double lower;
    double upper;
    int cls;
  };

  std::vector<window_row> rows;
  int discrete_upper_count = 0;

  for (const auto& theta : thetas) {
    const D d = ld::distrib_at_unit(D{}, theta.data(), &field);
    std::vector<bound_spec> windows;
    for (const auto& s : specs) {
      const bool lo_is_num = !std::isnan(s.lo_level);
      const bool hi_is_num = !std::isnan(s.hi_level);
      const double lower = lo_is_num ? ld::distrib_quantile(d, s.lo_level) : -inf;
      const double upper = hi_is_num ? ld::distrib_quantile(d, s.hi_level) : inf;
      if (lo_is_num && !std::isfinite(lower)) continue;
      if (hi_is_num && !std::isfinite(upper)) continue;
      windows.push_back({lower, upper, s.cls});
    }
    if constexpr (D::kind == ld::distrib_kind::continuous) {
      const double q60 = ld::distrib_quantile(d, 0.6);  // not the median, where some densities have a corner
      const double q25 = ld::distrib_quantile(d, 0.25);
      const double q75 = ld::distrib_quantile(d, 0.75);
      windows.push_back({q60, q60 + 1e-6 * (q75 - q25), middle});
    }

    for (const auto& win : windows) {
      const double lower = win.lower;
      const double upper = win.upper;
      if constexpr (D::kind == ld::distrib_kind::continuous) {
        if (!(upper > lower)) continue;
      } else {
        if (!(upper >= lower)) continue;
      }

      const double after = std::isfinite(lower) ? std::nextafter(lower, -inf) : lower;
      double up_to = upper;
      if constexpr (D::kind == ld::distrib_kind::discrete) {
        if (std::isfinite(upper)) {
          ++discrete_upper_count;
          if (discrete_upper_count % 2 == 0) {
            up_to = std::nextafter(upper + 1.0, -inf);
          }
        }
      }

      const ld::truncated_distrib<D> t{.parent = d, .lower = lower, .upper = upper, .lower_open = false};
      std::vector<double> candidates;
      if (win.cls == open_window) {
        const double ps[] = {1e-6, 0.1, 0.5, 0.9, 1.0 - 1e-6};
        for (double p : ps) candidates.push_back(ld::distrib_quantile(d, p));
      } else {
        const double ps[] = {0.1, 0.5, 0.9};
        for (double p : ps) candidates.push_back(ld::distrib_quantile(t, p));
        if (std::isfinite(lower)) candidates.push_back(lower);
        if (std::isfinite(upper)) candidates.push_back(upper);
      }

      double moved[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      if constexpr (D::kind == ld::distrib_kind::continuous) {
        const double at_lower = std::isfinite(lower) ? ld::detail_generic::log_density(t, lower) : -inf;
        if (std::isfinite(at_lower)) {
          constexpr double choose[5][5] = {{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 1, 0, 0}, {1, 3, 3, 1, 0}, {1, 4, 6, 4, 1}};
          double m[6];
          largest_derivatives(t, lower, m);
          moved[0] = std::exp(at_lower) * (lower - after);
          for (int K = 1; K < 6; ++K)
            for (int j = 0; j < K; ++j) moved[K] += choose[K - 1][j] * m[j + 1] * moved[K - 1 - j];
        }
      }
      std::vector<double> kept;
      for (double y : candidates) {
        if (!std::isfinite(y)) continue;
        if (!std::isfinite(ld::detail_generic::log_density(t, y))) continue;
        if (std::find(kept.begin(), kept.end(), y) != kept.end()) continue;
        kept.push_back(y);
        rows.push_back({theta, field, lower, upper, after, up_to, y, win.cls});
        std::copy(moved, moved + 6, rows.back().moved);
      }
    }
  }
  return rows;
}

using table = Kokkos::View<double**, Kokkos::LayoutRight>;

template <int K, int Last, class L, class OutView>
LAPLACE_HD void store_order_k(const L& law, double y, const OutView& out, int i) {
  constexpr int P = L::n_params;
  constexpr int off = ld::detail_atom_mixture::flat_tensors<P, Last>::offset(K);
  const auto t = ld::detail_generic::log_density_dk<K>(law, y);
  for (int c = 0; c < t.size; ++c) out(i, 1 + off + c) = t[c];
  if constexpr (K < Last) {
    store_order_k<K + 1, Last>(law, y, out, i);
  }
}

// The law with a window per row (into w), the law with constant bounds or D itself (into r) and the logarithm of the
// probability of the window (into z): the value in column 0, then the orders 1 to Last.
template <class D, int Last>
void window_form_kernel(int n, const table& in, const table& w, const table& r, const table& z) {
  constexpr int P = D::n_params;
  constexpr int Q = ld::distrib_n_data<D>();
  const auto proto = ld::censored(ld::unit_truncated(D{}));
  const D base{};

  Kokkos::parallel_for(
      "window_form_kernel", n, KOKKOS_LAMBDA(const int i) {
        double theta[P];
        for (int j = 0; j < P; ++j) theta[j] = in(i, j);
        const double field = in(i, P);
        const double lower = in(i, P + 1);
        const double upper = in(i, P + 2);
        const double after = in(i, P + 3);
        const double up_to = in(i, P + 4);
        const double y = in(i, P + 5);
        const bool is_open = in(i, P + 6) != 0.0;

        double fields[Q + 3];
        if constexpr (Q == 1) {
          fields[0] = field;
          fields[1] = after;
          fields[2] = up_to;
          fields[3] = y;
        } else {
          fields[0] = after;
          fields[1] = up_to;
          fields[2] = y;
        }

        const auto form = ld::distrib_at_unit(proto, theta, fields);
        const D d = ld::distrib_at_unit(base, theta, &field);
        const ld::truncated_distrib<D> t{.parent = d, .lower = lower, .upper = upper, .lower_open = false};

        w(i, 0) = ld::detail_generic::log_density(form, y);
        store_order_k<1, Last>(form, y, w, i);

        if (is_open) {
          r(i, 0) = ld::detail_generic::log_density(d, y);
          store_order_k<1, Last>(d, y, r, i);
        } else {
          r(i, 0) = ld::detail_generic::log_density(t, y);
          store_order_k<1, Last>(t, y, r, i);
        }

        const auto zt = t.template log_norm_term<Last>();
        z(i, 0) = zt.lv;
        for (int c = 0; c < zt.t.total; ++c) z(i, 1 + c) = zt.t.v[c];
      });
}

// at_kink: how many rows of each class have y or a bound where a derivative of the law is infinite; they are left out.
template <class D>
void compare_window_form(const char* name, const std::vector<std::vector<double>>& thetas,
                         const double (&bound)[3][6], double field = 0.0,
                         const std::array<int, 3>& at_kink = {}) {
  constexpr int P = D::n_params;
  constexpr int Q = ld::distrib_n_data<D>();
  using flat = ld::detail_atom_mixture::flat_tensors<P, 5>;
  constexpr int total = flat::total;
  constexpr double eps = 2.220446049250313e-16;
  static constexpr const char* class_name[3] = {"middle", "tail", "open"};

  const auto proto = ld::censored(ld::unit_truncated(D{}));
  using W = std::decay_t<decltype(proto)>;
  CHECK(W::params == D::params);
  CHECK(W::kind == D::kind);
  CHECK(W::n_params == D::n_params);

  const auto rows = window_rows<D>(thetas, field);
  const int n = static_cast<int>(rows.size());
  int count[3] = {0, 0, 0};
  for (const auto& row : rows) ++count[row.cls];
  REQUIRE(n >= 20);
  REQUIRE(count[middle] >= 1);
  REQUIRE(count[tail] >= 1);
  REQUIRE(count[open_window] >= 1);

  table in("window_form_in", n, P + 7);
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < P; ++j) h_in(i, j) = rows[i].theta[j];
    h_in(i, P) = rows[i].field;
    h_in(i, P + 1) = rows[i].lower;
    h_in(i, P + 2) = rows[i].upper;
    h_in(i, P + 3) = rows[i].after;
    h_in(i, P + 4) = rows[i].up_to;
    h_in(i, P + 5) = rows[i].y;
    h_in(i, P + 6) = rows[i].cls == open_window ? 1.0 : 0.0;
  }
  Kokkos::deep_copy(in, h_in);

  table w("window_form_w", n, 1 + total);
  table r("window_form_r", n, 1 + total);
  table z("window_form_z", n, 1 + total);
  window_form_kernel<D, 5>(n, in, w, r, z);
  auto h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, w);
  auto h_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, r);
  auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, z);

  int not_finite_reference[3] = {0, 0, 0};
  int not_finite_form[3] = {0, 0, 0};
  double worst[3][6] = {};
  int worst_row[3][6] = {{-1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1}};

  for (int i = 0; i < n; ++i) {
    const int cls = rows[i].cls;
    bool ref_ok = true;
    bool form_ok = true;
    for (int c = 0; c < 1 + total; ++c) {
      if (!std::isfinite(h_r(i, c)) || !std::isfinite(h_z(i, c))) ref_ok = false;
      if (!std::isfinite(h_w(i, c))) form_ok = false;
    }
    if (!ref_ok) {
      ++not_finite_reference[cls];
      continue;
    }
    if (!form_ok) {
      ++not_finite_form[cls];
      continue;
    }

    const double diff0 = std::fabs(h_w(i, 0) - h_r(i, 0));
    const double scale0 =
        std::fmax(std::fmax(1.0, rows[i].moved[0] / eps), std::fmax(std::fabs(h_r(i, 0)), std::fabs(h_z(i, 0))));
    const double err0 = diff0 == 0.0 ? 0.0 : diff0 / scale0 / eps;
    if (worst_row[cls][0] < 0 || !(err0 <= worst[cls][0])) {
      worst[cls][0] = err0;
      worst_row[cls][0] = i;
    }

    for (int K = 1; K <= 5; ++K) {
      const int off = flat::offset(K);
      const int m = ld::sym_tensor_size(P, K);
      double diff = 0.0;
      double scale = rows[i].moved[K] / eps;
      for (int c = 0; c < m; ++c) {
        diff = std::fmax(diff, std::fabs(h_w(i, 1 + off + c) - h_r(i, 1 + off + c)));
        scale = std::fmax(scale, std::fmax(std::fabs(h_r(i, 1 + off + c)), std::fabs(h_z(i, 1 + off + c))));
      }
      const double err = diff == 0.0 ? 0.0 : diff / scale / eps;
      if (worst_row[cls][K] < 0 || !(err <= worst[cls][K])) {
        worst[cls][K] = err;
        worst_row[cls][K] = i;
      }
    }
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    for (int cls = 0; cls < 3; ++cls) {
      std::printf("%s %s n=%d %.3g %.3g %.3g %.3g %.3g %.3g nf_ref=%d nf_form=%d\n", name, class_name[cls],
                  count[cls], worst[cls][0], worst[cls][1], worst[cls][2], worst[cls][3], worst[cls][4],
                  worst[cls][5], not_finite_reference[cls], not_finite_form[cls]);
      for (int K = 0; K < 6; ++K) {
        if (!(worst[cls][K] <= bound[cls][K]) && worst_row[cls][K] >= 0) {
          const auto& row = rows[worst_row[cls][K]];
          std::printf("  %s %s K=%d err=%.3g theta=(", name, class_name[cls], K, worst[cls][K]);
          for (int j = 0; j < P; ++j) std::printf(j == 0 ? "%.17g" : ", %.17g", row.theta[j]);
          std::printf(") lower=%.17g upper=%.17g y=%.17g\n", row.lower, row.upper, row.y);
        }
      }
    }
  }

  for (int cls = 0; cls < 3; ++cls) {
    INFO("law = " << std::string(name) << ", class = " << std::string(class_name[cls]));
    CHECK(not_finite_reference[cls] == at_kink[cls]);
    CHECK(not_finite_form[cls] == 0);
    for (int K = 0; K < 6; ++K) {
      INFO("K = " << K);
      CHECK(worst[cls][K] <= bound[cls][K]);
    }
  }

  {
    const D d = ld::distrib_at_unit(D{}, thetas[0].data(), &field);
    const double lo = ld::distrib_quantile(d, 0.2);
    const double hi = ld::distrib_quantile(d, 0.8);
    const double after = std::nextafter(lo, -std::numeric_limits<double>::infinity());
    const auto t = ld::truncated(d, lo, hi);
    constexpr int n_start = 40;
    std::vector<double> y(n_start);
    std::vector<double> data;
    data.reserve(static_cast<std::size_t>(n_start) * static_cast<std::size_t>(Q + 3));
    std::vector<double> data_of_D;
    if constexpr (Q == 1) data_of_D.assign(n_start, field);
    for (int i = 0; i < n_start; ++i) {
      y[i] = ld::distrib_quantile(t, (static_cast<double>(i) + 0.5) / static_cast<double>(n_start));
      if constexpr (Q == 1) data.push_back(field);
      data.push_back(after);
      data.push_back(hi);
      data.push_back(y[i]);
    }
    const auto form0 = ld::distrib_start_value(proto, y, data);
    const auto t0 = ld::distrib_start_value(t, y, data_of_D);
    const auto p_form = ld::distrib_param_values(form0.parent.parent);
    const auto p_trunc = ld::distrib_param_values(t0.parent);
    for (int j = 0; j < P; ++j) {
      INFO("law = " << std::string(name) << ", param = " << j);
      CHECK(p_form[j] == p_trunc[j]);
    }
  }
}

}  // namespace window_form_test
