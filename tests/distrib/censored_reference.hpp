// Shared reader and Kokkos evaluation harness for the censored and unit-truncated
// reference tests (tests/data/reference/distrib_censored.csv, written by
// tools/reference/distrib_censored.py).
#pragma once

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

namespace laplace_censored_test {

namespace ld = laplace::distrib;

struct censored_ref_row {
  std::string law;
  double theta0, theta1, lower, upper, entry, exit_;
  double v[28];
};

inline std::vector<censored_ref_row> read_censored_reference() {
  std::vector<censored_ref_row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_censored.csv", "r");
  REQUIRE(f != nullptr);
  char line[2048];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    const char* comma = std::strchr(line, ',');
    if (comma == nullptr) continue;
    censored_ref_row r;
    r.law.assign(line, static_cast<std::size_t>(comma - line));
    const char* p = comma + 1;
    double nums[34];
    bool ok = true;
    for (int k = 0; k < 34; ++k) {
      char* end = nullptr;
      nums[k] = std::strtod(p, &end);
      if (end == p) {
        ok = false;
        break;
      }
      p = (*end == ',') ? end + 1 : end;
    }
    if (!ok) continue;
    r.theta0 = nums[0];
    r.theta1 = nums[1];
    r.lower = nums[2];
    r.upper = nums[3];
    r.entry = nums[4];
    r.exit_ = nums[5];
    for (int k = 0; k < 28; ++k) r.v[k] = nums[6 + k];
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

// the derivatives of orders K to Last
template <int K, int Last, class L, class OutView>
LAPLACE_HD void store_order_k(const L& d, double y, const OutView& out, int i) {
  constexpr int P = L::n_params;
  constexpr int off = ld::detail_atom_mixture::flat_tensors<P, 6>::offset(K);
  if constexpr (L::kind == ld::distrib_kind::continuous) {
    const auto t = d.template logpdf_dk<K>(y);
    for (int c = 0; c < t.size; ++c) out(i, 1 + off + c) = t[c];
  } else {
    const auto t = d.template logpmf_dk<K>(y);
    for (int c = 0; c < t.size; ++c) out(i, 1 + off + c) = t[c];
  }
  if constexpr (K < Last) {
    store_order_k<K + 1, Last>(d, y, out, i);
  }
}

template <class L, class D>
L make_censored_proto() {
  if constexpr (std::is_same_v<L, ld::censored_distrib<D>>) {
    return ld::censored(D{});
  } else if constexpr (std::is_same_v<L, ld::censored_distrib<ld::unit_truncated_distrib<D>>>) {
    return ld::censored(ld::unit_truncated(D{}));
  } else {
    return ld::unit_truncated(D{});
  }
}

using reference_view = Kokkos::View<double**, Kokkos::LayoutRight>;

// The derivatives of orders First to Last (order 0 is the value) of the law L at the n rows of in, into out;
// which says how the law reads a row (censored_reference_case below).
template <class L, class D, int First, int Last>
void censored_reference_orders(int which, int n, const reference_view& in, const reference_view& out) {
  static_assert(0 <= First && First <= Last && 1 <= Last && Last <= 6);
  const L proto = make_censored_proto<L, D>();
  Kokkos::parallel_for(
      "distrib_censored_reference", n, KOKKOS_LAMBDA(const int i) {
        const double theta[2] = {in(i, 0), in(i, 1)};
        const double lower = in(i, 2);
        const double upper = in(i, 3);
        const double entry = in(i, 4);
        const double exit_ = in(i, 5);
        double fields[3] = {0.0, 0.0, 0.0};
        if (which == 0) {
          fields[0] = upper;
        } else if (which == 1) {
          fields[0] = entry;
          fields[1] = exit_;
          fields[2] = upper;
        } else {
          fields[0] = entry;
          fields[1] = exit_;
        }
        const L d = ld::distrib_at_unit(proto, theta, fields);
        (void)out;  // nvcc: no first capture inside an if constexpr
        if constexpr (First == 0) {
          if constexpr (L::kind == ld::distrib_kind::continuous) {
            out(i, 0) = d.logpdf(lower);
          } else {
            out(i, 0) = d.logpmf(lower);
          }
        }
        store_order_k<(First > 1 ? First : 1), Last>(d, lower, out, i);
      });
}

// log P(W) with its derivatives to order 6, the term that a unit's window subtracts: a kernel of its own, one for
// every law over the parent D that has a window
template <class D>
void censored_reference_window(int n, const reference_view& in, const reference_view& win) {
  const auto proto = ld::unit_truncated(D{});
  Kokkos::parallel_for(
      "distrib_censored_reference_window", n, KOKKOS_LAMBDA(const int i) {
        const double theta[2] = {in(i, 0), in(i, 1)};
        const double fields[2] = {in(i, 4), in(i, 5)};
        const auto z = ld::distrib_at_unit(proto, theta, fields).template log_norm_term<6>();
        win(i, 0) = z.lv;
        for (int c = 0; c < z.t.total; ++c) win(i, 1 + c) = z.t.v[c];
      });
}

// the orders First to 6 in one kernel per part, each part ending at the next of Ends
template <class L, class D, int First, int End, int... Ends>
void censored_reference_parts(int which, int n, const reference_view& in, const reference_view& out) {
  censored_reference_orders<L, D, First, End>(which, n, in, out);
  if constexpr (sizeof...(Ends) > 0) {
    censored_reference_parts<L, D, End + 1, Ends...>(which, n, in, out);
  }
}

}  // namespace laplace_censored_test

// The kernel of the orders First to Last of the law L over the parent D, declared (EXT = extern) in the file of
// the test case and instantiated (EXT empty) in a file beside it.
#define LAPLACE_TEST_CENSORED_ORDERS(EXT, L, D, First, Last)                             \
  EXT template void laplace_censored_test::censored_reference_orders<L, D, First, Last>( \
      int, int, const laplace_censored_test::reference_view&, const laplace_censored_test::reference_view&);

// The kernel of log P(W) over the parent D, in the same way.
#define LAPLACE_TEST_CENSORED_WINDOW(EXT, D)                              \
  EXT template void laplace_censored_test::censored_reference_window<D>( \
      int, const laplace_censored_test::reference_view&, const laplace_censored_test::reference_view&);

// The error of an order is divided by the largest reference component of that order or, when larger, by the
// largest component of log P(W): the contribution is a difference of two log-probabilities, and where they
// nearly cancel its error is that of the terms (order 0 also divides by one at least).
// Ends... are the last orders of the parts before the final one, each part a kernel of its own (<L, D, 2, 4>: orders
// 0 to 2, 3 to 4, 5 to 6), so that a law heavy for nvcc is compiled in several files; without them one kernel.
template <class L, class D, int... Ends>
void censored_reference_case(const char* label, const char* law, int which, const double (&bound)[7]) {
  namespace ld = laplace::distrib;
  constexpr int P = D::n_params;
  constexpr int total = ld::detail_atom_mixture::flat_tensors<P, 6>::total;
  constexpr double eps = 2.220446049250313e-16;

  const auto all = laplace_censored_test::read_censored_reference();
  REQUIRE(!all.empty());

  std::vector<laplace_censored_test::censored_ref_row> rows;
  for (const auto& r : all) {
    if (r.law != law) continue;
    if (which == 0) {
      if (std::isinf(r.entry) && r.entry < 0.0 && std::isinf(r.exit_) && r.exit_ > 0.0) rows.push_back(r);
    } else if (which == 1) {
      rows.push_back(r);
    } else {
      if (r.lower == r.upper) rows.push_back(r);
    }
  }
  REQUIRE(!rows.empty());

  const int n = static_cast<int>(rows.size());
  Kokkos::View<double**, Kokkos::LayoutRight> in("in", n, 6);
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    h_in(i, 0) = rows[i].theta0;
    h_in(i, 1) = rows[i].theta1;
    h_in(i, 2) = rows[i].lower;
    h_in(i, 3) = rows[i].upper;
    h_in(i, 4) = rows[i].entry;
    h_in(i, 5) = rows[i].exit_;
  }
  Kokkos::deep_copy(in, h_in);

  Kokkos::View<double**, Kokkos::LayoutRight> out("out", n, 1 + total), win("win", n, 1 + total);
  laplace_censored_test::censored_reference_parts<L, D, 0, Ends..., 6>(which, n, in, out);
  if constexpr (!std::is_same_v<L, ld::censored_distrib<D>>)  // without a window log P(W) = 0
    laplace_censored_test::censored_reference_window<D>(n, in, win);
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  auto h_win = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), win);

  double worst[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  int worst_row[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < n; ++i) {
    const double ref0 = rows[i].v[0];
    const double got0 = h_out(i, 0);
    const double e0 = std::fabs(got0 - ref0) / std::fmax(1.0, std::fmax(std::fabs(ref0), std::fabs(h_win(i, 0)))) / eps;
    if (worst[0] == worst[0] && !(e0 <= worst[0])) {
      worst[0] = e0;
      worst_row[0] = i;
    }

    for (int K = 1; K <= 6; ++K) {
      const int off = ld::detail_atom_mixture::flat_tensors<P, 6>::offset(K);
      const int m = ld::sym_tensor_size(P, K);
      double err = 0.0, scale = 0.0;
      for (int c = 0; c < m; ++c) {
        const double ref = rows[i].v[1 + off + c];
        const double got = h_out(i, 1 + off + c);
        const double diff = std::fabs(got - ref);
        if (err == err && !(diff <= err)) err = diff;
        scale = std::fmax(scale, std::fmax(std::fabs(ref), std::fabs(h_win(i, 1 + off + c))));
      }
      const double e = (err == 0.0 && scale == 0.0) ? 0.0 : err / scale / eps;
      if (worst[K] == worst[K] && !(e <= worst[K])) {
        worst[K] = e;
        worst_row[K] = i;
      }
    }
  }

  for (int K = 0; K <= 6; ++K) {
    const auto& r = rows[worst_row[K]];
    MESSAGE(std::string(label), " [", std::string(law), "] K=", K, ": worst ", worst[K], " eps at row ", worst_row[K],
            " (theta=", r.theta0, ",", r.theta1, " I=[", r.lower, ",", r.upper, "] W=(", r.entry, ",", r.exit_, "])");
    INFO("label = " << std::string(label) << ", law = " << std::string(law) << ", K = " << K);
    CHECK(worst[K] <= bound[K]);
  }
}
