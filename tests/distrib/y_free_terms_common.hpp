// Shared by test_y_free_terms.cpp and its units test_y_free_terms_<o|i>_<law>.cpp: the kernels of
// each law, compiled once.
#pragma once

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <doctest/doctest.h>

namespace ld = laplace::distrib;

namespace y_free_terms_test {

using tpo = ld::truncated_distrib<ld::poisson_distrib>;
using tnb = ld::truncated_distrib<ld::negbin2_distrib>;
using tga = ld::truncated_distrib<ld::gaussian2_distrib>;
using apo = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>;
using inb = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated>;
using mpo = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::inflated>;
using aga = ld::atom_mixture_distrib<ld::gaussian2_distrib, ld::atom_mode::adjusted>;

static_assert(ld::detail_generic::has_y_free_terms<tpo> && ld::detail_generic::has_y_free_terms<apo> &&
              ld::detail_generic::has_y_free_terms<mpo> && ld::detail_generic::has_y_free_terms<tga>);
static_assert(!ld::detail_generic::has_y_free_terms<ld::poisson_distrib> &&
              !ld::detail_generic::has_y_free_terms<ld::gaussian2_distrib>);

constexpr int n_y = 5;

// worst error by order 0..4 of the overloads given the terms against the members without them, over n_y
// points
template <class W>
struct overload_errors {
  W w;
  double y[n_y];
  Kokkos::View<double[5]> e;
  template <int K>
  KOKKOS_FUNCTION void order(const decltype(std::declval<const W&>().template y_free_terms<4>())& f, double yy) const {
    if constexpr (K == 0) {
      const double a = w.log_value(yy), b = w.log_value(yy, f);
      const double d = a == b ? 0.0 : Kokkos::fabs(a - b) / (0x1p-52 * Kokkos::fabs(a));
      e(0) = Kokkos::fmax(e(0), d);
    } else {
      const auto a = w.template log_value_dk<K>(yy);
      const auto b = w.template log_value_dk<K>(yy, f);
      double big = 0.0, d = 0.0;
      for (int i = 0; i < a.size; ++i) big = Kokkos::fmax(big, Kokkos::fabs(a[i]));
      for (int i = 0; i < a.size; ++i)
        if (!(a[i] == b[i])) d = Kokkos::fmax(d, Kokkos::fabs(a[i] - b[i]) / (0x1p-52 * big));
      e(K) = Kokkos::fmax(e(K), d);
    }
  }
  KOKKOS_FUNCTION void operator()(int) const {
    const auto f = w.template y_free_terms<4>();
    for (int i = 0; i < n_y; ++i) {
      order<0>(f, y[i]);
      order<1>(f, y[i]);
      order<2>(f, y[i]);
      order<3>(f, y[i]);
      order<4>(f, y[i]);
    }
  }
};

template <class W>
void check_overloads(const W& w, const double (&y)[n_y], const double (&bound)[5], const char* name) {
  overload_errors<W> k{w, {}, Kokkos::View<double[5]>("e")};
  for (int i = 0; i < n_y; ++i) k.y[i] = y[i];
  Kokkos::parallel_for("y_free_overloads", Kokkos::RangePolicy<>(0, 1), k);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), k.e);
  CAPTURE(name);
  for (int K = 0; K <= 4; ++K) {
    CAPTURE(K);
    CAPTURE(h(K));
    CHECK(h(K) <= bound[K]);
  }
}

// worst error of the expected information by order 0..2, in one form (H = 0: score into e(0..2), H = 1: hessian
// into e(3..5)), against the sum without the terms
template <class W, int H>
struct info_errors {
  W w;
  Kokkos::View<double[6]> e;
  template <int K, ld::info_form F>
  KOKKOS_FUNCTION double one() const {
    const auto a = ld::detail_generic::expected_info_sum<K, F>(w);
    const auto b = ld::expected_info_by_integral<K, F>(w);
    double big = 0.0, d = 0.0;
    if constexpr (K == 0) {
      for (int p = 0; p < a.size; ++p) big = Kokkos::fmax(big, Kokkos::fabs(a[p]));
      for (int p = 0; p < a.size; ++p)
        if (!(a[p] == b[p])) d = Kokkos::fmax(d, Kokkos::fabs(a[p] - b[p]) / (0x1p-52 * big));
    } else {
      for (int p = 0; p < a.n_pairs; ++p)
        for (int i = 0; i < a.pair[p].size; ++i) big = Kokkos::fmax(big, Kokkos::fabs(a.pair[p].v[i]));
      for (int p = 0; p < a.n_pairs; ++p)
        for (int i = 0; i < a.pair[p].size; ++i)
          if (!(a.pair[p].v[i] == b.pair[p].v[i]))
            d = Kokkos::fmax(d, Kokkos::fabs(a.pair[p].v[i] - b.pair[p].v[i]) / (0x1p-52 * big));
    }
    return d;
  }
  KOKKOS_FUNCTION void operator()(int) const {
    if constexpr (H == 0) {
      e(0) = one<0, ld::info_form::score>();
      e(1) = one<1, ld::info_form::score>();
      e(2) = one<2, ld::info_form::score>();
    } else {
      e(3) = one<0, ld::info_form::hessian>();
      e(4) = one<1, ld::info_form::hessian>();
      e(5) = one<2, ld::info_form::hessian>();
    }
  }
};

// one form's kernel; the two forms of a law are compiled in two units
template <class W, int H>
void info_launch(const W& w, const Kokkos::View<double[6]>& e) {
  Kokkos::parallel_for("y_free_info", Kokkos::RangePolicy<>(0, 1), info_errors<W, H>{w, e});
}

template <class W>
void check_info(const W& w, double bound, const char* name) {
  const Kokkos::View<double[6]> e("e");
  info_launch<W, 0>(w, e);
  info_launch<W, 1>(w, e);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), e);
  CAPTURE(name);
  for (int j = 0; j < 6; ++j) {
    CAPTURE(j);
    CAPTURE(h(j));
    CHECK(h(j) <= bound);
  }
}


// compiled once each, in test_y_free_terms_o_<law>.cpp and test_y_free_terms_i_<law>[_h].cpp
extern template void check_overloads<tpo>(const tpo&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<tnb>(const tnb&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<tga>(const tga&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<apo>(const apo&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<inb>(const inb&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<mpo>(const mpo&, const double (&)[n_y], const double (&)[5], const char*);
extern template void check_overloads<aga>(const aga&, const double (&)[n_y], const double (&)[5], const char*);
extern template void info_launch<tpo, 0>(const tpo&, const Kokkos::View<double[6]>&);
extern template void info_launch<tpo, 1>(const tpo&, const Kokkos::View<double[6]>&);
extern template void info_launch<tga, 0>(const tga&, const Kokkos::View<double[6]>&);
extern template void info_launch<tga, 1>(const tga&, const Kokkos::View<double[6]>&);
extern template void info_launch<apo, 0>(const apo&, const Kokkos::View<double[6]>&);
extern template void info_launch<apo, 1>(const apo&, const Kokkos::View<double[6]>&);
extern template void info_launch<mpo, 0>(const mpo&, const Kokkos::View<double[6]>&);
extern template void info_launch<mpo, 1>(const mpo&, const Kokkos::View<double[6]>&);

}  // namespace y_free_terms_test
