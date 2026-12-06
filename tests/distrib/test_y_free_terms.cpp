// y_free_terms(): the part of the log-density of truncated_distrib and atom_mixture_distrib that does not
// depend on y, computed once.
//   * the overloads given the terms (log_value(y, terms), log_value_dk<K>(y, terms), terms of order four)
//     against the members without them, K = 0..4, on an atom, off it, at and outside the window's ends,
//     over discrete and continuous parents, adjusted and inflated atoms;
//   * the generic expected information, which builds the terms once per call for a law that declares
//     them, against the same sum taken with the members without the terms
//     (detail_generic::expected_info_sum), orders 0..2 in both forms.
// Errors in eps of the largest component of the reference. Both comparisons are exact (zero) on gcc and on
// the CUDA build, measured: the members without the terms build them with the same calls and forward to
// the overloads, and the expected information reads the same values at every point.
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

namespace {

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

// worst error of the expected information by order 0..2, in both forms, against the sum without the terms
template <class W>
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
    e(0) = one<0, ld::info_form::score>();
    e(1) = one<1, ld::info_form::score>();
    e(2) = one<2, ld::info_form::score>();
    e(3) = one<0, ld::info_form::hessian>();
    e(4) = one<1, ld::info_form::hessian>();
    e(5) = one<2, ld::info_form::hessian>();
  }
};

template <class W>
void check_info(const W& w, double bound, const char* name) {
  info_errors<W> k{w, Kokkos::View<double[6]>("e")};
  Kokkos::parallel_for("y_free_info", Kokkos::RangePolicy<>(0, 1), k);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), k.e);
  CAPTURE(name);
  for (int j = 0; j < 6; ++j) {
    CAPTURE(j);
    CAPTURE(h(j));
    CHECK(h(j) <= bound);
  }
}

}  // namespace

TEST_CASE("y_free_terms: the overloads given the terms against the members without them") {
  const ld::poisson_distrib po{2.0};
  const ld::negbin2_distrib nb{2.0, 1.0};
  const ld::gaussian2_distrib ga{0.5, 1.5};
  const double yd[n_y] = {0.0, 1.0, 2.0, 3.0, 9.0};
  const double yc[n_y] = {-1.0, 0.0, 0.5, 3.0, 4.0};
  const double b_exact[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  check_overloads(tpo{.parent = po, .lower = 1.0, .upper = ld::distrib_infinity}, yd, b_exact, "truncated poisson");
  check_overloads(tnb{.parent = nb, .lower = 2.0, .upper = 8.0}, yd, b_exact, "truncated negbin2");
  check_overloads(tga{.parent = ga, .lower = 0.0, .upper = 3.0}, yc, b_exact, "truncated gaussian2");
  check_overloads(apo{.parent = po, .atom_alr = {0.3}, .point = {0.0}}, yd, b_exact, "adjusted poisson");
  check_overloads(inb{.parent = nb, .atom_alr = {-0.4}, .point = {0.0}}, yd, b_exact, "inflated negbin2");
  check_overloads(mpo{.parent = po, .atom_alr = {0.3, -1.0}, .point = {0.0, 2.0}}, yd, b_exact,
                  "poisson, adjusted at 0 and inflated at 2");
  check_overloads(aga{.parent = ga, .atom_alr = {0.3}, .point = {0.0}}, yc, b_exact, "adjusted gaussian2");
}

TEST_CASE("y_free_terms: the expected information with the terms once against the sum without them") {
  const ld::poisson_distrib po{2.0};
  const ld::gaussian2_distrib ga{0.5, 1.5};
  check_info(tpo{.parent = po, .lower = 1.0, .upper = ld::distrib_infinity}, 0.0, "truncated poisson");
  check_info(tga{.parent = ga, .lower = 0.0, .upper = 3.0}, 0.0, "truncated gaussian2");
  check_info(apo{.parent = po, .atom_alr = {0.3}, .point = {0.0}}, 0.0, "adjusted poisson");
  check_info(mpo{.parent = po, .atom_alr = {0.3, -1.0}, .point = {0.0, 2.0}}, 0.0,
             "poisson, adjusted at 0 and inflated at 2");
}
