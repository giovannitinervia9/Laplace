// Tests for the three branches of the mass a discrete parent keeps off adjusted points in
// atom_mixture_distrib: one minus the sum when the adjusted points hold at most half of the mass,
// fallback from the tail sum to the subtraction when the tail sum does not end within 4096 terms,
// and stopping of log_mass_beyond at its term bound.

#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <type_traits>

namespace atom_kept_mass_test {

namespace ld = laplace::distrib;

template <class D>
void evaluate(const D& d, const Kokkos::View<double*>& out) {
  Kokkos::parallel_for(
      "atom_kept_mass", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        const auto& parent = d.parent;
        using Parent = std::decay_t<decltype(d.parent)>;
        constexpr int P = Parent::n_params;
        const double lp0 = parent.logpmf(0.0);
        const double lp1 = parent.logpmf(1.0);
        const double p0 = laplace::math::exp(lp0);
        const double p1 = laplace::math::exp(lp1);
        const auto f = d.template y_free_terms<2>();
        out(0) = d.log_renorm();
        out(1) = f.lr;
        out(2) = Kokkos::log1p(-(p0 + p1));
        out(3) = laplace::math::log(-Kokkos::expm1(lp0) - p1);
        out(4) = ld::detail_atom_mixture::log_mass_beyond(parent, 1.0, 4096);
        const auto d0 = parent.template logpmf_dk<1>(0.0);
        const auto d1 = parent.template logpmf_dk<1>(1.0);
        const double ra = 1.0 - (p0 + p1);
        const double rb = -Kokkos::expm1(lp0) - p1;
        for (int i = 0; i < P; ++i) {
          out(5 + i) = f.rt.v[f.rt.offset(1) + i];
          double r = 0.0;
          r -= p0 * d0[i] / ra;
          r -= p1 * d1[i] / ra;
          out(5 + P + i) = r;
          double s = 0.0;
          s -= p0 * d0[i] / rb;
          s -= p1 * d1[i] / rb;
          out(5 + 2 * P + i) = s;
        }
      });
}

// Equal on the host. On the device nvcc fuses the products and the sums of two uses of one function in different ways.
inline void check_same(double got, double ref) {
#ifdef KOKKOS_ENABLE_CUDA
  CHECK(std::fabs(got - ref) <= 4.0 * 0x1p-52 * std::fabs(ref));
#else
  CHECK(got == ref);
#endif
}

template <class Parent>
void check_branch_a(const Parent& parent) {
  constexpr int P = Parent::n_params;
  const auto d = ld::zero_one_adjusted(parent, 0.0, 0.0);
  Kokkos::View<double*> out("out", 5 + 3 * P);
  evaluate(d, out);
  const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  CHECK(ho(0) == ho(2));
  CHECK(ho(1) == ho(2));
  for (int i = 0; i < P; ++i) check_same(ho(5 + i), ho(5 + P + i));
}

}  // namespace atom_kept_mass_test

TEST_CASE("atom_mixture: points that hold at most half of the mass keep one minus their sum") {
  namespace ld = laplace::distrib;
  atom_kept_mass_test::check_branch_a(ld::poisson_distrib{5.0});
  atom_kept_mass_test::check_branch_a(ld::negbin2_distrib{5.0, 2.0});
  atom_kept_mass_test::check_branch_a(ld::pig_distrib{5.0, 2.0});
}

TEST_CASE("atom_mixture: a tail too long to sum sends the value and the derivatives to the subtraction") {
  namespace ld = laplace::distrib;
  using Parent = ld::finite_mixture_distrib<ld::negbin2_distrib, 2>;
  constexpr int P = Parent::n_params;
  Parent parent{};
  parent.component[0] = ld::negbin2_distrib{1e-3, 1e3};
  parent.component[1] = ld::negbin2_distrib{100.0, 1e-3};
  parent.mix_alr[0] = 23.0;
  const auto d = ld::zero_one_adjusted(parent, 0.0, 0.0);
  Kokkos::View<double*> out("out", 5 + 3 * P);
  atom_kept_mass_test::evaluate(d, out);
  const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  CHECK(std::isnan(ho(4)));
  CHECK(ho(0) == ho(3));
  CHECK(ho(1) == ho(3));
  for (int i = 0; i < P; ++i) atom_kept_mass_test::check_same(ho(5 + i), ho(5 + 2 * P + i));
}

TEST_CASE("atom_mixture: the sum of the masses beyond a point stops at its bound") {
  namespace ld = laplace::distrib;
  {
    const auto parent = ld::pig_distrib{0.5, 1e-4};
    constexpr int P = decltype(parent)::n_params;
    const auto d = ld::zero_one_adjusted(parent, 0.0, 0.0);
    Kokkos::View<double*> out("out", 5 + 3 * P);
    atom_kept_mass_test::evaluate(d, out);
    const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    CHECK(std::isnan(ho(4)));
  }
  {
    const auto parent = ld::poisson_distrib{1e-6};
    constexpr int P = decltype(parent)::n_params;
    const auto d = ld::zero_one_adjusted(parent, 0.0, 0.0);
    Kokkos::View<double*> out("out", 5 + 3 * P);
    atom_kept_mass_test::evaluate(d, out);
    const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    CHECK(std::isfinite(ho(4)));
    atom_kept_mass_test::check_same(ho(4), ho(0));
  }
}
