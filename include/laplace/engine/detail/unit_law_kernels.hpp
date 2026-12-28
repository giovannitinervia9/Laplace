// The kernels of unit_law_operations.hpp: for every unit, the distribution function on the two sides of a value, a
// quantile, the mean and the variance, a draw.
//
// The kernels are functors and not lambdas: an extended lambda cannot capture a variable for the first time in an
// if constexpr branch, and every one of these has such branches.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/core/device_stack.hpp>
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_moments.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_quantile_d1.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {
template <class D>
struct transformed_distrib;
}  // namespace laplace::distrib

namespace laplace::engine::detail_unit_law {

using exec = Kokkos::DefaultExecutionSpace;
using mem = exec::memory_space;
using rows_view = Kokkos::View<double**, Kokkos::LayoutRight, mem>;

// ---- what a law can give

template <class D>
struct is_transformed : std::false_type {};
template <class D>
struct is_transformed<distrib::transformed_distrib<D>> : std::true_type {};

template <class D>
constexpr bool wraps_a_transform() {
  if constexpr (std::is_void_v<D>) return false;
  else return is_transformed<D>::value || wraps_a_transform<distrib::detail_generic::wrapped_law_t<D>>();
}

template <class D>
concept draws_with_state = requires(const D d, const typename D::state_type& s, const double* x, double* y) {
  d.rng(s, x, std::uint64_t{0}, std::uint64_t{0}, y);
};
template <class D>
concept draws_with_scratch = requires(const D d, const double* x, double* y) {
  d.rng_scratch_size();
  d.rng(x, std::uint64_t{0}, std::uint64_t{0}, y, y);
};
template <class L>
concept draws_itself = requires(const L law) { law.rng(std::uint64_t{0}, std::uint64_t{0}); };
template <class D>
concept mean_of_theta = requires(const D d, const double* p, double* o) { d.mean(p, p, o); };
template <class D>
concept mean_of_location = requires(const D d, const double* p, double* o) { d.mean(p, o); };
template <class D>
concept covariance_of_theta = requires(const D d, const double* p, double* o) { d.covariance(p, o, o); };
template <class D>
concept covariance_of_both = requires(const D d, const double* p, double* o) { d.covariance(p, p, o, o); };
template <class D>
concept covariance_d1_of_theta = requires(const D d, const double* p, double* o) { d.covariance_d1(p, 0, o, o); };
template <class D>
concept moments_d1_of_both = requires(const D d, const double* p, double* o) { d.mean_and_variance_d1(p, p, o, o); };

template <class D>
inline constexpr bool vector_draws = draws_with_state<D> || draws_with_scratch<D>;
template <class D>
inline constexpr bool vector_moments =
    (mean_of_theta<D> || mean_of_location<D>) && (covariance_of_theta<D> || covariance_of_both<D>);
template <class D>
inline constexpr bool vector_moments_d1 =
    vector_moments<D> && (covariance_d1_of_theta<D> || moments_d1_of_both<D> || distrib::mv_unit_counts_trials<D>);

template <class D>
constexpr bool admits_window() {
  if constexpr (distrib::multivariate_distrib<D>) return false;
  else return !distrib::detail_truncated::is_truncated<D>::value && !distrib::detail_generic::wraps_an_angle<D>();
}
template <class D>
constexpr bool admits_moments() {
  if constexpr (distrib::multivariate_distrib<D>) return vector_moments<D>;
  else return !wraps_a_transform<D>() && !distrib::detail_generic::wraps_an_angle<D>();
}
template <class D>
constexpr bool admits_moment_derivatives() {
  if constexpr (distrib::multivariate_distrib<D>) return vector_moments_d1<D>;
  else return admits_moments<D>();
}

// ---- the law of a unit

// A truncated law that holds log Z, the logarithm of the probability of its window: truncated_distrib computes it at
// every evaluation, and a quadrature makes about a thousand of them. It also gives the sum of a discrete law the points
// of mass of the parent, which truncated_distrib does not name.
template <class D>
struct truncated_with_norm : distrib::truncated_distrib<D> {
  double log_window;
  static constexpr int n_atom_points = distrib::detail_generic::discrete_atom_points<D>();
  LAPLACE_HD double normalized(double lv, double y) const {
    return this->inside(y) ? lv - log_window : -distrib::distrib_infinity;
  }
  LAPLACE_HD double logpdf(double y) const { return normalized(distrib::detail_generic::log_density(this->parent, y), y); }
  LAPLACE_HD double logpmf(double y) const { return logpdf(y); }
  // The score of the parent; it differs from that of the window by a constant, which the centred integrals of
  // distrib_mean_and_variance_d1() remove.
  LAPLACE_HD distrib::sym_tensor<D::n_params, 1> logpdf_d1(double y) const {
    return distrib::detail_generic::log_density_dk<1>(this->parent, y);
  }
  LAPLACE_HD distrib::sym_tensor<D::n_params, 1> logpmf_d1(double y) const { return logpdf_d1(y); }
  LAPLACE_HD double atom_point(int i) const { return distrib::distrib_atom_point(this->parent, i); }
  LAPLACE_HD double atom_log_mass(int i) const {
    return normalized(distrib::distrib_atom_log_mass(this->parent, i), atom_point(i));
  }
};

template <class L>
LAPLACE_HD distrib::distrib_mean_variance unit_moments(const L& law) {
  return distrib::distrib_mean_and_variance(law);
}
template <class D>
LAPLACE_HD distrib::distrib_mean_variance unit_moments(const distrib::truncated_distrib<D>& law) {
  return distrib::distrib_mean_and_variance(truncated_with_norm<D>{law, law.log_norm()});
}
template <class L>
LAPLACE_HD distrib::distrib_mean_variance_d1<L::n_params> unit_moments_d1(const L& law) {
  return distrib::distrib_mean_and_variance_d1(law);
}
template <class D>
LAPLACE_HD distrib::distrib_mean_variance_d1<D::n_params> unit_moments_d1(const distrib::truncated_distrib<D>& law) {
  return distrib::distrib_mean_and_variance_d1(truncated_with_norm<D>{law, law.log_norm()});
}

// the largest value whose distribution function does not count y
template <class L>
LAPLACE_HD double value_before(const L& law, double y) {
  if constexpr (L::kind == distrib::distrib_kind::discrete) {
    return (void)law, Kokkos::ceil(y) - 1.0;
  } else {
    // at the double just below an atom F has not counted it, and nothing is subtracted
    for (int i = 0; i < distrib::distrib_n_atoms<L>(); ++i)
      if (distrib::distrib_atom_point(law, i) == y) return Kokkos::nextafter(y, -distrib::distrib_infinity);
    return y;
  }
}

// The rows of a law of one number, in the memory of the kernels.
template <class D>
struct unit_law_view {
  D instance;
  rows_view theta, data, window;  // n x P, n x Q, n x 2; window has no rows without windows

  // Calls f with the law of unit i, or returns false when the unit has none: a NaN among its numbers, or a window that
  // holds no probability.
  template <class F>
  LAPLACE_HD bool visit(int i, const F& f) const {
    for (std::size_t j = 0; j < theta.extent(1); ++j)
      if (theta(i, j) != theta(i, j)) return false;
    for (std::size_t j = 0; j < data.extent(1); ++j)
      if (data(i, j) != data(i, j)) return false;
    const D law = distrib::distrib_at_unit(instance, theta.data() + i * theta.extent(1),
                                           data.extent(1) > 0 ? data.data() + i * data.extent(1) : nullptr);
    if constexpr (admits_window<D>()) {
      if (window.extent(0) > 0 &&
          (window(i, 0) > -distrib::distrib_infinity || window(i, 1) < distrib::distrib_infinity)) {
        const distrib::truncated_distrib<D> t{
            .parent = law, .lower = window(i, 0), .upper = window(i, 1), .lower_open = true};
        if (!(t.log_norm() > -distrib::distrib_infinity)) return false;
        f(t);
        return true;
      }
    }
    f(law);
    return true;
  }
};

// ---- the kernels of a law of one number

template <class D>
struct log_probability_kernel {
  unit_law_view<D> units;
  rows_view y, out;  // n x 1, n x 4
  LAPLACE_HD void operator()(int i) const {
    const double v = y(i, 0);
    const bool ok = v == v && units.visit(i, [&](const auto& law) {
      using distrib::detail_truncated::tail_value;
      const double before = value_before(law, v);
      out(i, 1) = tail_value(law, v, false);
      out(i, 3) = tail_value(law, v, true);
      out(i, 0) = before == v ? out(i, 1) : tail_value(law, before, false);
      out(i, 2) = before == v ? out(i, 3) : tail_value(law, before, true);
    });
    if (!ok)
      for (int j = 0; j < 4; ++j) out(i, j) = math::detail::quiet_nan();
  }
};

template <class D>
struct quantile_kernel {
  unit_law_view<D> units;
  rows_view p, out;  // n x 1, n x 1
  LAPLACE_HD void operator()(int i) const {
    const double v = p(i, 0);
    const bool ok = v >= 0.0 && v <= 1.0 &&
                    units.visit(i, [&](const auto& law) { out(i, 0) = distrib::distrib_quantile(law, v); });
    if (!ok) out(i, 0) = math::detail::quiet_nan();
  }
};

template <class D>
struct moment_kernel {
  unit_law_view<D> units;
  rows_view out;  // n x 2
  LAPLACE_HD void operator()(int i) const {
    const bool ok = units.visit(i, [&](const auto& law) {
      const distrib::distrib_mean_variance m = unit_moments(law);
      out(i, 0) = m.mean;
      out(i, 1) = m.variance;
    });
    if (!ok) out(i, 0) = out(i, 1) = math::detail::quiet_nan();
  }
};

template <class D>
struct moment_d1_kernel {
  unit_law_view<D> units;
  rows_view out;  // n x 2P
  LAPLACE_HD void operator()(int i) const {
    constexpr int P = D::n_params;
    const bool ok = units.visit(i, [&](const auto& law) {
      const distrib::distrib_mean_variance_d1<P> dm = unit_moments_d1(law);
      for (int j = 0; j < P; ++j) {
        out(i, j) = dm.mean[j];
        out(i, P + j) = dm.variance[j];
      }
    });
    if (!ok) {
      for (int j = 0; j < 2 * P; ++j) out(i, j) = math::detail::quiet_nan();
    }
  }
};

template <class D>
struct quantile_d1_kernel {
  unit_law_view<D> units;
  rows_view p, out;  // n x 1, n x P
  LAPLACE_HD void operator()(int i) const {
    constexpr int P = D::n_params;
    const double v = p(i, 0);
    const bool ok = v >= 0.0 && v <= 1.0 && units.visit(i, [&](const auto& law) {
      const double q = distrib::distrib_quantile(law, v);
      const distrib::sym_tensor<P, 1> dq = distrib::distrib_quantile_d1(law, q);
      for (int j = 0; j < P; ++j) out(i, j) = dq[j];
    });
    if (!ok) {
      for (int j = 0; j < P; ++j) out(i, j) = math::detail::quiet_nan();
    }
  }
};

template <class D>
struct probability_d1_kernel {
  unit_law_view<D> units;
  rows_view y, out;  // n x 1, n x P
  LAPLACE_HD void operator()(int i) const {
    constexpr int P = D::n_params;
    const double v = y(i, 0);
    const bool ok = v == v && units.visit(i, [&](const auto& law) {
      const distrib::sym_tensor<P, 1> df = distrib::distrib_cdf_d1(law, v);
      for (int j = 0; j < P; ++j) out(i, j) = df[j];
    });
    if (!ok) {
      for (int j = 0; j < P; ++j) out(i, j) = math::detail::quiet_nan();
    }
  }
};

template <class D>
struct draw_kernel {
  unit_law_view<D> units;
  std::uint64_t seed, first;
  rows_view out;  // n x 1
  LAPLACE_HD void operator()(int i) const {
    const std::uint64_t index = first + static_cast<std::uint64_t>(i);
    const bool ok = units.visit(i, [&](const auto& law) {
      if constexpr (draws_itself<std::remove_cvref_t<decltype(law)>>) out(i, 0) = law.rng(seed, index);
      else out(i, 0) = distrib::rng_by_inversion(law, seed, index);
    });
    if (!ok) out(i, 0) = math::detail::quiet_nan();
  }
};

// ---- the kernels of a vector law

template <class D>
LAPLACE_HD int vector_state_doubles(const D& law) {
  return law.state_size() + law.scratch_size();
}

// whether the number of trials comes with each unit, in its data: the law of the model reads it from the counts
template <class D>
LAPLACE_HD bool trials_per_unit(const D& law) {
  if constexpr (distrib::mv_unit_counts_trials<D>) return law.size == 0.0;
  else return (void)law, false;
}

// The indexed coordinates of a vector law are the last of its parameters, as mv_unit_kernel lays them out.
template <class D>
struct vector_draw_kernel {
  D law;
  rows_view theta, data;  // data: n x 1 when the trials come with the units, no rows otherwise
  std::uint64_t seed, first;
  rows_view out;  // n x d
  using team = Kokkos::TeamPolicy<exec>::member_type;

  LAPLACE_HD static int scratch_doubles(const D& law) {
    if constexpr (draws_with_scratch<D>) return law.rng_scratch_size();
    else return vector_state_doubles(law);
  }
  LAPLACE_HD void operator()(const team& t) const {
    const int i = t.league_rank(), P = static_cast<int>(theta.extent(1)), d = static_cast<int>(out.extent(1));
    const double* const par = theta.data() + static_cast<std::size_t>(i) * P;
    double* const y = out.data() + static_cast<std::size_t>(i) * d;
    for (int j = 0; j < P; ++j)
      if (par[j] != par[j]) {
        for (int k = 0; k < d; ++k) y[k] = math::detail::quiet_nan();
        return;
      }
    const bool own_trials = trials_per_unit(law);
    if (own_trials && data(i, 0) != data(i, 0)) {
      for (int k = 0; k < d; ++k) y[k] = math::detail::quiet_nan();
      return;
    }
    double* const w =
        static_cast<double*>(t.thread_scratch(1).get_shmem_aligned(sizeof(double) * (scratch_doubles(law) + 1), 8));
    const std::uint64_t index = first + static_cast<std::uint64_t>(i);
    if constexpr (draws_with_scratch<D>) {
      law.rng(par, seed, index, y, w);
    } else {
      const auto state = law.theta_state(par + (P - law.theta_size()), w);
      if constexpr (distrib::mv_unit_counts_trials<D>) {
        if (own_trials) {
          law.rng(state, par, seed, index, data(i, 0), y);
          return;
        }
      }
      law.rng(state, par, seed, index, y);
    }
  }
};

template <class D>
struct vector_moment_kernel {
  D law;
  rows_view theta, data, out;  // n x P, n x 1 or no rows, n x 2d
  using team = Kokkos::TeamPolicy<exec>::member_type;

  LAPLACE_HD static int covariance_doubles(const D& law) { return law.dim() * (law.dim() + 1) / 2; }
  LAPLACE_HD static int scratch_doubles(const D& law) {
    return covariance_doubles(law) + law.dim() + vector_state_doubles(law);
  }
  LAPLACE_HD void operator()(const team& t) const {
    const int i = t.league_rank(), P = static_cast<int>(theta.extent(1)), d = law.dim();
    const double* const par = theta.data() + static_cast<std::size_t>(i) * P;
    const double* const indexed = par + (P - law.theta_size());
    double* const m = out.data() + static_cast<std::size_t>(i) * 2 * d;
    for (int j = 0; j < P; ++j)
      if (par[j] != par[j]) {
        for (int k = 0; k < 2 * d; ++k) m[k] = math::detail::quiet_nan();
        return;
      }
    double* const c =
        static_cast<double*>(t.thread_scratch(1).get_shmem_aligned(sizeof(double) * (scratch_doubles(law) + 1), 8));
    double* const w = c + covariance_doubles(law);
    D one = law;
    double trials = 1.0;
    if constexpr (distrib::mv_unit_counts_trials<D>) {
      if (trials_per_unit(law)) one.size = 1.0, trials = data(i, 0);  // the moments are proportional to the trials
    }
    if constexpr (mean_of_theta<D>) one.mean(indexed, par, m);
    else one.mean(par, m);
    if constexpr (covariance_of_both<D>) one.covariance(indexed, par, c, w);
    else one.covariance(indexed, c, w);
    for (int k = 0; k < d; ++k) {
      m[d + k] = c[k * (k + 1) / 2 + k];
      // the laws write NaN for a covariance that is infinite; without a mean there is none
      if (m[d + k] != m[d + k] && m[k] == m[k]) m[d + k] = distrib::distrib_infinity;
    }
    if (trials != 1.0)
      for (int k = 0; k < 2 * d; ++k) m[k] *= trials;
  }
};

template <class D>
struct vector_moment_d1_kernel {
  D law;
  rows_view theta, data, out;  // n x P, n x 1 or no rows, n x (2 d P)
  using team = Kokkos::TeamPolicy<exec>::member_type;

  LAPLACE_HD static int covariance_doubles(const D& law) { return law.dim() * (law.dim() + 1) / 2; }
  LAPLACE_HD static int scratch_doubles(const D& law) {
    int n = covariance_doubles(law) + law.dim() + vector_state_doubles(law);
    if constexpr (distrib::mv_unit_counts_trials<D>) {
      D one = law;
      one.size = 1.0;
      const distrib::mv_unit_kernel<D> unit{one};
      n += 2 * law.dim() + unit.param_size() + unit.scratch_size(1, 0);
    }
    return n;
  }
  LAPLACE_HD void operator()(const team& t) const {
    const int i = t.league_rank(), P = static_cast<int>(theta.extent(1)), d = law.dim();
    const int nt = law.theta_size(), dx = P - nt;
    const double* const par = theta.data() + static_cast<std::size_t>(i) * P;
    const double* const indexed = par + dx;
    double* const row = out.data() + static_cast<std::size_t>(i) * 2 * d * P;
    const double nan = math::detail::quiet_nan();
    for (int j = 0; j < P; ++j)
      if (par[j] != par[j]) {
        for (int k = 0; k < 2 * d * P; ++k) row[k] = nan;
        return;
      }
    if constexpr (distrib::mv_unit_counts_trials<D>) {
      if (trials_per_unit(law) && data(i, 0) != data(i, 0)) {
        for (int k = 0; k < 2 * d * P; ++k) row[k] = nan;
        return;
      }
    }
    double* const c =
        static_cast<double*>(t.thread_scratch(1).get_shmem_aligned(sizeof(double) * (scratch_doubles(law) + 1), 8));
    double* const m_buf = c + covariance_doubles(law);
    double* const w = m_buf + d;
    if constexpr (covariance_d1_of_theta<D>) {
      for (int k = 0; k < 2 * d * P; ++k) row[k] = 0.0;
      for (int k = 0; k < d; ++k) row[k * P + k] = 1.0;
      if constexpr (mean_of_theta<D>) {
        law.mean(indexed, par, m_buf);
        for (int k = 0; k < d; ++k)
          if (m_buf[k] != m_buf[k])
            for (int j = 0; j < P; ++j) row[k * P + j] = nan;
      }
      for (int tt = 0; tt < nt; ++tt) {
        law.covariance_d1(indexed, tt, c, w);
        for (int k = 0; k < d; ++k) row[(d + k) * P + (dx + tt)] = c[k * (k + 1) / 2 + k];
      }
    } else if constexpr (moments_d1_of_both<D>) {
      law.mean_and_variance_d1(indexed, par, row, row + d * P);
    } else if constexpr (distrib::mv_unit_counts_trials<D>) {
      const double n = trials_per_unit(law) ? data(i, 0) : law.size;
      D one = law;
      one.size = 1.0;
      double* const p = w;
      double* const y = p + d;
      double* const g = y + d;
      double* const uw = g + P;
      if constexpr (mean_of_theta<D>) one.mean(indexed, par, p);
      else one.mean(par, p);
      const distrib::mv_unit_kernel<D> unit{one};
      for (int k = 0; k < d; ++k) y[k] = 0.0;
      for (int k = 0; k < d; ++k) {
        const double pk = p[k];
        if (pk == 0.0) {
          for (int j = 0; j < P; ++j) row[k * P + j] = row[(d + k) * P + j] = 0.0;
          continue;
        }
        y[k] = 1.0;
        const auto u = unit.prepare(y, par, 1, 0, uw);
        unit.d1(u, g);
        y[k] = 0.0;
        const double fm = n * pk, fv = n * (1.0 - 2.0 * pk) * pk;
        for (int j = 0; j < P; ++j) {
          row[k * P + j] = fm * g[j];
          row[(d + k) * P + j] = fv * g[j];
        }
      }
    }
  }
};

// ---- the host side

using host_rows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using const_host_rows =
    Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// `columns` numbers of each of n rows; no rows when v is empty
inline rows_view copy_rows(const char* name, const std::vector<double>& v, int columns) {
  const std::size_t n = v.empty() ? 0 : v.size() / static_cast<std::size_t>(columns);
  rows_view r(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)), n, columns);
  if (n > 0) Kokkos::deep_copy(r, const_host_rows(v.data(), n, columns));
  return r;
}

inline std::vector<double> to_host(const rows_view& r) {
  std::vector<double> v(r.extent(0) * r.extent(1));
  if (!v.empty()) Kokkos::deep_copy(host_rows(v.data(), r.extent(0), r.extent(1)), r);
  return v;
}

template <class Kernel>
std::vector<double> run_units(const char* name, int n, const Kernel& k) {
  detail_device_stack::clear_device_launch_error();
  // the work of a unit is a root or a sum, whose length changes with the unit
  Kokkos::parallel_for(name, Kokkos::RangePolicy<exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, n), k);
  Kokkos::fence(name);
  detail_device_stack::check_device_launch(name);
  return to_host(k.out);
}

template <class Kernel>
std::vector<double> run_vector_units(const char* name, int n, const Kernel& k) {
  detail_device_stack::clear_device_launch_error();
  const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(Kernel::scratch_doubles(k.law) + 2);
  Kokkos::parallel_for(name, Kokkos::TeamPolicy<exec>(n, 1).set_scratch_size(1, Kokkos::PerThread(bytes)), k);
  Kokkos::fence(name);
  detail_device_stack::check_device_launch(name);
  return to_host(k.out);
}

}  // namespace laplace::engine::detail_unit_law
