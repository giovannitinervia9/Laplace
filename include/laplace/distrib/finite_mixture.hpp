// A finite mixture of K laws of one family (laplace::distrib; plan, piano_laplace.md 7.13,
// piece 8a): a discrete latent state by unit, eliminated by its exact sum.
//
//   f(y) = sum_{k=0}^{K-1} pi_k f_D(y; theta_k)
//
// The weights are a point of the open simplex and are carried as the free coordinates of the
// additive log-ratio map (bijector/alr.hpp), the last component the reference,
//
//   mix_alr[k] = log(pi_k / pi_{K-1}),   k = 0, ..., K - 2,
//
// each on the whole line. The parameters are the components' own, component 0 first and each in
// its law's order, then the K - 1 coordinates: n_params = K Q + K - 1 with Q = D::n_params.
//
// With u_{K-1} = 0, a_k = u_k + l_k(theta_k) and H(u) = log sum_k e^{u_k},
//
//   log f = log sum_k e^{a_k} - H(u),
//
// and both terms are log-sum-exps whose terms' derivatives are known: a_k depends on the block
// theta_k through l_k = log f_D (or log F_D, log(1 - F_D) for the cumulative functions) and on
// u_k linearly. Every derivative comes from math::log_sum_exp_entry(), one component at a time.
// The tensor is dense: the posterior weights couple the components' blocks.
//
// There is no expected information of the mixture in closed form; the generic routes
// (distrib_expected_info) compute it. There is no start: the components' parameters are the
// user's (a start that puts every component at one point is a saddle of the likelihood).
#pragma once

#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/log_sum_exp_tensor.hpp>

#include <array>

namespace laplace::distrib {

namespace detail_finite_mixture {

inline constexpr const char* alr_names[5] = {"mix_alr1", "mix_alr2", "mix_alr3", "mix_alr4", "mix_alr5"};

template <class D, int K>
constexpr std::array<distrib_param_info, K * D::n_params + K - 1> params_of() {
  constexpr int Q = D::n_params;
  std::array<distrib_param_info, K * Q + K - 1> p{};
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < Q; ++j) p[k * Q + j] = D::params[j];
  for (int k = 0; k + 1 < K; ++k)
    p[K * Q + k] = {alr_names[k], -distrib_infinity, distrib_infinity, false, infinitely_smooth, false, infinitely_smooth};
  return p;
}

// the observation's regularity, declared for a continuous family only (a discrete one declares none)
template <class D, distrib_kind kind>
struct observation_regularity {};
template <class D>
struct observation_regularity<D, distrib_kind::continuous> {
  static constexpr int y_regularity = D::y_regularity;
};

template <class D>
concept has_log_cdf = requires(const D d) { d.log_cdf(0.0); };

template <class D>
concept has_log_cdf_derivatives = has_log_cdf<D> && requires(const D d) { d.log_cdf_d1(0.0); };

// which log quantity of a component the terms read
enum class target : int { density = 0, cdf = 1, ccdf = 2 };

// position of the sorted multi-index idx[0..m-1] in a packed tensor of order m in Q variables
LAPLACE_HD int packed_position(int Q, const int* idx, int m) {
  int pos = 0, prev = 0;
  for (int j = 0; j < m; ++j) {
    for (int v = prev; v < idx[j]; ++v) pos += binomial_coef(Q - v + m - j - 2, m - j - 1);
    prev = idx[j];
  }
  return pos;
}

// the derivatives of orders 1..N of one component's log quantity, packed one order after the other
template <int Q, int N>
struct component_tensors {
  LAPLACE_HD static constexpr int offset(int m) {
    int o = 0;
    for (int j = 1; j < m; ++j) o += sym_tensor_size(Q, j);
    return o;
  }
  double v[offset(N + 1) > 0 ? offset(N + 1) : 1] = {};
};

template <int T, target G, class D>
LAPLACE_HD sym_tensor<D::n_params, T> component_dk(const D& d, double y) {
  if constexpr (G == target::density) {
    if constexpr (D::kind == distrib_kind::continuous) {
      if constexpr (T == 1) return d.logpdf_d1(y);
      else if constexpr (T == 2) return d.logpdf_d2(y);
      else if constexpr (T == 3) return d.logpdf_d3(y);
      else if constexpr (T == 4) return d.logpdf_d4(y);
      else if constexpr (T == 5) return d.logpdf_d5(y);
      else return d.logpdf_d6(y);
    } else {
      if constexpr (T == 1) return d.logpmf_d1(y);
      else if constexpr (T == 2) return d.logpmf_d2(y);
      else if constexpr (T == 3) return d.logpmf_d3(y);
      else if constexpr (T == 4) return d.logpmf_d4(y);
      else if constexpr (T == 5) return d.logpmf_d5(y);
      else return d.logpmf_d6(y);
    }
  } else if constexpr (G == target::cdf) {
    if constexpr (T == 1) return d.log_cdf_d1(y);
    else if constexpr (T == 2) return d.log_cdf_d2(y);
    else if constexpr (T == 3) return d.log_cdf_d3(y);
    else if constexpr (T == 4) return d.log_cdf_d4(y);
    else if constexpr (T == 5) return d.log_cdf_d5(y);
    else return d.log_cdf_d6(y);
  } else {
    if constexpr (T == 1) return d.log_ccdf_d1(y);
    else if constexpr (T == 2) return d.log_ccdf_d2(y);
    else if constexpr (T == 3) return d.log_ccdf_d3(y);
    else if constexpr (T == 4) return d.log_ccdf_d4(y);
    else if constexpr (T == 5) return d.log_ccdf_d5(y);
    else return d.log_ccdf_d6(y);
  }
}

template <int T, int N, target G, class D>
LAPLACE_HD void fill_component(const D& d, double y, component_tensors<D::n_params, N>& c) {
  if constexpr (T <= N) {
    const auto t = component_dk<T, G>(d, y);
    constexpr int o = component_tensors<D::n_params, N>::offset(T);
    for (int i = 0; i < sym_tensor_size(D::n_params, T); ++i) c.v[o + i] = t[i];
    fill_component<T + 1, N, G>(d, y, c);
  }
}

template <class D, int N>
struct mixture_terms {  // a_k = u_k + l_k(theta_k): the accessor of log_sum_exp_entry
  static constexpr int Q = D::n_params;
  const component_tensors<Q, N>* c;
  int n_components;
  bool with_l;  // false: the terms of H, a_k = u_k
  LAPLACE_HD double operator()(int k, const int* idx, int m) const {
    const int first = k * Q;
    if (with_l && idx[0] >= first && idx[m - 1] < first + Q) {
      int local[math::log_sum_exp_max_order];
      for (int j = 0; j < m; ++j) local[j] = idx[j] - first;
      return c[k].v[component_tensors<Q, N>::offset(m) + packed_position(Q, local, m)];
    }
    return (m == 1 && k + 1 < n_components && idx[0] == n_components * Q + k) ? 1.0 : 0.0;
  }
};

}  // namespace detail_finite_mixture

/**
 * \ingroup distrib_finite_mixture
 * \brief A finite mixture of \f$K\f$ laws of the family \f$D\f$, its weights on the additive log-ratio chart.
 *
 * \f$f(y) = \sum_k \pi_k f_D(y; \theta_k)\f$ with \f$\pi_k \propto e^{u_k}\f$, \f$u_{K-1} = 0\f$. Parameters: the
 * components' (component 0 first), then the \f$K - 1\f$ coordinates `mix_alr`.
 * \tparam D Component family.
 * \tparam K Number of components, 2 to 6.
 */
template <class D, int K>
struct finite_mixture_distrib : detail_finite_mixture::observation_regularity<D, D::kind> {
  static_assert(K >= 2 && K <= 6, "finite_mixture_distrib takes two to six components");
  /// Number of components.
  static constexpr int n_components = K;
  /// The components, each a law of the family.
  D component[K];
  /// The free coordinates \f$u_k = \log(\pi_k / \pi_{K-1})\f$, \f$k < K - 1\f$.
  double mix_alr[K - 1];

  /// Distribution kind, the family's.
  static constexpr distrib_kind kind = D::kind;
  /// \f$KQ + K - 1\f$.
  static constexpr int n_params = K * D::n_params + K - 1;
  /// Number of per-unit data fields, the family's, shared by the components.
  static constexpr int n_data = distrib_n_data<D>();
  /// Whether the unit's data fields hold points of the response's scale, as the parent's (distrib_has_response_bounds()).
  static constexpr bool has_response_bounds = distrib_has_response_bounds<D>();
  /// Whether the component family is censored (distrib_is_censored()).
  static constexpr bool is_censored = distrib_is_censored<D>();
  /// Descriptors of the data fields, the family's.
  static constexpr const distrib_data_info* data_fields = distrib_data_fields<D>();

 private:
  static constexpr std::array<distrib_param_info, n_params> params_ = detail_finite_mixture::params_of<D, K>();
  static constexpr int Q = D::n_params;
  using target = detail_finite_mixture::target;

 public:
  /// Descriptors of the parameters: the components' in order, then the coordinates.
  static constexpr const distrib_param_info* params = params_.data();

  LAPLACE_HD finite_mixture_distrib at_unit(const double* theta, const double* fields) const {
    finite_mixture_distrib m = *this;
    for (int k = 0; k < K; ++k) m.component[k] = distrib_at_unit(component[k], theta + k * Q, fields);
    for (int k = 0; k + 1 < K; ++k) m.mix_alr[k] = theta[K * Q + k];
    return m;
  }
  std::array<double, n_params> param_values() const {
    std::array<double, n_params> p;
    for (int k = 0; k < K; ++k) {
      const auto q = distrib_param_values(component[k]);
      for (int j = 0; j < Q; ++j) p[k * Q + j] = q[j];
    }
    for (int k = 0; k + 1 < K; ++k) p[K * Q + k] = mix_alr[k];
    return p;
  }

  /// The log weights \f$\log\pi_k\f$.
  LAPLACE_HD void log_weights(double* lpi) const {
    double u[K], p[K];
    int c;
    for (int k = 0; k < K; ++k) u[k] = k + 1 < K ? mix_alr[k] : 0.0;
    const double h = math::log_sum_exp_value(K, u, c, p);
    for (int k = 0; k < K; ++k) lpi[k] = u[k] - h;
  }

 private:
  template <target G>
  LAPLACE_HD double component_log(int k, double y) const {
    if constexpr (G == target::density) {
      if constexpr (D::kind == distrib_kind::continuous) return component[k].logpdf(y);
      else return component[k].logpmf(y);
    } else if constexpr (G == target::cdf) {
      return component[k].log_cdf(y);
    } else {
      return component[k].log_ccdf(y);
    }
  }

  template <target G>
  LAPLACE_HD double log_value(double y) const {
    double a[K], u[K], p[K];
    int c;
    for (int k = 0; k < K; ++k) {
      u[k] = k + 1 < K ? mix_alr[k] : 0.0;
      a[k] = u[k] + component_log<G>(k, y);
    }
    const double g = math::log_sum_exp_value(K, a, c, p);
    return g - math::log_sum_exp_value(K, u, c, p);
  }

  // the derivatives of order N of log f (or log F, log(1 - F)): log_sum_exp of a_k = u_k + l_k minus that of u_k
  template <int N, target G>
  LAPLACE_HD sym_tensor<n_params, N> log_value_dk(double y) const {
    using ct = detail_finite_mixture::component_tensors<Q, N>;
    ct c[K];
    double a[K], u[K], pa[K], pu[K];
    for (int k = 0; k < K; ++k) {
      u[k] = k + 1 < K ? mix_alr[k] : 0.0;
      a[k] = u[k] + component_log<G>(k, y);
    }
    int ca, cu;
    math::log_sum_exp_value(K, a, ca, pa);
    math::log_sum_exp_value(K, u, cu, pu);
    for (int k = 0; k < K; ++k)
      if (pa[k] > 0.0 || k == ca) detail_finite_mixture::fill_component<1, N, G>(component[k], y, c[k]);
    const detail_finite_mixture::mixture_terms<D, N> ta{c, K, true}, tu{c, K, false};
    sym_tensor<n_params, N> t;
    int idx[N];
    for (int j = 0; j < N; ++j) idx[j] = 0;
    for (int pos = 0; pos < sym_tensor<n_params, N>::size; ++pos) {
      t[pos] = math::log_sum_exp_entry(K, pa, ca, idx, N, ta) - math::log_sum_exp_entry(K, pu, cu, idx, N, tu);
      int j = N - 1;  // next sorted multi-index, lexicographic (the packed order)
      while (j >= 0 && idx[j] == n_params - 1) --j;
      if (j < 0) break;
      const int v = idx[j] + 1;
      for (int q = j; q < N; ++q) idx[q] = v;
    }
    return t;
  }

 public:
  /// \f$\log f(y)\f$.
  LAPLACE_HD double logpdf(double y) const requires(D::kind == distrib_kind::continuous) { return log_value<target::density>(y); }
  /// \f$\log P(Y = y)\f$.
  LAPLACE_HD double logpmf(double y) const requires(D::kind == distrib_kind::discrete) { return log_value<target::density>(y); }
  /// The derivatives of order \f$N\f$ of \f$\log f\f$ in the parameters.
  template <int N>
  LAPLACE_HD sym_tensor<n_params, N> logpdf_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    return log_value_dk<N, target::density>(y);
  }
  /// The derivatives of order \f$N\f$ of \f$\log P(Y = y)\f$ in the parameters.
  template <int N>
  LAPLACE_HD sym_tensor<n_params, N> logpmf_dk(double y) const requires(D::kind == distrib_kind::discrete) {
    return log_value_dk<N, target::density>(y);
  }
  LAPLACE_HD sym_tensor<n_params, 1> logpdf_d1(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<1>(y); }
  LAPLACE_HD sym_tensor<n_params, 2> logpdf_d2(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<2>(y); }
  LAPLACE_HD sym_tensor<n_params, 3> logpdf_d3(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<3>(y); }
  LAPLACE_HD sym_tensor<n_params, 4> logpdf_d4(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<4>(y); }
  LAPLACE_HD sym_tensor<n_params, 5> logpdf_d5(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<5>(y); }
  LAPLACE_HD sym_tensor<n_params, 6> logpdf_d6(double y) const requires(D::kind == distrib_kind::continuous) { return logpdf_dk<6>(y); }
  LAPLACE_HD sym_tensor<n_params, 1> logpmf_d1(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<1>(y); }
  LAPLACE_HD sym_tensor<n_params, 2> logpmf_d2(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<2>(y); }
  LAPLACE_HD sym_tensor<n_params, 3> logpmf_d3(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<3>(y); }
  LAPLACE_HD sym_tensor<n_params, 4> logpmf_d4(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<4>(y); }
  LAPLACE_HD sym_tensor<n_params, 5> logpmf_d5(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<5>(y); }
  LAPLACE_HD sym_tensor<n_params, 6> logpmf_d6(double y) const requires(D::kind == distrib_kind::discrete) { return logpmf_dk<6>(y); }

  /// \f$\log F(y)\f$; above \f$-\log 2\f$ as \f$\log(1 - (1 - F))\f$ when the total mass is 1, so that a value near 0 keeps its digits, and directly when any component loses mass.
  LAPLACE_HD double log_cdf(double y) const requires(detail_finite_mixture::has_log_cdf<D>) {
    const double l = log_value<target::cdf>(y);
    return l > -0.6931471805599453 && !loses_mass() ? Kokkos::log1p(-math::exp(log_value<target::ccdf>(y))) : l;
  }
  /// \f$\log(1 - F(y))\f$; above \f$-\log 2\f$ as \f$\log(1 - F)\f$ read from \f$\log F\f$ when the total mass is 1, and directly when any component loses mass.
  LAPLACE_HD double log_ccdf(double y) const requires(detail_finite_mixture::has_log_cdf<D>) {
    const double l = log_value<target::ccdf>(y);
    return l > -0.6931471805599453 && !loses_mass() ? Kokkos::log1p(-math::exp(log_value<target::cdf>(y))) : l;
  }
  /// \f$F(y)\f$.
  LAPLACE_HD double cdf(double y) const requires(detail_finite_mixture::has_log_cdf<D>) { return math::exp(log_cdf(y)); }
  /// \f$1 - F(y)\f$.
  LAPLACE_HD double ccdf(double y) const requires(detail_finite_mixture::has_log_cdf<D>) { return math::exp(log_ccdf(y)); }
  /// The derivatives of order \f$N\f$ of \f$\log F\f$ in the parameters.
  template <int N>
  LAPLACE_HD sym_tensor<n_params, N> log_cdf_dk(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) {
    return log_value_dk<N, target::cdf>(y);
  }
  /// The derivatives of order \f$N\f$ of \f$\log(1 - F)\f$ in the parameters.
  template <int N>
  LAPLACE_HD sym_tensor<n_params, N> log_ccdf_dk(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) {
    return log_value_dk<N, target::ccdf>(y);
  }
  LAPLACE_HD sym_tensor<n_params, 1> log_cdf_d1(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<1>(y); }
  LAPLACE_HD sym_tensor<n_params, 2> log_cdf_d2(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<2>(y); }
  LAPLACE_HD sym_tensor<n_params, 3> log_cdf_d3(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<3>(y); }
  LAPLACE_HD sym_tensor<n_params, 4> log_cdf_d4(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<4>(y); }
  LAPLACE_HD sym_tensor<n_params, 5> log_cdf_d5(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<5>(y); }
  LAPLACE_HD sym_tensor<n_params, 6> log_cdf_d6(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_cdf_dk<6>(y); }
  LAPLACE_HD sym_tensor<n_params, 1> log_ccdf_d1(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<1>(y); }
  LAPLACE_HD sym_tensor<n_params, 2> log_ccdf_d2(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<2>(y); }
  LAPLACE_HD sym_tensor<n_params, 3> log_ccdf_d3(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<3>(y); }
  LAPLACE_HD sym_tensor<n_params, 4> log_ccdf_d4(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<4>(y); }
  LAPLACE_HD sym_tensor<n_params, 5> log_ccdf_d5(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<5>(y); }
  LAPLACE_HD sym_tensor<n_params, 6> log_ccdf_d6(double y) const requires(detail_finite_mixture::has_log_cdf_derivatives<D>) { return log_ccdf_dk<6>(y); }

  /// The quantile, by the generic root (continuous) or search (discrete) on the cumulative function.
  LAPLACE_HD double quantile(double p) const requires(detail_finite_mixture::has_log_cdf<D>) {
    if constexpr (D::kind == distrib_kind::continuous) return quantile_by_root(*this, p);
    else return quantile_by_search(*this, p);
  }

  /// The least of the components' lower ends.
  LAPLACE_HD double support_lower() const {
    double s = component[0].support_lower();
    for (int k = 1; k < K; ++k) s = component[k].support_lower() < s ? component[k].support_lower() : s;
    return s;
  }
  /// The largest of the components' upper ends.
  LAPLACE_HD double support_upper() const {
    double s = component[0].support_upper();
    for (int k = 1; k < K; ++k) s = component[k].support_upper() > s ? component[k].support_upper() : s;
    return s;
  }
  /// \brief Whether any component keeps a total mass below 1 (transformed_distrib). \return `true` when any component loses mass.
  LAPLACE_HD bool loses_mass() const {
    for (int k = 0; k < K; ++k)
      if (distrib_loses_mass(component[k])) return true;
    return false;
  }
  /// \f$\sum_k \pi_k c_k\f$, with \f$c_k\f$ the components' centers.
  LAPLACE_HD double center() const {
    double lpi[K], c = 0.0;
    log_weights(lpi);
    for (int k = 0; k < K; ++k) c += math::exp(lpi[k]) * component[k].center();
    return c;
  }
  /// \f$(\sum_k \pi_k (s_k^2 + (c_k - c)^2))^{1/2}\f$, with \f$s_k\f$ the components' scales.
  LAPLACE_HD double scale() const {
    double lpi[K], v = 0.0;
    log_weights(lpi);
    const double c = center();
    for (int k = 0; k < K; ++k) {
      const double s = component[k].scale(), d = component[k].center() - c;
      v += math::exp(lpi[k]) * (s * s + d * d);
    }
    return Kokkos::sqrt(v);
  }
  /**
   * \brief Mean \f$\sum_k \pi_k m_k\f$ and variance \f$\sum_k \pi_k v_k + \sum_{j < k} \pi_j \pi_k (m_j - m_k)^2\f$ of the mixture.
   *
   * \f$m_k\f$ and \f$v_k\f$ are the components' own; the member is declared only when the component family has them.
   * A component with an infinite variance makes the variance \f$+\infty\f$, and one without a mean (NaN) makes both moments NaN.
   * A component whose weight is 0 in double precision does not count.
   * \return The two moments.
   */
  LAPLACE_HD distrib_mean_variance mean_and_variance() const
    requires(declares_mean_and_variance<D>)
  {
    double w[K], m[K];
    log_weights(w);
    distrib_mean_variance r{0.0, 0.0};
    for (int k = 0; k < K; ++k) {
      w[k] = math::exp(w[k]);
      if (w[k] == 0.0) continue;  // 0 times an infinite variance would be NaN
      const distrib_mean_variance c = component[k].mean_and_variance();
      m[k] = c.mean;
      r.mean += w[k] * c.mean;
      r.variance += w[k] * c.variance;
      for (int j = 0; j < k; ++j)  // equal means add nothing, two infinite ones included
        if (w[j] != 0.0 && m[j] != m[k]) r.variance += w[j] * w[k] * ((m[k] - m[j]) * (m[k] - m[j]));
    }
    return r;
  }
  /// The components' kinks in \f$y\f$, together (at most 8 points).
  LAPLACE_HD distrib_kinks y_kinks() const {
    distrib_kinks r;
    r.continuous_order = infinitely_smooth;
    for (int k = 0; k < K; ++k) {
      const distrib_kinks q = component[k].y_kinks();
      for (int i = 0; i < q.count && r.count < 8; ++i) r.point[r.count++] = q.point[i];
      if (q.count > 0 && q.continuous_order < r.continuous_order) r.continuous_order = q.continuous_order;
    }
    if (r.count == 0) r.continuous_order = 0;
    return r;
  }
  /// The kinks in \f$y\f$ that parameter \f$j\f$ moves: its component's; none for a coordinate.
  LAPLACE_HD distrib_kinks param_kinks(int j, double y) const {
    if (j >= K * Q) return {};
    return component[j / Q].param_kinks(j % Q, y);
  }
};

}  // namespace laplace::distrib
