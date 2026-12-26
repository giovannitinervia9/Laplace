// mv_unit_kernel for the multivariate Gaussian, Student t and power exponential, covariance
// and precision forms, over unit_diagonal_scaled_pdmat<R>: the matrix is D R D when R has unit
// diagonal and D^-1 R D^-1 when the inverse of R has unit diagonal, D = diag(exp(s_k)).
//
// With t = -1 for the covariance form and t = +1 for the precision form when R has unit
// diagonal, and the opposite when the inverse of R has unit diagonal, and
//   x_k = (mu_k - y_k) exp(t s_k),
// the log-density is
//   log f(y; mu, D R D[, nu]) = log f(0; x, R[, nu]) + t sum_k s_k,
// so that it is the log-Cholesky kernel `inner` at y = 0 and at the inner parameters
// (x, lambda[, nu]), lambda = log_cholesky_map<R>(rho): the map carries the parameters rho of R
// alone.
//
// Block parameters (internal order): (mu_0, s_0), ..., (mu_{d-1}, s_{d-1}), rho[, nu], one block
// for each component, one for R (or one for each row of its Cholesky factor, lambda_table.hpp), one
// identity block for nu. With e = exp(t s_k), a derivative of
// x_k with b derivatives in s_k is t^b e with one derivative in mu_k, t^b x_k with none, 0 with
// two or more.
//
// The outer order is (mu, s, rho[, nu]). outer_index() maps an internal parameter to its outer
// one; with a common scale the d internal s_k have the same outer index. M and the directions
// are read through it, the outputs are summed through it.
#pragma once

#include <laplace/distrib/detail/structured_elliptical_unit.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>

namespace laplace::distrib {

namespace detail_mv_unit {

template <class D>
struct scaled_elliptical_unit
    : detail_block_chain::block_chain_unit<mv_unit_kernel<typename elliptical_law_parts<D>::inner_law>,
                                           structured_unit_max_dim + 1 +
                                               lambda_blocks<decltype(elliptical_law_parts<D>::structure_type::
                                                                          unit_structure)>::capacity(structured_unit_max_dim)> {
  using parts = elliptical_law_parts<D>;
  using correlation_type = decltype(parts::structure_type::unit_structure);
  using inner_law_type = typename parts::inner_law;
  using inner_kernel_type = mv_unit_kernel<inner_law_type>;
  using blocks_type = lambda_blocks<correlation_type>;
  using chain_type = detail_block_chain::block_chain_unit<
      inner_kernel_type, structured_unit_max_dim + 1 + blocks_type::capacity(structured_unit_max_dim)>;
  static constexpr int max_dim = structured_unit_max_dim;
  static constexpr int n_shape = parts::n_shape;
  static constexpr double scale_sign = (parts::precision ? 1.0 : -1.0) * parts::structure_type::scale_sign;

  static constexpr bool keeps_table = true;

  D law;

  struct unit_type : chain_type::unit_type {
    double sum_s = 0.0;
    double* zeros = nullptr;
    double* s = nullptr;
    double* identity = nullptr;
    double* key = nullptr;
    double* map_table = nullptr;
    double* map_w = nullptr;
    double* inner_w = nullptr;
    double* xi_b = nullptr;  // directions, internal order
    double* M_b = nullptr;   // M, internal order; the Hessian before
    double* g_b = nullptr;   // gradient or c3, internal order
    double* C_b = nullptr;
  };

  LAPLACE_HD explicit scaled_elliptical_unit(const D& l) : law(l) { (void)checked_structured_dim(l.dim()); }

  LAPLACE_HD int param_size() const { return law.dim() + law.structure.n_params() + n_shape; }

  LAPLACE_HD int scratch_size(int order, int A) const {
    unit_type u{};
    return carve(order, A, nullptr, u);
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w,
                               bool reuse = false) const {
    unit_type u{};
    carve(order, A, w, u);
    const int d = law.dim();
    const int m = pdmat::packed_size(d);
    const int n_scales = law.structure.n_scales();
    const int q = law.structure.unit_structure.n_params();

    const blocks_type map{law.structure.unit_structure};
    fill_lambda_table(map, par + d + n_scales, order, u.key, u.map_table, u.map_w, reuse);
    for (int i = 0; i < m; ++i) u.s[d + i] = u.map_table[i];
    if constexpr (n_shape > 0) u.s[d + m] = par[d + n_scales + q];
    fill_identity_table(order, u.identity);

    for (int k = 0; k < d; ++k) {
      const double sk = par[outer_index(2 * k + 1)];
      const double e = math::exp(scale_sign * sk);
      const double x = (par[k] - y[k]) * e;
      u.sum_s += sk;
      u.zeros[k] = 0.0;
      u.s[k] = x;
      double sign = 1.0;  // t^(K - 1)
      double* g = u.G[k];
      for (int K = 1; K <= order; ++K) {
        for (int b = 0; b < K - 1; ++b) g[b] = 0.0;
        g[K - 1] = sign * e;
        sign *= scale_sign;
        g[K] = sign * x;
        g += K + 1;
      }
    }

    const inner_kernel_type inner = make_inner();
    u.inner = inner.prepare(u.zeros, u.s, order, A, u.inner_w);
    if (order >= 1) {
      inner.d1(u.inner, u.l1);
      for (int b = 0; b < u.B; ++b) this->fill_W(u, b);
      for (int k = 0; k < d; ++k) this->W_ptr(u, k, 1)[1] += scale_sign;
    }
    if (order >= 2) inner.d2(u.inner, u.l2);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const { return make_inner().value(u.inner) + scale_sign * u.sum_s; }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    chain_type::d1(u, u.g_b);
    scatter_vector(u, u.g_b, g);
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    chain_type::d2(u, u.M_b);
    scatter_matrix(u, u.M_b, H);
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if (u.A <= 0 || u.order < 3) return;
    const int P = param_size();
    for (int a = 0; a < u.A; ++a) {
      for (int i = 0; i < u.P; ++i) u.xi_b[a * u.P + i] = xi[a * P + outer_index(i)];
    }
    chain_type::set_directions(make_inner(), u, u.xi_b);
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = param_size();
    gather_matrix(u, M);
    chain_type::d3_contracted(make_inner(), u, u.M_b, u.g_b, u.C_b);
    scatter_vector(u, u.g_b, c3);
    for (int a = 0; a < u.A; ++a) scatter_matrix(u, u.C_b + a * u.P * u.P, C + a * P * P);
  }

  // After d3_contracted() with the same M.
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if (u.A <= 0) return;
    gather_matrix(u, M);
    chain_type::d4_contracted(make_inner(), u, u.M_b, n);
  }

 private:
  LAPLACE_HD inner_kernel_type make_inner() const { return inner_kernel_type{inner_law_type{log_chol{law.dim()}}}; }

  LAPLACE_HD int outer_index(int i) const {
    const int d = law.dim();
    if (i >= 2 * d) return i - d + law.structure.n_scales();
    const int k = i / 2;
    if (i % 2 == 0) return k;
    return d + (law.structure.common_scale ? 0 : k);
  }

  LAPLACE_HD void gather_matrix(const unit_type& u, const double* M) const {
    const int P = param_size();
    for (int i = 0; i < u.P; ++i) {
      const double* Mi = M + outer_index(i) * P;
      for (int j = 0; j < u.P; ++j) u.M_b[i * u.P + j] = Mi[outer_index(j)];
    }
  }

  LAPLACE_HD void scatter_vector(const unit_type& u, const double* g_b, double* g) const {
    const int P = param_size();
    for (int p = 0; p < P; ++p) g[p] = 0.0;
    for (int i = 0; i < u.P; ++i) g[outer_index(i)] += g_b[i];
  }

  LAPLACE_HD void scatter_matrix(const unit_type& u, const double* H_b, double* H) const {
    const int P = param_size();
    for (int p = 0; p < P * P; ++p) H[p] = 0.0;
    for (int i = 0; i < u.P; ++i) {
      double* Hi = H + outer_index(i) * P;
      for (int j = 0; j < u.P; ++j) Hi[outer_index(j)] += H_b[i * u.P + j];
    }
  }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type& u) const {
    using detail_block_chain::carve_slice;
    const int d = law.dim();
    const blocks_type map{law.structure.unit_structure};
    for (int k = 0; k < d; ++k) chain_type::add_block(u, 1, 2, order);
    map.template add<chain_type>(u, order);
    for (int k = 0; k < n_shape; ++k) chain_type::add_block(u, 1, 1, order);

    int off = 0;
    u.key = carve_slice(w, off, lambda_key_size(map.cols()));
    u.zeros = carve_slice(w, off, d);
    u.s = carve_slice(w, off, u.N);
    u.identity = carve_slice(w, off, order);
    u.map_table = carve_slice(w, off, map.table_size(order));
    u.map_w = carve_slice(w, off, map.scratch_size(order));
    u.inner_w = carve_slice(w, off, make_inner().scratch_size(order, A));
    for (int k = 0; k < d; ++k) u.G[k] = carve_slice(w, off, chain_type::table_size(1, 2, order));
    if (w != nullptr) map.attach(u, d, u.map_table, order);
    if constexpr (n_shape > 0) u.G[u.B - 1] = u.identity;
    chain_type::carve(u, order, A, w, off);
    if (order >= 1) u.g_b = carve_slice(w, off, u.P);
    if (order >= 2) u.M_b = carve_slice(w, off, u.P * u.P);
    if (order >= 3 && A > 0) {
      u.xi_b = carve_slice(w, off, A * u.P);
      u.C_b = carve_slice(w, off, A * u.P * u.P);
    }
    return off;
  }
};

}  // namespace detail_mv_unit

template <class R>
struct mv_unit_kernel<mvgaussian1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvgaussian1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvgaussian1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

template <class R>
struct mv_unit_kernel<mvgaussian2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvgaussian2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvgaussian2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

template <class R>
struct mv_unit_kernel<mvstudent_t1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvstudent_t1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvstudent_t1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

template <class R>
struct mv_unit_kernel<mvstudent_t2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvstudent_t2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvstudent_t2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

template <class R>
struct mv_unit_kernel<mvpowerexp1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvpowerexp1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvpowerexp1_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

template <class R>
struct mv_unit_kernel<mvpowerexp2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>>
    : detail_mv_unit::scaled_elliptical_unit<mvpowerexp2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>> {
  using distrib_type = mvpowerexp2_distrib<pdmat::unit_diagonal_scaled_pdmat<R>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& law)
      : detail_mv_unit::scaled_elliptical_unit<distrib_type>(law) {}
};

}  // namespace laplace::distrib
