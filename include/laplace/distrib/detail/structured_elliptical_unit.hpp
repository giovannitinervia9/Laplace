// mv_unit_kernel for the multivariate Student t and power exponential, covariance and precision
// forms, over the structures of mapped_shape_structure below.
//
// The log-density is the log-Cholesky kernel `inner` evaluated at the N inner parameters
// (mu, lambda, shape), lambda = log_cholesky_map<S>(eta) with m = d (d + 1) / 2 entries.
// Blocks of the chain rule (block_chain_unit.hpp), in the order of the outer parameters
// (mu, eta, shape): one identity block for each mu_k, the block (m rows, q parameters) of the
// map, one identity block for the shape parameter.
//
// Only where it was measured faster than the block kernel on the Student t over one evaluation
// of the marginal criterion (docs/numerics.md). A structure with one or two parameters, or a
// Gaussian, has few derivatives of its own, and the detour through lambda costs more than it
// saves.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/block_chain_unit.hpp>
#include <laplace/distrib/detail/lambda_table.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <type_traits>

namespace laplace::distrib {

namespace detail_mv_unit {

/// Structure, log-Cholesky twin and form of an elliptical law.
template <class D>
struct elliptical_law_parts;

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvgaussian1_distrib<S>> {
  using structure_type = S;
  using inner_law = mvgaussian1_distrib<log_chol>;
  static constexpr bool precision = false;
  static constexpr int n_shape = 0;
};

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvgaussian2_distrib<S>> {
  using structure_type = S;
  using inner_law = mvgaussian2_distrib<log_chol>;
  static constexpr bool precision = true;
  static constexpr int n_shape = 0;
};

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvstudent_t1_distrib<S>> {
  using structure_type = S;
  using inner_law = mvstudent_t1_distrib<log_chol>;
  static constexpr bool precision = false;
  static constexpr int n_shape = 1;
};

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvstudent_t2_distrib<S>> {
  using structure_type = S;
  using inner_law = mvstudent_t2_distrib<log_chol>;
  static constexpr bool precision = true;
  static constexpr int n_shape = 1;
};

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvpowerexp1_distrib<S>> {
  using structure_type = S;
  using inner_law = mvpowerexp1_distrib<log_chol>;
  static constexpr bool precision = false;
  static constexpr int n_shape = 1;
};

template <pdmat::pdmat_structure S>
struct elliptical_law_parts<mvpowerexp2_distrib<S>> {
  using structure_type = S;
  using inner_law = mvpowerexp2_distrib<log_chol>;
  static constexpr bool precision = true;
  static constexpr int n_shape = 1;
};

/// Structures over which a law with a shape parameter (Student t, power exponential) takes the kernel of this file.
template <class S>
concept mapped_shape_structure =
    std::is_same_v<S, pdmat::unstructured_pdmat<bijector::matrix_log_bijector>> ||
    std::is_same_v<S, pdmat::factor_analytic_pdmat> || std::is_same_v<S, pdmat::diagonal_pdmat>;

/// Largest dimension of the kernels over a structure: capacity of their block arrays.
inline constexpr int structured_unit_max_dim = 32;

/// The laws check their dimension here: the block arrays have a fixed capacity.
LAPLACE_HD int checked_structured_dim(int d) {
  if (d > structured_unit_max_dim) Kokkos::abort("mv_unit_kernel: dimension above 32 for a matrix structure");
  return d;
}

/// Tables of an identity block (one row, one parameter): 1, 0, 0, 0 for orders 1 to 4.
LAPLACE_HD void fill_identity_table(int order, double* G) {
  for (int K = 1; K <= order; ++K) G[K - 1] = K == 1 ? 1.0 : 0.0;
}

template <class D>
struct structured_elliptical_unit
    : detail_block_chain::block_chain_unit<mv_unit_kernel<typename elliptical_law_parts<D>::inner_law>,
                                           structured_unit_max_dim + 2> {
  using parts = elliptical_law_parts<D>;
  using structure_type = typename parts::structure_type;
  using inner_law_type = typename parts::inner_law;
  using inner_kernel_type = mv_unit_kernel<inner_law_type>;
  using chain_type = detail_block_chain::block_chain_unit<inner_kernel_type, structured_unit_max_dim + 2>;
  static constexpr int max_dim = structured_unit_max_dim;
  static constexpr int n_shape = parts::n_shape;

  static constexpr bool keeps_table = true;

  D law;

  struct unit_type : chain_type::unit_type {
    double* s = nullptr;
    double* identity = nullptr;
    double* key = nullptr;
    double* map_table = nullptr;
    double* map_w = nullptr;
    double* inner_w = nullptr;
  };

  LAPLACE_HD explicit structured_elliptical_unit(const D& l) : law(l) { (void)checked_structured_dim(l.dim()); }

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
    const int q = law.structure.n_params();

    const pdmat::log_cholesky_map<structure_type> map{law.structure};
    fill_lambda_table(map, par + d, order, u.key, u.map_table, u.map_w, reuse);
    for (int k = 0; k < d; ++k) u.s[k] = par[k];
    for (int i = 0; i < m; ++i) u.s[d + i] = u.map_table[i];
    if constexpr (n_shape > 0) u.s[d + m] = par[d + q];
    fill_identity_table(order, u.identity);

    const inner_kernel_type inner = make_inner();
    u.inner = inner.prepare(y, u.s, order, A, u.inner_w);
    if (order >= 1) {
      inner.d1(u.inner, u.l1);
      for (int b = 0; b < u.B; ++b) this->fill_W(u, b);
    }
    if (order >= 2) inner.d2(u.inner, u.l2);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const { return make_inner().value(u.inner); }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    chain_type::set_directions(make_inner(), u, xi);
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    chain_type::d3_contracted(make_inner(), u, M, c3, C);
  }

  // After d3_contracted() with the same M.
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    chain_type::d4_contracted(make_inner(), u, M, n);
  }

 private:
  LAPLACE_HD inner_kernel_type make_inner() const { return inner_kernel_type{inner_law_type{log_chol{law.dim()}}}; }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type& u) const {
    using detail_block_chain::carve_slice;
    const int d = law.dim();
    const pdmat::log_cholesky_map<structure_type> map{law.structure};
    for (int k = 0; k < d; ++k) chain_type::add_block(u, 1, 1, order);
    chain_type::add_block(u, map.rows(), map.cols(), order);
    for (int k = 0; k < n_shape; ++k) chain_type::add_block(u, 1, 1, order);

    int off = 0;
    u.key = carve_slice(w, off, lambda_key_size(map.cols()));
    u.s = carve_slice(w, off, u.N);
    u.identity = carve_slice(w, off, order);
    u.map_table = carve_slice(w, off, map.table_size(order));
    u.map_w = carve_slice(w, off, map.scratch_size(order));
    u.inner_w = carve_slice(w, off, make_inner().scratch_size(order, A));
    for (int b = 0; b < u.B; ++b) u.G[b] = u.identity;
    if (w != nullptr) u.G[d] = u.map_table + map.offset(1);
    chain_type::carve(u, order, A, w, off);
    return off;
  }
};

}  // namespace detail_mv_unit

template <detail_mv_unit::mapped_shape_structure S>
struct mv_unit_kernel<mvstudent_t1_distrib<S>> : detail_mv_unit::structured_elliptical_unit<mvstudent_t1_distrib<S>> {
  LAPLACE_HD explicit mv_unit_kernel(const mvstudent_t1_distrib<S>& law)
      : detail_mv_unit::structured_elliptical_unit<mvstudent_t1_distrib<S>>(law) {}
};

template <detail_mv_unit::mapped_shape_structure S>
struct mv_unit_kernel<mvstudent_t2_distrib<S>> : detail_mv_unit::structured_elliptical_unit<mvstudent_t2_distrib<S>> {
  LAPLACE_HD explicit mv_unit_kernel(const mvstudent_t2_distrib<S>& law)
      : detail_mv_unit::structured_elliptical_unit<mvstudent_t2_distrib<S>>(law) {}
};

template <detail_mv_unit::mapped_shape_structure S>
struct mv_unit_kernel<mvpowerexp1_distrib<S>> : detail_mv_unit::structured_elliptical_unit<mvpowerexp1_distrib<S>> {
  LAPLACE_HD explicit mv_unit_kernel(const mvpowerexp1_distrib<S>& law)
      : detail_mv_unit::structured_elliptical_unit<mvpowerexp1_distrib<S>>(law) {}
};

template <detail_mv_unit::mapped_shape_structure S>
struct mv_unit_kernel<mvpowerexp2_distrib<S>> : detail_mv_unit::structured_elliptical_unit<mvpowerexp2_distrib<S>> {
  LAPLACE_HD explicit mv_unit_kernel(const mvpowerexp2_distrib<S>& law)
      : detail_mv_unit::structured_elliptical_unit<mvpowerexp2_distrib<S>>(law) {}
};

}  // namespace laplace::distrib
