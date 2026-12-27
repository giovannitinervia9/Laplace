// The pieces shared by the structured matrices (laplace::pdmat); the design is
// in note/pdmat_structures.md, the interface was decided with Giovanni on
// 2026-11-12.
//
// A structure maps q unconstrained parameters theta to a symmetric p x p
// matrix M(theta). Each structure owns the constraint of its inputs (a fixed
// scalar bijector: rho = tanh(theta) for AR(1), ...) and its derivatives are
// written directly in theta, never composed through the bijector by Faa di
// Bruno (which loses up to 1.2e-5 relative on the AR(1) log-determinant at
// theta = 10, order 6; docs/numerics.md).
//
// A structure is a small struct copied by value into kernels. Its dimension p
// is a runtime field (dim); every matrix is written by the caller's buffer in
// packed lower-triangular storage by rows, entry (i, j), j <= i, at
// packed_index(i, j) = i (i + 1)/2 + j, packed_size(p) values in all.
//
//   dim, n_params()                p and q
//   scratch_size()                 doubles of caller scratch w any function needs
//   unit_diagonal                  M has unit diagonal (a correlation matrix)
//   closed_inverse                 M^-1 in closed form (else inverse() takes the
//                                  generic route of generic_inverse_dk below)
//   closed_factor                  cholesky() is available
//   has_density                    theta -> M is a bijection onto its image, with
//                                  log_jacobian(_dK) (unstructured_pdmat only)
//   matrix(theta, m, w)            M
//   log_det(theta, w)              log det M
//   inverse(theta, m, w)           M^-1
//   cholesky(theta, l, w)          L, lower triangular with positive diagonal, M = L L^T
//   matrix_dK(theta, idx, m, w)    d^K M / dtheta_idx[0] ... dtheta_idx[K-1], K = 1..6
//   log_det_dK(theta, idx, w)      likewise for log det M
//   inverse_dK, cholesky_dK        likewise for M^-1 and L
//   params_from_matrix(m_hat, theta)  host: theta from a target symmetric
//                                  matrix m_hat (packed), exact where the map
//                                  inverts, a simple fit elsewhere, always
//                                  inside the domain (detail/from_matrix.hpp)
//
// w is a caller buffer of scratch_size() doubles (0 for the pilot structures),
// one per thread; the functions use it freely and leave nothing in it.
//
// idx is a sorted tuple of parameter indices, idx[0] <= ... <= idx[K-1]. The
// matrix derivatives return false, and leave the buffer untouched, when the
// derivative is identically zero for that tuple by the structure (for
// instance a mixed tuple of diagonal_pdmat); a log_det_dK that is identically
// zero returns 0.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/faa_di_bruno.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/pdmat/detail/tuple_classes.hpp>

#include <concepts>

namespace laplace::pdmat {

/**
 * \ingroup pdmat
 * \brief Position of entry \f$(i, j)\f$, \f$j \le i\f$, in packed lower-triangular storage by rows.
 *
 * Computes the 0-based linear index:
 * \f[
 * k = \frac{i(i + 1)}{2} + j
 * \f]
 *
 * \param i Row index (\f$i \ge 0\f$).
 * \param j Column index (\f$0 \le j \le i\f$).
 * \return 0-based packed linear index.
 *
 * \see packed_size()
 */
LAPLACE_HD constexpr int packed_index(int i, int j) { return i * (i + 1) / 2 + j; }

/**
 * \ingroup pdmat
 * \brief Number of values of a packed symmetric or lower-triangular \f$p \times p\f$ matrix.
 *
 * Computes the total number of entries in packed lower-triangular storage:
 * \f[
 * N = \frac{p(p + 1)}{2}
 * \f]
 *
 * \param p Matrix dimension (\f$p \ge 0\f$).
 * \return Number of packed elements.
 *
 * \see packed_index()
 */
LAPLACE_HD constexpr int packed_size(int p) { return p * (p + 1) / 2; }

// The derivatives under their public names, one per order and quantity. A
// structure S derives from pdmat_orders<S> and implements the templates
// matrix_dk<K>, log_det_dk<K>, inverse_dk<K> and cholesky_dk<K>.
/**
 * \ingroup pdmat
 * \brief CRTP base providing named derivative functions of orders 1 to 6.
 *
 * A derived structure \c S implements `matrix_dk<K>`, `log_det_dk<K>`, `inverse_dk<K>`,
 * `cholesky_dk<K>` (when `closed_factor`), and `log_jacobian_dk<K>` (when `has_density`)
 * for \f$K \in \{1, \dots, 6\}\f$.
 *
 * \tparam S Derived structured matrix class modeling \ref pdmat_structure.
 */
template <class S>
struct pdmat_orders {
  /// \ingroup pdmat
  /// \brief Order-1 partial derivative \f$\partial M/\partial\theta_{i_1}\f$; forwards to `matrix_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d1(), inverse_d1(), cholesky_d1()
  LAPLACE_HD bool matrix_d1(const double* t, const int (&i)[1], double* m, double* w) const { return s().template matrix_dk<1>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-2 partial derivative \f$\partial^2 M/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `matrix_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d2(), inverse_d2(), cholesky_d2()
  LAPLACE_HD bool matrix_d2(const double* t, const int (&i)[2], double* m, double* w) const { return s().template matrix_dk<2>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-3 partial derivative \f$\partial^3 M/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `matrix_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d3(), inverse_d3(), cholesky_d3()
  LAPLACE_HD bool matrix_d3(const double* t, const int (&i)[3], double* m, double* w) const { return s().template matrix_dk<3>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-4 partial derivative \f$\partial^4 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `matrix_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d4(), inverse_d4(), cholesky_d4()
  LAPLACE_HD bool matrix_d4(const double* t, const int (&i)[4], double* m, double* w) const { return s().template matrix_dk<4>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-5 partial derivative \f$\partial^5 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `matrix_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d5(), inverse_d5(), cholesky_d5()
  LAPLACE_HD bool matrix_d5(const double* t, const int (&i)[5], double* m, double* w) const { return s().template matrix_dk<5>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-6 partial derivative \f$\partial^6 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `matrix_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see matrix(), log_det_d6(), inverse_d6(), cholesky_d6()
  LAPLACE_HD bool matrix_d6(const double* t, const int (&i)[6], double* m, double* w) const { return s().template matrix_dk<6>(t, i, m, w); }

  /// \ingroup pdmat
  /// \brief Order-1 partial derivative \f$\partial \log\det M/\partial\theta_{i_1}\f$; forwards to `log_det_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d1(), inverse_d1(), cholesky_d1()
  LAPLACE_HD double log_det_d1(const double* t, const int (&i)[1], double* w) const { return s().template log_det_dk<1>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-2 partial derivative \f$\partial^2 \log\det M/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `log_det_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d2(), inverse_d2(), cholesky_d2()
  LAPLACE_HD double log_det_d2(const double* t, const int (&i)[2], double* w) const { return s().template log_det_dk<2>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-3 partial derivative \f$\partial^3 \log\det M/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `log_det_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d3(), inverse_d3(), cholesky_d3()
  LAPLACE_HD double log_det_d3(const double* t, const int (&i)[3], double* w) const { return s().template log_det_dk<3>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-4 partial derivative \f$\partial^4 \log\det M/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `log_det_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d4(), inverse_d4(), cholesky_d4()
  LAPLACE_HD double log_det_d4(const double* t, const int (&i)[4], double* w) const { return s().template log_det_dk<4>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-5 partial derivative \f$\partial^5 \log\det M/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `log_det_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d5(), inverse_d5(), cholesky_d5()
  LAPLACE_HD double log_det_d5(const double* t, const int (&i)[5], double* w) const { return s().template log_det_dk<5>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-6 partial derivative \f$\partial^6 \log\det M/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `log_det_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see log_det(), matrix_d6(), inverse_d6(), cholesky_d6()
  LAPLACE_HD double log_det_d6(const double* t, const int (&i)[6], double* w) const { return s().template log_det_dk<6>(t, i, w); }

  /// \ingroup pdmat
  /// \brief Order-1 partial derivative \f$\partial M^{-1}/\partial\theta_{i_1}\f$; forwards to `inverse_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d1(), log_det_d1(), cholesky_d1()
  LAPLACE_HD bool inverse_d1(const double* t, const int (&i)[1], double* m, double* w) const { return s().template inverse_dk<1>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-2 partial derivative \f$\partial^2 M^{-1}/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `inverse_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d2(), log_det_d2(), cholesky_d2()
  LAPLACE_HD bool inverse_d2(const double* t, const int (&i)[2], double* m, double* w) const { return s().template inverse_dk<2>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-3 partial derivative \f$\partial^3 M^{-1}/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `inverse_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d3(), log_det_d3(), cholesky_d3()
  LAPLACE_HD bool inverse_d3(const double* t, const int (&i)[3], double* m, double* w) const { return s().template inverse_dk<3>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-4 partial derivative \f$\partial^4 M^{-1}/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `inverse_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d4(), log_det_d4(), cholesky_d4()
  LAPLACE_HD bool inverse_d4(const double* t, const int (&i)[4], double* m, double* w) const { return s().template inverse_dk<4>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-5 partial derivative \f$\partial^5 M^{-1}/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `inverse_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d5(), log_det_d5(), cholesky_d5()
  LAPLACE_HD bool inverse_d5(const double* t, const int (&i)[5], double* m, double* w) const { return s().template inverse_dk<5>(t, i, m, w); }
  /// \ingroup pdmat
  /// \brief Order-6 partial derivative \f$\partial^6 M^{-1}/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `inverse_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see inverse(), matrix_d6(), log_det_d6(), cholesky_d6()
  LAPLACE_HD bool inverse_d6(const double* t, const int (&i)[6], double* m, double* w) const { return s().template inverse_dk<6>(t, i, m, w); }

  /// \ingroup pdmat
  /// \brief Order-1 partial derivative \f$\partial L/\partial\theta_{i_1}\f$; forwards to `cholesky_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d1(), log_det_d1(), inverse_d1()
  LAPLACE_HD bool cholesky_d1(const double* t, const int (&i)[1], double* l, double* w) const { return s().template cholesky_dk<1>(t, i, l, w); }
  /// \ingroup pdmat
  /// \brief Order-2 partial derivative \f$\partial^2 L/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `cholesky_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d2(), log_det_d2(), inverse_d2()
  LAPLACE_HD bool cholesky_d2(const double* t, const int (&i)[2], double* l, double* w) const { return s().template cholesky_dk<2>(t, i, l, w); }
  /// \ingroup pdmat
  /// \brief Order-3 partial derivative \f$\partial^3 L/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `cholesky_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d3(), log_det_d3(), inverse_d3()
  LAPLACE_HD bool cholesky_d3(const double* t, const int (&i)[3], double* l, double* w) const { return s().template cholesky_dk<3>(t, i, l, w); }
  /// \ingroup pdmat
  /// \brief Order-4 partial derivative \f$\partial^4 L/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `cholesky_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d4(), log_det_d4(), inverse_d4()
  LAPLACE_HD bool cholesky_d4(const double* t, const int (&i)[4], double* l, double* w) const { return s().template cholesky_dk<4>(t, i, l, w); }
  /// \ingroup pdmat
  /// \brief Order-5 partial derivative \f$\partial^5 L/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `cholesky_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d5(), log_det_d5(), inverse_d5()
  LAPLACE_HD bool cholesky_d5(const double* t, const int (&i)[5], double* l, double* w) const { return s().template cholesky_dk<5>(t, i, l, w); }
  /// \ingroup pdmat
  /// \brief Order-6 partial derivative \f$\partial^6 L/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `cholesky_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param l Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see cholesky(), matrix_d6(), log_det_d6(), inverse_d6()
  LAPLACE_HD bool cholesky_d6(const double* t, const int (&i)[6], double* l, double* w) const { return s().template cholesky_dk<6>(t, i, l, w); }

  /// \ingroup pdmat
  /// \brief Order-1 partial derivative \f$\partial\log\lvert\det J\rvert/\partial\theta_{i_1}\f$ (`has_density` only); forwards to `log_jacobian_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d1(), log_det_d1(), inverse_d1(), cholesky_d1()
  LAPLACE_HD double log_jacobian_d1(const double* t, const int (&i)[1], double* w) const { return s().template log_jacobian_dk<1>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-2 partial derivative \f$\partial^2\log\lvert\det J\rvert/\partial\theta_{i_1}\partial\theta_{i_2}\f$ (`has_density` only); forwards to `log_jacobian_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d2(), log_det_d2(), inverse_d2(), cholesky_d2()
  LAPLACE_HD double log_jacobian_d2(const double* t, const int (&i)[2], double* w) const { return s().template log_jacobian_dk<2>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-3 partial derivative \f$\partial^3\log\lvert\det J\rvert/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$ (`has_density` only); forwards to `log_jacobian_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d3(), log_det_d3(), inverse_d3(), cholesky_d3()
  LAPLACE_HD double log_jacobian_d3(const double* t, const int (&i)[3], double* w) const { return s().template log_jacobian_dk<3>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-4 partial derivative \f$\partial^4\log\lvert\det J\rvert/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$ (`has_density` only); forwards to `log_jacobian_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d4(), log_det_d4(), inverse_d4(), cholesky_d4()
  LAPLACE_HD double log_jacobian_d4(const double* t, const int (&i)[4], double* w) const { return s().template log_jacobian_dk<4>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-5 partial derivative \f$\partial^5\log\lvert\det J\rvert/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$ (`has_density` only); forwards to `log_jacobian_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d5(), log_det_d5(), inverse_d5(), cholesky_d5()
  LAPLACE_HD double log_jacobian_d5(const double* t, const int (&i)[5], double* w) const { return s().template log_jacobian_dk<5>(t, i, w); }
  /// \ingroup pdmat
  /// \brief Order-6 partial derivative \f$\partial^6\log\lvert\det J\rvert/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$ (`has_density` only); forwards to `log_jacobian_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if structurally zero. \see matrix_d6(), log_det_d6(), inverse_d6(), cholesky_d6()
  LAPLACE_HD double log_jacobian_d6(const double* t, const int (&i)[6], double* w) const { return s().template log_jacobian_dk<6>(t, i, w); }

 private:
  LAPLACE_HD const S& s() const { return static_cast<const S&>(*this); }
};

/**
 * \ingroup pdmat
 * \brief Concept defining what every structured positive definite matrix supplies.
 *
 * A type \c S models `pdmat_structure` if it provides runtime dimension `dim`,
 * parameter count `n_params()`, scratch size `scratch_size()`, compile-time
 * descriptors `unit_diagonal`, `closed_inverse`, `closed_factor` and
 * `has_density`, matrix evaluation `matrix()`,
 * log-determinant `log_det()`, and the named derivative methods
 * `matrix_d1()`, `matrix_d6()`, `log_det_d1()`, and `log_det_d6()`.
 * It also requires the host method `params_from_matrix()` mapping a packed
 * target matrix to parameters inside the domain.
 */
template <class S>
concept pdmat_structure = requires(const S s, const double* t, double* m, double* w, const int (&i1)[1], const int (&i6)[6]) {
  { s.dim } -> std::convertible_to<int>;
  { s.n_params() } -> std::convertible_to<int>;
  { s.scratch_size() } -> std::convertible_to<int>;
  { S::unit_diagonal } -> std::convertible_to<bool>;
  { S::closed_inverse } -> std::convertible_to<bool>;
  { S::closed_factor } -> std::convertible_to<bool>;
  { S::has_density } -> std::convertible_to<bool>;
  s.matrix(t, m, w);
  { s.log_det(t, w) } -> std::same_as<double>;
  { s.matrix_d1(t, i1, m, w) } -> std::same_as<bool>;
  { s.matrix_d6(t, i6, m, w) } -> std::same_as<bool>;
  { s.log_det_d1(t, i1, w) } -> std::same_as<double>;
  { s.log_det_d6(t, i6, w) } -> std::same_as<double>;
  s.params_from_matrix(t, m);
};

/// \ingroup pdmat
/// \brief Structure without derivatives of its Cholesky factor that still supplies the factor's value more accurately
/// than a factorization of M.
template <class S>
concept supplies_factor_value =
    !S::closed_factor && requires(const S s, const double* t, double* l, double* w) { s.cholesky_factor(t, l, w); };

/**
 * \ingroup pdmat
 * \brief Whether the inverse of the structure `S` has ones on its diagonal, by its member `unit_diagonal_inverse`.
 */
template <class S>
concept has_unit_diagonal_inverse = requires {
  { S::unit_diagonal_inverse } -> std::convertible_to<bool>;
} && static_cast<bool>(S::unit_diagonal_inverse);

/**
 * \ingroup psdmat
 * \brief CRTP base providing named derivative functions of orders 1 to 6.
 *
 * A derived structure \c S implements `matrix_dk<K>` and `log_pdet_dk<K>`
 * for \f$K \in \{1, \dots, 6\}\f$.
 *
 * \tparam S Derived structured positive semidefinite matrix class modeling \ref psdmat_structure.
 */
// The positive semidefinite structures (psdmat, note/pdmat_structures.md
// section 10): theta -> M(theta) symmetric p x p of rank r, constant in theta,
// with the storage and the conventions of the pdmat above. In place of
// log det M they supply log|M|_+, the log of the product of the r nonzero
// eigenvalues (log_pdet), and they have no inverse. Two static flags describe the
// null space: constant_null_space (it does not move with theta) and
// supplies_null_space (null_space_basis() exists, required only then). A structure S derives from
// psdmat_orders<S> and implements matrix_dk<K> and log_pdet_dk<K>, or (a host
// only structure) writes the named functions itself; psdmat_structure checks
// only the members, so a host-only type satisfies it.
template <class S>
struct psdmat_orders {
  /// \ingroup psdmat
  /// \brief Order-1 partial derivative \f$\partial M/\partial\theta_{i_1}\f$; forwards to `matrix_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d1(), psdmat_structure
  LAPLACE_HD bool matrix_d1(const double* t, const int (&i)[1], double* m, double* w) const { return s().template matrix_dk<1>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-2 partial derivative \f$\partial^2 M/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `matrix_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d2(), psdmat_structure
  LAPLACE_HD bool matrix_d2(const double* t, const int (&i)[2], double* m, double* w) const { return s().template matrix_dk<2>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-3 partial derivative \f$\partial^3 M/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `matrix_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d3(), psdmat_structure
  LAPLACE_HD bool matrix_d3(const double* t, const int (&i)[3], double* m, double* w) const { return s().template matrix_dk<3>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-4 partial derivative \f$\partial^4 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `matrix_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d4(), psdmat_structure
  LAPLACE_HD bool matrix_d4(const double* t, const int (&i)[4], double* m, double* w) const { return s().template matrix_dk<4>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-5 partial derivative \f$\partial^5 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `matrix_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d5(), psdmat_structure
  LAPLACE_HD bool matrix_d5(const double* t, const int (&i)[5], double* m, double* w) const { return s().template matrix_dk<5>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-6 partial derivative \f$\partial^6 M/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `matrix_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param m Packed output buffer. \param w Scratch buffer.
  /// \return \c true if written; \c false (buffer untouched) if structurally zero. \see log_pdet_d6(), psdmat_structure
  LAPLACE_HD bool matrix_d6(const double* t, const int (&i)[6], double* m, double* w) const { return s().template matrix_dk<6>(t, i, m, w); }
  /// \ingroup psdmat
  /// \brief Order-1 partial derivative \f$\partial\log\lvert M\rvert_+/\partial\theta_{i_1}\f$; forwards to `log_pdet_dk<1>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted index \f$i_1\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d1(), psdmat_structure
  LAPLACE_HD double log_pdet_d1(const double* t, const int (&i)[1], double* w) const { return s().template log_pdet_dk<1>(t, i, w); }
  /// \ingroup psdmat
  /// \brief Order-2 partial derivative \f$\partial^2\log\lvert M\rvert_+/\partial\theta_{i_1}\partial\theta_{i_2}\f$; forwards to `log_pdet_dk<2>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d2(), psdmat_structure
  LAPLACE_HD double log_pdet_d2(const double* t, const int (&i)[2], double* w) const { return s().template log_pdet_dk<2>(t, i, w); }
  /// \ingroup psdmat
  /// \brief Order-3 partial derivative \f$\partial^3\log\lvert M\rvert_+/\partial\theta_{i_1}\partial\theta_{i_2}\partial\theta_{i_3}\f$; forwards to `log_pdet_dk<3>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le i_2 \le i_3\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d3(), psdmat_structure
  LAPLACE_HD double log_pdet_d3(const double* t, const int (&i)[3], double* w) const { return s().template log_pdet_dk<3>(t, i, w); }
  /// \ingroup psdmat
  /// \brief Order-4 partial derivative \f$\partial^4\log\lvert M\rvert_+/(\partial\theta_{i_1}\cdots\partial\theta_{i_4})\f$; forwards to `log_pdet_dk<4>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_4\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d4(), psdmat_structure
  LAPLACE_HD double log_pdet_d4(const double* t, const int (&i)[4], double* w) const { return s().template log_pdet_dk<4>(t, i, w); }
  /// \ingroup psdmat
  /// \brief Order-5 partial derivative \f$\partial^5\log\lvert M\rvert_+/(\partial\theta_{i_1}\cdots\partial\theta_{i_5})\f$; forwards to `log_pdet_dk<5>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_5\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d5(), psdmat_structure
  LAPLACE_HD double log_pdet_d5(const double* t, const int (&i)[5], double* w) const { return s().template log_pdet_dk<5>(t, i, w); }
  /// \ingroup psdmat
  /// \brief Order-6 partial derivative \f$\partial^6\log\lvert M\rvert_+/(\partial\theta_{i_1}\cdots\partial\theta_{i_6})\f$; forwards to `log_pdet_dk<6>()`.
  /// \param t Parameter array \f$\theta\f$. \param i Sorted indices \f$i_1 \le \dots \le i_6\f$. \param w Scratch buffer.
  /// \return Derivative value, or \f$0.0\f$ if identically zero. \see matrix_d6(), psdmat_structure
  LAPLACE_HD double log_pdet_d6(const double* t, const int (&i)[6], double* w) const { return s().template log_pdet_dk<6>(t, i, w); }

 private:
  LAPLACE_HD const S& s() const { return static_cast<const S&>(*this); }
};

/**
 * \ingroup psdmat
 * \brief Concept defining what every structured positive semidefinite matrix supplies.
 *
 * A type \c S models `psdmat_structure` if it provides runtime dimension `dim`,
 * parameter count `n_params()`, scratch size `scratch_size()`, constant rank
 * `rank()`, matrix evaluation `matrix()`, log pseudo-determinant `log_pdet()`,
 * and the named derivative methods `matrix_d1()` to `matrix_d6()` returning
 * `bool` and `log_pdet_d1()` to `log_pdet_d6()` returning `double`. It also
 * requires the host method `params_from_matrix()` mapping a packed target
 * matrix to parameters inside the domain, and compile-time descriptors
 * `constant_null_space` and `supplies_null_space` (requiring
 * `null_space_basis()` only when `supplies_null_space` is `true`). The concept
 * checks nothing about execution space, so a host-only structure satisfies it.
 */
template <class S>
concept psdmat_structure = requires(const S s, const double* t, double* m, double* w, const int (&i1)[1], const int (&i6)[6]) {
  { s.dim } -> std::convertible_to<int>;
  { s.n_params() } -> std::convertible_to<int>;
  { s.scratch_size() } -> std::convertible_to<int>;
  { s.rank() } -> std::convertible_to<int>;
  s.matrix(t, m, w);
  { s.log_pdet(t, w) } -> std::same_as<double>;
  { s.matrix_d1(t, i1, m, w) } -> std::same_as<bool>;
  { s.matrix_d6(t, i6, m, w) } -> std::same_as<bool>;
  { s.log_pdet_d1(t, i1, w) } -> std::same_as<double>;
  { s.log_pdet_d6(t, i6, w) } -> std::same_as<double>;
  s.params_from_matrix(t, m);
  { S::constant_null_space } -> std::convertible_to<bool>;
  { S::supplies_null_space } -> std::convertible_to<bool>;
  requires(!S::supplies_null_space || requires(const S& x) { x.null_space_basis(); });
};

namespace detail_pdmat {

namespace m = laplace::math;

LAPLACE_HD_FORCEINLINE double ipow(double x, int n) {  // n >= 0, by squaring
  double r = 1.0;
  while (n > 0) {
    if (n & 1) r *= x;
    x *= x;
    n >>= 1;
  }
  return r;
}

LAPLACE_HD_FORCEINLINE void fill_zero(double* m, int n) {
  for (int k = 0; k < n; ++k) m[k] = 0.0;
}

// expit(x) and its derivatives of orders 1..n (n <= 6) into d[0..n], from one
// exponential, with the formulas of the inverse of the logit bijector
// (bijector/scalar.hpp): with s = expit(x), q = 1 - s, U = s q, D = q - s,
// expit^(K) = U, U D, U (1 - 6U), U D (1 - 12U), U (1 - 30U + 120U^2),
// U D (1 - 60U + 360U^2).
LAPLACE_HD void expit_all(double x, int n, double* d) {
  const double a = x < 0.0 ? -x : x, e = m::exp(-a), r = 1.0 / (1.0 + e);
  const double big = r, small = e * r;  // expit(|x|), expit(-|x|)
  const double U = big * small, D = (x < 0.0 ? 1.0 : -1.0) * (-Kokkos::expm1(-a)) * r;
  d[0] = x < 0.0 ? small : big;
  if (n >= 1) d[1] = U;
  if (n >= 2) d[2] = U * D;
  if (n >= 3) d[3] = U * (1.0 - 6.0 * U);
  if (n >= 4) d[4] = U * D * (1.0 - 12.0 * U);
  if (n >= 5) d[5] = U * (1.0 - 30.0 * U + 120.0 * U * U);
  if (n >= 6) d[6] = U * D * (1.0 - 60.0 * U + 360.0 * U * U);
}
// one order alone, from the logit bijector itself (up to 3 ulp more accurate
// than expit_all on the compound symmetry derivatives, measured 2026-11-12)
LAPLACE_HD double expit_d(int n, double x) {
  const bijector::scalar_bijector b{bijector::scalar_bijector_map::logit};
  switch (n) {
    case 0: return b.inverse(x);
    case 1: return b.inverse_d1(x);
    case 2: return b.inverse_d2(x);
    case 3: return b.inverse_d3(x);
    case 4: return b.inverse_d4(x);
    case 5: return b.inverse_d5(x);
    case 6: return b.inverse_d6(x);
  }
  return m::detail::quiet_nan();
}

// tanh(theta) = T, sech^2 = S = 1 - T^2 and sech, from e = exp(-2|theta|), so
// that S does not cancel as |theta| grows.
struct tanh_parts {
  double T, S, sech;
};
LAPLACE_HD tanh_parts tanh_of(double theta) {
  const double a = theta < 0.0 ? -theta : theta;
  const double e = m::exp(-2.0 * a), d = 1.0 + e;
  const double T = -Kokkos::expm1(-2.0 * a) / d;
  return {theta < 0.0 ? -T : T, 4.0 * e / (d * d), 2.0 * m::exp(-a) / d};
}

// d^K/dtheta^K of T^k sech^h, h = 0 or 1. With D T = S and D S^b = -2b T S^b,
// D^K T^k sech^h = sum_n c_n T^(k + K - 2n) S^n sech^h, n = 0..K, and one more
// derivative maps c_n to c'_(n+1) += (k + K - 2n) c_n, c'_n -= (2n + h) c_n.
// Every term keeps the factor S, so nothing cancels as T -> +-1.
LAPLACE_HD double tanh_power_d(int K, int k, int h, const tanh_parts& t) {
  double c[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < K; ++s)
    for (int n = s; n >= 0; --n) {
      const double cn = c[n];
      c[n + 1] += (k + s - 2 * n) * cn;
      c[n] = -(2 * n + h) * cn;
    }
  double r = 0.0;
  for (int n = K; n >= 0; --n) {
    const int a = k + K - 2 * n;
    if (c[n] == 0.0 || a < 0) continue;
    r += c[n] * ipow(t.T, a) * ipow(t.S, n);
  }
  return h ? r * t.sech : r;
}

// log(A + B e^theta), A >= 0, B > 0, into d[0], and its derivatives of orders
// 1..n into d[1..n]: the j-th is expit^(j-1)(t), t = theta + log(B/A), or
// 1, 0, 0, ... when A = 0.
LAPLACE_HD void log_lin_exp_all(double A, double B, double theta, int n, double* d) {
  if (A == 0.0) {
    d[0] = m::log(B) + theta;
    for (int j = 1; j <= n; ++j) d[j] = j == 1 ? 1.0 : 0.0;
    return;
  }
  const double t = theta + m::log(B / A);
  double e[7];
  expit_all(t, n > 0 ? n - 1 : 0, e);
  // log(1 + e^t) = -log expit(-t)
  d[0] = m::log(A) + (t > 0.0 ? t + Kokkos::log1p(m::exp(-t)) : Kokkos::log1p(m::exp(t)));
  for (int j = 1; j <= n; ++j) d[j] = e[j - 1];
}

// d^n/dtheta^n exp(g(theta)) from eg = exp(g) and g[1..n]: eg Y_n(g1, ..., gn),
// the complete Bell polynomial.
LAPLACE_HD double exp_chain(int n, double eg, const double* g) {
  if (n == 0) return eg;
  double s = 0.0;
  for (int k = n; k >= 1; --k) s += m::bell_partial(n, k, g);
  return eg * s;
}

// ------------------------------------------------ the generic route to M^-1
// For a structure without M^-1 in closed form but with its Cholesky factor L:
// M^-1 = Y^T Y with Y = L^-1, lower triangular. Along a tuple of K positions,
// with Y[S] the derivative of Y along the positions in the mask S and L[T]
// that of L, differentiating L Y = I over the subsets gives
//   Y[S] = -Y[0] sum_(T nonempty subset of S) L[T] Y[S \ T],
// and Leibniz's rule gives the derivative of M^-1 along the whole tuple F,
//   X[F] = sum_(T subset of F) Y[T]^T Y[F \ T];
// about 3^K p^3 / 6 operations for the Y and 2^K p^3 / 3 for X, plus one call
// of cholesky_dK per sub-tuple. The recursion runs on L rather than on M
// (X[S] = -X[0] sum M[T] X[S \ T]) because its cancellation grows with the
// condition number of L, the square root of that of M: at the test's spread
// points (p = 4, kappa(M) = 8.1e4 for log_cholesky, 9.7e3 for partial_corr)
// the route through M lost up to 1.4e8 and 2.3e6 ulpN, this one 28 and 60
// (gcc, 2026-11-13). The sub-tuples of a sorted tuple are sorted. A derivative is zero by
// structure when every product has a factor that is (cholesky_dK returned
// false), and the function then returns false with out untouched.
constexpr int generic_masks = 64;  // 2^6 sub-tuples at order 6

// doubles of scratch, before the structure's own scratch (which follows)
LAPLACE_HD constexpr int generic_inverse_scratch(int p) {
  return generic_masks * p * p + generic_masks * packed_size(p) + p * p;
}

// d^k L along the k indices sub[0..k-1], k = 1..6, with k known at run time
template <int K, class S>
LAPLACE_HD bool cholesky_dk_of(const S& s, const double* t, const int* sub, double* l, double* w) {
  int idx[K];
  for (int q = 0; q < K; ++q) idx[q] = sub[q];
  return s.template cholesky_dk<K>(t, idx, l, w);
}
template <class S>
LAPLACE_HD bool cholesky_dk_runtime(const S& s, int k, const double* t, const int* sub, double* l, double* w) {
  switch (k) {
    case 1: return cholesky_dk_of<1>(s, t, sub, l, w);
    case 2: return cholesky_dk_of<2>(s, t, sub, l, w);
    case 3: return cholesky_dk_of<3>(s, t, sub, l, w);
    case 4: return cholesky_dk_of<4>(s, t, sub, l, w);
    case 5: return cholesky_dk_of<5>(s, t, sub, l, w);
    default: return cholesky_dk_of<6>(s, t, sub, l, w);
  }
}

// Y = L^-1 (full storage, lower part, zeros above) from the packed L, by
// forward substitution
LAPLACE_HD void lower_inverse(int p, const double* l, double* Y) {
  for (int j = 0; j < p; ++j) {
    for (int i = 0; i < j; ++i) Y[i * p + j] = 0.0;
    Y[j * p + j] = 1.0 / l[packed_index(j, j)];
    for (int i = j + 1; i < p; ++i) {
      double r = 0.0;
      for (int k = j; k < i; ++k) r += l[packed_index(i, k)] * Y[k * p + j];
      Y[i * p + j] = -r / l[packed_index(i, i)];
    }
  }
}

// out (packed) += sum_k A_ki B_kj over the lower triangles of A and B
LAPLACE_HD void add_gram(int p, const double* A, const double* B, double* out) {
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) {
      double r = 0.0;
      for (int k = i; k < p; ++k) r += A[k * p + i] * B[k * p + j];
      out[packed_index(i, j)] += r;
    }
}

template <class S>
LAPLACE_HD void generic_inverse(const S& s, const double* t, double* m, double* w) {
  const int p = s.dim, np = packed_size(p);
  double* Y = w;
  double* l = w + p * p;
  s.cholesky(t, l, w + generic_inverse_scratch(p));
  lower_inverse(p, l, Y);
  for (int k = 0; k < np; ++k) m[k] = 0.0;
  add_gram(p, Y, Y, m);
}

// Equal indices of the tuple are interchangeable (detail/tuple_classes.hpp):
// equal sub-tuples have the same L[T] and Y[Q], so cholesky_dK is called and
// Y[Q] computed for the canonical mask of each class only, prod (m_v + 1) - 1
// times instead of 2^K - 1 (6 instead of 63 for a pure tuple of order 6), m_v
// the multiplicities; the others read it through rep. The sums still run over
// every subset: summing over the classes with binomial weights was 2 to 5 times
// faster again but moved the errors (log_cholesky order 4 from 28 to 35 ulpN),
// and this way the error maxima of the references are those of the version
// without merging (measured on 2026-11-16).
template <int K, class S>
LAPLACE_HD bool generic_inverse_dk(const S& s, const double* t, const int (&idx)[K], double* out, double* w) {
  constexpr int NM = 1 << K, F = NM - 1;
  const int p = s.dim, pp = p * p, np = packed_size(p);
  double* Y = w;                         // Y[Q] for each canonical mask Q, full p x p matrices
  double* LT = Y + generic_masks * pp;   // L[T] for each canonical mask T, packed
  double* acc = LT + generic_masks * np;  // the sum of products
  double* ws = w + generic_inverse_scratch(p);
  const tuple_classes<K> cl(idx);
  const unsigned char* rep = cl.rep;
  bool lz[NM], yz[NM];  // nonzero by structure, at the canonical masks
  s.cholesky(t, LT, ws);
  lz[0] = true;
  for (int T = 1; T < NM; ++T) {
    if (rep[T] != T) continue;
    int sub[K], k = 0;
    for (int q = 0; q < K; ++q)
      if (T & (1 << q)) sub[k++] = idx[q];
    lz[T] = cholesky_dk_runtime(s, k, t, sub, LT + T * np, ws);
  }
  lower_inverse(p, LT, Y);
  yz[0] = true;
  for (int Q = 1; Q < NM; ++Q) {
    if (rep[Q] != Q) continue;
    yz[Q] = false;
    for (int e = 0; e < pp; ++e) acc[e] = 0.0;
    for (int T = Q; T != 0; T = (T - 1) & Q) {
      const int R = rep[Q ^ T];
      if (!lz[rep[T]] || !yz[R]) continue;
      yz[Q] = true;
      const double* L = LT + rep[T] * np;
      const double* YR = Y + R * pp;
      for (int i = 0; i < p; ++i)
        for (int k = 0; k <= i; ++k) {
          const double a = L[packed_index(i, k)];
          for (int j = 0; j <= k; ++j) acc[i * p + j] += a * YR[k * p + j];
        }
    }
    if (!yz[Q]) continue;
    double* YQ = Y + Q * pp;
    for (int i = 0; i < p; ++i)
      for (int j = 0; j < p; ++j) {
        double r = 0.0;
        for (int k = j; k <= i; ++k) r += Y[i * p + k] * acc[k * p + j];
        YQ[i * p + j] = j <= i ? -r : 0.0;
      }
  }
  bool nz = false;
  for (int T = 0; T < NM; ++T) nz = nz || (yz[rep[T]] && yz[rep[F ^ T]]);
  if (!nz) return false;
  for (int k = 0; k < np; ++k) out[k] = 0.0;
  for (int T = 0; T < NM; ++T)
    if (yz[rep[T]] && yz[rep[F ^ T]]) add_gram(p, Y + rep[T] * pp, Y + rep[F ^ T] * pp, out);
  return true;
}

}  // namespace detail_pdmat
}  // namespace laplace::pdmat
