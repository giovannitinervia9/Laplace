// Device-callable primitive functions for compiled formula evaluation (laplace::formula):
//
//   reciprocal_gamma(a)         1/Gamma(a) for a >= 0 (NaN for a < 0)
//   reciprocal_gamma_d1..d6(a)  its derivatives of order 1..6
//   power_derivative(j,k,t,p)   d^(j+k) t^p / dt^j dp^k for j + k <= 6
//   evaluate_primitive(code, u) derivative of order code % 8 of primitive code / 8
#pragma once

#include <Kokkos_Core.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/core/config.hpp>
#include <laplace/formula/program.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/exprel.hpp>
#include <laplace/math/faa_di_bruno.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/special.hpp>

#include <boost/math/special_functions/gamma.hpp>

#include <cstddef>
#include <utility>

namespace laplace::formula {

namespace detail_formula {

// Taylor coefficients c_0..c_36 of g(x) = 1/Gamma(1 + x) = sum_{n=0}^{36} c_n x^n,
// computed with mpmath.
constexpr double reciprocal_gamma_taylor(int n) {
  constexpr double c[37] = {
      0x1.0000000000000p+0,   0x1.2788cfc6fb619p-1,  -0x1.4fcf4026afa2ep-1,  -0x1.5815e8fa27048p-5,
      0x1.5512320b43fbep-3,  -0x1.59af103c34092p-5,  -0x1.3b4af28483e21p-7,   0x1.d919c527f60b2p-8,
     -0x1.317112ce3a2a8p-10, -0x1.c364fe6f1563dp-13,  0x1.0c8a78cd9f9d2p-13, -0x1.51ce8af47eabep-16,
     -0x1.4fad41fc34fbbp-20,  0x1.302509dbc0de3p-20, -0x1.b9986666c225dp-23,  0x1.a44b7ba22d629p-28,
      0x1.57bc3fc384334p-28, -0x1.44b4cedca388fp-30,  0x1.cae7675c18607p-34,  0x1.11d065bfaf067p-37,
     -0x1.0423bac8ca3fbp-38,  0x1.1f20151323cd0p-41, -0x1.72cb88ea5ae6ep-46, -0x1.815f72a05f16fp-48,
      0x1.6198491a83bcdp-50, -0x1.10613dde57a89p-53,  0x1.5e3fee81de0eap-60,  0x1.a0dc770fb8a4ap-60,
     -0x1.0f635344a29eap-62,  0x1.43d79a4b90ce8p-66,  0x1.435a100c67b42p-73, -0x1.f0aee5efb2fccp-73,
      0x1.089cd2aab3897p-75, -0x1.0c11b581fb5bap-79, -0x1.d3919adcde092p-86,  0x1.7165deac7ad6cp-86,
     -0x1.5f78a5e20c673p-89};
  return c[n];
}

// Falling factorial n (n - 1) ... (n - m + 1) times c_n, evaluated at compile time.
constexpr double reciprocal_gamma_deriv_coeff(int n, int m) {
  double f = 1.0;
  for (int i = 0; i < m; ++i) f *= static_cast<double>(n - i);
  return f * reciprocal_gamma_taylor(n);
}

template <int N, int M>
inline constexpr double reciprocal_gamma_coeff_v = reciprocal_gamma_deriv_coeff(N, M);

// Evaluates g^(M)(x) = sum_{n=M}^{36} n(n-1)...(n-M+1) c_n x^(n-M) by Horner's rule
// using compile-time constants so no runtime table is read on the device.
template <int M, std::size_t... I>
LAPLACE_HD_FORCEINLINE double reciprocal_gamma_horner_impl(double x, std::index_sequence<I...>) {
  double acc = reciprocal_gamma_coeff_v<36, M>;
  ((acc = acc * x + reciprocal_gamma_coeff_v<35 - static_cast<int>(I), M>), ...);
  return acc;
}

template <int M>
LAPLACE_HD_FORCEINLINE double reciprocal_gamma_series(double x) {
  return reciprocal_gamma_horner_impl<M>(x, std::make_index_sequence<36 - M>{});
}

template <int K>
LAPLACE_HD double reciprocal_gamma_dk(double a) {
  if (!(a >= 0.0)) return math::detail::quiet_nan();
  if (a <= 1.0) {
    if constexpr (K == 0) {
      return a * reciprocal_gamma_series<0>(a);
    } else {
      return a * reciprocal_gamma_series<K>(a) + static_cast<double>(K) * reciprocal_gamma_series<K - 1>(a);
    }
  }
  if (a <= 2.0) {
    return reciprocal_gamma_series<K>(a - 1.0);
  }
  const double r = (a <= 170.0) ? (1.0 / boost::math::tgamma(a, math::detail::boost_policy()))
                                : math::exp(-math::lgamma(a));
  if constexpr (K == 0) {
    return r;
  } else {
    const double ones[7] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double x[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int i = 1; i <= K; ++i) x[i] = -math::polygamma(i - 1, a);
    if constexpr (K == 1) {
      return r * math::chain_rule_d1(ones, x);
    } else if constexpr (K == 2) {
      return r * math::chain_rule_d2(ones, x);
    } else if constexpr (K == 3) {
      return r * math::chain_rule_d3(ones, x);
    } else if constexpr (K == 4) {
      return r * math::chain_rule_d4(ones, x);
    } else if constexpr (K == 5) {
      return r * math::chain_rule_d5(ones, x);
    } else {
      return r * math::chain_rule_d6(ones, x);
    }
  }
}

}  // namespace detail_formula

/**
 * \ingroup formula_primitives
 * \brief Reciprocal gamma function, \f$f(a) = 1 / \Gamma(a)\f$.
 *
 * Evaluates \f$1 / \Gamma(a)\f$ for \f$a \ge 0\f$ with \f$f(0) = 0\f$, and returns
 * quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$1 / \Gamma(a)\f$.
 *
 * \see reciprocal_gamma_d1()
 */
LAPLACE_HD double reciprocal_gamma(double a) { return detail_formula::reciprocal_gamma_dk<0>(a); }

/**
 * \ingroup formula_primitives
 * \brief First derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}}{\mathrm{d}a} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma(), reciprocal_gamma_d2()
 */
LAPLACE_HD double reciprocal_gamma_d1(double a) { return detail_formula::reciprocal_gamma_dk<1>(a); }

/**
 * \ingroup formula_primitives
 * \brief Second derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}^2}{\mathrm{d}a^2} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma_d1(), reciprocal_gamma_d3()
 */
LAPLACE_HD double reciprocal_gamma_d2(double a) { return detail_formula::reciprocal_gamma_dk<2>(a); }

/**
 * \ingroup formula_primitives
 * \brief Third derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}^3}{\mathrm{d}a^3} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma_d2(), reciprocal_gamma_d4()
 */
LAPLACE_HD double reciprocal_gamma_d3(double a) { return detail_formula::reciprocal_gamma_dk<3>(a); }

/**
 * \ingroup formula_primitives
 * \brief Fourth derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}^4}{\mathrm{d}a^4} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma_d3(), reciprocal_gamma_d5()
 */
LAPLACE_HD double reciprocal_gamma_d4(double a) { return detail_formula::reciprocal_gamma_dk<4>(a); }

/**
 * \ingroup formula_primitives
 * \brief Fifth derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}^5}{\mathrm{d}a^5} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma_d4(), reciprocal_gamma_d6()
 */
LAPLACE_HD double reciprocal_gamma_d5(double a) { return detail_formula::reciprocal_gamma_dk<5>(a); }

/**
 * \ingroup formula_primitives
 * \brief Sixth derivative of \f$1 / \Gamma(a)\f$.
 *
 * \param a Real argument \f$a \ge 0\f$.
 * \return The value of \f$\frac{\mathrm{d}^6}{\mathrm{d}a^6} (1 / \Gamma(a))\f$, or quiet NaN for \f$a < 0\f$ or NaN.
 *
 * \see reciprocal_gamma_d5()
 */
LAPLACE_HD double reciprocal_gamma_d6(double a) { return detail_formula::reciprocal_gamma_dk<6>(a); }

/**
 * \ingroup formula_primitives
 * \brief Mixed partial derivative \f$\frac{\partial^{j+k}}{\partial t^j \partial p^k} t^p\f$.
 *
 * Evaluates \f$t^{p-j} \sum_{i=0}^{\min(j, k)} \binom{k}{i} q_i (\log t)^{k-i}\f$, where
 * \f$q_i\f$ is the \f$i\f$-th derivative in \f$p\f$ of the falling factorial
 * \f$p(p-1)\cdots(p-j+1)\f$, with right-hand limits at \f$t = 0\f$.
 *
 * \param j Derivative order in the base \f$t\f$.
 * \param k Derivative order in the exponent \f$p\f$, with \f$j + k \le 6\f$.
 * \param t Base argument.
 * \param p Exponent argument.
 * \return The mixed partial derivative, or quiet NaN when undefined or on NaN inputs.
 *
 * \see power_code()
 */
LAPLACE_HD double power_derivative(int j, int k, double t, double p) {
  if (t != t || p != p || j < 0 || k < 0 || j + k > formula_max_order) {
    return math::detail::quiet_nan();
  }

  // Coefficients c[i] = [e^i] prod_{m=0}^{j-1} (p - m + e).
  double c[7] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int m = 0; m < j; ++m) {
    const double factor = p - static_cast<double>(m);
    for (int i = m + 1; i >= 1; --i) {
      c[i] = c[i] * factor + c[i - 1];
    }
    c[0] *= factor;
  }

  // a[i] = C(k, i) * q_i = C(k, i) * i! * c[i] = k(k-1)...(k-i+1) * c[i].
  const int n = (j < k) ? j : k;
  double a[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double mult = 1.0;
  for (int i = 0; i <= n; ++i) {
    a[i] = mult * c[i];
    mult *= static_cast<double>(k - i);
  }

  if (t == 0.0) {
    const double dj = static_cast<double>(j);
    if (p > dj) return 0.0;
    int lead = -1;
    for (int i = 0; i <= n; ++i) {
      if (a[i] != 0.0) {
        lead = i;
        break;
      }
    }
    if (lead < 0) return 0.0;
    if (p == dj && k == lead) return a[lead];
    const bool neg = (a[lead] < 0.0) != (((k - lead) & 1) != 0);
    return neg ? -math::detail::pos_inf() : math::detail::pos_inf();
  }

  const double w = Kokkos::pow(t, p - static_cast<double>(j));
  if (k == 0) return a[0] * w;
  if (w == 0.0) return 0.0;

  const double L = math::log(t);
  double s = a[0];
  for (int i = 1; i <= k; ++i) {
    s = s * L + (i <= n ? a[i] : 0.0);
  }
  return w * s;
}

namespace detail_formula {

template <int K>
LAPLACE_HD double primitive_dk(formula_primitive p, double u) {
  namespace ds = bijector::detail_scalar;
  switch (p) {
    case formula_primitive::plogis:
      return ds::logit_inv<K>(u);
    case formula_primitive::pnorm:
      if constexpr (K == 0) {
        return math::Phi(u);
      } else {
        return math::detail::quiet_nan();
      }
    case formula_primitive::pgumbel:
      return ds::loglog_inv<K>(u);
    case formula_primitive::pcloglog:
      return ds::cloglog_inv<K>(u);
    case formula_primitive::tanh:
      return ds::atanh_inv<K>(u);
    case formula_primitive::softplus: {
      const auto b = bijector::scalar_bijector::softplus(1.0);
      if constexpr (K == 0) {
        return b.inverse(u);
      } else if constexpr (K == 1) {
        return b.inverse_d1(u);
      } else if constexpr (K == 2) {
        return b.inverse_d2(u);
      } else if constexpr (K == 3) {
        return b.inverse_d3(u);
      } else if constexpr (K == 4) {
        return b.inverse_d4(u);
      } else if constexpr (K == 5) {
        return b.inverse_d5(u);
      } else {
        return b.inverse_d6(u);
      }
    }
    case formula_primitive::lgamma:
      if constexpr (K == 0) {
        return math::lgamma(u);
      } else {
        return math::polygamma(K - 1, u);
      }
    case formula_primitive::exprel:
      if constexpr (K == 0) {
        return math::exprel(u);
      } else if constexpr (K == 1) {
        return math::exprel_d1(u);
      } else if constexpr (K == 2) {
        return math::exprel_d2(u);
      } else if constexpr (K == 3) {
        return math::exprel_d3(u);
      } else if constexpr (K == 4) {
        return math::exprel_d4(u);
      } else if constexpr (K == 5) {
        return math::exprel_d5(u);
      } else {
        return math::exprel_d6(u);
      }
    case formula_primitive::reciprocal_gamma:
      if constexpr (K == 0) {
        return reciprocal_gamma(u);
      } else if constexpr (K == 1) {
        return reciprocal_gamma_d1(u);
      } else if constexpr (K == 2) {
        return reciprocal_gamma_d2(u);
      } else if constexpr (K == 3) {
        return reciprocal_gamma_d3(u);
      } else if constexpr (K == 4) {
        return reciprocal_gamma_d4(u);
      } else if constexpr (K == 5) {
        return reciprocal_gamma_d5(u);
      } else {
        return reciprocal_gamma_d6(u);
      }
  }
  return math::detail::quiet_nan();
}

}  // namespace detail_formula

/**
 * \ingroup formula_primitives
 * \brief Evaluates a formula primitive or one of its derivatives.
 *
 * Dispatches on the encoded primitive `code / 8` and derivative order `code % 8`
 * in \f$\{0, \dots, 6\}\f$.
 *
 * \param code Encoded primitive and derivative order from primitive_code().
 * \param u Real argument.
 * \return The primitive or derivative value, or quiet NaN if `code` is invalid.
 *
 * \see primitive_code(), formula_primitive
 */
LAPLACE_HD double evaluate_primitive(int code, double u) {
  if (code < 0) return math::detail::quiet_nan();
  const auto p = static_cast<formula_primitive>(code / 8);
  switch (code % 8) {
    case 0: return detail_formula::primitive_dk<0>(p, u);
    case 1: return detail_formula::primitive_dk<1>(p, u);
    case 2: return detail_formula::primitive_dk<2>(p, u);
    case 3: return detail_formula::primitive_dk<3>(p, u);
    case 4: return detail_formula::primitive_dk<4>(p, u);
    case 5: return detail_formula::primitive_dk<5>(p, u);
    case 6: return detail_formula::primitive_dk<6>(p, u);
    default: return math::detail::quiet_nan();
  }
}

}  // namespace laplace::formula
