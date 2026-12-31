#pragma once

// Normal score and quantile of one random-effect margin (laplace::engine), behind a virtual host
// interface for quadrature_criterion.

#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/math/normal.hpp>

#include <memory>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_marginal_laplace
 * \brief Largest number of parameters of the univariate law of one effect in effect_score_orders.
 * \see effect_score_orders, effect_score, \ref engine
 */
inline constexpr int effect_score_capacity = 4;

/**
 * \ingroup engine_marginal_laplace
 * \brief Normal score \f$z = \Phi^{-1}(F(b; \theta))\f$ of one effect and its derivatives up to total order 3.
 *
 * Parameter-pair indices \f$pq\f$ are packed for \f$p \le q\f$ in lexicographic order.
 * \see effect_score, effect_score_of, \ref engine
 */
struct effect_score_orders {
  double z[4] = {};              ///< \f$\partial^J z / \partial b^J\f$ for \f$J = 0, \dots, 3\f$.
  double z_theta[3][4] = {};     ///< \f$\partial^{J+1} z / (\partial b^J \partial\theta_p)\f$ for \f$J = 0, 1, 2\f$.
  double z_theta2[2][10] = {};   ///< \f$\partial^{J+2} z / (\partial b^J \partial\theta_p \partial\theta_q)\f$ for \f$J = 0, 1\f$.
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Host interface for the quantile and normal-score derivatives of one random effect's univariate law.
 * \see effect_score_of, effect_score_orders, quadrature_effects, \ref engine
 */
class effect_score {
 public:
  /**
   * \ingroup engine_marginal_laplace
   * \brief Virtual destructor.
   */
  virtual ~effect_score() = default;
  /**
   * \ingroup engine_marginal_laplace
   * \brief Number of natural parameters of the effect's law.
   * \return Parameter count, at most effect_score_capacity.
   */
  virtual int n_params() const = 0;
  /**
   * \ingroup engine_marginal_laplace
   * \brief Value \f$b\f$ whose normal score \f$z(b; \theta)\f$ equals `z`.
   * \param theta Natural parameters of the law, `n_params()` doubles.
   * \param z Target normal score.
   * \return Quantile \f$b = F^{-1}(\Phi(z); \theta)\f$.
   */
  virtual double quantile(const double* theta, double z) const = 0;
  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates the normal score \f$z(b; \theta)\f$ and its derivatives to total order 3.
   * \param theta Natural parameters of the law, `n_params()` doubles.
   * \param b Effect value.
   * \param out Populated effect_score_orders.
   */
  virtual void orders(const double* theta, double b, effect_score_orders& out) const = 0;
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Concrete effect_score for a continuous univariate distribution `D`.
 * \tparam D Continuous univariate distribution type with `D::n_params <= effect_score_capacity`.
 * \see effect_score, effect_score_orders, \ref engine
 */
template <class D>
class effect_score_of final : public effect_score {
 public:
  static_assert(D::kind == distrib::distrib_kind::continuous,
                "effect_score_of requires a continuous univariate distribution");
  static_assert(D::n_params <= effect_score_capacity,
                "effect_score_of: distribution has more parameters than effect_score_capacity");

  /**
   * \ingroup engine_marginal_laplace
   * \brief Number of natural parameters of `D`.
   * \return `D::n_params`.
   */
  int n_params() const override { return D::n_params; }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$F^{-1}(\Phi(z); \theta)\f$ from the logarithm of the smaller tail.
   * \param theta Natural parameters of `D`.
   * \param z Target normal score.
   * \return Quantile \f$b\f$ with \f$z(b; \theta) = z\f$.
   */
  double quantile(const double* theta, double z) const override {
    const D law = distrib::distrib_with_params(D{}, theta);
    return z <= 0.0 ? distrib::distrib_quantile_from_log(law, math::log_Phi(z))
                    : distrib::distrib_quantile_from_log_upper(law, math::log_Phi(-z));
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$z(b; \theta)\f$ and its derivatives to total order 3 via distrib_normal_score_orders().
   * \param theta Natural parameters of `D`.
   * \param b Effect value.
   * \param out Output structure receiving the derivatives.
   */
  void orders(const double* theta, double b, effect_score_orders& out) const override {
    const D law = distrib::distrib_with_params(D{}, theta);
    const auto ord = distrib::distrib_normal_score_orders<3>(law, b);
    out = {};
    for (int j = 0; j <= 3; ++j) out.z[j] = ord.z0[j];
    for (int j = 0; j <= 2; ++j)
      for (int p = 0; p < D::n_params; ++p) out.z_theta[j][p] = ord.z1[j][p];
    constexpr int P2 = D::n_params * (D::n_params + 1) / 2;
    for (int j = 0; j <= 1; ++j)
      for (int pq = 0; pq < P2; ++pq) out.z_theta2[j][pq] = ord.z2[j][pq];
  }
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Univariate laws of the random effects of one replicate and their places in the penalty's hyperparameters.
 * \see quadrature_criterion, effect_score, \ref engine
 */
struct quadrature_effects {
  std::vector<std::shared_ptr<const effect_score>> law;  ///< 1 or 2 laws of a replicate's effects, in the penalty's order
  std::vector<int> theta_begin;                          ///< index of the first parameter of each law in the penalty's hyperparameters
  int correlation = -1;                                  ///< index of \f$a\f$ in the penalty's hyperparameters (\f$\rho = \tanh a\f$); \f$-1\f$ for independent effects
};

}  // namespace laplace::engine
