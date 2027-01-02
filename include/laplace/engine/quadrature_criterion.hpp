#pragma once

// The marginal criterion by adaptive Gauss-Hermite quadrature for one or two random effects per group
// (laplace::engine), with its exact gradient and Hessian on the host.

#include <laplace/core/config.hpp>
#include <laplace/engine/effect_scores.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/unit_scores.hpp>
#include <laplace/engine/unit_values.hpp>
#include <laplace/math/gauss_hermite_points.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_marginal_laplace
 * \brief Counters specific to quadrature_criterion: non-finite points, non-positive-definite precisions, and point passes.
 * \see quadrature_criterion, \ref engine
 */
struct quadrature_counts {
  long not_finite = 0;             ///< evaluations refused as \f$+\infty\f$ because a quadrature point or log-integrand was not finite
  long not_positive_definite = 0;  ///< evaluations refused as \f$+\infty\f$ because \f$P_g\f$ was not positive definite or not finite
  long point_passes = 0;           ///< calls to row_model_unit_law_values() at quadrature points
};

/**
 * \ingroup engine_marginal_laplace
 * \brief Marginal criterion by adaptive Gauss-Hermite quadrature for one or two random effects per group, with exact
 *        gradient and Hessian.
 *
 * For a single-grouping model with \f$G\f$ replicates of \f$q \in \{1, 2\}\f$ random effects, the inner mode
 * \f$\hat x(u)\f$ is found by laplace_marginal_criterion, where the penalty is minus the log-density of the normal
 * scores \f$z(b; \theta)\f$ without the Jacobian of the transformation from \f$z\f$ to \f$b\f$. For each replicate
 * \f$g\f$, the quadrature in normal-score space is centred at \f$m_g = z(\hat b_g; \theta)\f$ with width given by the
 * lower-triangular factor \f$C_g\f$ satisfying \f$C_g C_g^\top = P_g^{-1}\f$, where
 * \f[
 *   P_g = D_g (I_g + H_g) D_g, \qquad (D_g)_{ii} = \left(\frac{\partial z_i}{\partial b_i}(\hat b_{g,i})\right)^{-1},
 * \f]
 * \f$I_g\f$ is the observed row information and \f$H_g\f$ the second derivative of the penalty, both in the effects \f$b\f$
 * of the replicate at the mode. \f$P_g\f$ is then minus the second derivative at the mode, in \f$z\f$, of what is integrated,
 * and is positive definite where the mode is a proper one. With the expected information \f$P_g = S^{-1} + D_g I_g D_g\f$,
 * where \f$S^{-1}\f$ is the precision of the normal scores. With product Gauss-Hermite points \f$X_k\f$, weights \f$\Omega_k\f$ summing to
 * \f$1\f$, \f$s_k = \tfrac12 \lVert X_k \rVert^2\f$, \f$z_{gk} = m_g + C_g X_k\f$, \f$b_{gk} = z^{-1}(z_{gk}; \theta)\f$,
 * and \f$E_{gk} = \log \Omega_k + L_{gk} - P(b_{gk}; \theta) + s_k\f$, the criterion is
 * \f[
 *   V(u) = \sum_{g=1}^{G} \left[ \frac{1}{2} \log\det P_g - \log\sum_k e^{E_{gk}} \right] - G \frac{q}{2} \log(2\pi).
 * \f]
 * When the observed information is used, \f$P_g\f$ may fail to be positive definite; the criterion then returns
 * \f$+\infty\f$ and increments quadrature_counts::not_positive_definite.
 *
 * The class is a laplace_marginal_criterion: what that class says of the inner fit, of its mode and of the curvature there
 * holds here too. Until integrate_by_points() is called every member answers as that class does, so a program that chooses
 * the approximation at run time names one type. The members that this class declares again are not virtual: call them on an
 * object of this type.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \see laplace_marginal_criterion, quadrature_effects, quadrature_counts, \ref engine
 */
template <class List>
class quadrature_criterion : public laplace_marginal_criterion<List> {
  using base_type = laplace_marginal_criterion<List>;

 public:
  /**
   * \ingroup engine_marginal_laplace
   * \brief Outer curvature matrix type exposed to `optimizers::curvature_objective`.
   */
  using curvature_type = optimizers::dense_curvature_matrix;

  /**
   * \ingroup engine_marginal_laplace
   * \brief Deleted: the criterion keeps the address of the model, so a temporary model does not compile.
   */
  quadrature_criterion(const row_model&&, std::vector<penalty_term>, std::vector<penalty_hyperparameter>,
                       std::vector<int>, std::vector<int>, std::vector<double>,
                       optimizers::newton_optimizer<> = {}) = delete;

  /**
   * \ingroup engine_marginal_laplace
   * \brief Builds the criterion, by the Laplace approximation until integrate_by_points() is called.
   *
   * The arguments and the refusals are those of laplace_marginal_criterion.
   * \param m Built model (must outlive the criterion).
   * \param penalties Penalty terms.
   * \param hyper One per outer hyperparameter.
   * \param outer_coordinates Coordinates estimated on the criterion (\f$\psi\f$), held in the inner fit.
   * \param fixed Coordinates held at their value in `x0` and not estimated.
   * \param x0 Start of the first inner fit, length \f$N\f$.
   * \param inner_newton Options of the inner Newton fits.
   */
  quadrature_criterion(const row_model& m, std::vector<penalty_term> penalties,
                       std::vector<penalty_hyperparameter> hyper, std::vector<int> outer_coordinates,
                       std::vector<int> fixed, std::vector<double> x0, optimizers::newton_optimizer<> inner_newton = {})
      : base_type(m, std::move(penalties), hyper, outer_coordinates, fixed, std::move(x0), inner_newton),
        model_(&m), hyper_(std::move(hyper)), psi_(std::move(outer_coordinates)), fixed_(std::move(fixed)) {}

  /**
   * \ingroup engine_marginal_laplace
   * \brief Integrates the effects of each group by Gauss-Hermite points from now on.
   *
   * The penalty of the criterion must be minus the log-density of the normal scores \f$z(b; \theta)\f$, without the change
   * of variable from \f$z\f$ to \f$b\f$. Throws `std::invalid_argument`, and leaves the criterion as it was, if `points`
   * is outside `[1, math::quad::gauss_hermite_most_points]`, if there is not exactly one smooth penalty term without
   * criterion term or `design_coefficients` of dimension 1 or 2 matching `effects`, if `effects.correlation >= 0` with one
   * effect, if the model has a recursion, a latent class, coordinate charts, a multivariate distribution, a response through
   * a node, or other than one grouping, or if the replicates do not partition the non-held coordinates within single groups.
   *
   * \param effects Marginal normal-score laws and hyperparameter offsets of the replicate's effects.
   * \param points Gauss-Hermite points per effect, in `[1, math::quad::gauss_hermite_most_points]`.
   * \param information Information used in \f$P_g\f$ (`observed` or `expected`).
   */
  void integrate_by_points(quadrature_effects effects, int points,
                           marginal_determinant_information information = marginal_determinant_information::observed) {
    validate(*model_, base_type::inner().penalties().terms(), psi_, fixed_, effects, points, information);
    effects_ = std::move(effects), points_ = points, information_ = information;
    level_ = -1, u_last_.clear();
    init_layout();
    sync_counts();
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Sets the iteration budget of every inner fit and drops the cached evaluation.
   * \param n Iteration budget, at least 1.
   */
  void set_inner_iteration_budget(int n) {
    base_type::set_inner_iteration_budget(n);
    level_ = -1, u_last_.clear();
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Chooses the optimizer of every inner fit and drops the cached evaluation.
   * \param options As for laplace_marginal_criterion::set_inner_optimizer().
   */
  void set_inner_optimizer(const inner_optimizer_options& options) {
    base_type::set_inner_optimizer(options);
    level_ = -1, u_last_.clear();
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Sets the curvature of the steps of every inner fit and drops the cached evaluation.
   * \param curvature As for laplace_marginal_criterion::set_inner_curvature().
   */
  void set_inner_curvature(row_curvature curvature) {
    base_type::set_inner_curvature(curvature);
    level_ = -1, u_last_.clear();
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Whether a finite evaluation is held and the mode finder also holds a point.
   * \return `true` when the last value was finite.
   */
  bool has_point() const {
    return base_type::has_point() && (points_ == 0 || (level_ >= 0 && std::isfinite(V_)));
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Last outer vector evaluated.
   * \return Outer coordinate vector; empty when no evaluation is held.
   */
  const std::vector<double>& last_outer_point() const {
    return points_ == 0 ? base_type::last_outer_point() : u_last_;
  }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Number of Gauss-Hermite points per effect.
   * \return Point count, 0 with the Laplace approximation.
   */
  int points() const { return points_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Quadrature-specific counters.
   * \return Const reference to quadrature_counts.
   */
  const quadrature_counts& quadrature_count() const { return qcounts_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Counts of the mode finder with `evaluations[0..2]` replaced by those of this criterion.
   * \return Const reference to marginal_criterion_counts.
   */
  const marginal_criterion_counts& counts() const { return points_ == 0 ? base_type::counts() : counts_; }
  /**
   * \ingroup engine_marginal_laplace
   * \brief Record of the last finite outer Hessian computed.
   * \return Const reference to outer_hessian_record.
   */
  const outer_hessian_record& last_outer_hessian() const {
    return points_ == 0 ? base_type::last_outer_hessian() : record_;
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$, returning \f$+\infty\f$ when the inner fit fails, \f$P_g\f$ is not positive
   *        definite, or a quadrature point or log-integrand is not finite.
   * \param u Outer coordinate vector of length `n_outer()`.
   * \return Criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value(const optimizers::optimizer_point& u) {
    if (points_ == 0) return base_type::value(u);
    ++eval_counts_[0];
    evaluate(u, 0);
    sync_counts();
    return V_;
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$ and writes its exact gradient into `g`.
   * \param u Outer coordinate vector of length `n_outer()`.
   * \param g Writable host vector of length `n_outer()` receiving \f$\nabla V(u)\f$.
   * \return Criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value_gradient(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g) {
    if (points_ == 0) return base_type::value_gradient(u, g);
    if (base_type::n_outer() == 0) return value(u);
    // ponytail: the gradient alone would need one pass of order 3; add it if an optimizer without curvature is used
    ++eval_counts_[1];
    evaluate(u, 2);
    sync_counts();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int a = 0; a < base_type::n_outer(); ++a) g(a) = std::isfinite(V_) ? grad_[a] : nan;
    return V_;
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Evaluates \f$V(u)\f$, its exact gradient `g`, and its exact dense Hessian `H`.
   * \param u Outer coordinate vector of length `n_outer()`.
   * \param g Writable host vector of length `n_outer()` receiving \f$\nabla V(u)\f$.
   * \param H Dense outer curvature matrix of size `n_outer()` by `n_outer()` receiving \f$\nabla^2 V(u)\f$.
   * \return Criterion value \f$V(u)\f$, or \f$+\infty\f$.
   */
  double value_gradient_curvature(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g,
                                  curvature_type& H) {
    if (points_ == 0) return base_type::value_gradient_curvature(u, g, H);
    if (base_type::n_outer() == 0) return value(u);
    ++eval_counts_[2];
    evaluate(u, 2);
    sync_counts();
    const int A = base_type::n_outer();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int a = 0; a < A; ++a) {
      g(a) = std::isfinite(V_) ? grad_[a] : nan;
      for (int b = 0; b < A; ++b) H(a, b) = std::isfinite(V_) ? hess_[a + A * b] : nan;
    }
    return V_;
  }

  /**
   * \ingroup engine_marginal_laplace
   * \brief Groups whose points stand around a mode that is not their highest, at the last evaluation.
   *
   * The rows and the density of the normal scores are read on a grid of the scores, from -6 to 6: by 1/4 with one effect a
   * group, by 1 with two. A group with a point of the grid above its mode is counted, and `point`, when given, receives the
   * coordinates with the effects of these groups at their best point of the grid, from which an inner fit reaches the higher
   * mode. A higher mode narrower than the grid can be missed.
   * \param point Coordinate vector to fill, or null.
   * \return The number of these groups; 0 when no evaluation by points is held.
   */
  int groups_at_a_lower_mode(std::vector<double>* point = nullptr) {
    if (points_ == 0 || !has_point()) return 0;
    const auto& xhat = base_type::inner_point();
    const auto& pen = base_type::inner().penalties();
    const auto& reps = pen.terms()[0].replicates;
    const auto& theta = pen.theta(0);
    auto& pe = pen.evaluator(0);
    std::vector<double> best(static_cast<std::size_t>(G_)), xk = xhat, top = xhat;
    std::vector<vec2> b(static_cast<std::size_t>(G_));
    const auto log_joint = [&](std::vector<double>& L) {
      ++qcounts_.point_passes;
      const unit_law_values uv = row_model_unit_law_values<List>(*model_, xk);
      L.assign(static_cast<std::size_t>(G_), 0.0);
      for (int u = 0; u < uv.n_units; ++u)
        if (unit_rep_[u] >= 0) L[unit_rep_[u]] += unit_weight_[u] * uv.log_density[u];
      for (int g = 0; g < G_; ++g) L[g] -= pe.value(b[g].data());
    };
    for (int g = 0; g < G_; ++g) b[g] = effects_at_mode(g);
    log_joint(best);
    std::vector<double> L;
    std::vector<char> higher(static_cast<std::size_t>(G_), 0);
    const int side = q_ == 1 ? 49 : 13;
    const double step = 12.0 / (side - 1);
    for (int k = 0; k < (q_ == 1 ? side : side * side); ++k) {
      const double z[2] = {-6.0 + step * (k % side), -6.0 + step * (k / side)};
      for (int g = 0; g < G_; ++g)
        for (int i = 0; i < q_; ++i)
          xk[reps[g][i]] = b[g][i] = effects_.law[i]->quantile(theta.data() + effects_.theta_begin[i], z[i]);
      log_joint(L);
      for (int g = 0; g < G_; ++g)
        if (std::isfinite(L[g]) && L[g] > best[g] + 1e-6) {
          best[g] = L[g], higher[g] = 1;
          for (int i = 0; i < q_; ++i) top[reps[g][i]] = b[g][i];
        }
    }
    const int count = static_cast<int>(std::count(higher.begin(), higher.end(), char(1)));
    if (count > 0 && point != nullptr) *point = std::move(top);
    return count;
  }

 private:
  using mat2 = std::array<std::array<double, 2>, 2>;
  using vec2 = std::array<double, 2>;

  const row_model* model_;
  std::vector<penalty_hyperparameter> hyper_;
  std::vector<int> psi_, fixed_;
  quadrature_effects effects_;
  int points_ = 0;  // 0: the Laplace approximation of the base
  marginal_determinant_information information_ = marginal_determinant_information::observed;

  int q_ = 0;
  int G_ = 0;
  int M_ = 0;
  std::vector<vec2> X_;
  std::vector<double> log_omega_;
  std::vector<double> sk_;
  std::vector<int> coord_rep_;
  std::vector<int> coord_slot_;
  std::vector<int> coord_psi_;
  std::vector<int> unit_rep_;
  std::vector<double> unit_weight_;
  std::vector<int> sorted_rep_;
  std::vector<double> sorted_weight_;
  std::vector<std::array<std::array<int, 2>, 2>> info_pos_;

  // cached evaluation state
  std::vector<double> u_last_;
  int level_ = -1;
  double V_ = 0.0;
  std::vector<double> grad_, hess_;
  long eval_counts_[3] = {0, 0, 0};
  quadrature_counts qcounts_{};
  marginal_criterion_counts counts_{};
  outer_hessian_record record_{};

  // kept from the value evaluation for the derivatives
  std::vector<mat2> I_g_, P_g_, C_g_;
  std::vector<vec2> m_g_, D_g_;
  std::vector<std::array<effect_score_orders, 2>> mode_ord_;
  std::vector<vec2> b_gk_;     // G * M
  std::vector<double> p_gk_;   // G * M
  std::vector<vec2> b_row_gk_;  // G * M: the effect at which the rows are read, b_gk_ but where a parameter overflows

  static int pair_index(int a, int b, int n) { return a * n - a * (a - 1) / 2 + (b - a); }

  static int pack_pair(int p, int r, int np) {
    if (p > r) std::swap(p, r);
    return p * np - p * (p - 1) / 2 + (r - p);
  }

  static void validate(const row_model& m, const std::vector<penalty_term>& penalties,
                                   const std::vector<int>& outer_coordinates, const std::vector<int>& fixed,
                                   const quadrature_effects& effects, int points,
                                   marginal_determinant_information information) {
    const std::string who = "quadrature_criterion: ";
    if (points < 1 || points > math::quad::gauss_hermite_most_points)
      throw std::invalid_argument(who + "points must be between 1 and " +
                                  std::to_string(math::quad::gauss_hermite_most_points));
    if (penalties.size() != 1 || !penalties[0].penalty)
      throw std::invalid_argument(who + "requires exactly one penalty term");
    const auto& term = penalties[0];
    const auto& pen = *term.penalty;
    const int q = pen.dim();
    if (q != 1 && q != 2)
      throw std::invalid_argument(who + "the penalty dimension must be 1 or 2");
    if (static_cast<int>(effects.law.size()) != q)
      throw std::invalid_argument(who + "effects.law must have length equal to the penalty dimension");
    if (static_cast<int>(effects.theta_begin.size()) != q)
      throw std::invalid_argument(who + "effects.theta_begin must have length equal to the penalty dimension");
    for (int i = 0; i < q; ++i) {
      if (!effects.law[i]) throw std::invalid_argument(who + "an empty effect_score in effects.law");
      if (effects.theta_begin[i] < 0 || effects.theta_begin[i] + effects.law[i]->n_params() > pen.theta_size())
        throw std::invalid_argument(who + "effects.theta_begin out of range of the penalty hyperparameters");
    }
    if (!term.design_coefficients.empty())
      throw std::invalid_argument(who + "a penalty with design_coefficients is not supported");
    if (pen.has_criterion_term())
      throw std::invalid_argument(who + "a penalty with a criterion term is not supported");
    if (pen.kinks() != penalty::penalty_kink_geometry::none)
      throw std::invalid_argument(who + "a penalty with kinks is not supported");
    if (effects.correlation >= 0 && q == 1)
      throw std::invalid_argument(who + "correlation requires two effects per replicate");
    if (effects.correlation < -1 || effects.correlation >= pen.theta_size())
      throw std::invalid_argument(who + "effects.correlation out of range of the penalty hyperparameters");
    if (m.rec.n_series > 0)
      throw std::invalid_argument(who + "a model with a recursion is not supported");
    if (m.latent.n_classes > 0)
      throw std::invalid_argument(who + "a model with a latent class per group is not supported");
    if (!m.chart_instances.empty())
      throw std::invalid_argument(who + "a model with coordinate charts is not supported");
    if (detail_rows::model_distrib_is_vector<List>(m))
      throw std::invalid_argument(who + "a model with a multivariate distribution is not supported");
    if (m.view.has_response)
      throw std::invalid_argument(who + "a model with a response through a node is not supported");
    if (m.view.n_groupings != 1)
      throw std::invalid_argument(who + "the model must have exactly one grouping");
    if (information == marginal_determinant_information::expected)
      detail_rows::check_expected_information<List>(m, "quadrature_criterion");

    const int N = m.n_coordinates();
    std::vector<int> held(static_cast<std::size_t>(N), 0);
    for (int c : outer_coordinates) {
      if (c < 0 || c >= N) throw std::invalid_argument(who + "an outer coordinate outside [0, N)");
      held[c] = 1;
    }
    for (int c : fixed) {
      if (c < 0 || c >= N) throw std::invalid_argument(who + "a fixed coordinate outside [0, N)");
      held[c] = 1;
    }
    const int ng = m.view.n_global;
    const int w = m.view.group_width;
    const int n_groups = m.view.n_groups;
    std::vector<int> rep_count(static_cast<std::size_t>(N), 0);
    std::vector<int> group_seen(static_cast<std::size_t>(n_groups), 0);
    for (const auto& rep : term.replicates) {
      if (static_cast<int>(rep.size()) != q)
        throw std::invalid_argument(who + "a replicate has the wrong length");
      int grp = -1;
      for (int i = 0; i < q; ++i) {
        const int c = rep[i];
        if (c < 0 || c >= N) throw std::invalid_argument(who + "a replicate coordinate outside [0, N)");
        if (held[c]) throw std::invalid_argument(who + "a replicate coordinate is held");
        if (c < ng || w <= 0)
          throw std::invalid_argument(who + "a replicate coordinate does not belong to a group");
        const int g = (c - ng) / w;
        if (g < 0 || g >= n_groups)
          throw std::invalid_argument(who + "a replicate coordinate is outside the grouping");
        if (i == 0) grp = g;
        else if (g != grp)
          throw std::invalid_argument(who + "the coordinates of a replicate must belong to one group");
        ++rep_count[c];
      }
      if (group_seen[grp]++)
        throw std::invalid_argument(who + "two replicates belong to the same group");
    }
    for (int c = 0; c < N; ++c) {
      if (!held[c] && rep_count[c] != 1)
        throw std::invalid_argument(who + "every non-held coordinate must appear in exactly one replicate");
    }
  }

  void init_layout() {
    const auto& term = base_type::inner().penalties().terms()[0];
    q_ = static_cast<int>(effects_.law.size());
    G_ = static_cast<int>(term.replicates.size());

    const auto gh = math::quad::gauss_hermite_points(points_);
    M_ = (q_ == 1) ? points_ : points_ * points_;
    X_.resize(static_cast<std::size_t>(M_));
    log_omega_.resize(static_cast<std::size_t>(M_));
    sk_.resize(static_cast<std::size_t>(M_));
    if (q_ == 1) {
      for (int k = 0; k < points_; ++k) {
        X_[k] = {gh.point[k], 0.0};
        log_omega_[k] = std::log(gh.weight[k]);
        sk_[k] = 0.5 * gh.point[k] * gh.point[k];
      }
    } else {
      for (int k0 = 0, k = 0; k0 < points_; ++k0)
        for (int k1 = 0; k1 < points_; ++k1, ++k) {
          X_[k] = {gh.point[k0], gh.point[k1]};
          log_omega_[k] = std::log(gh.weight[k0] * gh.weight[k1]);
          sk_[k] = 0.5 * (gh.point[k0] * gh.point[k0] + gh.point[k1] * gh.point[k1]);
        }
    }

    const int N = model_->n_coordinates();
    coord_rep_.assign(static_cast<std::size_t>(N), -1);
    coord_slot_.assign(static_cast<std::size_t>(N), -1);
    coord_psi_.assign(static_cast<std::size_t>(N), -1);
    for (std::size_t r = 0; r < psi_.size(); ++r) coord_psi_[psi_[r]] = static_cast<int>(r);

    std::vector<int> group_to_rep(static_cast<std::size_t>(model_->view.n_groups), -1);
    const int ng = model_->view.n_global, w = model_->view.group_width;
    for (int g = 0; g < G_; ++g) {
      const auto& rep = term.replicates[g];
      const int grp = (rep[0] - ng) / w;
      group_to_rep[grp] = g;
      for (int i = 0; i < q_; ++i) {
        coord_rep_[rep[i]] = g;
        coord_slot_[rep[i]] = i;
      }
    }

    info_pos_.assign(static_cast<std::size_t>(G_), {{{-1, -1}, {-1, -1}}});
    for (std::size_t pos = 0; pos < model_->information_row.size(); ++pos) {
      const int r = model_->information_row[pos], c = model_->information_column[pos];
      if (coord_rep_[r] >= 0 && coord_rep_[r] == coord_rep_[c]) {
        const int g = coord_rep_[r], i = coord_slot_[r], j = coord_slot_[c];
        info_pos_[g][i][j] = info_pos_[g][j][i] = static_cast<int>(pos);
      }
    }

    const int n_sorted = model_->view.n;
    const int n_data = model_->n_data_units();
    unit_rep_.assign(static_cast<std::size_t>(n_data), -1);
    unit_weight_.assign(static_cast<std::size_t>(n_data), 1.0);
    sorted_rep_.assign(static_cast<std::size_t>(n_sorted), -1);
    sorted_weight_.assign(static_cast<std::size_t>(n_sorted), 1.0);

    const auto h_bb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), model_->view.block_begin);
    const auto h_be = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), model_->view.block_end);
    const auto h_bg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), model_->view.block_groups);
    Kokkos::View<double*, Kokkos::HostSpace> h_w;
    if (model_->view.has_weight) h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), model_->view.weight);
    for (int b = 0; b < model_->view.n_blocks; ++b) {
      const int grp = h_bg(b, 0);
      const int g = (grp >= 0 && grp < model_->view.n_groups) ? group_to_rep[grp] : -1;
      for (int p = h_bb(b); p < h_be(b); ++p) {
        const double wt = model_->view.has_weight ? h_w(p) : 1.0;
        sorted_rep_[p] = g;
        sorted_weight_[p] = wt;
        const int u = model_->order[p];
        if (u >= 0 && u < n_data) {
          unit_rep_[u] = g;
          unit_weight_[u] = wt;
        }
      }
    }
  }

  void sync_counts() {
    counts_ = base_type::counts();
    for (int k = 0; k < 3; ++k) counts_.evaluations[k] = eval_counts_[k];
  }

  void evaluate(const optimizers::optimizer_point& u, int level) {
    if (base_type::stop_requested()) {
      V_ = std::numeric_limits<double>::infinity();
      level_ = -1;
      u_last_.clear();
      return;
    }
    const int A = base_type::n_outer();
    bool same = level_ >= 0 && static_cast<int>(u_last_.size()) == A;
    for (int a = 0; same && a < A; ++a) same = u(a) == u_last_[a];
    if (same && level_ >= level) return;
    if (!same) {
      u_last_.assign(u.data(), u.data() + A);
      level_ = 0;
      const double vm = base_type::value(u);
      if (!std::isfinite(vm) || base_type::stop_requested()) {
        V_ = vm;
        if (base_type::stop_requested() || !base_type::has_point()) {
          level_ = -1;
          u_last_.clear();
        }
        return;
      }
      if (!mode_orders()) return;
      if (!point_values()) return;
    }
    if (level >= 2 && std::isfinite(V_)) {
      compute_derivatives();
    }
    level_ = std::max(level_, level);
  }

  // Row information I_g, normal-score orders at the mode, precision P_g and factor C_g.
  bool mode_orders() {
    const int N = model_->n_coordinates();
    const auto& xhat = base_type::inner_point();
    row_model_view::dview xd("laplace::engine::quad_xhat", N);
    {
      auto hx = Kokkos::create_mirror_view(xd);
      for (int j = 0; j < N; ++j) hx(j) = xhat[j];
      Kokkos::deep_copy(xd, hx);
    }
    row_assembly as;
    const row_quantity rq = information_ == marginal_determinant_information::observed
                                ? row_quantity::observed_information
                                : row_quantity::expected_information;
    assemble_row_model<List>(*model_, xd, rq, as);

    const auto& pen = base_type::inner().penalties();
    const auto& reps = pen.terms()[0].replicates;
    const auto& theta = pen.theta(0);

    // The observed information takes the curvature of the penalty in b, which has that of the map from z to b; the
    // expected one takes the precision of the normal scores alone.
    const bool exact = information_ == marginal_determinant_information::observed;
    auto& pe = pen.evaluator(0);
    std::vector<double> buf(static_cast<std::size_t>(std::max(pe.tensor_size(2), 1)));

    mat2 R = {};
    if (!exact) R[0][0] = R[1][1] = 1.0;
    if (!exact && q_ == 2 && effects_.correlation >= 0) {
      const double a = theta[effects_.correlation];
      R[0][0] = R[1][1] = 0.5 * (1.0 + std::cosh(2.0 * a));
      R[0][1] = R[1][0] = -0.5 * std::sinh(2.0 * a);
    }

    I_g_.assign(static_cast<std::size_t>(G_), {});
    P_g_.assign(static_cast<std::size_t>(G_), {});
    C_g_.assign(static_cast<std::size_t>(G_), {});
    m_g_.assign(static_cast<std::size_t>(G_), {});
    D_g_.assign(static_cast<std::size_t>(G_), {});
    mode_ord_.resize(static_cast<std::size_t>(G_));

    for (int g = 0; g < G_; ++g) {
      const auto& rep = reps[g];
      for (int i = 0; i < q_; ++i) {
        const double bi = xhat[rep[i]];
        effects_.law[i]->orders(theta.data() + effects_.theta_begin[i], bi, mode_ord_[g][i]);
        m_g_[g][i] = mode_ord_[g][i].z[0];
        D_g_[g][i] = 1.0 / mode_ord_[g][i].z[1];
      }
      for (int i = 0; i < q_; ++i)
        for (int j = 0; j < q_; ++j) {
          const int pos = info_pos_[g][i][j];
          I_g_[g][i][j] = pos >= 0 ? as.information[pos] : 0.0;
        }
      if (exact) {
        vec2 bg = {0.0, 0.0};
        for (int i = 0; i < q_; ++i) bg[i] = xhat[rep[i]];
        if (pe.derivative(2, 0, nullptr, bg.data(), buf.data()))
          for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) { I_g_[g][c[0]][c[1]] += v; });
      }
      for (int i = 0; i < q_; ++i)
        for (int j = 0; j < q_; ++j) P_g_[g][i][j] = R[i][j] + D_g_[g][i] * I_g_[g][i][j] * D_g_[g][j];

      if (q_ == 1) {
        const double p00 = P_g_[g][0][0];
        if (!(p00 > 0.0) || !std::isfinite(p00)) {
          ++qcounts_.not_positive_definite;
          V_ = std::numeric_limits<double>::infinity();
          return false;
        }
        C_g_[g][0][0] = 1.0 / std::sqrt(p00);
      } else {
        const double p00 = P_g_[g][0][0], p01 = P_g_[g][0][1], p11 = P_g_[g][1][1];
        const double d = p00 * p11 - p01 * p01;
        if (!(p11 > 0.0) || !(d > 0.0) || !std::isfinite(p00) || !std::isfinite(p01) || !std::isfinite(p11) ||
            !std::isfinite(d)) {
          ++qcounts_.not_positive_definite;
          V_ = std::numeric_limits<double>::infinity();
          return false;
        }
        const double c00 = std::sqrt(p11 / d);
        C_g_[g][0][0] = c00;
        C_g_[g][0][1] = 0.0;
        C_g_[g][1][0] = -p01 / (d * c00);
        C_g_[g][1][1] = 1.0 / std::sqrt(p11);
      }
    }
    return true;
  }

  // Quadrature points, unit log-densities, weights p_gk and criterion value V.
  bool point_values() {
    const auto& xhat = base_type::inner_point();
    const auto& pen = base_type::inner().penalties();
    const auto& reps = pen.terms()[0].replicates;
    const auto& theta = pen.theta(0);
    auto& pe = pen.evaluator(0);

    b_gk_.assign(static_cast<std::size_t>(G_) * static_cast<std::size_t>(M_), {});
    p_gk_.assign(static_cast<std::size_t>(G_) * static_cast<std::size_t>(M_), 0.0);
    b_row_gk_.assign(p_gk_.size(), {});
    std::vector<double> E(static_cast<std::size_t>(G_) * static_cast<std::size_t>(M_), 0.0);
    std::vector<double> xk(xhat.size());
    std::vector<double> L_g(static_cast<std::size_t>(G_), 0.0);

    for (int k = 0; k < M_; ++k) {
      xk = xhat;
      for (int g = 0; g < G_; ++g) {
        const auto& rep = reps[g];
        vec2 bgk = {0.0, 0.0};
        for (int i = 0; i < q_; ++i) {
          double z_i = m_g_[g][i];
          for (int j = 0; j <= i; ++j) z_i += C_g_[g][i][j] * X_[k][j];
          const double bi = effects_.law[i]->quantile(theta.data() + effects_.theta_begin[i], z_i);
          if (!std::isfinite(bi)) {
            ++qcounts_.not_finite;
            V_ = std::numeric_limits<double>::infinity();
            return false;
          }
          bgk[i] = bi;
          xk[rep[i]] = bi;
        }
        b_gk_[static_cast<std::size_t>(g) * M_ + k] = bgk;
      }

      ++qcounts_.point_passes;
      unit_law_values uv = row_model_unit_law_values<List>(*model_, xk);
      // An effect with heavy tails can put a parameter beyond the square root of the range of a double, where the chain
      // rule of a log link has 0 times infinity. The likelihood of a group has reached its limit long before (it is 0,
      // or it no longer depends on the parameter), so its rows are read at an effect nearer to the mode, by halves
      // until every parameter is below 1e150. The density of the effect keeps the point.
      std::vector<char> beyond(static_cast<std::size_t>(G_), 0);
      for (int round = 0; round < 1100; ++round) {
        std::fill(beyond.begin(), beyond.end(), char(0));
        bool any = false;
        for (int u = 0; u < uv.n_units; ++u) {
          const int g = unit_rep_[u];
          if (g < 0) continue;
          for (int j = 0; j < uv.n_params; ++j)
            if (std::abs(uv.parameters[static_cast<std::size_t>(u) * uv.n_params + j]) > 1e150) beyond[g] = 1, any = true;
        }
        if (!any) break;
        for (int g = 0; g < G_; ++g)
          if (beyond[g])
            for (int i = 0; i < q_; ++i) xk[reps[g][i]] = 0.5 * (xk[reps[g][i]] + xhat[reps[g][i]]);
        ++qcounts_.point_passes;
        uv = row_model_unit_law_values<List>(*model_, xk);
      }
      for (int g = 0; g < G_; ++g)
        for (int i = 0; i < q_; ++i) b_row_gk_[static_cast<std::size_t>(g) * M_ + k][i] = xk[reps[g][i]];
      std::fill(L_g.begin(), L_g.end(), 0.0);
      for (int u = 0; u < uv.n_units; ++u) {
        // a law can be NaN where a parameter has left the range of a double: there the point has no weight
        const double ld = std::isnan(uv.log_density[u]) ? -std::numeric_limits<double>::infinity() : uv.log_density[u];
        const int g = unit_rep_[u];
        if (g >= 0) L_g[g] += unit_weight_[u] * ld;
      }

      for (int g = 0; g < G_; ++g) {
        const vec2& bgk = b_gk_[static_cast<std::size_t>(g) * M_ + k];
        const double pval = pe.value(bgk.data());
        const double egk = log_omega_[k] + (L_g[g] - pval) + sk_[k];
        if (std::isnan(egk) || (std::isinf(egk) && egk > 0.0)) {
          ++qcounts_.not_finite;
          V_ = std::numeric_limits<double>::infinity();
          return false;
        }
        E[static_cast<std::size_t>(g) * M_ + k] = egk;
      }
    }

    const double neg_inf = -std::numeric_limits<double>::infinity();
    double V = 0.0;
    for (int g = 0; g < G_; ++g) {
      const double* eg = E.data() + static_cast<std::size_t>(g) * M_;
      double emax = neg_inf;
      for (int k = 0; k < M_; ++k)
        if (eg[k] > emax) emax = eg[k];
      if (!(emax > neg_inf)) {
        ++qcounts_.not_finite;
        V_ = std::numeric_limits<double>::infinity();
        return false;
      }
      double sum = 0.0;
      for (int k = 0; k < M_; ++k) sum += std::exp(eg[k] - emax);
      const double lse = emax + std::log(sum);
      double* pg = p_gk_.data() + static_cast<std::size_t>(g) * M_;
      // a weight below 1e-100 changes no digit of the derivatives, and there the derivatives of a row, which have
      // powers of 1 / mu, can overflow: such a point is left out of them
      for (int k = 0; k < M_; ++k) {
        const double w = std::exp(eg[k] - lse);
        pg[k] = w < 1e-100 ? 0.0 : w;
      }
      const double detP =
          (q_ == 1) ? P_g_[g][0][0] : (P_g_[g][0][0] * P_g_[g][1][1] - P_g_[g][0][1] * P_g_[g][1][0]);
      V += 0.5 * std::log(detP) - lse;
    }
    V -= static_cast<double>(G_) * (0.5 * static_cast<double>(q_)) * std::log(2.0 * std::numbers::pi);
    V_ = V;
    return true;
  }

  // First derivatives at the mode: m_a, s_a, D_a, P_a, M_a, N_a, C_a.
  struct mode_first_data {
    std::vector<vec2> b_a, m_a, s_a, D_a;  // G * A
    std::vector<mat2> I_a, P_a, M_a, N_a, C_a;  // G * A
    mat2 R1 = {};
    mat2 R2 = {};
  };

  void mode_first(const std::vector<double>& v, const std::vector<double>& dt, const std::vector<double>& pass1,
                  const outer_pass_layout& lo, mode_first_data& mf) const {
    const int N = model_->n_coordinates();
    const int A = base_type::n_outer();
    const auto& pen = base_type::inner().penalties();
    const auto& reps = pen.terms()[0].replicates;
    const auto& theta = pen.theta(0);

    const std::size_t GA = static_cast<std::size_t>(G_) * static_cast<std::size_t>(A);
    mf.b_a.assign(GA, {});
    mf.m_a.assign(GA, {});
    mf.s_a.assign(GA, {});
    mf.D_a.assign(GA, {});
    mf.I_a.assign(GA, {});
    mf.P_a.assign(GA, {});
    mf.M_a.assign(GA, {});
    mf.N_a.assign(GA, {});
    mf.C_a.assign(GA, {});

    mf.R1 = {};
    mf.R2 = {};
    const bool exact = information_ == marginal_determinant_information::observed;
    auto& pe = pen.evaluator(0);
    std::vector<double> buf(static_cast<std::size_t>(std::max({pe.tensor_size(3), pe.tensor_size(2), 1})));
    if (!exact && q_ == 2 && effects_.correlation >= 0) {
      const double a = theta[effects_.correlation];
      mf.R1[0][0] = mf.R1[1][1] = std::sinh(2.0 * a);
      mf.R1[0][1] = mf.R1[1][0] = -std::cosh(2.0 * a);
      mf.R2[0][0] = mf.R2[1][1] = 2.0 * std::cosh(2.0 * a);
      mf.R2[0][1] = mf.R2[1][0] = -2.0 * std::sinh(2.0 * a);
    }

    for (int g = 0; g < G_; ++g) {
      const auto& rep = reps[g];
      const mat2& I = I_g_[g];
      const mat2& C = C_g_[g];
      const vec2& D = D_g_[g];
      for (int a = 0; a < A; ++a) {
        const std::size_t ga = static_cast<std::size_t>(g) * A + a;
        const double* Ta = pass1.data() + lo.third_direction(a);
        for (int i = 0; i < q_; ++i) {
          mf.b_a[ga][i] = v[rep[i] + static_cast<std::size_t>(N) * a];
          const auto& ord = mode_ord_[g][i];
          const int tb = effects_.theta_begin[i];
          const int np = effects_.law[i]->n_params();
          double ma = ord.z[1] * mf.b_a[ga][i];
          double sa = ord.z[2] * mf.b_a[ga][i];
          for (int p = 0; p < np; ++p) {
            const double ta = dt[static_cast<std::size_t>(tb + p) * A + a];
            ma += ord.z_theta[0][p] * ta;
            sa += ord.z_theta[1][p] * ta;
          }
          mf.m_a[ga][i] = ma;
          mf.s_a[ga][i] = sa;
          mf.D_a[ga][i] = -D[i] * D[i] * sa;
          for (int j = 0; j < q_; ++j) {
            const int pos = info_pos_[g][i][j];
            mf.I_a[ga][i][j] = pos >= 0 ? Ta[pos] : 0.0;
          }
        }
      }
      if (exact) add_penalty_curvature_first(pe, g, dt, mf, buf);
      for (int a = 0; a < A; ++a) {
        const std::size_t ga = static_cast<std::size_t>(g) * A + a;
        const double aa = (q_ == 2 && effects_.correlation >= 0)
                              ? dt[static_cast<std::size_t>(effects_.correlation) * A + a]
                              : 0.0;
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j)
            mf.P_a[ga][i][j] = mf.R1[i][j] * aa + mf.D_a[ga][i] * I[i][j] * D[j] +
                               D[i] * mf.I_a[ga][i][j] * D[j] + D[i] * I[i][j] * mf.D_a[ga][j];

        // M_a = C' P_a C
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j) {
            double s = 0.0;
            for (int r = 0; r < q_; ++r)
              for (int c = 0; c < q_; ++c) s += C[r][i] * mf.P_a[ga][r][c] * C[c][j];
            mf.M_a[ga][i][j] = s;
          }
        // N_a = -low(M_a)
        mf.N_a[ga][0][0] = -0.5 * mf.M_a[ga][0][0];
        if (q_ == 2) {
          mf.N_a[ga][0][1] = 0.0;
          mf.N_a[ga][1][0] = -mf.M_a[ga][1][0];
          mf.N_a[ga][1][1] = -0.5 * mf.M_a[ga][1][1];
        }
        // C_a = C N_a
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j) {
            double s = 0.0;
            for (int r = 0; r < q_; ++r) s += C[i][r] * mf.N_a[ga][r][j];
            mf.C_a[ga][i][j] = s;
          }
      }
    }
  }

  // I_a += the first derivatives of the curvature of the penalty in b, along b_a and theta_a.
  void add_penalty_curvature_first(penalty_evaluator& pe, int g, const std::vector<double>& dt, mode_first_data& mf,
                                   std::vector<double>& buf) const {
    const int A = base_type::n_outer();
    const auto& term = base_type::inner().penalties().terms()[0];
    const vec2 bg = effects_at_mode(g);
    if (pe.derivative(3, 0, nullptr, bg.data(), buf.data()))
      for_each_penalty_entry(pe, 3, buf.data(), [&](const int* c, double v) {
        for (int a = 0; a < A; ++a) {
          const std::size_t ga = static_cast<std::size_t>(g) * A + a;
          mf.I_a[ga][c[0]][c[1]] += v * mf.b_a[ga][c[2]];
        }
      });
    for (int j = 0; j < static_cast<int>(term.theta_source.size()); ++j) {
      const int a = term.theta_source[j];
      if (a < 0 || !pe.derivative(2, 1, &j, bg.data(), buf.data())) continue;
      const double t = dt[static_cast<std::size_t>(j) * A + a];
      for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) {
        mf.I_a[static_cast<std::size_t>(g) * A + a][c[0]][c[1]] += v * t;
      });
    }
  }

  // The second derivatives of the curvature of the penalty in b, without the term in b_ab: one matrix per pair.
  void penalty_curvature_second(penalty_evaluator& pe, int g, const std::vector<double>& dt,
                                const std::vector<double>& d2t, const mode_first_data& mf, std::vector<double>& buf,
                                std::vector<mat2>& H_ab) const {
    const int A = base_type::n_outer();
    const auto& src = base_type::inner().penalties().terms()[0].theta_source;
    const int h = static_cast<int>(src.size());
    const vec2 bg = effects_at_mode(g);
    const vec2* ba = mf.b_a.data() + static_cast<std::size_t>(g) * A;
    std::fill(H_ab.begin(), H_ab.end(), mat2{});
    if (pe.derivative(4, 0, nullptr, bg.data(), buf.data()))
      for_each_penalty_entry(pe, 4, buf.data(), [&](const int* c, double v) {
        for (int a = 0, ab = 0; a < A; ++a)
          for (int b = a; b < A; ++b, ++ab) H_ab[ab][c[0]][c[1]] += v * ba[a][c[2]] * ba[b][c[3]];
      });
    for (int j = 0; j < h; ++j) {
      if (src[j] < 0) continue;
      const double* tj = dt.data() + static_cast<std::size_t>(j) * A;
      if (pe.derivative(3, 1, &j, bg.data(), buf.data()))
        for_each_penalty_entry(pe, 3, buf.data(), [&](const int* c, double v) {
          for (int a = 0, ab = 0; a < A; ++a)
            for (int b = a; b < A; ++b, ++ab)
              H_ab[ab][c[0]][c[1]] += v * (ba[a][c[2]] * tj[b] + ba[b][c[2]] * tj[a]);
        });
      if (pe.derivative(2, 1, &j, bg.data(), buf.data())) {
        const double t2 = d2t[static_cast<std::size_t>(j) * A + src[j]];
        const int ab = pair_index(src[j], src[j], A);
        for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) { H_ab[ab][c[0]][c[1]] += v * t2; });
      }
      for (int l = j; l < h; ++l) {
        const int idx[2] = {j, l};
        if (src[l] < 0 || !pe.derivative(2, 2, idx, bg.data(), buf.data())) continue;
        const double* tl = dt.data() + static_cast<std::size_t>(l) * A;
        for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) {
          for (int a = 0, ab = 0; a < A; ++a)
            for (int b = a; b < A; ++b, ++ab)
              H_ab[ab][c[0]][c[1]] += v * (l == j ? tj[a] * tj[b] : tj[a] * tl[b] + tl[a] * tj[b]);
        });
      }
    }
  }

  vec2 effects_at_mode(int g) const {
    const auto& rep = base_type::inner().penalties().terms()[0].replicates[g];
    vec2 b = {0.0, 0.0};
    for (int i = 0; i < q_; ++i) b[i] = base_type::inner_point()[rep[i]];
    return b;
  }

  // Second derivatives at the mode without b_ab: m_ab°, P_ab°, Nq_ab.
  struct mode_second_data {
    std::vector<vec2> m_ab;   // G * n_pairs
    std::vector<mat2> P_ab;   // G * n_pairs
    std::vector<mat2> Nq_ab;  // G * n_pairs
  };

  void mode_second(const std::vector<double>& dt, const std::vector<double>& d2t, const mode_first_data& mf,
                   mode_second_data& ms) const {
    const int A = base_type::n_outer();
    const int npairs = A * (A + 1) / 2;
    const std::size_t GP = static_cast<std::size_t>(G_) * static_cast<std::size_t>(npairs);
    ms.m_ab.assign(GP, {});
    ms.P_ab.assign(GP, {});
    ms.Nq_ab.assign(GP, {});

    const bool exact = information_ == marginal_determinant_information::observed;
    auto& pe = base_type::inner().penalties().evaluator(0);
    std::vector<double> buf(
        static_cast<std::size_t>(std::max({pe.tensor_size(4), pe.tensor_size(3), pe.tensor_size(2), 1})));
    std::vector<mat2> H_ab(static_cast<std::size_t>(npairs));

    for (int g = 0; g < G_; ++g) {
      if (exact) penalty_curvature_second(pe, g, dt, d2t, mf, buf, H_ab);
      const mat2& I = I_g_[g];
      const vec2& D = D_g_[g];
      for (int a = 0, ab = 0; a < A; ++a)
        for (int b = a; b < A; ++b, ++ab) {
          const std::size_t ga = static_cast<std::size_t>(g) * A + a;
          const std::size_t gb = static_cast<std::size_t>(g) * A + b;
          const std::size_t gab = static_cast<std::size_t>(g) * npairs + ab;
          vec2 D_ab = {0.0, 0.0};
          for (int i = 0; i < q_; ++i) {
            const auto& ord = mode_ord_[g][i];
            const int tb = effects_.theta_begin[i];
            const int np = effects_.law[i]->n_params();
            const double bai = mf.b_a[ga][i], bbi = mf.b_a[gb][i];
            double mab = ord.z[2] * bai * bbi;
            double sab = ord.z[3] * bai * bbi;
            for (int p = 0; p < np; ++p) {
              const double tap = dt[static_cast<std::size_t>(tb + p) * A + a];
              const double tbp = dt[static_cast<std::size_t>(tb + p) * A + b];
              const double tabp = (a == b) ? d2t[static_cast<std::size_t>(tb + p) * A + a] : 0.0;
              mab += ord.z_theta[1][p] * (bai * tbp + bbi * tap) + ord.z_theta[0][p] * tabp;
              sab += ord.z_theta[2][p] * (bai * tbp + bbi * tap) + ord.z_theta[1][p] * tabp;
              for (int r = 0; r < np; ++r) {
                const double tbr = dt[static_cast<std::size_t>(tb + r) * A + b];
                const int pr = pack_pair(p, r, np);
                mab += ord.z_theta2[0][pr] * tap * tbr;
                sab += ord.z_theta2[1][pr] * tap * tbr;
              }
            }
            ms.m_ab[gab][i] = mab;
            D_ab[i] = 2.0 * D[i] * D[i] * D[i] * mf.s_a[ga][i] * mf.s_a[gb][i] - D[i] * D[i] * sab;
          }

          mat2 R_ab = {};
          if (!exact && q_ == 2 && effects_.correlation >= 0) {
            const int c = effects_.correlation;
            const double aa = dt[static_cast<std::size_t>(c) * A + a];
            const double ab_t = dt[static_cast<std::size_t>(c) * A + b];
            const double aab = (a == b) ? d2t[static_cast<std::size_t>(c) * A + a] : 0.0;
            for (int i = 0; i < 2; ++i)
              for (int j = 0; j < 2; ++j) R_ab[i][j] = mf.R2[i][j] * aa * ab_t + mf.R1[i][j] * aab;
          }

          for (int i = 0; i < q_; ++i)
            for (int j = 0; j < q_; ++j)
              ms.P_ab[gab][i][j] =
                  R_ab[i][j] + D[i] * H_ab[ab][i][j] * D[j] + D_ab[i] * I[i][j] * D[j] + D[i] * I[i][j] * D_ab[j] +
                  mf.D_a[ga][i] * I[i][j] * mf.D_a[gb][j] + mf.D_a[gb][i] * I[i][j] * mf.D_a[ga][j] +
                  mf.D_a[ga][i] * mf.I_a[gb][i][j] * D[j] + mf.D_a[gb][i] * mf.I_a[ga][i][j] * D[j] +
                  D[i] * mf.I_a[gb][i][j] * mf.D_a[ga][j] + D[i] * mf.I_a[ga][i][j] * mf.D_a[gb][j];

          // B_ab = N_a' M_b + M_b N_a + N_b' M_a + M_a N_b + N_a' N_b + N_b' N_a, Nq_ab = -low(B_ab)
          const mat2& Na = mf.N_a[ga];
          const mat2& Nb = mf.N_a[gb];
          const mat2& Ma = mf.M_a[ga];
          const mat2& Mb = mf.M_a[gb];
          mat2 B = {};
          for (int i = 0; i < q_; ++i)
            for (int j = 0; j < q_; ++j) {
              double s = 0.0;
              for (int r = 0; r < q_; ++r)
                s += Na[r][i] * Mb[r][j] + Mb[i][r] * Na[r][j] + Nb[r][i] * Ma[r][j] + Ma[i][r] * Nb[r][j] +
                     Na[r][i] * Nb[r][j] + Nb[r][i] * Na[r][j];
              B[i][j] = s;
            }
          ms.Nq_ab[gab][0][0] = -0.5 * B[0][0];
          if (q_ == 2) {
            ms.Nq_ab[gab][0][1] = 0.0;
            ms.Nq_ab[gab][1][0] = -B[1][0];
            ms.Nq_ab[gab][1][1] = -0.5 * B[1][1];
          }
        }
    }
  }

  // First and second derivatives at the quadrature points: r_g, T_g, la_g, S_ab, Q_ab.
  struct point_deriv_data {
    std::vector<vec2> r_g;     // G
    std::vector<mat2> T_g;     // G
    std::vector<double> la_g;  // G * A
    std::vector<double> S_ab;  // n_pairs
    std::vector<double> Q_ab;  // n_pairs
  };

  void point_first_second(const std::vector<double>& dt, const std::vector<double>& d2t, const mode_first_data& mf,
                          point_deriv_data& pd) const {
    const int N = model_->n_coordinates();
    const int A = base_type::n_outer();
    const int Kh = base_type::n_hyperparameters();
    const int n_psi = static_cast<int>(psi_.size());
    const int npairs = A * (A + 1) / 2;
    const auto& xhat = base_type::inner_point();
    const auto& pen = base_type::inner().penalties();
    const auto& term = pen.terms()[0];
    const auto& reps = term.replicates;
    const auto& theta = pen.theta(0);
    const auto& src = term.theta_source;
    const int h = static_cast<int>(src.size());
    auto& pe = pen.evaluator(0);

    pd.r_g.assign(static_cast<std::size_t>(G_), {});
    pd.T_g.assign(static_cast<std::size_t>(G_), {});
    pd.la_g.assign(static_cast<std::size_t>(G_) * A, 0.0);
    pd.S_ab.assign(static_cast<std::size_t>(npairs), 0.0);
    pd.Q_ab.assign(static_cast<std::size_t>(npairs), 0.0);

    std::vector<double> xk(static_cast<std::size_t>(N));
    std::vector<vec2> L_rep(static_cast<std::size_t>(G_));
    std::vector<double> L_psi(static_cast<std::size_t>(G_) * static_cast<std::size_t>(n_psi));
    std::vector<double> Y(static_cast<std::size_t>(A) * static_cast<std::size_t>(N));
    std::vector<vec2> bk_a(static_cast<std::size_t>(A));
    std::vector<double> l_a(static_cast<std::size_t>(A));
    std::vector<double> buf(static_cast<std::size_t>(std::max({pe.tensor_size(2), pe.tensor_size(1), 1})));
    std::vector<double> P_th(static_cast<std::size_t>(h));
    std::vector<double> P_b_th(static_cast<std::size_t>(2 * h));
    std::vector<double> P_th2(static_cast<std::size_t>(h) * static_cast<std::size_t>(h));

    row_model_view::dview xd_k("laplace::engine::quad_xk", N);
    row_model_view::dview mw_w("laplace::engine::quad_w", model_->view.n);
    auto h_xk = Kokkos::create_mirror_view(xd_k);
    auto h_mw_w = Kokkos::create_mirror_view(mw_w);

    for (int k = 0; k < M_; ++k) {
      xk = xhat;
      for (int g = 0; g < G_; ++g) {
        if (p_gk_[static_cast<std::size_t>(g) * M_ + k] > 0.0) {
          const vec2& bgk = b_row_gk_[static_cast<std::size_t>(g) * M_ + k];
          for (int i = 0; i < q_; ++i) xk[reps[g][i]] = bgk[i];
        }
      }

      const unit_score_rows sc = row_model_unit_scores<List>(*model_, xk);
      std::fill(L_rep.begin(), L_rep.end(), vec2{0.0, 0.0});
      std::fill(L_psi.begin(), L_psi.end(), 0.0);
      for (int u = 0; u < sc.n_rows; ++u) {
        const int g = unit_rep_[u];
        if (g < 0 || !(p_gk_[static_cast<std::size_t>(g) * M_ + k] > 0.0)) continue;
        const double w = unit_weight_[u];
        for (std::size_t idx = sc.row_begin[u]; idx < sc.row_begin[u + 1]; ++idx) {
          const int c = sc.coordinate[idx];
          const double val = sc.value[idx];
          if (coord_rep_[c] == g) L_rep[g][coord_slot_[c]] += w * val;
          else if (coord_psi_[c] >= 0) L_psi[static_cast<std::size_t>(g) * n_psi + coord_psi_[c]] += w * val;
        }
      }

      std::fill(Y.begin(), Y.end(), 0.0);
      for (int r = 0; r < n_psi; ++r) Y[static_cast<std::size_t>(Kh + r) * N + psi_[r]] = 1.0;

      for (int g = 0; g < G_; ++g) {
        const double p = p_gk_[static_cast<std::size_t>(g) * M_ + k];
        if (!(p > 0.0)) continue;
        const vec2& bgk = b_gk_[static_cast<std::size_t>(g) * M_ + k];
        std::array<effect_score_orders, 2> ord{};
        for (int i = 0; i < q_; ++i)
          effects_.law[i]->orders(theta.data() + effects_.theta_begin[i], bgk[i], ord[i]);

        vec2 P1 = {0.0, 0.0};
        mat2 P2 = {};
        if (pe.derivative(1, 0, nullptr, bgk.data(), buf.data()))
          for_each_penalty_entry(pe, 1, buf.data(), [&](const int* c, double v) { P1[c[0]] += v; });
        if (pe.derivative(2, 0, nullptr, bgk.data(), buf.data()))
          for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) { P2[c[0]][c[1]] += v; });
        std::fill(P_th.begin(), P_th.end(), 0.0);
        std::fill(P_b_th.begin(), P_b_th.end(), 0.0);
        std::fill(P_th2.begin(), P_th2.end(), 0.0);
        for (int j = 0; j < h; ++j) {
          if (src[j] < 0) continue;
          if (pe.derivative(0, 1, &j, bgk.data(), buf.data())) P_th[j] = buf[0];
          if (pe.derivative(1, 1, &j, bgk.data(), buf.data()))
            for_each_penalty_entry(pe, 1, buf.data(), [&](const int* c, double v) { P_b_th[c[0] * h + j] += v; });
          for (int l = j; l < h; ++l) {
            if (src[l] < 0) continue;
            const int idx[2] = {j, l};
            if (pe.derivative(0, 2, idx, bgk.data(), buf.data())) P_th2[j * h + l] = P_th2[l * h + j] = buf[0];
          }
        }

        vec2 gv = {0.0, 0.0}, ev = {0.0, 0.0};
        for (int i = 0; i < q_; ++i) {
          gv[i] = L_rep[g][i] - P1[i];
          ev[i] = gv[i] / ord[i].z[1];
          pd.r_g[g][i] += p * ev[i];
        }
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j) pd.T_g[g][i][j] += p * X_[k][i] * ev[j];

        for (int a = 0; a < A; ++a) {
          const std::size_t ga = static_cast<std::size_t>(g) * A + a;
          for (int i = 0; i < q_; ++i) {
            double zka = mf.m_a[ga][i];
            for (int j = 0; j <= i; ++j) zka += mf.C_a[ga][i][j] * X_[k][j];
            const int tb = effects_.theta_begin[i];
            const int np = effects_.law[i]->n_params();
            for (int ip = 0; ip < np; ++ip) zka -= ord[i].z_theta[0][ip] * dt[static_cast<std::size_t>(tb + ip) * A + a];
            bk_a[a][i] = zka / ord[i].z[1];
            Y[static_cast<std::size_t>(a) * N + reps[g][i]] = bk_a[a][i];
          }
          double la = 0.0;
          for (int i = 0; i < q_; ++i) la += gv[i] * bk_a[a][i];
          for (int j = 0; j < h; ++j)
            if (src[j] >= 0) la -= P_th[j] * dt[static_cast<std::size_t>(j) * A + a];
          if (a >= Kh) la += L_psi[static_cast<std::size_t>(g) * n_psi + (a - Kh)];
          l_a[a] = la;
          pd.la_g[ga] += p * la;
        }

        for (int a = 0, ab = 0; a < A; ++a)
          for (int b = a; b < A; ++b, ++ab) {
            pd.S_ab[ab] += p * l_a[a] * l_a[b];
            double gkb = 0.0;
            for (int i = 0; i < q_; ++i) {
              const int tb = effects_.theta_begin[i];
              const int np = effects_.law[i]->n_params();
              const double bkai = bk_a[a][i], bkbi = bk_a[b][i];
              double num = ord[i].z[2] * bkai * bkbi;
              for (int ip = 0; ip < np; ++ip) {
                const double tap = dt[static_cast<std::size_t>(tb + ip) * A + a];
                const double tbp = dt[static_cast<std::size_t>(tb + ip) * A + b];
                const double tabp = (a == b) ? d2t[static_cast<std::size_t>(tb + ip) * A + a] : 0.0;
                num += ord[i].z_theta[1][ip] * (bkai * tbp + bkbi * tap) + ord[i].z_theta[0][ip] * tabp;
                for (int ir = 0; ir < np; ++ir) {
                  const double tbr = dt[static_cast<std::size_t>(tb + ir) * A + b];
                  num += ord[i].z_theta2[0][pack_pair(ip, ir, np)] * tap * tbr;
                }
              }
              gkb += gv[i] * (-num / ord[i].z[1]);
            }
            double pen2 = 0.0;
            for (int i = 0; i < q_; ++i) {
              for (int j = 0; j < q_; ++j) pen2 += P2[i][j] * bk_a[a][i] * bk_a[b][j];
              for (int j = 0; j < h; ++j)
                if (src[j] >= 0)
                  pen2 += P_b_th[i * h + j] * (bk_a[a][i] * dt[static_cast<std::size_t>(j) * A + b] +
                                               bk_a[b][i] * dt[static_cast<std::size_t>(j) * A + a]);
            }
            for (int j = 0; j < h; ++j) {
              if (src[j] < 0) continue;
              const double taj = dt[static_cast<std::size_t>(j) * A + a];
              if (a == b) pen2 += P_th[j] * d2t[static_cast<std::size_t>(j) * A + a];
              for (int l = 0; l < h; ++l)
                if (src[l] >= 0) pen2 += P_th2[j * h + l] * taj * dt[static_cast<std::size_t>(l) * A + b];
            }
            pd.Q_ab[ab] += p * (gkb - pen2);
          }
      }

      // Second derivative of L at x_k weighted by w_i p_gk: Q_ab -= Y_a' H Y_b.
      for (int j = 0; j < N; ++j) h_xk(j) = xk[j];
      Kokkos::deep_copy(xd_k, h_xk);
      for (int pos = 0; pos < model_->view.n; ++pos) {
        const int g = sorted_rep_[pos];
        h_mw_w(pos) = sorted_weight_[pos] * (g >= 0 ? p_gk_[static_cast<std::size_t>(g) * M_ + k] : 0.0);
      }
      Kokkos::deep_copy(mw_w, h_mw_w);
      row_model mw = *model_;
      mw.view.weight = mw_w;
      mw.view.has_weight = true;
      row_assembly out;
      assemble_row_model<List>(mw, xd_k, row_quantity::observed_information, out);
      for (std::size_t pos = 0; pos < out.information.size(); ++pos) {
        const double hv = out.information[pos];
        if (hv == 0.0) continue;
        const int r = model_->information_row[pos], c = model_->information_column[pos];
        for (int a = 0, ab = 0; a < A; ++a) {
          const double yar = Y[static_cast<std::size_t>(a) * N + r];
          const double yac = Y[static_cast<std::size_t>(a) * N + c];
          for (int b = a; b < A; ++b, ++ab) {
            const double ybr = Y[static_cast<std::size_t>(b) * N + r];
            const double ybc = Y[static_cast<std::size_t>(b) * N + c];
            pd.Q_ab[ab] -= (r == c) ? hv * yar * ybr : hv * (yar * ybc + yac * ybr);
          }
        }
      }
    }
  }

  // Terms in b_ab (the second derivative of the mode), summed over the replicates.
  void second_mode(const std::vector<double>& dt, const std::vector<double>& d2t, const mode_first_data& mf,
                   const point_deriv_data& pd, const std::vector<mat2>& W_g, const double* tau,
                   const std::vector<double>& pass_tvv, const outer_pass_layout& lo,
                   std::vector<double>& out) const {
    const int A = base_type::n_outer();
    const int npairs = A * (A + 1) / 2;
    const auto& xhat = base_type::inner_point();
    const auto& obs_info = base_type::inner().last_assembly().information;
    const auto& pen = base_type::inner().penalties();
    const auto& term = pen.terms()[0];
    const auto& reps = term.replicates;
    const auto& src = term.theta_source;
    const int h = static_cast<int>(src.size());
    auto& pe = pen.evaluator(0);

    out.assign(static_cast<std::size_t>(npairs), 0.0);
    std::vector<double> b_mode;
    std::vector<double> buf(
        static_cast<std::size_t>(std::max({pe.tensor_size(3), pe.tensor_size(2), pe.tensor_size(1), 1})));
    std::vector<vec2> f_ab(static_cast<std::size_t>(npairs));

    for (int g = 0; g < G_; ++g) {
      const auto& rep = reps[g];
      pen.gather([&](int j) { return xhat[j]; }, 0, rep, b_mode);

      vec2 cv = {0.0, 0.0};
      for (int i = 0; i < q_; ++i) {
        double wid = 0.0;
        for (int j = 0; j < q_; ++j) wid += W_g[g][i][j] * I_g_[g][i][j] * D_g_[g][j];
        cv[i] = tau[rep[i]] - pd.r_g[g][i] * mode_ord_[g][i].z[1] -
                2.0 * D_g_[g][i] * D_g_[g][i] * mode_ord_[g][i].z[2] * wid;
      }

      if (information_ == marginal_determinant_information::observed &&
          pe.derivative(3, 0, nullptr, b_mode.data(), buf.data()))
        for_each_penalty_entry(pe, 3, buf.data(), [&](const int* c, double w) {
          cv[c[2]] += w * D_g_[g][c[0]] * W_g[g][c[0]][c[1]] * D_g_[g][c[1]];
        });

      mat2 H = {};
      for (int i = 0; i < q_; ++i)
        for (int j = 0; j < q_; ++j) {
          const int pos = info_pos_[g][i][j];
          H[i][j] = pos >= 0 ? obs_info[pos] : 0.0;
        }
      if (pe.derivative(2, 0, nullptr, b_mode.data(), buf.data()))
        for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) { H[c[0]][c[1]] += v; });

      vec2 y = {0.0, 0.0};
      if (q_ == 1) {
        y[0] = cv[0] / H[0][0];
      } else {
        const double d = H[0][0] * H[1][1] - H[0][1] * H[1][0];
        y[0] = (H[1][1] * cv[0] - H[0][1] * cv[1]) / d;
        y[1] = (-H[1][0] * cv[0] + H[0][0] * cv[1]) / d;
      }

      for (int ab = 0; ab < npairs; ++ab) {
        f_ab[ab] = {0.0, 0.0};
        const double* tvv = pass_tvv.data() + lo.third_pair(ab);
        for (int i = 0; i < q_; ++i) f_ab[ab][i] = tvv[rep[i]];
      }

      if (pe.derivative(3, 0, nullptr, b_mode.data(), buf.data())) {
        for_each_penalty_split(pe, 3, buf.data(), {1, 2}, [&](const int* c, double w) {
          const int i0 = c[0], i1 = c[1], i2 = c[2];
          if (i1 == i2) {
            for (int a = 0, ab = 0; a < A; ++a) {
              const double ba1 = mf.b_a[static_cast<std::size_t>(g) * A + a][i1];
              for (int b = a; b < A; ++b, ++ab)
                f_ab[ab][i0] += w * ba1 * mf.b_a[static_cast<std::size_t>(g) * A + b][i1];
            }
          } else {
            const double hw = 0.5 * w;
            for (int a = 0, ab = 0; a < A; ++a) {
              const double ba1 = mf.b_a[static_cast<std::size_t>(g) * A + a][i1];
              const double ba2 = mf.b_a[static_cast<std::size_t>(g) * A + a][i2];
              for (int b = a; b < A; ++b, ++ab) {
                const double bb1 = mf.b_a[static_cast<std::size_t>(g) * A + b][i1];
                const double bb2 = mf.b_a[static_cast<std::size_t>(g) * A + b][i2];
                f_ab[ab][i0] += hw * (ba1 * bb2 + ba2 * bb1);
              }
            }
          }
        });
      }

      for (int th = 0; th < h; ++th) {
        const int a0 = src[th];
        if (a0 < 0) continue;
        if (pe.derivative(2, 1, &th, b_mode.data(), buf.data())) {
          const double d1 = dt[static_cast<std::size_t>(th) * A + a0];
          for_each_penalty_entry(pe, 2, buf.data(), [&](const int* c, double v) {
            const int i0 = c[0], j0 = c[1];
            for (int a = 0, ab = 0; a < A; ++a)
              for (int b = a; b < A; ++b, ++ab) {
                double s = 0.0;
                if (b == a0) s += mf.b_a[static_cast<std::size_t>(g) * A + a][j0] * d1;
                if (a == a0) s += mf.b_a[static_cast<std::size_t>(g) * A + b][j0] * d1;
                f_ab[ab][i0] += v * s;
              }
          });
        }
        if (pe.derivative(1, 1, &th, b_mode.data(), buf.data())) {
          const double d2 = d2t[static_cast<std::size_t>(th) * A + a0];
          const int aa = pair_index(a0, a0, A);
          for_each_penalty_entry(pe, 1, buf.data(), [&](const int* c, double v) { f_ab[aa][c[0]] += v * d2; });
        }
        for (int ph = th; ph < h; ++ph) {
          const int b0 = src[ph];
          if (b0 < 0) continue;
          const int idx[2] = {th, ph};
          if (pe.derivative(1, 2, idx, b_mode.data(), buf.data())) {
            const double mult = (th != ph && a0 == b0) ? 2.0 : 1.0;
            const double coeff = mult * dt[static_cast<std::size_t>(th) * A + a0] *
                                 dt[static_cast<std::size_t>(ph) * A + b0];
            const int ab = pair_index(std::min(a0, b0), std::max(a0, b0), A);
            for_each_penalty_entry(pe, 1, buf.data(), [&](const int* c, double v) { f_ab[ab][c[0]] += coeff * v; });
          }
        }
      }

      for (int ab = 0; ab < npairs; ++ab)
        for (int i = 0; i < q_; ++i) out[ab] -= y[i] * f_ab[ab][i];
    }
  }

  void compute_derivatives() {
    const int N = model_->n_coordinates();
    const int A = base_type::n_outer();
    const int npairs = A * (A + 1) / 2;
    const auto& xhat = base_type::inner_point();
    const auto& src = base_type::inner().penalties().terms()[0].theta_source;
    const int h = static_cast<int>(src.size());

    std::vector<double> dt(static_cast<std::size_t>(h) * A, 0.0);
    std::vector<double> d2t(static_cast<std::size_t>(h) * A, 0.0);
    for (int j = 0; j < h; ++j) {
      const int a = src[j];
      if (a >= 0) {
        dt[static_cast<std::size_t>(j) * A + a] = hyper_[a].map.inverse_d1(u_last_[a]);
        d2t[static_cast<std::size_t>(j) * A + a] = hyper_[a].map.inverse_d2(u_last_[a]);
      }
    }

    const std::vector<double> v = base_type::mode_derivative_matrix();
    row_model_view::dview xd("laplace::engine::quad_xd", N);
    Kokkos::View<double**, Kokkos::LayoutLeft, row_model_view::mem> Vd("laplace::engine::quad_Vd", N, A);
    {
      auto hx = Kokkos::create_mirror_view(xd);
      auto hv = Kokkos::create_mirror_view(Vd);
      for (int j = 0; j < N; ++j) {
        hx(j) = xhat[j];
        for (int a = 0; a < A; ++a) hv(j, a) = v[j + static_cast<std::size_t>(N) * a];
      }
      Kokkos::deep_copy(xd, hx);
      Kokkos::deep_copy(Vd, hv);
    }

    const outer_pass_layout lo{N, A, model_->view.information_size};
    row_model_view::dview zero_U("laplace::engine::quad_zero_U", model_->view.information_size);
    std::vector<double> pass1, pass_obs;
    assemble_outer_row_model<List>(*model_, 4, xd, zero_U, Vd, A, pass1, information_);
    if (information_ == marginal_determinant_information::expected)
      assemble_outer_row_model<List>(*model_, 4, xd, zero_U, Vd, A, pass_obs,
                                     marginal_determinant_information::observed);

    mode_first_data mf;
    mode_first(v, dt, pass1, lo, mf);

    mode_second_data ms;
    mode_second(dt, d2t, mf, ms);

    point_deriv_data pd;
    point_first_second(dt, d2t, mf, pd);

    std::vector<mat2> W_g(static_cast<std::size_t>(G_));
    row_model_view::dview Ud("laplace::engine::quad_U", model_->view.information_size);
    {
      auto hU = Kokkos::create_mirror_view(Ud);
      for (int pos = 0; pos < model_->view.information_size; ++pos) hU(pos) = 0.0;
      for (int g = 0; g < G_; ++g) {
        const mat2& C = C_g_[g];
        const mat2& T = pd.T_g[g];
        mat2 TC = {};
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j) {
            double s = 0.0;
            for (int l = 0; l < q_; ++l) s += T[i][l] * C[l][j];
            TC[i][j] = s;
          }
        mat2 Gmat = {};
        Gmat[0][0] = 0.5 * TC[0][0];
        if (q_ == 2) {
          Gmat[1][1] = 0.5 * TC[1][1];
          Gmat[0][1] = Gmat[1][0] = 0.5 * TC[0][1];
        }
        // W = P^-1 / 2 + C G C' = C (I / 2 + G) C'
        mat2 Hmid = Gmat;
        for (int i = 0; i < q_; ++i) Hmid[i][i] += 0.5;
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j < q_; ++j) {
            double s = 0.0;
            for (int r = 0; r < q_; ++r)
              for (int c = 0; c < q_; ++c) s += C[i][r] * Hmid[r][c] * C[j][c];
            W_g[g][i][j] = s;
          }
        for (int i = 0; i < q_; ++i)
          for (int j = 0; j <= i; ++j) {
            const int pos = info_pos_[g][i][j];
            if (pos >= 0) hU(pos) = D_g_[g][i] * W_g[g][i][j] * D_g_[g][j];
          }
      }
      Kokkos::deep_copy(Ud, hU);
    }

    std::vector<double> pass2;
    assemble_outer_row_model<List>(*model_, 4, xd, Ud, Vd, A, pass2, information_);

    std::vector<double> sec_mode;
    const std::vector<double>& pass_tvv =
        information_ == marginal_determinant_information::observed ? pass2 : pass_obs;
    second_mode(dt, d2t, mf, pd, W_g, pass2.data() + lo.tau(), pass_tvv, lo, sec_mode);

    grad_.assign(static_cast<std::size_t>(A), 0.0);
    for (int a = 0; a < A; ++a) {
      double ga = 0.0;
      for (int g = 0; g < G_; ++g) {
        const std::size_t idx = static_cast<std::size_t>(g) * A + a;
        double tr = 0.0;
        for (int i = 0; i < q_; ++i) tr += mf.M_a[idx][i][i];
        ga += 0.5 * tr - pd.la_g[idx];
      }
      grad_[a] = ga;
    }

    hess_.assign(static_cast<std::size_t>(A) * static_cast<std::size_t>(A), 0.0);
    for (int a = 0, ab = 0; a < A; ++a)
      for (int b = a; b < A; ++b, ++ab) {
        double vab = pass2[lo.fourth_pair(ab)] - pd.Q_ab[ab] - pd.S_ab[ab] + sec_mode[ab];
        for (int g = 0; g < G_; ++g) {
          const std::size_t ga = static_cast<std::size_t>(g) * A + a;
          const std::size_t gb = static_cast<std::size_t>(g) * A + b;
          const std::size_t gab = static_cast<std::size_t>(g) * npairs + ab;
          double w_pab = 0.0, tr_m = 0.0, tr_cnt = 0.0, rm = 0.0;
          for (int i = 0; i < q_; ++i) {
            rm += pd.r_g[g][i] * ms.m_ab[gab][i];
            for (int j = 0; j < q_; ++j) {
              w_pab += W_g[g][i][j] * ms.P_ab[gab][i][j];
              tr_m += mf.M_a[ga][i][j] * mf.M_a[gb][i][j];
              double cnq = 0.0;
              for (int l = 0; l < q_; ++l) cnq += C_g_[g][i][l] * ms.Nq_ab[gab][l][j];
              tr_cnt += cnq * pd.T_g[g][j][i];
            }
          }
          vab += w_pab - 0.5 * tr_m - tr_cnt - rm + pd.la_g[ga] * pd.la_g[gb];
        }
        hess_[a + A * b] = hess_[b + A * a] = vab;
      }

    bool hess_finite = true;
    for (double val : hess_) hess_finite = hess_finite && std::isfinite(val);
    if (hess_finite) {
      const curvature_pivots piv = base_type::inner_curvature_pivots();
      record_ = {u_last_, hess_, base_type::inner_point(), base_type::inner_value(), base_type::inner_iterations(), piv, piv};
    }
  }
};

}  // namespace laplace::engine
