#pragma once

// The penalties of the engine (laplace::engine; plan, section 7.12; interface
// 3.5). A penalty is any penalty of laplace::penalty: minus the log of a prior
// with its normalizing constant (proper or intrinsic), or an unnormalizable one
// (SCAD, MCP), smooth or with kinks. A penalty term applies one penalty to
// several replicates, each a gathered list of model coordinates in any order
// (the group effects of one node or of several, the columns of a smooth): the
// replicates share the hyperparameters, so their state is computed once.
//
// Each hyperparameter theta_j of the penalty is either fixed (a natural value)
// or read from an outer coordinate a: theta_j = phi_a(u_a), with phi_a the
// inverse of the scalar bijector of that coordinate (penalty_hyperparameter).
// Two penalties share a hyperparameter by reading the same coordinate.
//
// The penalty is evaluated on the host, through penalty_evaluator, a type-erased
// wrapper of the template penalty (penalty_evaluator_of<P>). Its derivatives are
// those of P::value_dbeta_dk<J, K> in the block layout of P: block after block,
// the packed symmetric tensor of order J over the coordinates of the block.
// for_each_penalty_entry() walks such a tensor and hands every entry, at every
// distinct permutation of its tuple, with the coordinates in the penalty's own
// numbering. for_each_penalty_split() walks the same tensor once per distinct
// split of each entry into groups of roles, with the number of orderings it
// stands for as a weight: a contraction symmetric within each group then costs
// one callback per split instead of one per permutation.

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/penalty/core.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

namespace detail_penalty_term {
// named concepts: nvcc evaluates an inline requires-expression in a member differently from gcc
template <class P>
concept has_prox_beta = requires(const P q, const typename P::state_type& s, const double* v, double* o) {
  q.prox_beta(s, v, 1.0, o, o);
};
template <class P>
concept has_prox_beta_at = requires(const P q, const typename P::state_type& s, double* o) {
  { q.prox_beta_at(s, 0, 0.0, 1.0, o) } -> std::same_as<double>;
};
template <class P>
concept has_weak_convexity_at = requires(const P q, const double* t, int j) {
  { q.weak_convexity_at(t, j) } -> std::same_as<double>;
};
template <class P>
concept has_distribution = requires(const P q) { q.distribution; };
template <class P>
concept has_linear_map = requires(const P q) { q.linear_map; };
template <class P>
concept has_criterion_term = requires(const P q, const typename P::state_type& s, const double* b, double* w) {
  { q.criterion_term(s, b, w) } -> std::same_as<double>;
};
template <class P>
concept has_start_value = requires(const P q, const double* t, double* b) {
  q.start_value(t, b);
};
// a penalty that keeps what it computed at the last beta in the doubles its state's `cache` points to
template <class P>
concept has_point_cache = requires(const P q, typename P::state_type& s, double* c) {
  { q.point_cache_size() } -> std::same_as<int>;
  s.cache = c;
};
template <class P>
concept has_max_total_order = requires { P::max_total_order; };
// the largest total order J + K that the penalty writes
template <class P>
constexpr int max_total_order() {
  if constexpr (has_max_total_order<P>) return P::max_total_order;
  else return 6;
}
// one coordinate per block: a diagonal map, or a separable penalty without one (a function template,
// so that the branch not taken is not instantiated: MSVC instantiates both in a non-template lambda)
template <class P>
constexpr bool separable_layout() {
  if constexpr (has_linear_map<P>) return std::decay_t<decltype(std::declval<P>().linear_map)>::is_diagonal;
  else return P::structure == penalty::penalty_structure::separable;
}
}  // namespace detail_penalty_term

/**
 * \ingroup engine_inner_objective
 * \brief Highest derivative orders of a penalty that the engine asks for: 5 in \f$\beta\f$ and 2 in \f$\theta\f$, at most 6
 *        in all.
 */
inline constexpr int penalty_max_beta_order = 5;
/**
 * \ingroup engine_inner_objective
 * \brief Highest derivative order in \f$\theta\f$ that the engine asks of a penalty.
 */
inline constexpr int penalty_max_theta_order = 2;

/**
 * \ingroup engine_inner_objective
 * \brief Host evaluator of one penalty at fixed hyperparameters, behind a virtual interface.
 *
 * Holds a copy of the penalty, its natural hyperparameters \f$\theta\f$ and the state computed
 * from them. Built by make_penalty_term() through penalty_evaluator_of.
 *
 * \see penalty_evaluator_of, penalty_term, \ref engine
 */
class penalty_evaluator {
 public:
  /**
   * \ingroup engine_inner_objective
   * \brief Virtual destructor.
   */
  virtual ~penalty_evaluator() = default;
  /**
   * \ingroup engine_inner_objective
   * \brief Dimension \f$d\f$ of the coefficient vector \f$\beta\f$.
   * \return Coefficient count \f$d\f$.
   */
  virtual int dim() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Number of natural hyperparameters \f$\theta\f$ of the penalty.
   * \return Hyperparameter count.
   */
  virtual int theta_size() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Normalization class of the penalty (`proper`, `intrinsic`, or `unnormalizable`).
   * \return Normalization class.
   */
  virtual penalty::penalty_normalization normalization() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Geometry of kinks in \f$\beta\f$.
   * \return Kink geometry.
   */
  virtual penalty::penalty_kink_geometry kinks() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Regularity in \f$\beta\f$ (`distrib::infinitely_smooth` or the continuous derivative order \f$r\f$).
   * \return Regularity order in \f$\beta\f$.
   */
  virtual int beta_regularity() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Regularity in \f$\theta\f$ (`distrib::infinitely_smooth` or the continuous derivative order \f$r\f$).
   * \return Regularity order in \f$\theta\f$.
   */
  virtual int theta_regularity() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Whether the underlying penalty provides a single-step proximal operator in \f$\beta\f$.
   * \return `true` if `prox()` is supported.
   */
  virtual bool has_prox() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Coupling structure across coordinates (`separable`, `grouped`, or `coupled`).
   * \return Penalty structure.
   */
  virtual penalty::penalty_structure structure() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Whether the penalty's Hessian may couple two coordinates of a replicate.
   * \return `true` (the default): the sparse pattern holds every pair of the replicate's coordinates; `false`:
   *         the penalty's derivatives have one block per coordinate, and the pattern holds its diagonal only.
   */
  virtual bool couples_coordinates() const { return true; }
  /**
   * \ingroup engine_inner_objective
   * \brief Weak-convexity constant \f$\rho = \sup(-\mathrm{pen}'')\f$ at the current \f$\theta\f$.
   * \return Non-negative weak-convexity constant (0 for a convex penalty).
   */
  virtual double weak_convexity() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Kind of the slope of the penalty's kinks (`none`, `finite`, or `infinite`).
   * \return Kink slope kind.
   */
  virtual penalty::penalty_kink_slope_kind kink_slope_kind() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Position and rate of kink `j` at the current \f$\theta\f$.
   *
   * Index `j` is a coordinate of \f$\beta\f$ when `kinks()` is `per_coordinate`
   * and a row of the linear map when `kinks()` is `linear_map`.
   *
   * \param j Kink index.
   * \return Location and rate, or `{0.0, 0.0}` for a penalty without kinks, an index without one, or an out-of-range index.
   * \throws std::invalid_argument when `kink_slope_kind()` is `infinite`.
   */
  virtual penalty::penalty_kink_slope kink_slope(int j) const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Number of kink indices: the rows of the linear map \f$s = D\beta\f$ whose entries carry the kinks.
   *
   * Returns `dim()` when `kinks()` is `per_coordinate` (\f$D\f$ is the identity, diagonal maps included),
   * the rows of the linear map when `kinks()` is `linear_map`, and `0` without kinks.
   * \return Number of kink indices.
   * \throws std::invalid_argument when `kinks()` is `radial`.
   * \see kink_map_apply(), kink_map_apply_transpose(), kink_slope()
   */
  virtual int kink_map_rows() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the kink functionals \f$s = D\beta\f$ (\f$\beta\f$ when `kinks()` is `per_coordinate`, diagonal maps included).
   * \param beta `dim()` coefficients.
   * \param s `kink_map_rows()` values receiving \f$D\beta\f$.
   * \throws std::invalid_argument when `kinks()` is `radial`.
   * \see kink_map_rows(), kink_map_apply_transpose()
   */
  virtual void kink_map_apply(const double* beta, double* s) const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the transpose \f$D^\top g\f$ of the kink map (\f$g\f$ when `kinks()` is `per_coordinate`, diagonal maps included).
   * \param g `kink_map_rows()` values.
   * \param out `dim()` values receiving \f$D^\top g\f$.
   * \throws std::invalid_argument when `kinks()` is `radial`.
   * \see kink_map_rows(), kink_map_apply()
   */
  virtual void kink_map_apply_transpose(const double* g, double* out) const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Derivative of order \f$J\f$ in \f$\beta\f$ of the smooth remainder
   * \f$r(\beta) = \mathrm{pen}(\beta) - \sum_j \lambda_j \lvert s_j - c_j \rvert\f$ of a penalty with kinks of
   * finite slope (\f$s = D\beta\f$, location \f$c_j\f$ and rate \f$\lambda_j\f$ from kink_slope()).
   *
   * Uses the same block layout and return value as derivative(), at orders \f$J = 1, \dots,\f$
   * `penalty_max_beta_order` in \f$\beta\f$ and \f$K = 0\f$ in \f$\theta\f$ (derivative() refuses orders
   * above beta_regularity()). At \f$J = 1\f$, it subtracts
   * \f$\sum_j \lambda_j \operatorname{sign}(s_j - c_j)\, a_j\f$ (with \f$a_j\f$ row \f$j\f$ of \f$D\f$,
   * \f$\operatorname{sign}(0) = 0\f$, and \f$s\f$ evaluated in the penalty's own arithmetic against the
   * inner penalty's kinks through a map) and returns `true`. At \f$J \ge 2\f$ it evaluates the penalty's
   * derivative.
   * \param J Derivative order in \f$\beta\f$ (\f$1 \le J \le\f$ `penalty_max_beta_order`).
   * \param K Derivative order in \f$\theta\f$ (must be `0`).
   * \param idx Unused (`K` is `0`).
   * \param beta `dim()` coefficients.
   * \param out `tensor_size(J)` doubles receiving the derivative in block layout.
   * \return `false` (`out` untouched) when \f$J \ge 2\f$ and every block is zero by structure; `true` otherwise.
   * \throws std::invalid_argument when `kink_slope_kind()` is not `finite`, or for any other order.
   * \see derivative(), kink_slope_kind(), kink_slope(), kink_map_apply()
   */
  virtual bool kink_remainder_derivative(int J, int K, const int* idx, const double* beta, double* out) = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief The second derivative in \f$\beta\f$ of a penalty with a radial kink, in the block layout of derivative().
   *
   * derivative() refuses it, because beta_regularity() is that of the kink. Away from the kink it is finite. At the kink
   * it is the limit where the penalty has one there, and has entries that are not finite otherwise.
   * \param beta `dim()` coefficients.
   * \param out `tensor_size(2)` doubles.
   * \return `false`, `out` untouched, when the derivative is zero by structure.
   * \throws std::invalid_argument when `kinks()` is not `radial`.
   */
  virtual bool curvature_off_radial_kink(const double* beta, double* out) {
    (void)beta, (void)out;
    throw std::invalid_argument("penalty_evaluator: curvature_off_radial_kink() is for a penalty with a radial kink");
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Number of blocks in the penalty's derivative layout.
   * \return Block count.
   */
  virtual int n_blocks() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief First coordinate of block `g` in the penalty's numbering (`dim()` when `g == n_blocks()`).
   * \param g Block index in \f$[0,\f$ `n_blocks()`\f$]\f$.
   * \return Starting coordinate index.
   */
  virtual int block_start(int g) const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Sets the natural hyperparameters and computes the state.
   * \param theta `theta_size()` values, copied.
   */
  virtual void set_theta(const double* theta) = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Says that the next evaluations are at the coordinates of replicate `r`.
   *
   * A penalty that keeps what it computed at the last \f$\beta\f$ then keeps it once per replicate, so that
   * another pass over the replicates at the same coordinates does not compute it again. What is kept is read
   * only at the \f$\beta\f$ it was computed at: any `r` gives the same values. The default does nothing.
   * \param r Index of the replicate.
   */
  virtual void set_replicate(int r) { (void)r; }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the penalty at \f$\beta\f$ and the current \f$\theta\f$.
   * \param beta `dim()` coefficients.
   * \return The penalty value, its normalizing constant included.
   */
  virtual double value(const double* beta) = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Derivatives `J` in \f$\beta\f$ and `K` in \f$\theta\f$ along the sorted tuple `idx`, in the block layout.
   * \param J Order in \f$\beta\f$, at most `penalty_max_beta_order` and at most `beta_regularity()`.
   * \param K Order in \f$\theta\f$, at most `penalty_max_theta_order` and at most `theta_regularity()`.
   * \param idx Sorted tuple of `K` indices of \f$\theta\f$.
   * \param beta `dim()` coefficients.
   * \param out `tensor_size(J)` doubles.
   * \return `false`, `out` untouched, when the block is zero by structure.
   */
  virtual bool derivative(int J, int K, const int* idx, const double* beta, double* out) = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Proximal operator \f$\arg\min_b \{\mathrm{pen}(b) + \lVert b - v\rVert^2/(2t)\}\f$ at the current \f$\theta\f$.
   * \param v `dim()` values.
   * \param t Step.
   * \param out `dim()` values.
   */
  virtual void prox(const double* v, double t, double* out) = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Whether the penalty adds a term \f$C(\beta; \theta)\f$ to the marginal criterion, not to the inner objective.
   * \return `true` when the penalty supplies a criterion term, `false` otherwise.
   */
  virtual bool has_criterion_term() const { return false; }
  /**
   * \ingroup engine_inner_objective
   * \brief Evaluates the marginal criterion term \f$C(\beta; \theta)\f$ at \f$\beta\f$ and the current \f$\theta\f$.
   * \param beta `dim()` coefficients.
   * \return The criterion term value (`0.0` when the penalty has none).
   */
  virtual double criterion_term(const double* beta) {
    (void)beta;
    return 0.0;
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Derivatives of the criterion term \f$C\f$: order `J` in \f$\beta\f$ and `K` in \f$\theta\f$ along `idx` (\f$1 \le J + K \le 4\f$,
   * \f$K \le 2\f$).
   *
   * Output layout: `J = 0` writes one scalar; `J >= 1` writes `dim()` values (the diagonal).
   *
   * \param J Order in \f$\beta\f$.
   * \param K Order in \f$\theta\f$.
   * \param idx Sorted tuple of `K` indices of \f$\theta\f$.
   * \param beta `dim()` coefficients.
   * \param out Output buffer of length `1` (`J == 0`) or `dim()` (`J >= 1`).
   * \return `false` (`out` untouched) when structurally zero or when the penalty has no criterion term.
   */
  virtual bool criterion_term_derivative(int J, int K, const int* idx, const double* beta, double* out) {
    (void)J;
    (void)K;
    (void)idx;
    (void)beta;
    (void)out;
    return false;
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Writes a starting value for one replicate's coordinates at the current \f$\theta\f$.
   * \param beta Output buffer of `dim()` values.
   * \return `true` when a start value was written, `false` otherwise.
   */
  virtual bool start_value(double* beta) const {
    (void)beta;
    return false;
  }
  /**
   * \ingroup engine_inner_objective
   * \brief Clones the evaluator, preserving its current \f$\theta\f$ and state.
   * \return Owning pointer to a copy.
   */
  virtual std::unique_ptr<penalty_evaluator> clone() const = 0;
  /**
   * \ingroup engine_inner_objective
   * \brief Weak-convexity constant of the penalty along coordinate `j` of a replicate alone, at the current \f$\theta\f$.
   * \param j Coordinate index within a replicate.
   * \return Weak-convexity constant along coordinate `j`; default: `weak_convexity()`, which bounds it.
   */
  virtual double weak_convexity_at(int j) const { (void)j; return weak_convexity(); }
  /**
   * \ingroup engine_inner_objective
   * \brief Proximal operator of coordinate `j` alone at the current \f$\theta\f$.
   *
   * Default: evaluates `prox()` on a vector of `dim()` zeros with `v` at coordinate `j` and returns coordinate `j`.
   * \param j Coordinate index within a replicate.
   * \param v Coordinate value.
   * \param t Step.
   * \return Minimizer for coordinate `j`.
   */
  // last virtual function of the class so that the vtable positions of the earlier ones do not change
  virtual double prox_at(int j, double v, double t) {
    const int d = dim();
    std::vector<double> in(d, 0.0), out(d);
    in[j] = v;
    prox(in.data(), t, out.data());
    return out[j];
  }

  /**
   * \ingroup engine_inner_objective
   * \brief Number of doubles in a block-layout derivative tensor of order `J` in \f$\beta\f$.
   * \param J Derivative order in \f$\beta\f$ (`0` returns `1`).
   * \return Total scalar entries summed across all blocks.
   */
  int tensor_size(int J) const {
    if (J == 0) return 1;
    int n = 0;
    for (int g = 0; g < n_blocks(); ++g) n += distrib::sym_tensor_size(block_start(g + 1) - block_start(g), J);
    return n;
  }
};

/**
 * \ingroup engine_inner_objective
 * \brief The penalty_evaluator of a penalty type `P` of laplace::penalty.
 *
 * The block layout is that of `P`: the blocks of its distribution for a `distrib_penalty`, one
 * coordinate per block for a separable penalty without a distribution (SCAD, MCP, a diagonal map),
 * one block otherwise.
 *
 * \tparam P Type satisfying `penalty::penalty`, with `theta_state`, `value` and `value_dbeta_dk`.
 * \see penalty_evaluator, make_penalty_term(), \ref engine
 */
template <penalty::penalty P>
class penalty_evaluator_of final : public penalty_evaluator {
 public:
  /**
   * \brief Wraps a copy of `p`, with no state until set_theta().
   * \param p The penalty.
   */
  explicit penalty_evaluator_of(const P& p)
      : p_(p), theta_(p.theta_size(), 0.0), w_(static_cast<std::size_t>(p.state_size() + p.scratch_size()) + 1, 0.0) {}
  penalty_evaluator_of(const penalty_evaluator_of& o) : p_(o.p_), theta_(o.theta_), w_(o.w_.size(), 0.0) {
    if (o.have_) set_theta(theta_.data());
  }

  int dim() const override { return p_.dim(); }
  int theta_size() const override { return p_.theta_size(); }
  penalty::penalty_normalization normalization() const override { return P::normalization; }
  penalty::penalty_kink_geometry kinks() const override { return P::kinks; }
  int beta_regularity() const override { return P::beta_regularity; }
  int theta_regularity() const override { return P::theta_regularity; }
  bool has_prox() const override { return detail_penalty_term::has_prox_beta<P>; }
  penalty::penalty_structure structure() const override { return P::structure; }
  bool couples_coordinates() const override { return !detail_penalty_term::separable_layout<P>(); }
  double weak_convexity() const override { return p_.weak_convexity(theta_.data()); }
  double weak_convexity_at(int j) const override {
    if constexpr (detail_penalty_term::has_weak_convexity_at<P>) return p_.weak_convexity_at(theta_.data(), j);
    else return (void)j, p_.weak_convexity(theta_.data());
  }
  penalty::penalty_kink_slope_kind kink_slope_kind() const override { return P::kink_slope_kind; }
  penalty::penalty_kink_slope kink_slope(int j) const override {
    if constexpr (P::kink_slope_kind == penalty::penalty_kink_slope_kind::finite)
      return p_.kink_slope(theta_.data(), j);
    else if constexpr (P::kink_slope_kind == penalty::penalty_kink_slope_kind::none)
      return {0.0, 0.0};
    else
      throw std::invalid_argument("penalty_evaluator: a kink of infinite slope has no position and rate");
  }
  int kink_map_rows() const override {
    if constexpr (P::kinks == penalty::penalty_kink_geometry::none) return 0;
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::per_coordinate) return p_.dim();
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::linear_map) return p_.linear_map.m();
    else throw std::invalid_argument("penalty_evaluator: radial kinks have no linear kink map");
  }
  void kink_map_apply(const double* beta, double* s) const override {
    if constexpr (P::kinks == penalty::penalty_kink_geometry::per_coordinate) std::copy(beta, beta + p_.dim(), s);
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::linear_map) p_.linear_map.apply(beta, s);
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::radial)
      throw std::invalid_argument("penalty_evaluator: radial kinks have no linear kink map");
  }
  void kink_map_apply_transpose(const double* g, double* out) const override {
    if constexpr (P::kinks == penalty::penalty_kink_geometry::per_coordinate) std::copy(g, g + p_.dim(), out);
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::linear_map) p_.linear_map.apply_transpose(g, out);
    else if constexpr (P::kinks == penalty::penalty_kink_geometry::radial)
      throw std::invalid_argument("penalty_evaluator: radial kinks have no linear kink map");
  }
  int n_blocks() const override {
    if constexpr (detail_penalty_term::has_distribution<P>) return distrib::mv_n_blocks(p_.distribution);
    else if constexpr (separable_layout) return p_.dim();
    else return 1;
  }
  int block_start(int g) const override {
    if constexpr (detail_penalty_term::has_distribution<P>) return distrib::mv_block_start(p_.distribution, distrib::y_slot, g);
    else if constexpr (separable_layout) return g;
    else return g == 0 ? 0 : p_.dim();
  }
  void set_theta(const double* theta) override {
    std::copy(theta, theta + p_.theta_size(), theta_.begin());
    st_ = p_.theta_state(theta_.data(), w_.data());
    have_ = true;
    caches_.clear();
    if constexpr (detail_penalty_term::has_point_cache<P>) own_cache_ = st_.cache;
  }
  void set_replicate(int r) override {
    if constexpr (detail_penalty_term::has_point_cache<P>) {
      const std::size_t m = static_cast<std::size_t>(p_.point_cache_size()), at = m * static_cast<std::size_t>(r);
      if (at + m > max_cache_doubles) {
        st_.cache = own_cache_;
        return;
      }
      if (caches_.size() < at + m) caches_.resize(at + m, -1.0);
      st_.cache = caches_.data() + at;
    } else {
      (void)r;
    }
  }
  double value(const double* beta) override { return p_.value(st_, beta, scratch()); }
  bool derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if (K > penalty_max_theta_order || J > penalty_max_beta_order || J + K > 6 || K > P::theta_regularity)
      throw std::invalid_argument("penalty_evaluator: a derivative order the engine does not ask for");
    if (J + K > detail_penalty_term::max_total_order<P>())
      throw std::invalid_argument("penalty_evaluator: this penalty has derivatives up to total order " +
                                  std::to_string(detail_penalty_term::max_total_order<P>()));
    if (J > P::beta_regularity)
      throw std::invalid_argument("penalty_evaluator: an order in beta above the penalty's beta_regularity (" +
                                  std::to_string(J) + " > " + std::to_string(P::beta_regularity) + ")");
    return dispatch_j(J, K, idx, beta, out, std::make_integer_sequence<int, penalty_max_beta_order + 1>{});
  }
  bool kink_remainder_derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if constexpr (P::kink_slope_kind != penalty::penalty_kink_slope_kind::finite) {
      throw std::invalid_argument("penalty_evaluator: a smooth remainder exists only for kinks of finite slope");
    } else {
      if (J < 1 || K != 0 || J > penalty_max_beta_order)
        throw std::invalid_argument("penalty_evaluator: the smooth remainder is read at orders 1 to " +
                                    std::to_string(penalty_max_beta_order) + " in beta and 0 in theta");
      // orders 2 and above are the penalty's own; at order 1 the kink term is removed with the sign the
      // penalty itself sees
      bool r = dispatch_j(J, K, idx, beta, out, std::make_integer_sequence<int, penalty_max_beta_order + 1>{});
      if (J == 1) {
        if (!r) std::fill(out, out + p_.dim(), 0.0);
        subtract_kink_term(beta, out);
        r = true;
      }
      return r;
    }
  }
  bool curvature_off_radial_kink(const double* beta, double* out) override {
    if constexpr (P::kinks == penalty::penalty_kink_geometry::radial) return call<2, 0>(nullptr, beta, out);
    else return penalty_evaluator::curvature_off_radial_kink(beta, out);
  }
  void prox(const double* v, double t, double* out) override {
    if constexpr (detail_penalty_term::has_prox_beta<P>)
      p_.prox_beta(st_, v, t, out, scratch());
    else
      throw std::invalid_argument("penalty_evaluator: the penalty has no proximal operator");
  }
  double prox_at(int j, double v, double t) override {
    if constexpr (detail_penalty_term::has_prox_beta_at<P>)
      return p_.prox_beta_at(st_, j, v, t, scratch());
    else
      return penalty_evaluator::prox_at(j, v, t);
  }
  bool has_criterion_term() const override { return detail_penalty_term::has_criterion_term<P>; }
  double criterion_term(const double* beta) override {
    if constexpr (detail_penalty_term::has_criterion_term<P>)
      return p_.criterion_term(st_, beta, scratch());
    else
      return (void)beta, 0.0;
  }
  bool criterion_term_derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if constexpr (detail_penalty_term::has_criterion_term<P>) {
      if (J == 0 && K == 1) return p_.template criterion_term_dbeta_dk<0, 1>(st_, beta, idx, out, scratch());
      if (J == 1 && K == 0) return p_.template criterion_term_dbeta_dk<1, 0>(st_, beta, idx, out, scratch());
      if (J == 0 && K == 2) return p_.template criterion_term_dbeta_dk<0, 2>(st_, beta, idx, out, scratch());
      if (J == 1 && K == 1) return p_.template criterion_term_dbeta_dk<1, 1>(st_, beta, idx, out, scratch());
      if (J == 2 && K == 0) return p_.template criterion_term_dbeta_dk<2, 0>(st_, beta, idx, out, scratch());
      if (J == 2 && K == 1) return p_.template criterion_term_dbeta_dk<2, 1>(st_, beta, idx, out, scratch());
      if (J == 3 && K == 0) return p_.template criterion_term_dbeta_dk<3, 0>(st_, beta, idx, out, scratch());
      if (J == 1 && K == 2) return p_.template criterion_term_dbeta_dk<1, 2>(st_, beta, idx, out, scratch());
      if (J == 2 && K == 2) return p_.template criterion_term_dbeta_dk<2, 2>(st_, beta, idx, out, scratch());
      if (J == 3 && K == 1) return p_.template criterion_term_dbeta_dk<3, 1>(st_, beta, idx, out, scratch());
      if (J == 4 && K == 0) return p_.template criterion_term_dbeta_dk<4, 0>(st_, beta, idx, out, scratch());
      throw std::invalid_argument("penalty_evaluator: criterion_term_derivative requires 1 <= J + K <= 4 and K <= 2");
    } else {
      (void)J;
      (void)K;
      (void)idx;
      (void)beta;
      (void)out;
      return false;
    }
  }
  bool start_value(double* beta) const override {
    if constexpr (detail_penalty_term::has_start_value<P>) {
      p_.start_value(theta_.data(), beta);
      return true;
    } else {
      (void)beta;
      return false;
    }
  }
  std::unique_ptr<penalty_evaluator> clone() const override { return std::make_unique<penalty_evaluator_of>(*this); }

 private:
  static constexpr bool separable_layout = detail_penalty_term::separable_layout<P>();
  P p_;
  std::vector<double> theta_, w_;
  typename P::state_type st_{};
  bool have_ = false;
  // one cache per replicate (has_point_cache), up to 16 MB; the replicates beyond share the state's own
  static constexpr std::size_t max_cache_doubles = std::size_t{1} << 21;
  std::vector<double> caches_;
  double* own_cache_ = nullptr;

  double* scratch() { return w_.data() + p_.state_size(); }

  // out -= D' (rate sign(s - c)), s = D beta and the kinks as the penalty computes them: through a linear
  // map u = D beta against the kinks of the inner penalty, otherwise beta against the penalty's own
  void subtract_kink_term(const double* beta, double* out) const {
    auto sgn = [](double z) { return z > 0.0 ? 1.0 : (z < 0.0 ? -1.0 : 0.0); };
    if constexpr (requires { p_.linear_map; p_.inner_penalty; }) {
      const int m = p_.linear_map.m();
      std::vector<double> u(m), gu(m), t(p_.dim());
      p_.linear_map.apply(beta, u.data());
      for (int j = 0; j < m; ++j) {
        const auto k = p_.inner_penalty.kink_slope(theta_.data(), j);
        gu[j] = k.rate * sgn(u[j] - k.location);
      }
      p_.linear_map.apply_transpose(gu.data(), t.data());
      for (int i = 0; i < p_.dim(); ++i) out[i] -= t[i];
    } else {
      for (int j = 0; j < p_.dim(); ++j) {
        const auto k = p_.kink_slope(theta_.data(), j);
        out[j] -= k.rate * sgn(beta[j] - k.location);
      }
    }
  }

  template <int J, int K>
  bool call(const int* idx, const double* beta, double* out) {
    // refused in derivative(); never reached (the penalties give total orders J + K up to max_total_order())
    if constexpr (K > P::theta_regularity || J + K > detail_penalty_term::max_total_order<P>()) return false;
    else return p_.template value_dbeta_dk<J, K>(st_, beta, idx, out, scratch());
  }
  template <int J, int... Ks>
  bool dispatch_k(int K, const int* idx, const double* beta, double* out, std::integer_sequence<int, Ks...>) {
    bool r = false;
    ((K == Ks ? (r = call<J, Ks>(idx, beta, out), true) : false) || ...);
    return r;
  }
  template <int... Js>
  bool dispatch_j(int J, int K, const int* idx, const double* beta, double* out, std::integer_sequence<int, Js...>) {
    bool r = false;
    ((J == Js ? (r = dispatch_k<Js>(K, idx, beta, out, std::make_integer_sequence<int, penalty_max_theta_order + 1>{}), true)
              : false) ||
     ...);
    return r;
  }
};

/**
 * \ingroup engine_inner_objective
 * \brief An outer coordinate that carries a hyperparameter: the bijector from its natural value to the free scale.
 *
 * The natural value is \f$\theta = \phi(u)\f$, \f$\phi\f$ the inverse of `map`: `scalar_bijector::lower_bounded(0)`
 * (the logarithm) for a scale or a rate, the identity for a parameter of a `pdmat` structure, which
 * is already free.
 *
 * `max_outer_step` bounds the change of \f$u\f$ in one step of the outer Newton optimizer (fit_marginal()), in the units of
 * the free scale: on the logarithmic scale of a standard deviation or of a rate, 5 is a factor of 148. The whole step is
 * scaled, so that its direction is kept. A bound that is given must be positive; infinity means none. Without one the
 * marginal criterion takes 5, and no bound for a coordinate that a term lists in `penalty_term::design_coefficients`: a
 * coefficient has the units of its explanatory variable, so that no length has a meaning for it. The `max_step` of the
 * optimizer still bounds every coordinate.
 *
 * \see penalty_term, \ref engine
 */
struct penalty_hyperparameter {
  bijector::scalar_bijector map{};  ///< natural value to free coordinate
  std::optional<double> max_outer_step{};  ///< largest change of the free coordinate in one outer Newton step; empty: see above
};

/**
 * \ingroup engine_inner_objective
 * \brief One penalty applied to several gathered lists of model coordinates, sharing its hyperparameters.
 *
 * \see make_penalty_term(), penalty_evaluator, \ref engine
 */
struct penalty_term {
  std::shared_ptr<const penalty_evaluator> penalty;  ///< the penalty (cloned by whoever evaluates it)
  std::vector<std::vector<int>> replicates;          ///< each a list of `penalty->dim()` model coordinates
  std::vector<int> theta_source;                     ///< per hyperparameter: its outer coordinate, or \f$-1\f$ when fixed
  std::vector<double> theta_value;                   ///< per hyperparameter: its natural value where fixed
  /// The outer coordinates that are coefficients of explanatory variables on a hyperparameter (make_design_penalty_terms()).
  std::vector<int> design_coefficients{};
};

/**
 * \ingroup engine_inner_objective
 * \brief Builds a penalty_term from a penalty of laplace::penalty.
 * \tparam P Penalty type.
 * \param p The penalty.
 * \param replicates The gathered coordinate lists, each of length `p.dim()`.
 * \param theta_source Per hyperparameter, the index of the outer hyperparameter it reads, or \f$-1\f$ for fixed.
 * \param theta_value Per hyperparameter, its natural value (used where fixed; it may be empty when none is fixed).
 * \return The term.
 */
template <penalty::penalty P>
penalty_term make_penalty_term(const P& p, std::vector<std::vector<int>> replicates, std::vector<int> theta_source,
                               std::vector<double> theta_value = {}) {
  const int h = p.theta_size();
  if (static_cast<int>(theta_source.size()) != h)
    throw std::invalid_argument("make_penalty_term: one source per hyperparameter");
  if (theta_value.empty()) theta_value.assign(h, 0.0);
  if (static_cast<int>(theta_value.size()) != h) throw std::invalid_argument("make_penalty_term: one value per hyperparameter");
  for (int j = 0; j < h; ++j)
    if (theta_source[j] < 0 && theta_source[j] != -1) throw std::invalid_argument("make_penalty_term: a source below -1");
  for (const auto& r : replicates)
    if (static_cast<int>(r.size()) != p.dim()) throw std::invalid_argument("make_penalty_term: a replicate of the wrong length");
  return penalty_term{std::make_shared<penalty_evaluator_of<P>>(p), std::move(replicates), std::move(theta_source),
                      std::move(theta_value)};
}

/**
 * \ingroup engine_inner_objective
 * \brief Calls `f(c, value)` for every entry of a derivative of order `J` in \f$\beta\f$, at every distinct permutation of its tuple.
 *
 * `c` holds `J` coordinates in the penalty's numbering; the sum of `f` over the calls is the full
 * contraction of the symmetric tensor.
 *
 * \param e The evaluator whose block layout the tensor has.
 * \param J Order, \f$1 \le J \le\f$ penalty_max_beta_order.
 * \param t The tensor, `e.tensor_size(J)` doubles.
 * \param f Callable `(const int* c, double value)`.
 */
template <class F>
void for_each_penalty_entry(const penalty_evaluator& e, int J, const double* t, F&& f) {
  int q = 0;
  for (int g = 0; g < e.n_blocks(); ++g) {
    const int s = e.block_start(g), n = e.block_start(g + 1) - s;
    int tu[penalty_max_beta_order] = {}, c[penalty_max_beta_order];
    do {
      const double v = t[q++];
      if (v != 0.0) {
        for (int r = 0; r < J; ++r) c[r] = s + tu[r];
        std::sort(c, c + J);
        do f(static_cast<const int*>(c), v);
        while (std::next_permutation(c, c + J));
      }
    } while (distrib::detail_mv::next_block_tuple(n, J, tu));
  }
}

/**
 * \ingroup engine_inner_objective
 * \brief Calls `f(c, w)` once for every distinct split of every entry of a derivative of order `J` in \f$\beta\f$ into groups of roles.
 *
 * The `J` slots of the tensor are cut into consecutive groups of sizes `groups[0]`, `groups[1]`, ...
 * (summing to `J`). For each entry, `f` is called once for every distinct way of distributing its
 * index multiset among the groups, with `c` holding the indices of each group sorted, and
 * \f$w = t \prod_g m_g\f$, where \f$m_g\f$ is the number of distinct orderings of group \f$g\f$.
 * When `f` is symmetric within every group, the sum of `f` over the calls equals the sum of
 * for_each_penalty_entry() over every distinct permutation; a callback that is not symmetric within a
 * group averages over that group's orderings itself.
 *
 * \param e The evaluator whose block layout the tensor has.
 * \param J Order, \f$1 \le J \le\f$ penalty_max_beta_order.
 * \param t The tensor, `e.tensor_size(J)` doubles.
 * \param groups Sizes of the groups, each at least 1, summing to `J`.
 * \param f Callable `(const int* c, double w)`.
 */
template <int G, class F>
void for_each_penalty_split(const penalty_evaluator& e, int J, const double* t, const int (&groups)[G], F&& f) {
  int sum = 0;
  for (int g = 0; g < G; ++g) sum += groups[g];
  if (sum != J) throw std::invalid_argument("for_each_penalty_split: the groups must sum to the order");
  // the number of distinct orderings of a sorted run x[0..m): m! / prod (run length)!
  auto orderings = [](const int* x, int m) {
    int num = 1, den = 1;
    for (int i = 1, run = 1; i <= m; ++i) {
      num *= i;
      if (i < m && x[i] == x[i - 1]) den *= ++run;
      else run = 1;
    }
    return num / den;
  };
  int q = 0;
  for (int b = 0; b < e.n_blocks(); ++b) {
    const int s = e.block_start(b), n = e.block_start(b + 1) - s;
    int tu[penalty_max_beta_order] = {}, c[penalty_max_beta_order];
    do {
      const double v = t[q++];
      if (v != 0.0) {
        for (int r = 0; r < J; ++r) c[r] = s + tu[r];
        std::sort(c, c + J);
        // ponytail: walk all J! <= 120 orderings and keep those sorted within each group (one per split);
        // integer work only, the callback runs once per split
        do {
          bool sorted = true;
          for (int g = 0, o = 0; sorted && g < G; o += groups[g++])
            for (int r = o + 1; r < o + groups[g]; ++r)
              if (c[r - 1] > c[r]) sorted = false;
          if (!sorted) continue;
          double w = v;
          for (int g = 0, o = 0; g < G; o += groups[g++]) w *= orderings(c + o, groups[g]);
          f(static_cast<const int*>(c), w);
        } while (std::next_permutation(c, c + J));
      }
    } while (distrib::detail_mv::next_block_tuple(n, J, tu));
  }
}

}  // namespace laplace::engine
