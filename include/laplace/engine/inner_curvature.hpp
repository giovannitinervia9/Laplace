#pragma once

// What is read from the curvature at the minimum of an inner objective, after a fit (laplace::engine).
//
// At a point x the curvature of the inner objective is the sum of two parts: the observed information of the
// log-likelihood, and the second derivative of the penalties. This header keeps them apart as lists of entries
// (log_likelihood_information, penalty_curvature), gives the degrees of freedom of the coordinates, which read both
// the inverse of the sum and the first part, and holds the factor of the sum for a fit that has no marginal
// criterion (factorized_inner_curvature). A fit through laplace_marginal_criterion reads the same quantities from the
// criterion, which holds the factor already. Host code; the factorization is sparse_ldlt's.

#include <laplace/engine/inner_fit.hpp>
#include <laplace/sparse/sparse_ldlt.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_inner_fit
 * \brief A symmetric matrix over the \f$N\f$ model coordinates as the list of its lower triangle, each pair once.
 * \see log_likelihood_information(), penalty_curvature(), \ref engine
 */
struct symmetric_entries {
  int n = 0;                  ///< the dimension \f$N\f$
  std::vector<int> row;       ///< row of each entry, at least its column
  std::vector<int> column;    ///< column of each entry
  std::vector<double> value;  ///< the entries
};

/**
 * \ingroup engine_inner_fit
 * \brief One symmetric matrix over the \f$N\f$ model coordinates per outer coordinate, on one list of positions.
 *
 * The positions are those of the information of the log-likelihood, then the pairs that the penalties couple, each part
 * without repetitions. A pair in both parts appears twice, and its two values add up.
 * \see laplace_marginal_criterion::curvature_derivative(), \ref engine
 */
struct curvature_derivative_entries {
  int n = 0;                  ///< the dimension \f$N\f$
  int n_outer = 0;            ///< the number \f$A\f$ of outer coordinates
  std::vector<int> row;       ///< row of each position, at least its column
  std::vector<int> column;    ///< column of each position
  std::vector<double> value;  ///< the entries, `row.size()` per outer coordinate, one outer coordinate after the other
  /**
   * \brief The numbers \f$y^\top \dot H_a y\f$, \f$\dot H_a\f$ the matrix of outer coordinate \f$a\f$.
   *
   * With \f$y = P w\f$ they are minus the derivatives of the variance \f$w^\top P w\f$ in the outer vector. \f$y\f$ must be
   * laplace_marginal_criterion::inverse_curvature_times() with inner_curvature_directions::off_kinks, since the matrices
   * follow a mode whose indices at their kink stay there; without kinked penalties the two directions are the same.
   * \param y Vector of length \f$N\f$.
   * \return One number per outer coordinate.
   * \throws std::invalid_argument when `y` has another length.
   */
  std::vector<double> quadratic_forms(const std::vector<double>& y) const {
    if (static_cast<int>(y.size()) != n)
      throw std::invalid_argument("curvature_derivative_entries: a vector of N entries is needed");
    std::vector<double> o(static_cast<std::size_t>(n_outer), 0.0);
    const std::size_t entries = row.size();
    for (std::size_t a = 0; a < o.size(); ++a)
      for (std::size_t q = 0; q < entries; ++q)
        o[a] += (row[q] == column[q] ? 1.0 : 2.0) * value[a * entries + q] * y[static_cast<std::size_t>(row[q])] *
                y[static_cast<std::size_t>(column[q])];
    return o;
  }
};

/**
 * \ingroup engine_inner_fit
 * \brief Pivots of the factor \f$L D L^\top\f$ of a curvature.
 *
 * A held coordinate has the row of the identity in the factorized matrix, hence a pivot equal to 1.
 * \see factorized_inner_curvature, laplace_marginal_criterion::inner_curvature_pivots(), \ref engine
 */
struct curvature_pivots {
  bool available = false;  ///< `false` when no positive definite factor is held; the other fields then have no meaning
  double smallest = std::numeric_limits<double>::quiet_NaN();             ///< smallest entry of \f$D\f$
  double largest = std::numeric_limits<double>::quiet_NaN();              ///< largest entry of \f$D\f$
  double log_abs_determinant = std::numeric_limits<double>::quiet_NaN();  ///< sum of \f$\log|D_{ii}|\f$
  long factor_nonzeros = 0;  ///< entries of \f$L\f$ below its diagonal
};

/**
 * \ingroup engine_inner_fit
 * \brief The directions in which the inverse of a curvature lets the coordinates move.
 *
 * They differ only at a mode where a penalty has indices that sit at their kink.
 * \see laplace_marginal_criterion::inverse_curvature_times(), \ref engine_kinked
 */
enum class inner_curvature_directions : int {
  all_free,   ///< every coordinate that is not held
  off_kinks,  ///< the active set: only the directions that leave every index at its kink where it is
};

/**
 * \ingroup engine_inner_fit
 * \brief The observed information of the log-likelihood at the last assembly of an objective, held coordinates included.
 *
 * The entries are those of row_model_objective::last_assembly(), which holds an information only after an evaluation
 * that asked for the curvature.
 * \param objective The inner objective.
 * \return Minus the second derivative of the weighted log-likelihood in the coordinates.
 */
template <class List, class Curvature>
symmetric_entries log_likelihood_information(const row_model_objective<List, Curvature>& objective) {
  const row_model& m = detail_inner_start::model_access::of(objective);
  symmetric_entries e;
  e.n = m.n_coordinates();
  e.row = m.information_row;
  e.column = m.information_column;
  e.value = objective.last_assembly().information;
  if (e.value.size() != e.row.size())
    throw std::logic_error("log_likelihood_information: the last assembly holds no information");
  return e;
}

namespace detail_inner_curvature {

// the entries (column * n + row, value), those at one pair summed
inline symmetric_entries merged(std::vector<std::pair<long long, double>> all, int n) {
  std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  symmetric_entries e;
  e.n = n;
  for (std::size_t q = 0; q < all.size(); ++q) {
    if (q > 0 && all[q].first == all[q - 1].first) {
      e.value.back() += all[q].second;
      continue;
    }
    e.column.push_back(static_cast<int>(all[q].first / n));
    e.row.push_back(static_cast<int>(all[q].first % n));
    e.value.push_back(all[q].second);
  }
  return e;
}
inline symmetric_entries sum(const symmetric_entries& a, const symmetric_entries& b) {
  std::vector<std::pair<long long, double>> all;
  for (const auto* e : {&a, &b})
    for (std::size_t q = 0; q < e->value.size(); ++q)
      all.push_back({static_cast<long long>(e->column[q]) * a.n + e->row[q], e->value[q]});
  return merged(std::move(all), a.n);
}

}  // namespace detail_inner_curvature

/**
 * \ingroup engine_inner_fit
 * \brief The second derivative of the penalties at `x`, held coordinates included.
 * \tparam X Callable supporting `x(j)` for coordinate index `j`.
 * \param penalties The penalty terms at their current hyperparameters.
 * \param x Model coordinates.
 * \param n Number of model coordinates.
 * \return The entries of the lower triangle, sorted by column and row, those of different terms at one pair summed.
 */
template <class X>
symmetric_entries penalty_curvature(const penalty_set& penalties, const X& x, int n) {
  std::vector<std::pair<long long, double>> all;
  penalties.for_each_hessian_entry(x, [&](int r, int c, double v) {
    if (r >= c) all.push_back({static_cast<long long>(c) * n + r, v});
  });
  return detail_inner_curvature::merged(std::move(all), n);
}

/**
 * \ingroup engine_inner_fit
 * \brief The diagonal of \f$P \mathcal I\f$: \f$d_j = \sum_k P_{jk} \mathcal I_{kj}\f$, with \f$\mathcal I\f$ the information of the log-likelihood.
 *
 * \f$P\f$ is the inverse of the curvature of the penalized objective. The sum of \f$d_j\f$ over the coordinates of a term
 * is the effective degrees of freedom of the term.
 * \tparam InverseEntry Callable `inverse_entry(i, j)` giving \f$P_{ij}\f$.
 * \param information \f$\mathcal I\f$, by its lower triangle.
 * \param inverse_entry \f$P\f$ at the pairs where \f$\mathcal I\f$ has an entry; zero on held coordinates.
 * \return One number per coordinate.
 */
template <class InverseEntry>
std::vector<double> degrees_of_freedom_by_coordinate(const symmetric_entries& information, InverseEntry&& inverse_entry) {
  std::vector<double> d(static_cast<std::size_t>(information.n), 0.0);
  for (std::size_t q = 0; q < information.value.size(); ++q) {
    const int r = information.row[q], c = information.column[q];
    const double t = inverse_entry(r, c) * information.value[q];
    d[static_cast<std::size_t>(r)] += t;
    if (r != c) d[static_cast<std::size_t>(c)] += t;
  }
  return d;
}

namespace detail_inner_curvature {

struct kink_functional {
  double location = 0.0, rate = 0.0;
  std::vector<int> col;
  std::vector<double> val;
  bool unit = false;  // a_j = e_col[0]: a kink per coordinate
};

// the kink functionals of every replicate of a kinked penalty at its current hyperparameters, from its kink map (D by its
// columns) and its kink_slope; indices of rate 0 carry no kink
inline void append_kink_functionals(const penalty_evaluator& e, const std::vector<std::vector<int>>& replicates,
                                    std::vector<kink_functional>& out) {
  const int r = e.kink_map_rows(), d = e.dim();
  std::vector<double> D(static_cast<std::size_t>(r) * d), unit(d, 0.0), s(r);
  for (int j = 0; j < d; ++j) {
    unit[j] = 1.0;
    e.kink_map_apply(unit.data(), s.data());
    unit[j] = 0.0;
    for (int i = 0; i < r; ++i) D[i * d + j] = s[i];
  }
  const bool per_coordinate = e.kinks() == penalty::penalty_kink_geometry::per_coordinate;
  for (const auto& rep : replicates)
    for (int i = 0; i < r; ++i) {
      const auto ks = e.kink_slope(i);
      if (ks.rate == 0.0) continue;
      kink_functional k;
      k.location = ks.location, k.rate = ks.rate, k.unit = per_coordinate;
      for (int j = 0; j < d; ++j)
        if (D[i * d + j] != 0.0) k.col.push_back(rep[j]), k.val.push_back(D[i * d + j]);
      out.push_back(std::move(k));
    }
}

// whether index k sits at its kink, its offset zeta = s - c given: exactly for a kink per coordinate, within 64 eps of
// |c| + sum |a_q x_q| through a map
template <class X>
bool at_kink(const kink_functional& k, double zeta, X&& x) {
  if (k.unit) return zeta == 0.0;
  double scale = std::abs(k.location);
  for (std::size_t q = 0; q < k.col.size(); ++q) scale += std::abs(k.val[q] * x(k.col[q]));
  return std::abs(zeta) <= 64.0 * std::numeric_limits<double>::epsilon() * scale;
}

// The smooth remainder r = pen - sum_j rate_j |s_j - c_j| of a penalty whose kinks have a finite slope, as a
// smooth penalty: its value, and its derivatives in beta from the wrapped evaluator, which gives those of
// the remainder above beta_regularity. Its hyperparameters are fixed (no derivative in theta is asked).
class kink_remainder_evaluator final : public penalty_evaluator {
 public:
  explicit kink_remainder_evaluator(std::unique_ptr<penalty_evaluator> e) : e_(std::move(e)) {}
  int dim() const override { return e_->dim(); }
  int theta_size() const override { return e_->theta_size(); }
  penalty::penalty_normalization normalization() const override { return e_->normalization(); }
  penalty::penalty_kink_geometry kinks() const override { return penalty::penalty_kink_geometry::none; }
  int beta_regularity() const override { return distrib::infinitely_smooth; }
  int theta_regularity() const override { return e_->theta_regularity(); }
  bool has_prox() const override { return false; }
  penalty::penalty_structure structure() const override { return e_->structure(); }
  bool couples_coordinates() const override { return e_->couples_coordinates(); }
  double weak_convexity() const override { return 0.0; }
  penalty::penalty_kink_slope_kind kink_slope_kind() const override { return penalty::penalty_kink_slope_kind::none; }
  penalty::penalty_kink_slope kink_slope(int) const override { return {0.0, 0.0}; }
  int kink_map_rows() const override { return 0; }
  void kink_map_apply(const double*, double*) const override {}
  void kink_map_apply_transpose(const double*, double*) const override {}
  int n_blocks() const override { return e_->n_blocks(); }
  int block_start(int g) const override { return e_->block_start(g); }
  void set_theta(const double* theta) override { e_->set_theta(theta); }
  double value(const double* beta) override {
    const int r = e_->kink_map_rows();
    std::vector<double> s(r);
    e_->kink_map_apply(beta, s.data());
    double v = e_->value(beta);
    for (int j = 0; j < r; ++j) {
      const auto k = e_->kink_slope(j);
      v -= k.rate * std::abs(s[j] - k.location);
    }
    return v;
  }
  bool derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if (K > 0) throw std::invalid_argument("kink_remainder_evaluator: the hyperparameters of a kinked penalty are fixed");
    if (J == 0) {
      out[0] = value(beta);
      return true;
    }
    return e_->kink_remainder_derivative(J, K, idx, beta, out);
  }
  bool kink_remainder_derivative(int, int, const int*, const double*, double*) override {
    throw std::invalid_argument("kink_remainder_evaluator: the remainder has no kinks");
  }
  void prox(const double*, double, double*) override {
    throw std::invalid_argument("kink_remainder_evaluator: no proximal operator");
  }
  std::unique_ptr<penalty_evaluator> clone() const override {
    return std::make_unique<kink_remainder_evaluator>(e_->clone());
  }

 private:
  std::unique_ptr<penalty_evaluator> e_;
};

inline curvature_pivots pivots_of(const sparse::sparse_ldlt& f) {
  curvature_pivots p;
  p.available = true;
  p.smallest = f.min_pivot(), p.largest = f.max_pivot();
  p.log_abs_determinant = f.log_abs_determinant();
  p.factor_nonzeros = f.factor_nonzeros();
  return p;
}

}  // namespace detail_inner_curvature

/**
 * \ingroup engine_inner_fit
 * \brief The smallest share \f$1 / (H_{jj} P_{jj})\f$ that tells a determined coordinate from rounding: \f$\max(10^{-12}, n \varepsilon)\f$.
 *
 * The rounding of \f$H\f$ comes from the sums over the \f$n\f$ rows and reaches \f$0.12\, n \varepsilon\f$ when all the
 * terms are alike.
 * \param rows Number of data units \f$n\f$.
 * \return The threshold.
 * \see factorized_inner_curvature, free_direction_rule, \ref engine
 */
inline double determined_curvature_limit(int rows) {
  return std::max(1e-12, static_cast<double>(rows) * std::numeric_limits<double>::epsilon());
}

/**
 * \ingroup engine_inner_fit
 * \brief What factorized_inner_curvature does when the curvature has a free direction.
 * \see factorized_inner_curvature, determined_curvature_limit(), \ref engine
 */
enum class free_direction_rule {
  refuse,  ///< a curvature with a free direction throws, as one that is not positive definite
  hold     ///< one coordinate for each free direction is held by the class, the rest is factorized, and the coordinates that the directions move are listed in undetermined()
};

/**
 * \ingroup engine_inner_fit
 * \brief The curvature of an inner objective at a point, factorized once, with its two parts.
 *
 * For a fit of fit_inner() alone, a model without hyperparameters to estimate. With \f$\mathcal I\f$ the observed information of
 * the log-likelihood and \f$S\f$ the second derivative of the penalties, it holds the factor of \f$H = \mathcal I + S\f$ on the
 * coordinates that are not held, \f$P\f$ denoting its inverse padded with zeros on the held ones. The construction runs one
 * assembly of the observed information (none when the objective has it at `x` already) and one factorization.
 *
 * \tparam List distrib_list of the objective.
 * \see fit_inner(), laplace_marginal_criterion, \ref engine
 */
template <class List>
class factorized_inner_curvature {
 public:
  /**
   * \brief Assembles and factorizes the curvature at `x`.
   * \param objective The inner objective; its cached assembly becomes the one at `x`.
   * \param x Host vector of length \f$N\f$, the minimum of a fit.
   * \param held Coordinates held in the fit, those that the objective holds included.
   * \param rule What to do when the curvature has a free direction.
   * \throws std::invalid_argument when a coordinate of `held` is outside \f$[0, N)\f$, when the objective holds a
   *         coordinate that is not in `held`, or when the matrix is not positive definite (or has a free direction under
   *         `free_direction_rule::refuse`).
   */
  factorized_inner_curvature(row_model_objective<List, optimizers::sparse_curvature_matrix>& objective,
                             const optimizers::optimizer_point& x, const std::vector<int>& held = {},
                             free_direction_rule rule = free_direction_rule::refuse)
      : n_(static_cast<int>(x.extent(0))), rule_(rule) {
    hold(held);
    assemble(objective, objective, x);
    factorize();
  }
  /**
   * \brief As the first constructor, for a fit with kinked penalties: the coordinates at their kink count as held.
   *
   * \f$S\f$ then holds the second derivatives of the smooth penalties, of the smooth remainders of the kinked ones, and of
   * the group penalties (radial kinks) on the replicates that are not at zero. A replicate at its kink is held. Near the
   * kink the second derivative of a group penalty is limited to \f$10^8\f$ times the largest diagonal entry of
   * \f$\mathcal I\f$ on the group. The kinks must be of finite slope, or radial with a shape of at least 1/2, and an index
   * at its kink must read one coordinate.
   * \param objective The composite objective; its cached assembly becomes the one at `x`.
   * \param x Host vector of length \f$N\f$, the minimum of a fit.
   * \param held Coordinates held in the fit.
   * \param rule What to do when the curvature has a free direction.
   * \throws std::invalid_argument also for a kink of infinite slope, for a product of penalties with radial kinks, and for an
   *         index at its kink through a map that reads more than one coordinate.
   */
  factorized_inner_curvature(row_model_composite_objective<List, optimizers::sparse_curvature_matrix>& objective,
                             const optimizers::optimizer_point& x, const std::vector<int>& held = {},
                             free_direction_rule rule = free_direction_rule::refuse)
      : n_(static_cast<int>(x.extent(0))), rule_(rule) {
    hold(held);
    const auto& kinked = objective.kinked();
    std::vector<detail_inner_curvature::kink_functional> kinks;
    std::vector<penalty_term> remainders;
    std::vector<int> radial;
    for (int t = 0; t < static_cast<int>(kinked.terms().size()); ++t) {
      const auto& e = kinked.evaluator(t);
      const auto& term = kinked.terms()[static_cast<std::size_t>(t)];
      if (e.kinks() == penalty::penalty_kink_geometry::radial) {
        // a product of laws has one kink per component and does not say which: only one law over the whole replicate
        if (e.structure() != penalty::penalty_structure::coupled)
          throw std::invalid_argument("factorized_inner_curvature: a product of penalties with radial kinks; give one term to each");
        if (!std::isfinite(e.weak_convexity()))
          throw std::invalid_argument("factorized_inner_curvature: a radial kink of infinite slope (a shape below 1/2)");
        radial.push_back(t);
        continue;
      }
      if (e.kink_slope_kind() != penalty::penalty_kink_slope_kind::finite)
        throw std::invalid_argument("factorized_inner_curvature: a penalty whose kinks are of infinite slope");
      detail_inner_curvature::append_kink_functionals(e, term.replicates, kinks);
      remainders.push_back(term);
    }
    assemble(objective, objective.smooth(), x);
    for (const auto& k : kinks) {
      double zeta = -k.location;
      for (std::size_t q = 0; q < k.col.size(); ++q) zeta += k.val[q] * x(k.col[q]);
      if (!detail_inner_curvature::at_kink(k, zeta, [&](int q) { return x(q); })) continue;
      if (k.col.size() != 1)
        throw std::invalid_argument("factorized_inner_curvature: an index at its kink through a map that reads more than one coordinate");
      held_[static_cast<std::size_t>(k.col[0])] = 1;
    }
    for (auto& t : remainders) t.penalty = std::make_shared<detail_inner_curvature::kink_remainder_evaluator>(t.penalty->clone());
    if (!remainders.empty())
      penalty_ = detail_inner_curvature::sum(
          penalty_, laplace::engine::penalty_curvature(penalty_set(std::move(remainders), kinked.hyperparameters(), n_), x, n_));
    if (!radial.empty()) add_radial_curvature(kinked, radial, x);
    factorize();
  }

  /** \brief The pivots of the factor. \return Smallest, largest, the log determinant and the size of the factor. */
  curvature_pivots pivots() const { return detail_inner_curvature::pivots_of(ldlt_); }
  /**
   * \brief The product \f$P w\f$, one solve.
   * \param w Vector of length \f$N\f$; its held entries are not read.
   * \return \f$P w\f$, zero on held coordinates; all NaN when `w` reads an undetermined coordinate.
   */
  std::vector<double> inverse_curvature_times(std::vector<double> w) const {
    if (static_cast<int>(w.size()) != n_)
      throw std::invalid_argument("factorized_inner_curvature: a vector of N entries is needed");
    for (int j : undetermined_)
      if (w[static_cast<std::size_t>(j)] != 0.0)
        return std::vector<double>(static_cast<std::size_t>(n_), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t j = 0; j < w.size(); ++j)
      if (held_[j] || free_[j]) w[j] = 0.0;
    ldlt_.solve(w.data());
    for (std::size_t j = 0; j < w.size(); ++j)
      if (held_[j] || free_[j]) w[j] = 0.0;
    return w;
  }
  /**
   * \brief The entry \f$P_{ij}\f$, from the selected inverse, which the first call computes.
   * \param i Row.
   * \param j Column.
   * \return \f$P_{ij}\f$, zero on a held coordinate, \f$+\infty\f$ on the diagonal of an undetermined coordinate, and NaN
   *         off the diagonal when either coordinate is undetermined; throws `std::out_of_range` outside the pattern of the
   *         factor.
   */
  double inverse_curvature_entry(int i, int j) {
    if (i < 0 || i >= n_ || j < 0 || j >= n_)
      throw std::out_of_range("factorized_inner_curvature: a coordinate outside [0, N)");
    if (held_[static_cast<std::size_t>(i)] || held_[static_cast<std::size_t>(j)]) return 0.0;
    if (std::binary_search(undetermined_.begin(), undetermined_.end(), i) ||
        std::binary_search(undetermined_.begin(), undetermined_.end(), j))
      return i == j ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    return raw_entry(i, j);
  }
  /** \brief The observed information \f$\mathcal I\f$ of the log-likelihood. \return Its entries, held coordinates included. */
  const symmetric_entries& log_likelihood_information() const { return information_; }
  /** \brief The second derivative \f$S\f$ of the penalties. \return Its entries, held coordinates included. */
  const symmetric_entries& penalty_curvature() const { return penalty_; }
  /** \brief Whether a coordinate has no variance here: held in the fit, or at its kink. \param j The coordinate. \return `true` when its row and column of \f$P\f$ are zero. */
  bool is_held(int j) const { return held_.at(static_cast<std::size_t>(j)) != 0; }
  /** \brief The coordinates that a free direction moves, in increasing order; empty with `refuse`. \return Sorted coordinate indices. */
  const std::vector<int>& undetermined() const { return undetermined_; }
  /** \brief The diagonal of \f$P \mathcal I\f$ (degrees_of_freedom_by_coordinate()). \return One number per coordinate, zero on held ones and on coordinates held for a free direction. */
  std::vector<double> degrees_of_freedom() {
    return degrees_of_freedom_by_coordinate(information_, [&](int i, int j) { return raw_entry(i, j); });
  }

 private:
  void hold(const std::vector<int>& held) {
    held_.assign(static_cast<std::size_t>(n_), 0);
    free_.assign(static_cast<std::size_t>(n_), 0);
    for (int h : held) {
      if (h < 0 || h >= n_) throw std::invalid_argument("factorized_inner_curvature: a held coordinate outside [0, N)");
      held_[static_cast<std::size_t>(h)] = 1;
    }
  }
  double raw_entry(int i, int j) {
    if (held_[static_cast<std::size_t>(i)] || held_[static_cast<std::size_t>(j)] ||
        free_[static_cast<std::size_t>(i)] || free_[static_cast<std::size_t>(j)])
      return 0.0;
    if (!selected_) selected_ = ldlt_.compute_selected_inverse();
    return ldlt_.selected_inverse_entry(i, j);
  }
  // the two parts of the smooth objective at x (`evaluated` is that objective or the composite one that owns it)
  template <class Objective>
  void assemble(Objective& evaluated, const row_model_objective<List, optimizers::sparse_curvature_matrix>& smooth,
                const optimizers::optimizer_point& x) {
    rows_ = detail_inner_start::model_access::of(smooth).n_data_units();
    optimizers::optimizer_vector g("laplace::engine::factorized_inner_curvature::g", static_cast<std::size_t>(n_));
    optimizers::sparse_curvature_matrix A;
    (void)evaluated.observed_value_gradient_curvature(x, g, A);
    information_ = laplace::engine::log_likelihood_information(smooth);
    penalty_ = laplace::engine::penalty_curvature(smooth.penalties(), x, n_);
    // a coordinate held by the objective has the row of the identity in A, and not I_jj + S_jj on the diagonal
    std::vector<double> diagonal(static_cast<std::size_t>(n_), 0.0);
    for (const auto* e : {&information_, &penalty_})
      for (std::size_t q = 0; q < e->value.size(); ++q)
        if (e->row[q] == e->column[q]) diagonal[static_cast<std::size_t>(e->row[q])] += e->value[q];
    for (int c = 0; c < n_; ++c)
      if (!held_[static_cast<std::size_t>(c)] && A.values[static_cast<std::size_t>(A.col_ptr[c])] == 1.0 &&
          std::abs(diagonal[static_cast<std::size_t>(c)] - 1.0) > 1e-12)
        throw std::invalid_argument("factorized_inner_curvature: the objective holds coordinate " + std::to_string(c) +
                                    ", which `held` leaves out");
  }
  // The second derivatives of the penalties with a radial kink. A replicate where one is not finite is at its kink, and its
  // coordinates are held. Near a kink the derivative grows as 1 / |b| and leaves the direction of b free: its ratio to the
  // information is limited, or that direction is lost to rounding.
  void add_radial_curvature(const penalty_set& kinked, const std::vector<int>& terms, const optimizers::optimizer_point& x) {
    constexpr double largest_ratio = 1e8;  // moves the count of a group by about 1e-8 for each coordinate; rounding leaves about 1e-7
    std::vector<double> diagonal(static_cast<std::size_t>(n_), 0.0), b, d;
    for (std::size_t q = 0; q < information_.value.size(); ++q)
      if (information_.row[q] == information_.column[q])
        diagonal[static_cast<std::size_t>(information_.row[q])] += information_.value[q];
    std::vector<std::pair<long long, double>> all;
    for (const int t : terms) {
      auto& e = kinked.evaluator(t);
      d.resize(static_cast<std::size_t>(e.tensor_size(2)));
      const auto finite = [&](const std::vector<double>& at) {
        if (!e.curvature_off_radial_kink(at.data(), d.data())) std::fill(d.begin(), d.end(), 0.0);
        return std::all_of(d.begin(), d.end(), [](double v) { return std::isfinite(v); });
      };
      const bool smooth = finite(std::vector<double>(static_cast<std::size_t>(e.dim()), 0.0));  // a shape of 1 or more
      for (const auto& r : kinked.terms()[static_cast<std::size_t>(t)].replicates) {
        kinked.gather(x, t, r, b);
        if (!finite(b)) {
          for (const int j : r) held_[static_cast<std::size_t>(j)] = 1;
          continue;
        }
        double scale = 1.0;
        if (!smooth) {
          double information = 0.0, curvature = 0.0;
          for (const int j : r) information = std::max(information, diagonal[static_cast<std::size_t>(j)]);
          for_each_penalty_entry(e, 2, d.data(), [&](const int* c, double v) {
            if (c[0] == c[1]) curvature = std::max(curvature, v);
          });
          if (information > 0.0 && curvature > largest_ratio * information) scale = largest_ratio * information / curvature;
        }
        for_each_penalty_entry(e, 2, d.data(), [&](const int* c, double v) {
          const int i = r[static_cast<std::size_t>(c[0])], j = r[static_cast<std::size_t>(c[1])];
          if (i >= j) all.push_back({static_cast<long long>(j) * n_ + i, scale * v});
        });
      }
    }
    penalty_ = detail_inner_curvature::sum(penalty_, detail_inner_curvature::merged(std::move(all), n_));
  }
  bool factorized_and_determined(const symmetric_entries& a, const std::vector<int>& start,
                                 const std::vector<double>& d) {
    selected_ = false;
    std::vector<double> value = a.value;
    for (std::size_t q = 0; q < value.size(); ++q) {
      const int r = a.row[q], c = a.column[q];
      if (held_[static_cast<std::size_t>(r)] || held_[static_cast<std::size_t>(c)] ||
          free_[static_cast<std::size_t>(r)] || free_[static_cast<std::size_t>(c)])
        value[q] = r == c ? 1.0 : 0.0;
    }
    if (ldlt_.factorize(n_, start.data(), a.row.data(), value.data()) != sparse::sparse_ldlt_outcome::positive_definite)
      return false;
    if (!ldlt_.compute_selected_inverse()) return false;
    const double limit = determined_curvature_limit(rows_);
    for (int j = 0; j < n_; ++j) {
      if (held_[static_cast<std::size_t>(j)] || free_[static_cast<std::size_t>(j)]) continue;
      if (!(1.0 / (d[static_cast<std::size_t>(j)] * ldlt_.selected_inverse_entry(j, j)) >= limit)) return false;
    }
    selected_ = true;
    return true;
  }
  void hold_free_directions(const symmetric_entries& a, const std::vector<int>& start, const std::vector<double>& d) {
    const double limit = determined_curvature_limit(rows_);
    std::vector<double> value = a.value;
    for (std::size_t q = 0; q < value.size(); ++q) {
      const int r = a.row[q], c = a.column[q];
      if (held_[static_cast<std::size_t>(r)] || held_[static_cast<std::size_t>(c)] ||
          free_[static_cast<std::size_t>(r)] || free_[static_cast<std::size_t>(c)]) {
        value[q] = r == c ? 1.0 : 0.0;
      } else if (r == c) {
        // the shift gives a free direction a curvature that rounding cannot change by more than about 6 per cent
        value[q] += 2.0 * limit * d[static_cast<std::size_t>(r)];
      }
    }
    if (ldlt_.factorize(n_, start.data(), a.row.data(), value.data()) != sparse::sparse_ldlt_outcome::positive_definite ||
        !ldlt_.compute_selected_inverse())
      throw std::invalid_argument("factorized_inner_curvature: the curvature at x is not positive definite");
    std::vector<double> q(static_cast<std::size_t>(n_), 0.0);
    std::vector<char> open(static_cast<std::size_t>(n_), 0);
    double first = 0.0;
    for (int j = 0; j < n_; ++j) {
      if (held_[static_cast<std::size_t>(j)] || free_[static_cast<std::size_t>(j)]) continue;
      const double qj = d[static_cast<std::size_t>(j)] * ldlt_.selected_inverse_entry(j, j);
      q[static_cast<std::size_t>(j)] = qj;
      if (qj > 0.0) {
        open[static_cast<std::size_t>(j)] = 1;
        if (qj > first) first = qj;
      }
    }
    std::vector<double> p(static_cast<std::size_t>(n_), 0.0);
    for (;;) {
      double most = 0.0;
      bool any_open = false;
      for (int j = 0; j < n_; ++j) {
        if (!open[static_cast<std::size_t>(j)]) continue;
        if (!any_open || q[static_cast<std::size_t>(j)] > most) {
          most = q[static_cast<std::size_t>(j)];
          any_open = true;
        }
      }
      if (!any_open || most < 0.25 * first) break;
      int h = -1;
      for (int j = 0; j < n_; ++j) {
        if (open[static_cast<std::size_t>(j)] && q[static_cast<std::size_t>(j)] >= 0.5 * most) {
          h = j;
          break;
        }
      }
      if (h < 0) break;
      free_[static_cast<std::size_t>(h)] = 1;
      std::fill(p.begin(), p.end(), 0.0);
      p[static_cast<std::size_t>(h)] = 1.0;
      ldlt_.solve(p.data());
      const double ph = p[static_cast<std::size_t>(h)];
      open[static_cast<std::size_t>(h)] = 0;
      for (int i = 0; i < n_; ++i) {
        if (!open[static_cast<std::size_t>(i)]) continue;
        const double pii = q[static_cast<std::size_t>(i)] / d[static_cast<std::size_t>(i)];
        if (p[static_cast<std::size_t>(i)] * p[static_cast<std::size_t>(i)] > 1e-4 * ph * pii)
          open[static_cast<std::size_t>(i)] = 0;
      }
    }
  }
  void factorize() {
    symmetric_entries diagonal;  // every column starts with its diagonal entry
    diagonal.n = n_;
    for (int j = 0; j < n_; ++j) diagonal.row.push_back(j), diagonal.column.push_back(j), diagonal.value.push_back(0.0);
    const auto a = detail_inner_curvature::sum(detail_inner_curvature::sum(diagonal, information_), penalty_);
    std::vector<int> start(static_cast<std::size_t>(n_) + 1, 0);
    for (std::size_t q = 0; q < a.value.size(); ++q) ++start[static_cast<std::size_t>(a.column[q]) + 1];
    for (int c = 0; c < n_; ++c) start[static_cast<std::size_t>(c) + 1] += start[static_cast<std::size_t>(c)];

    std::vector<double> d(static_cast<std::size_t>(n_), 0.0);
    for (int c = 0; c < n_; ++c) d[static_cast<std::size_t>(c)] = a.value[static_cast<std::size_t>(start[static_cast<std::size_t>(c)])];

    if (factorized_and_determined(a, start, d)) return;
    if (rule_ == free_direction_rule::refuse)
      throw std::invalid_argument("factorized_inner_curvature: the curvature at x is not positive definite");

    // zero rows are free by themselves; any other non-positive diagonal is indefinite
    std::vector<char> has_nonzero(static_cast<std::size_t>(n_), 0);
    for (std::size_t q = 0; q < a.value.size(); ++q) {
      const int r = a.row[q], c = a.column[q];
      if (held_[static_cast<std::size_t>(r)] || held_[static_cast<std::size_t>(c)]) continue;
      if (a.value[q] != 0.0) {
        has_nonzero[static_cast<std::size_t>(r)] = 1;
        has_nonzero[static_cast<std::size_t>(c)] = 1;
      }
    }
    for (int j = 0; j < n_; ++j) {
      if (held_[static_cast<std::size_t>(j)]) continue;
      if (d[static_cast<std::size_t>(j)] == 0.0 && !has_nonzero[static_cast<std::size_t>(j)]) {
        free_[static_cast<std::size_t>(j)] = 1;
      } else if (!(d[static_cast<std::size_t>(j)] > 0.0)) {
        throw std::invalid_argument("factorized_inner_curvature: the curvature at x is not positive definite");
      }
    }

    int rounds = 0;
    while (!factorized_and_determined(a, start, d)) {
      if (rounds >= n_)
        throw std::invalid_argument("factorized_inner_curvature: the curvature at x is not positive definite");
      hold_free_directions(a, start, d);
      ++rounds;
    }

    // gather the columns of `a` for every coordinate held for a free direction in one pass
    std::vector<int> free_coords;
    std::vector<int> free_index(static_cast<std::size_t>(n_), -1);
    for (int j = 0; j < n_; ++j) {
      if (free_[static_cast<std::size_t>(j)]) {
        free_index[static_cast<std::size_t>(j)] = static_cast<int>(free_coords.size());
        free_coords.push_back(j);
      }
    }
    std::vector<std::vector<std::pair<int, double>>> columns(free_coords.size());
    for (std::size_t q = 0; q < a.value.size(); ++q) {
      const int r = a.row[q], c = a.column[q];
      const double val = a.value[q];
      if (free_[static_cast<std::size_t>(c)] && !held_[static_cast<std::size_t>(r)] && !free_[static_cast<std::size_t>(r)])
        columns[static_cast<std::size_t>(free_index[static_cast<std::size_t>(c)])].push_back({r, val});
      else if (free_[static_cast<std::size_t>(r)] && !held_[static_cast<std::size_t>(c)] && !free_[static_cast<std::size_t>(c)])
        columns[static_cast<std::size_t>(free_index[static_cast<std::size_t>(r)])].push_back({c, val});
    }

    std::vector<char> is_undetermined(static_cast<std::size_t>(n_), 0);
    const double limit = determined_curvature_limit(rows_);
    std::vector<double> v(static_cast<std::size_t>(n_), 0.0);
    for (std::size_t k = 0; k < free_coords.size(); ++k) {
      const int h = free_coords[k];
      is_undetermined[static_cast<std::size_t>(h)] = 1;
      std::fill(v.begin(), v.end(), 0.0);
      for (const auto& [row, val] : columns[k]) v[static_cast<std::size_t>(row)] = -val;
      ldlt_.solve(v.data());
      for (int j = 0; j < n_; ++j)
        if (held_[static_cast<std::size_t>(j)] || free_[static_cast<std::size_t>(j)]) v[static_cast<std::size_t>(j)] = 0.0;
      v[static_cast<std::size_t>(h)] = 1.0;
      double big = d[static_cast<std::size_t>(h)];
      for (int j = 0; j < n_; ++j) {
        if (held_[static_cast<std::size_t>(j)] || free_[static_cast<std::size_t>(j)]) continue;
        const double e = v[static_cast<std::size_t>(j)] * v[static_cast<std::size_t>(j)] * d[static_cast<std::size_t>(j)];
        if (e > big) big = e;
      }
      if (big > 0.0) {
        for (int j = 0; j < n_; ++j) {
          if (held_[static_cast<std::size_t>(j)] || free_[static_cast<std::size_t>(j)]) continue;
          const double e = v[static_cast<std::size_t>(j)] * v[static_cast<std::size_t>(j)] * d[static_cast<std::size_t>(j)];
          if (e > limit * big) is_undetermined[static_cast<std::size_t>(j)] = 1;
        }
      }
    }
    undetermined_.clear();
    for (int j = 0; j < n_; ++j)
      if (is_undetermined[static_cast<std::size_t>(j)]) undetermined_.push_back(j);
  }

  int n_;
  int rows_ = 0;
  free_direction_rule rule_;
  std::vector<char> held_;
  std::vector<char> free_;
  std::vector<int> undetermined_;
  symmetric_entries information_, penalty_;
  sparse::sparse_ldlt ldlt_;
  bool selected_ = false;
};

}  // namespace laplace::engine
