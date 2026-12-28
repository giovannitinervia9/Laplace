#pragma once

// Penalty hyperparameters that depend on explanatory variables of the replicate
// (laplace::engine). Replicate g of a penalty has natural hyperparameters
//
//   theta_gj = m_j^-1(zeta_gj),   zeta_gj = sum_c w_gjc alpha_c,
//
// where j indexes the hyperparameters of the penalty, alpha_c are free outer
// coordinates of the marginal criterion, w_gjc is the design row of replicate g,
// and m_j is a scalar_bijector from the natural value to the linear scale.
//
// Replicates with identical design rows share one design_evaluator and one
// penalty_term. The wrapper carries the chain rule from alpha to theta for
// value, derivative (orders K = 0, 1, 2 in alpha), and criterion_term_derivative.

#include <laplace/engine/penalty_term.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_inner_objective
 * \brief Design of one hyperparameter of a penalty across replicates.
 *
 * When `outer` is non-empty, replicate \f$g\f$ receives
 * \f$\theta_{gj} = m_j^{-1}(\zeta_{gj})\f$ with
 * \f$\zeta_{gj} = \sum_c w_{gjc} \alpha_c\f$, where \f$m_j\f$ is `map`,
 * \f$\alpha_c\f$ is the outer coordinate named by `outer`, and `rows` holds
 * one row of length `outer.size()` per replicate in row-major order.
 * When `outer` is empty, the hyperparameter is fixed at the natural value `value`
 * and `rows` must be empty.
 *
 * \see make_design_penalty_terms(), penalty_term, \ref engine
 */
struct hyperparameter_design {
  bijector::scalar_bijector map{};  ///< natural value to the scale on which the variables act
  std::vector<int> outer;           ///< outer coordinates of the coefficients; empty when the hyperparameter is fixed
  std::vector<double> rows;         ///< one row per replicate, row-major, outer.size() columns
  double value = 0.0;               ///< natural value where fixed
};

namespace detail_penalty_design {

struct design_entry {
  int coefficient;  // position in the wrapper's own hyperparameter vector
  double weight;
};

class design_evaluator final : public penalty_evaluator {
 public:
  design_evaluator(std::unique_ptr<penalty_evaluator> e, std::vector<bijector::scalar_bijector> maps,
                   std::vector<std::vector<design_entry>> entries, std::vector<double> value, int n_coefficients)
      : e_(std::move(e)),
        maps_(std::move(maps)),
        entries_(std::move(entries)),
        value_(std::move(value)),
        n_coefficients_(n_coefficients),
        theta_(static_cast<std::size_t>(e_->theta_size()), 0.0),
        d1_(static_cast<std::size_t>(e_->theta_size()), 0.0),
        d2_(static_cast<std::size_t>(e_->theta_size()), 0.0),
        alpha_(static_cast<std::size_t>(n_coefficients), 0.0) {}

  int dim() const override { return e_->dim(); }
  int theta_size() const override { return n_coefficients_; }
  penalty::penalty_normalization normalization() const override { return e_->normalization(); }
  penalty::penalty_kink_geometry kinks() const override { return e_->kinks(); }
  int beta_regularity() const override { return e_->beta_regularity(); }
  int theta_regularity() const override { return e_->theta_regularity(); }
  bool has_prox() const override { return false; }
  penalty::penalty_structure structure() const override { return e_->structure(); }
  bool couples_coordinates() const override { return e_->couples_coordinates(); }
  double weak_convexity() const override { return e_->weak_convexity(); }
  penalty::penalty_kink_slope_kind kink_slope_kind() const override { return penalty::penalty_kink_slope_kind::none; }
  penalty::penalty_kink_slope kink_slope(int) const override { return {0.0, 0.0}; }
  int kink_map_rows() const override { return 0; }
  void kink_map_apply(const double*, double*) const override {}
  void kink_map_apply_transpose(const double*, double*) const override {}
  bool kink_remainder_derivative(int, int, const int*, const double*, double*) override {
    throw std::invalid_argument("design_evaluator: no kinks");
  }
  int n_blocks() const override { return e_->n_blocks(); }
  int block_start(int g) const override { return e_->block_start(g); }

  void set_theta(const double* alpha) override {
    if (n_coefficients_ > 0) std::copy(alpha, alpha + n_coefficients_, alpha_.begin());
    const int h = e_->theta_size();
    for (int j = 0; j < h; ++j) {
      const auto& ent = entries_[static_cast<std::size_t>(j)];
      if (ent.empty()) {
        theta_[static_cast<std::size_t>(j)] = value_[static_cast<std::size_t>(j)];
        d1_[static_cast<std::size_t>(j)] = 0.0;
        d2_[static_cast<std::size_t>(j)] = 0.0;
      } else {
        double zeta = 0.0;
        for (const auto& en : ent) zeta += en.weight * alpha_[static_cast<std::size_t>(en.coefficient)];
        theta_[static_cast<std::size_t>(j)] = maps_[static_cast<std::size_t>(j)].inverse(zeta);
        d1_[static_cast<std::size_t>(j)] = maps_[static_cast<std::size_t>(j)].inverse_d1(zeta);
        d2_[static_cast<std::size_t>(j)] = maps_[static_cast<std::size_t>(j)].inverse_d2(zeta);
      }
    }
    e_->set_theta(theta_.data());
    have_ = true;
  }

  void set_replicate(int r) override { e_->set_replicate(r); }

  double value(const double* beta) override { return e_->value(beta); }

  bool derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if (K > penalty_max_theta_order || K < 0 || J > penalty_max_beta_order || J < 0 || J + K > 6 ||
        K > e_->theta_regularity())
      throw std::invalid_argument("penalty_evaluator: a derivative order the engine does not ask for");
    if (J > e_->beta_regularity())
      throw std::invalid_argument("penalty_evaluator: an order in beta above the penalty's beta_regularity (" +
                                  std::to_string(J) + " > " + std::to_string(e_->beta_regularity()) + ")");
    const int sz = tensor_size(J);
    return apply_chain(K, idx, sz, out,
                       [&](int k, const int* i, double* o) { return e_->derivative(J, k, i, beta, o); });
  }

  void prox(const double*, double, double*) override {
    throw std::invalid_argument("design_evaluator: no proximal operator");
  }

  bool has_criterion_term() const override { return e_->has_criterion_term(); }

  double criterion_term(const double* beta) override { return e_->criterion_term(beta); }

  bool criterion_term_derivative(int J, int K, const int* idx, const double* beta, double* out) override {
    if (!e_->has_criterion_term()) return false;
    if (J < 0 || K < 0 || J + K < 1 || J + K > (J >= 2 ? 3 : 2))
      throw std::invalid_argument("penalty_evaluator: criterion_term_derivative requires 1 <= J + K <= 2, or (3, 0) or (2, 1)");
    const int sz = (J == 0) ? 1 : e_->dim();
    return apply_chain(K, idx, sz, out,
                       [&](int k, const int* i, double* o) { return e_->criterion_term_derivative(J, k, i, beta, o); });
  }

  bool start_value(double* beta) const override { return e_->start_value(beta); }

  std::unique_ptr<penalty_evaluator> clone() const override {
    auto copy = std::make_unique<design_evaluator>(e_->clone(), maps_, entries_, value_, n_coefficients_);
    if (have_) copy->set_theta(alpha_.data());
    return copy;
  }

 private:
  std::unique_ptr<penalty_evaluator> e_;
  std::vector<bijector::scalar_bijector> maps_;
  std::vector<std::vector<design_entry>> entries_;
  std::vector<double> value_;
  int n_coefficients_;
  std::vector<double> theta_;
  std::vector<double> d1_;
  std::vector<double> d2_;
  std::vector<double> alpha_;
  bool have_ = false;
  std::vector<double> buf_;

  double weight_of(int j, int a) const {
    double w = 0.0;
    for (const auto& en : entries_[static_cast<std::size_t>(j)])
      if (en.coefficient == a) w += en.weight;
    return w;
  }

  template <class Eval>
  bool apply_chain(int K, const int* idx, int size, double* out, Eval&& eval) {
    if (K == 0) return eval(0, idx, out);
    std::fill(out, out + size, 0.0);
    if (static_cast<int>(buf_.size()) < size) buf_.resize(static_cast<std::size_t>(size));
    const int h = e_->theta_size();
    bool any = false;
    if (K == 1) {
      const int a = idx[0];
      for (int j = 0; j < h; ++j) {
        const double factor = d1_[static_cast<std::size_t>(j)] * weight_of(j, a);
        if (factor == 0.0) continue;
        const int jj[1] = {j};
        if (eval(1, jj, buf_.data())) {
          for (int q = 0; q < size; ++q) out[q] += factor * buf_[static_cast<std::size_t>(q)];
          any = true;
        }
      }
      return any;
    }
    // K == 2
    const int a = idx[0];
    const int b = idx[1];
    for (int j = 0; j < h; ++j) {
      const double wja = weight_of(j, a);
      const double wjb = weight_of(j, b);
      const double f1 = d2_[static_cast<std::size_t>(j)] * wja * wjb;
      if (f1 != 0.0) {
        const int jj[1] = {j};
        if (eval(1, jj, buf_.data())) {
          for (int q = 0; q < size; ++q) out[q] += f1 * buf_[static_cast<std::size_t>(q)];
          any = true;
        }
      }
      const double d1j = d1_[static_cast<std::size_t>(j)];
      for (int k = j; k < h; ++k) {
        const double d1k = d1_[static_cast<std::size_t>(k)];
        double f2 = 0.0;
        if (j == k) {
          f2 = (d1j * wja) * (d1j * wjb);
        } else {
          const double wka = weight_of(k, a);
          const double wkb = weight_of(k, b);
          f2 = (d1j * wja) * (d1k * wkb) + (d1k * wka) * (d1j * wjb);
        }
        if (f2 == 0.0) continue;
        const int jk[2] = {j, k};
        if (eval(2, jk, buf_.data())) {
          for (int q = 0; q < size; ++q) out[q] += f2 * buf_[static_cast<std::size_t>(q)];
          any = true;
        }
      }
    }
    return any;
  }
};

}  // namespace detail_penalty_design

/**
 * \ingroup engine_inner_objective
 * \brief Builds penalty terms whose hyperparameters depend on explanatory variables of the replicate.
 *
 * Replicate \f$g\f$ of the penalty receives natural hyperparameters
 * \f[
 *   \theta_{gj} = m_j^{-1}(\zeta_{gj}), \qquad \zeta_{gj} = \sum_c w_{gjc} \alpha_c,
 * \f]
 * where \f$j\f$ indexes the hyperparameters of `p`, \f$\alpha_c\f$ are outer coordinates of the marginal
 * criterion, \f$w_{gjc}\f$ is the design row of replicate \f$g\f$ for hyperparameter \f$j\f$, and
 * \f$m_j\f$ is `design[j].map` (from the natural value to the free scale).
 *
 * The outer coordinates read by these terms are free coefficients: their `penalty_hyperparameter`
 * keeps the identity map (its default `{}`), because `design[j].map` already transforms from the
 * linear scale to the natural hyperparameter. One outer coordinate may be read by several
 * hyperparameters of the same penalty or by other terms.
 *
 * Each term lists in `design_coefficients` the outer coordinates of the hyperparameters that have more than one column, or
 * one column that is not 1 in every row. The outer search does not bound their steps by default
 * (`penalty_hyperparameter::max_outer_step`). One column of ones is the hyperparameter itself, and is not listed.
 *
 * Replicates with identical design rows across all hyperparameters are grouped in order of first
 * appearance into one `penalty_term`. Each distinct row costs one evaluator at its own \f$\theta\f$
 * and evaluates only the outer coefficients with non-zero weight in that row.
 *
 * For example, for the standard deviation of a group effect whose logarithm is
 * \f$\alpha_0 + \alpha_1 w_g\f$, set `map` to the log bijector, `outer` to `{0, 1}`, and `rows` to
 * the flattened pairs \f$(1, w_g)\f$ across groups.
 *
 * The terms hold copies of `p` made by penalty_evaluator::clone(), which own what the copies of that evaluator own:
 * `p` itself does not have to outlive them. The hyperparameters that `p` holds when it is passed have no effect.
 *
 * \param p The penalty, without kinks (`p.kinks() == penalty::penalty_kink_geometry::none`), with its type erased.
 * \param replicates Gathered coordinate lists, one per replicate, each of length `p.dim()`.
 * \param design One hyperparameter_design per hyperparameter of `p`.
 * \return One `penalty_term` per distinct design row, in order of first appearance.
 * \throws std::invalid_argument When `p` has kinks, `replicates` is empty, `design.size() != p.theta_size()`,
 *         a replicate has length different from `p.dim()`, `rows.size() != replicates.size() * outer.size()`,
 *         an outer index is negative or repeated within a hyperparameter, or a row entry is not finite.
 * \see hyperparameter_design, make_penalty_term(), penalty_term, \ref engine
 */
inline std::vector<penalty_term> make_design_penalty_terms(const penalty_evaluator& p,
                                                           const std::vector<std::vector<int>>& replicates,
                                                           const std::vector<hyperparameter_design>& design) {
  if (p.kinks() != penalty::penalty_kink_geometry::none)
    throw std::invalid_argument("make_design_penalty_terms: penalties with kinks are not supported");
  if (replicates.empty())
    throw std::invalid_argument("make_design_penalty_terms: at least one replicate is required");
  const int h = p.theta_size();
  if (static_cast<int>(design.size()) != h)
    throw std::invalid_argument("make_design_penalty_terms: one design per hyperparameter");
  for (const auto& r : replicates) {
    if (static_cast<int>(r.size()) != p.dim())
      throw std::invalid_argument("make_design_penalty_terms: a replicate of the wrong length");
  }
  const std::size_t n_rep = replicates.size();
  for (int j = 0; j < h; ++j) {
    const auto& d = design[static_cast<std::size_t>(j)];
    if (d.rows.size() != n_rep * d.outer.size())
      throw std::invalid_argument("make_design_penalty_terms: rows size does not match replicates times outer");
    for (int c : d.outer) {
      if (c < 0) throw std::invalid_argument("make_design_penalty_terms: an outer index below 0");
    }
    auto sorted_outer = d.outer;
    std::sort(sorted_outer.begin(), sorted_outer.end());
    if (std::adjacent_find(sorted_outer.begin(), sorted_outer.end()) != sorted_outer.end())
      throw std::invalid_argument("make_design_penalty_terms: duplicate outer index in one hyperparameter");
    for (double w : d.rows) {
      if (!std::isfinite(w)) throw std::invalid_argument("make_design_penalty_terms: non-finite row entry");
    }
  }

  struct row_group {
    std::size_t first_rep = 0;
    std::vector<std::vector<int>> reps;
  };
  std::map<std::vector<double>, int> group_index;
  std::vector<row_group> groups;
  std::vector<double> key;
  for (std::size_t g = 0; g < n_rep; ++g) {
    key.clear();
    for (int j = 0; j < h; ++j) {
      const auto& d = design[static_cast<std::size_t>(j)];
      const std::size_t m = d.outer.size();
      const std::size_t off = g * m;
      for (std::size_t c = 0; c < m; ++c) key.push_back(d.rows[off + c]);
    }
    auto it = group_index.find(key);
    int gid = 0;
    if (it == group_index.end()) {
      gid = static_cast<int>(groups.size());
      group_index.emplace(key, gid);
      groups.push_back(row_group{g, {}});
    } else {
      gid = it->second;
    }
    groups[static_cast<std::size_t>(gid)].reps.push_back(replicates[g]);
  }

  std::vector<bijector::scalar_bijector> maps(static_cast<std::size_t>(h));
  for (int j = 0; j < h; ++j) maps[static_cast<std::size_t>(j)] = design[static_cast<std::size_t>(j)].map;

  std::vector<int> coefficients;
  for (const auto& d : design)
    if (d.outer.size() > 1 || std::any_of(d.rows.begin(), d.rows.end(), [](double w) { return w != 1.0; }))
      coefficients.insert(coefficients.end(), d.outer.begin(), d.outer.end());
  std::sort(coefficients.begin(), coefficients.end());
  coefficients.erase(std::unique(coefficients.begin(), coefficients.end()), coefficients.end());

  std::vector<penalty_term> terms;
  terms.reserve(groups.size());
  for (auto& grp : groups) {
    const std::size_t g0 = grp.first_rep;
    std::vector<int> theta_source;
    for (int j = 0; j < h; ++j) {
      const auto& d = design[static_cast<std::size_t>(j)];
      const std::size_t m = d.outer.size();
      const std::size_t off = g0 * m;
      for (std::size_t c = 0; c < m; ++c) {
        if (d.rows[off + c] != 0.0) theta_source.push_back(d.outer[c]);
      }
    }
    std::sort(theta_source.begin(), theta_source.end());
    theta_source.erase(std::unique(theta_source.begin(), theta_source.end()), theta_source.end());

    std::vector<std::vector<detail_penalty_design::design_entry>> entries(static_cast<std::size_t>(h));
    std::vector<double> values(static_cast<std::size_t>(h), 0.0);
    for (int j = 0; j < h; ++j) {
      const auto& d = design[static_cast<std::size_t>(j)];
      const std::size_t m = d.outer.size();
      const std::size_t off = g0 * m;
      for (std::size_t c = 0; c < m; ++c) {
        const double w = d.rows[off + c];
        if (w != 0.0) {
          const auto pos = static_cast<int>(
              std::lower_bound(theta_source.begin(), theta_source.end(), d.outer[c]) - theta_source.begin());
          entries[static_cast<std::size_t>(j)].push_back(detail_penalty_design::design_entry{pos, w});
        }
      }
      values[static_cast<std::size_t>(j)] = d.outer.empty() ? d.value : d.map.inverse(0.0);
    }

    const int n_coeff = static_cast<int>(theta_source.size());
    auto eval = std::make_shared<detail_penalty_design::design_evaluator>(
        p.clone(), maps, std::move(entries), std::move(values), n_coeff);
    std::vector<double> theta_value(static_cast<std::size_t>(n_coeff), 0.0);
    terms.push_back(penalty_term{std::move(eval), std::move(grp.reps), std::move(theta_source), std::move(theta_value),
                                 coefficients});
  }
  return terms;
}

/**
 * \ingroup engine_inner_objective
 * \brief The same terms from a penalty of laplace::penalty.
 * \tparam P Penalty type without kinks (`P::kinks == penalty::penalty_kink_geometry::none`).
 * \param p The penalty. The terms hold copies of it: what it only points to must outlive them.
 * \param replicates As in the other overload.
 * \param design As in the other overload.
 * \return As in the other overload.
 * \throws std::invalid_argument As in the other overload.
 */
template <penalty::penalty P>
std::vector<penalty_term> make_design_penalty_terms(const P& p, const std::vector<std::vector<int>>& replicates,
                                                    const std::vector<hyperparameter_design>& design) {
  return make_design_penalty_terms(static_cast<const penalty_evaluator&>(penalty_evaluator_of<P>(p)), replicates, design);
}

}  // namespace laplace::engine
