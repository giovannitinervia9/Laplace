#pragma once

// The marginal log-likelihood of a model whose subjects have random break-points: the sum over the subjects of
// break_point_weighted_points.hpp or break_point_positions.hpp, for a row_model and the penalties of the engine
// (laplace::engine). Host only.

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/break_point_positions_fourth.hpp>
#include <laplace/engine/break_point_positions_third.hpp>
#include <laplace/engine/break_point_nodes.hpp>
#include <laplace/engine/break_point_weighted_points.hpp>
#include <laplace/engine/break_point_weighted_points_mean.hpp>
#include <laplace/engine/break_point_weighted_points_second.hpp>
#include <laplace/engine/break_point_weighted_points_fourth.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/optimizers/objective.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_break_point_subjects
 * \brief One entry of the constant part of an effect: \f$m_{ge} \mathrel{+}= v_g c\f$ for subject \f$g\f$.
 */
struct break_point_constant {
  int effect = 0;             ///< effect \f$e\f$ of the term, `block * k + place` for break-point \f$k\f$ (break_point_set)
  int coefficient = 0;        ///< global coordinate \f$c\f$ of the model
  std::vector<double> value;  ///< \f$v_g\f$, one for each subject, or empty for 1
};

/**
 * \ingroup engine_break_point_subjects
 * \brief A set of break-points added to one predictor of a row_model whose first grouping is the subject.
 *
 * Effect \f$e\f$ of subject \f$g\f$ is \f$m_{ge} + b_{ge}\f$: the constant part from `constants`, plus coordinate
 * `group_effect[e]` of the subject's block, whose law is given by a penalty_term as for any random effect.
 * A change (slope or jump) may have no coordinate of the subject; a position must have one.
 *
 * \see break_point_subjects, break_point_set
 */
struct break_point_term {
  int predictor = 0;                                 ///< the linear predictor entered
  break_point_kind kind = break_point_kind::slope;   ///< kind of change
  int n_break_points = 1;                            ///< number of break-points \f$K\f$
  std::vector<double> z;                             ///< explanatory variable, one value for each unit of the model
  std::vector<int> group_effect;                     ///< for each effect, its column in the subject's block, or \f$-1\f$ for none
  std::vector<break_point_constant> constants;       ///< the constant parts
};

/**
 * \ingroup engine_break_point_subjects
 * \brief How the effects of a subject are integrated out.
 *
 * - `automatic`: `merged_histories` for a model that it can take, `weighted_points` otherwise.
 * - `weighted_points`: break_point_points_log_density(), for any smooth law and any response.
 * - `merged_histories`: break_point_positions_log_density(), a sum over nodes of the positions in which nothing is
 *   merged any more, for one or two break-points, Gaussian effects, gaussian1_distrib rows without weights, one
 *   term, and effects of the subject that are at most a level and a slope in the term's variable.
 */
enum class break_point_route : int { automatic, weighted_points, merged_histories };

/**
 * \ingroup engine_break_point_subjects
 * \brief Settings of break_point_subjects.
 */
struct break_point_subjects_options {
  weighted_points_options fit{};                            ///< the mixture of the positions
  int n_points = 1024;                                      ///< points of each subject
  std::uint64_t seed = 1;                                   ///< seed of the points
  break_point_route route = break_point_route::automatic;   ///< how the effects are integrated out
  int n_normals = 8;                                        ///< not read: no history is merged
  std::size_t memory_limit = std::size_t{4} << 30;          ///< bytes above which the constructor refuses
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Bytes that break_point_subjects takes, computed before they are allocated.
 */
struct break_point_memory {
  std::size_t points = 0;      ///< the points of all the subjects and their mixtures, or their quadrature nodes
  std::size_t per_thread = 0;  ///< scratch of one thread
  int n_threads = 1;           ///< threads of the host execution space
  /// \return Total bytes.
  std::size_t total() const { return points + per_thread * static_cast<std::size_t>(n_threads); }
};

/**
 * \ingroup engine_break_point_subjects
 * \brief What is known of one subject after an evaluation.
 */
struct break_point_subject_report {
  double log_density = 0.0;      ///< log-density of its rows, the positions restricted to their order
  /// Effective share of its points, the smaller of the rows' and the order's. For merged histories 1, or 0 where the
  /// panels of their nodes are too wide for its density or do not reach far enough.
  double effective_share = 0.0;
  /// The same at the parameters where the points were chosen. For merged histories 1, or 0 where the panels could not be
  /// made narrow enough.
  double placed_share = 0.0;
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Which effect of a subject an entry of break_point_effect_moments is.
 */
struct break_point_effect_place {
  int column = -1;  ///< column of the subject's block, or -1 for an effect that is the same for every subject
  int term = -1;    ///< index of the break_point_term, or -1 for an effect of the predictors
  int effect = -1;  ///< place in `break_point_term::group_effect`, or -1
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Mean and covariance matrix of the effects of one subject given its response.
 *
 * The effects are total: what varies among the subjects is `mean` less `constant`.
 */
struct break_point_effect_moments {
  /// The part of the effects that is not random: the shared coefficients that enter through them. A shared coefficient
  /// whose column is not proportional to that of an effect over the rows of the subject is in the predictor, not here.
  std::vector<double> constant;
  std::vector<double> mean;        ///< mean of the total effects
  std::vector<double> covariance;  ///< lower triangle by rows; zero for an effect that is the same for every subject
  double effective_share = 0.0;    ///< as in break_point_subject_report, of the points of the rows alone
};

/**
 * \ingroup engine_break_point_subjects
 * \brief How the mean of the effects of one subject given its response moves with the outer vector.
 */
struct break_point_effect_mean_derivatives {
  std::vector<std::size_t> entry;  ///< entries of the outer vector that the subject reads, in increasing order
  /// Derivative of `mean` less `constant` of break_point_effect_moments: one row for each effect, one column for each of `entry`.
  std::vector<double> value;
};

/**
 * \ingroup engine_break_point_subjects
 * \brief Thrown by break_point_subjects for a model that it does not take: the reason, and what it is about.
 */
struct break_point_refusal : std::invalid_argument {
  /// \param why The reason, in words.
  /// \param term_index, subject_index, penalty_index See the members.
  explicit break_point_refusal(const std::string& why, int term_index = -1, int subject_index = -1, int penalty_index = -1)
      : std::invalid_argument(why), term(term_index), subject(subject_index), penalty(penalty_index) {}
  int term;     ///< index of the break_point_term, or \f$-1\f$
  int subject;  ///< index of the subject, or \f$-1\f$
  int penalty;  ///< index of the penalty_term, or \f$-1\f$
};

namespace detail_break_point_subjects {

using host_exec = Kokkos::DefaultHostExecutionSpace;

[[noreturn]] inline void refuse(const std::string& why, int term = -1, int subject = -1, int penalty = -1) {
  throw break_point_refusal("break_point_subjects: " + why, term, subject, penalty);
}

// The law of the effects of one subject: the penalties whose replicates lie in its block, seen as one penalty of
// the type that break_point_points_log_density() reads. The evaluators belong to the calling thread.
struct subject_law {
  struct state_type {};
  struct piece {
    penalty_evaluator* e = nullptr;
    const int* at = nullptr;  // its coordinates among the effects of the subject that have a law
    int theta = 0;            // its first hyperparameter in the subject's list
  };
  const piece* pieces = nullptr;
  int n_pieces = 0, n = 0, n_theta = 0;

  int dim() const { return n; }
  int theta_size() const { return n_theta; }
  int scratch_size() const { return n + std::max(n * (n + 1) * (n + 2) / 6, n * (n + 1) * (n + 2) * (n + 3) / 24); }

  const double* gather(const piece& p, const double* b, double* w) const {
    for (int i = 0; i < p.e->dim(); ++i) w[i] = b[p.at[i]];
    return w;
  }
  double value(const state_type&, const double* b, double* w) const {
    double v = 0.0;
    for (int k = 0; k < n_pieces; ++k) v += pieces[k].e->value(gather(pieces[k], b, w));
    return v;
  }
  double criterion_term(const state_type&, const double* b, double* w) const {
    double v = 0.0;
    for (int k = 0; k < n_pieces; ++k)
      if (pieces[k].e->has_criterion_term()) v += pieces[k].e->criterion_term(gather(pieces[k], b, w));
    return v;
  }
  template <int J, int K>
  bool value_dbeta_dk(const state_type&, const double* b, const int* idx, double* out, double* w) const {
    return derivative<J, K, false>(b, idx, out, w);
  }
  template <int J, int K>
  bool criterion_term_dbeta_dk(const state_type&, const double* b, const int* idx, double* out, double* w) const {
    return derivative<J, K, true>(b, idx, out, w);
  }

 private:
  template <int J, int K, bool Criterion>
  bool derivative(const double* b, const int* idx, double* out, double* w) const {
    static_assert(J + K >= 1 && J <= 4 && K <= 2);
    double* t = w + n;
    int first = 0, last = n_pieces, hyper[K > 0 ? K : 1] = {0};
    if constexpr (K >= 1) {  // one penalty reads the hyperparameters: those of two penalties have no mixed derivative
      first = n_pieces - 1;
      while (idx[0] < pieces[first].theta) --first;
      last = first + 1;
      for (int k = 0; k < K; ++k) hyper[k] = idx[k] - pieces[first].theta;
      if (last < n_pieces && idx[K - 1] >= pieces[last].theta) return false;
    }
    const auto call = [&](const piece& p, double* o) {
      const double* v = gather(p, b, w);
      return Criterion ? p.e->criterion_term_derivative(J, K, hyper, v, o) : p.e->derivative(J, K, hyper, v, o);
    };
    if constexpr (J == 0) {
      return call(pieces[first], out);
    } else {
      constexpr bool diagonal = Criterion || J == 1;
      for (int i = 0; i < (diagonal ? n : distrib::sym_tensor_size(n, J)); ++i) out[i] = 0.0;
      for (int k = first; k < last; ++k) {
        const piece& p = pieces[k];
        if (!call(p, t)) continue;
        if constexpr (diagonal) {
          for (int i = 0; i < p.e->dim(); ++i) out[p.at[i]] += t[i];
        } else if constexpr (J >= 3) {
          for (int g = 0, q = 0; g < p.e->n_blocks(); ++g) {
            const int start = p.e->block_start(g), size = p.e->block_start(g + 1) - start;
            int u[J] = {};
            do {
              int c[J];
              for (int r = 0; r < J; ++r) c[r] = p.at[start + u[r]];
              out[detail::break_point_tuple_position<J>(n, c)] += t[q++];
            } while (distrib::detail_mv::next_block_tuple(size, J, u));
          }
        } else {
          for (int g = 0, q = 0; g < p.e->n_blocks(); ++g)
            for (int i = p.e->block_start(g); i < p.e->block_start(g + 1); ++i)
              for (int j = p.e->block_start(g); j <= i; ++j, ++q) {
                const int r = std::max(p.at[i], p.at[j]), c = std::min(p.at[i], p.at[j]);
                out[r * (r + 1) / 2 + c] += t[q];
              }
        }
      }
      return true;
    }
  }
};

// The rows of one subject at given linear predictors: units first, first + 1, ... of the sorted model.
template <class D, int R>
struct subject_rows {
  static constexpr bool gaussian = std::is_same_v<D, distrib::gaussian1_distrib>;
  const row_model_view& M;
  const D& instance;
  int first;

  // Parameter p of the law of row j at the linear predictors eta, with its derivatives in them.
  predictor_value<R> parameter(int j, const double* eta, int p) const {
    predictor_value<R> val[R + row_node_capacity];
    for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R>(r, eta[r]);
    detail_rows::walk_nodes<R, 2>(M, first + j, val);
    return val[M.param_value[p]];
  }
  double operator()(int j, const double* eta, double* d) const {
    constexpr int P = D::n_params;
    const int i = first + j;
    const double* rec = &M.unit_record(i, 0);
    const double wi = M.has_weight ? M.weight(i) : 1.0;
    double th[P > 0 ? P : 1];
    if (d == nullptr) {
      double v[row_value_capacity];
      for (int r = 0; r < R; ++r) v[r] = eta[r];
      detail_rows::walk_node_values<false>(M, i, v);
      for (int p = 0; p < P; ++p) th[p] = v[M.param_value[p]];
      return wi * detail_rows::log_density(distrib::distrib_at_unit(instance, th, rec + 1), rec[0]);
    }
    using V = predictor_value<R>;
    V val[R + row_node_capacity];
    for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R>(r, eta[r]);
    detail_rows::walk_nodes<R, 2>(M, i, val);
    const V* in[P > 0 ? P : 1];
    for (int p = 0; p < P; ++p) {
      in[p] = &val[M.param_value[p]];
      th[p] = in[p]->v;
    }
    const D law = distrib::distrib_at_unit(instance, th, rec + 1);
    const auto l1 = detail_rows::log_density_d1(law, rec[0]);
    const auto l2 = detail_rows::log_density_d2(law, rec[0]);
    V out;
    chain_rule_d1<R, P>(in, l1.v, out);
    chain_rule_d2<R, P>(in, l1.v, l2.v, out);
    for (int a = 0; a < R; ++a) d[a] = wi * out.d1[a];
    for (int a = 0, t = R; a < R; ++a)
      for (int b = 0; b <= a; ++b, ++t) d[t] = wi * out.d2[packed_pair(b, a, R)];
    return wi * detail_rows::log_density(law, rec[0]);
  }
  // d as above, and the third derivatives in d3, dense.
  void third(int j, const double* eta, double* d, double* d3) const {
    constexpr int P = D::n_params;
    const int i = first + j;
    const double* rec = &M.unit_record(i, 0);
    const double wi = M.has_weight ? M.weight(i) : 1.0;
    using V = predictor_value<R, 3>;
    V val[R + row_node_capacity];
    for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R, 3>(r, eta[r]);
    detail_rows::walk_nodes<R, 3>(M, i, val);
    const V* in[P > 0 ? P : 1];
    double th[P > 0 ? P : 1];
    for (int p = 0; p < P; ++p) {
      in[p] = &val[M.param_value[p]];
      th[p] = in[p]->v;
    }
    const D law = distrib::distrib_at_unit(instance, th, rec + 1);
    const auto l1 = detail_rows::log_density_d1(law, rec[0]);
    const auto l2 = detail_rows::log_density_d2(law, rec[0]);
    const auto l3 = detail_rows::log_density_d3(law, rec[0]);
    V out;
    chain_rule_d1<R, P>(in, l1.v, out);
    chain_rule_d2<R, P>(in, l1.v, l2.v, out);
    chain_rule_d3<R, P>(in, l1.v, l2.v, l3.v, out);
    for (int a = 0; a < R; ++a) d[a] = wi * out.d1[a];
    for (int a = 0, t = R; a < R; ++a)
      for (int b = 0; b <= a; ++b, ++t) d[t] = wi * out.d2[packed_pair(b, a, R)];
    for (int a = 0; a < R; ++a)
      for (int b = 0; b < R; ++b)
        for (int c = 0; c < R; ++c) {
          const int lo = std::min({a, b, c}), hi = std::max({a, b, c});
          d3[(a * R + b) * R + c] = wi * out.d3[packed_triple<R>(lo, a + b + c - lo - hi, hi)];
        }
  }
  // The same and the fourth derivatives in d4, dense.
  void fourth(int j, const double* eta, double* d, double* d3, double* d4) const {
    constexpr int P = D::n_params;
    const int i = first + j;
    const double* rec = &M.unit_record(i, 0);
    const double wi = M.has_weight ? M.weight(i) : 1.0;
    using V = predictor_value<R, 4>;
    V val[R + row_node_capacity];
    for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R, 4>(r, eta[r]);
    detail_rows::walk_nodes<R, 4>(M, i, val);
    const V* in[P > 0 ? P : 1];
    double th[P > 0 ? P : 1];
    for (int p = 0; p < P; ++p) {
      in[p] = &val[M.param_value[p]];
      th[p] = in[p]->v;
    }
    const D law = distrib::distrib_at_unit(instance, th, rec + 1);
    const auto l1 = detail_rows::log_density_d1(law, rec[0]);
    const auto l2 = detail_rows::log_density_d2(law, rec[0]);
    const auto l3 = detail_rows::log_density_d3(law, rec[0]);
    const auto l4 = detail_rows::log_density_d4(law, rec[0]);
    V out;
    chain_rule_d1<R, P>(in, l1.v, out);
    chain_rule_d2<R, P>(in, l1.v, l2.v, out);
    chain_rule_d3<R, P>(in, l1.v, l2.v, l3.v, out);
    chain_rule_d4<R, P>(in, l1.v, l2.v, l3.v, l4.v, out);
    for (int a = 0; a < R; ++a) d[a] = wi * out.d1[a];
    for (int a = 0, t = R; a < R; ++a)
      for (int b = 0; b <= a; ++b, ++t) d[t] = wi * out.d2[packed_pair(b, a, R)];
    for (int a = 0; a < R; ++a)
      for (int b = 0; b < R; ++b)
        for (int c = 0; c < R; ++c) {
          const int lo = std::min({a, b, c}), hi = std::max({a, b, c});
          d3[(a * R + b) * R + c] = wi * out.d3[packed_triple<R>(lo, a + b + c - lo - hi, hi)];
        }
    for (int q = 0; q < R * R * R * R; ++q) {
      int c[4] = {q / (R * R * R), q / (R * R) % R, q / R % R, q % R};
      std::sort(c, c + 4);
      d4[q] = wi * out.d4[packed_quad<R>(c[0], c[1], c[2], c[3])];
    }
  }
};

// Rows of any law and number of predictors behind one type, for a kernel long to compile.
struct any_rows {
  const void* rows;
  double (*value)(const void*, int, const double*, double*);
  void (*fourth_of)(const void*, int, const double*, double*, double*, double*);
  template <class Rows>
  static any_rows of(const Rows& r) {
    return {&r, [](const void* p, int j, const double* eta, double* d) { return (*static_cast<const Rows*>(p))(j, eta, d); },
            [](const void* p, int j, const double* eta, double* d, double* d3, double* d4) { static_cast<const Rows*>(p)->fourth(j, eta, d, d3, d4); }};
  }
  double operator()(int j, const double* eta, double* d) const { return value(rows, j, eta, d); }
  void fourth(int j, const double* eta, double* d, double* d3, double* d4) const { fourth_of(rows, j, eta, d, d3, d4); }
};

// The quadrature nodes of one position and their range.
struct position_nodes {
  std::vector<double> x, log_weight;
  std::vector<int> interval;
  double lo = 0.0, hi = 0.0;
};

// What the choice of the panels needs of one thread.
struct panel_scratch {
  std::vector<double> work, bound;
  std::vector<unsigned char> kept;  // the pairs that the sum over the positions takes, then those of their order
};

// How fine the panels are: the nodes in each; the largest half width of a panel, in standard deviations of the peak that
// it crosses, when the nodes are placed; and how many times wider it may become while they are held. The coarse rule
// serves only to find where a search from a start goes: the likelihood that it reaches is computed again with the other.
struct panel_rule {
  int points;
  double limit, held_factor;
};
inline constexpr panel_rule fine_panels{6, 1.0, 3.0}, coarse_panels{4, 2.0, 9.0};
// Pairs of panels beyond which they are not halved any more, or four times the pairs that the rows alone make when
// these are more.
inline constexpr std::size_t max_panel_pairs = 1000000;

// The pairs of the panels of nodes[0..1] that the sum over the positions takes and, in nodes[2..3], those that the
// probability of their order takes. Returns whether the panels are narrow enough. The arguments are those of
// break_point_choose_panels(). The nodes point into the scratch.
inline bool choose_panels(const break_point_subject& b, break_point_nodes* nodes, bool ordered, int per_panel, double limit, double within,
                          double cut, panel_scratch& s, unsigned char* const* wide) {
  using namespace laplace::engine::detail;
  std::size_t pairs = 1;
  for (int k = 0; k < b.n_break_points; ++k) pairs *= static_cast<std::size_t>(nodes[k].n_nodes / per_panel);
  s.work.resize(std::max(s.work.size(), break_point_positions_work_size(b.n_rows)));
  s.bound.resize(std::max(s.bound.size(), pairs));
  s.kept.resize(std::max(s.kept.size(), 2 * pairs));
  nodes[2] = nodes[0];
  nodes[3] = nodes[1];
  nodes[0].kept = s.kept.data();
  nodes[2].kept = s.kept.data() + pairs;
  bool narrow = break_point_choose_panels<true>(b, nodes, per_panel, limit, within, cut, s.work.data(), s.bound.data(), s.kept.data(), wide);
  if (ordered)
    narrow &= break_point_choose_panels<false>(b, nodes + 2, per_panel, limit, within, cut, nullptr, s.bound.data(), s.kept.data() + pairs, wide);
  return narrow;
}

// The nodes of each position of b in panels cut at the rows, then halved while half a panel is wider than `limit` in a
// pair that counts, with `per_panel` nodes each. `set` has the ranges. Returns whether the panels became narrow enough.
inline bool divide_panels(const break_point_subject& b, std::vector<position_nodes>& set, bool ordered, int per_panel, double limit,
                          panel_scratch& s) {
  // While dividing, one node in the middle of each panel.
  const auto add = [](position_nodes& c, double lo, double hi, int from) {
    c.x.push_back(0.5 * (lo + hi));
    c.log_weight.push_back(std::log(hi - lo));
    c.interval.push_back(from);
  };
  for (auto& c : set) {
    double at = c.lo;
    for (int i = 0; i <= b.n_rows; ++i) {
      const double to = i < b.n_rows ? std::min(b.z[i], c.hi) : c.hi;
      if (!(to > at)) continue;
      add(c, at, to, i);
      at = to;
    }
  }
  bool narrow = false;
  std::size_t most = max_panel_pairs;
  for (int round = 0; round < 60; ++round) {
    std::size_t pairs = 1;
    std::vector<unsigned char> wide[2];
    unsigned char* marks[2] = {nullptr, nullptr};
    break_point_nodes nodes[4];
    for (std::size_t k = 0; k < set.size(); ++k) {
      const auto& c = set[k];
      pairs *= c.x.size();
      wide[k].assign(c.x.size(), 0);
      marks[k] = wide[k].data();
      nodes[k] = {static_cast<int>(c.x.size()), c.x.data(), c.log_weight.data(), c.interval.data()};
    }
    if (round == 0) most = std::max(most, 4 * pairs);
    if (pairs > most) break;
    narrow = choose_panels(b, nodes, ordered, 1, limit, 60.0, 60.0, s, marks);
    if (narrow) break;
    bool halved = false;
    for (std::size_t k = 0; k < set.size(); ++k) {
      const position_nodes old = std::move(set[k]);
      position_nodes& c = set[k] = {};
      c.lo = old.lo;
      c.hi = old.hi;
      for (std::size_t i = 0; i < old.x.size(); ++i) {
        const double x = old.x[i], half = 0.5 * std::exp(old.log_weight[i]);
        if (wide[k][i] && x - 0.5 * half < x && x < x + 0.5 * half) {
          add(c, x - half, x, old.interval[i]);
          add(c, x, x + half, old.interval[i]);
          halved = true;
        } else {  // as it is: made again from its middle, a panel as narrow as the spacing of the numbers could get no width
          c.x.push_back(x);
          c.log_weight.push_back(old.log_weight[i]);
          c.interval.push_back(old.interval[i]);
        }
      }
    }
    if (!halved) break;
  }
  double xi[16], weight[16];
  laplace::engine::detail::break_point_gauss_legendre_rule(per_panel, xi, weight);
  for (auto& c : set) {
    position_nodes all;
    all.lo = c.lo;
    all.hi = c.hi;
    for (std::size_t i = 0; i < c.x.size(); ++i) {
      const double half = 0.5 * std::exp(c.log_weight[i]);
      for (int e = 0; e < per_panel; ++e) {
        all.x.push_back(c.x[i] + half * xi[e]);
        all.log_weight.push_back(std::log(half * weight[e]));
        all.interval.push_back(c.interval[i]);
      }
    }
    c = std::move(all);
  }
  return narrow;
}

}  // namespace detail_break_point_subjects

/**
 * \ingroup engine_break_point_subjects
 * \brief Minus the marginal log-likelihood of a model with random break-points, with its gradient, at points held fixed.
 *
 * The model is a row_model whose first and only grouping is the subject: its global coordinates \f$c\f$ are the
 * coefficients shared by the subjects and its block holds the effects of a subject. The terms add break-points to
 * its predictors. The effects are integrated out for each subject by break_point_points_log_density() or by
 * break_point_positions_log_density() (break_point_route); where a term has more than one break-point, the law of
 * the effects is restricted to positions in order.
 *
 * The outer vector is \f$(\alpha, c)\f$: the free coordinates of the hyperparameters, then the global coordinates.
 * place_points() chooses the points, or the quadrature nodes of the histories, at an outer vector; value() and
 * value_gradient() then hold them fixed. The subjects are shared among the threads one at a time, and the sum is taken
 * in the order of the subjects, so the result does not depend on the number of threads. A subject whose value is
 * not finite makes the value \f$+\infty\f$, which the optimizers refuse as a trial point. A subject without rows
 * adds exactly 0 to the value and to the gradient.
 *
 * \tparam List distrib_list that the model's distrib indexes.
 * \see break_point_term, break_point_points_log_density(), \ref engine
 */
template <class List>
class break_point_subjects {
 public:
  /** \brief Deleted: this object keeps the address of the model, so a temporary model does not compile. */
  break_point_subjects(const row_model&&, std::vector<break_point_term>, std::vector<penalty_term>,
                       std::vector<penalty_hyperparameter>, break_point_subjects_options = {}) = delete;
  /**
   * \brief Checks the model and lays out the subjects; the points are chosen by place_points().
   * \param m Built model (must outlive this object).
   * \param terms The break-points.
   * \param penalties Laws of the effects of the subjects, replicates in coordinates of the model.
   * \param hyperparameters One for each free hyperparameter.
   * \param options Settings.
   * \throws break_point_refusal with the reason, for a model outside this version or above `memory_limit`.
   */
  break_point_subjects(const row_model& m, std::vector<break_point_term> terms, std::vector<penalty_term> penalties,
                       std::vector<penalty_hyperparameter> hyperparameters, break_point_subjects_options options = {})
      : model_(&m), terms_(std::move(terms)), penalties_(std::move(penalties)), hyper_(std::move(hyperparameters)),
        options_(options) {
    check_model();
    lay_out_effects();
    lay_out_subjects();
    lay_out_laws();
    choose_route();
    reserve();
  }

  /// \return Length of the outer vector.
  int n_outer() const { return n_hyperparameters() + model_->view.n_global; }
  /// \return Number of free hyperparameters.
  int n_hyperparameters() const { return static_cast<int>(hyper_.size()); }
  /// \return Number of subjects.
  int n_subjects() const { return static_cast<int>(subjects_.size()); }
  /// \return Number of break-points of a subject, over all the terms.
  int n_break_points() const { return n_positions_; }
  /// \return Points of each subject.
  int n_points() const { return options_.n_points; }
  /// \return Normals kept by a merged history.
  int n_normals() const { return options_.n_normals; }
  /**
   * \brief Changes the number of points and of normals; place_points() must follow. The mixtures are kept as a start.
   * \param n_points Points of each subject.
   * \param n_normals Normals kept by a merged history.
   */
  void set_accuracy(int n_points, int n_normals) {
    if (n_points < 1 || n_normals < 1) detail_break_point_subjects::refuse("n_points and n_normals must be positive");
    options_.n_points = n_points;
    options_.n_normals = n_normals;
    placed_ = false;
    reserve();
  }
  /**
   * \brief Chooses between the two rules of the quadrature over the positions; place_points() must follow. Without effect
   * where the effects are integrated by weighted points.
   * \param coarse Whether the panels are wide and with few nodes, for a search that only looks for a maximum.
   */
  void set_coarse_panels(bool coarse) {
    panels_ = coarse ? detail_break_point_subjects::coarse_panels : detail_break_point_subjects::fine_panels;
    placed_ = false;
  }
  /// \return Bytes taken.
  const break_point_memory& memory() const { return memory_; }
  /// \return One report for each subject, from the last evaluation.
  const std::vector<break_point_subject_report>& reports() const { return reports_; }
  /// \return How the effects are integrated out, never `automatic`.
  break_point_route route() const { return options_.route; }
  /// \return Why the merged histories were not taken; empty when they were or the points were asked for.
  const std::string& no_histories() const { return no_histories_; }
  /// \return The break-points of the model.
  const std::vector<break_point_term>& terms() const { return terms_; }
  /**
   * \brief Global coordinates of the model that enter the predictor of some term or a constant part of a break-point.
   * \return Sorted coordinates, each once.
   */
  std::vector<int> predictor_coefficients() const {
    const row_model_view& M = view();
    std::vector<char> used(static_cast<std::size_t>(M.n_global), 0);
    std::vector<char> term_pred(static_cast<std::size_t>(M.R), 0);
    for (const auto& t : terms_) {
      term_pred[static_cast<std::size_t>(t.predictor)] = 1;
      for (const auto& c : t.constants) used[static_cast<std::size_t>(c.coefficient)] = 1;
    }
    for (int i = 0; i < M.n; ++i)
      for (int e = 0; e < M.width; ++e) {
        const int q = M.design_slot(i, e);
        if (q >= 0 && q < M.n_global && term_pred[static_cast<std::size_t>(M.entry_predictor(e))] &&
            M.design_value(i, e) != 0.0)
          used[static_cast<std::size_t>(q)] = 1;
      }
    std::vector<int> out;
    for (int q = 0; q < M.n_global; ++q)
      if (used[static_cast<std::size_t>(q)]) out.push_back(q);
    return out;
  }
  /**
   * \brief 64-bit FNV-1a hash of the columns of the given global coordinates in the predictors and constants of the terms.
   * \param coefficients Global coordinates of the model, in the order to hash.
   * \return Hash value, equal for two models whose given coefficients have the same columns.
   */
  std::uint64_t coefficient_data(const std::vector<int>& coefficients) const {
    const row_model_view& M = view();
    std::uint64_t h = 14695981039346656037ULL;
    const auto add = [&](double v) {
      if (v == 0.0) v = 0.0;
      unsigned char bytes[8];
      std::memcpy(bytes, &v, sizeof(bytes));
      for (const unsigned char b : bytes) {
        h ^= static_cast<std::uint64_t>(b);
        h *= 1099511628211ULL;
      }
    };
    const std::size_t n = static_cast<std::size_t>(M.n);
    for (std::size_t t = 0; t < terms_.size(); ++t) {
      add(static_cast<double>(static_cast<int>(terms_[t].kind)));
      add(static_cast<double>(terms_[t].n_break_points));
      for (std::size_t i = 0; i < n; ++i) add(z_[t * n + i]);
    }
    for (const int coeff : coefficients) {
      for (int i = 0; i < M.n; ++i) {
        for (const auto& t : terms_) {
          double sum = 0.0;
          for (int e = 0; e < M.width; ++e)
            if (M.design_slot(i, e) == coeff && M.entry_predictor(e) == t.predictor) sum += M.design_value(i, e);
          add(sum);
        }
      }
      for (std::size_t t = 0; t < terms_.size(); ++t) {
        for (const auto& c : terms_[t].constants) {
          if (c.coefficient != coeff) continue;
          add(static_cast<double>(t));
          add(static_cast<double>(c.effect));
          if (c.value.empty()) {
            for (int g = 0; g < M.n_groups; ++g) add(1.0);
          } else {
            for (const double v : c.value) add(v);
          }
        }
      }
    }
    return h;
  }
  /**
   * \brief Standard deviation of a position under its law, from the second derivatives of the penalties at their centre.
   * \param u Outer vector.
   * \param term Index of the break_point_term.
   * \param k Break-point of the term.
   * \return The standard deviation: exact for a Gaussian law, an approximation for another.
   */
  double position_deviation(const optimizers::optimizer_point& u, int term, int k) {
    std::size_t at = static_cast<std::size_t>(n_effects_);
    for (int t = 0; t < term; ++t) {
      const auto& other = terms_[static_cast<std::size_t>(t)];
      at += static_cast<std::size_t>(other.n_break_points * (break_point_effect_count(other.kind) + 1));
    }
    at += static_cast<std::size_t>((k + 1) * (break_point_effect_count(terms_[static_cast<std::size_t>(term)].kind) + 1) - 1);
    set_laws(u);
    worker& w = workers_[0];
    set_subject(w, 0, u.data() + n_hyperparameters());
    vec centre(static_cast<std::size_t>(dim_)), sd(static_cast<std::size_t>(dim_));
    const auto positive = std::make_unique<bool[]>(static_cast<std::size_t>(dim_));
    start_of_law(design(subjects_[0], w, false), law_of(subjects_[0], w), positive.get(), centre.data(), sd.data(), w.work.data());
    return sd[at] / start_widening;
  }
  /**
   * \brief Median distance between two successive different values that the explanatory variable of a term takes in the
   *        rows of a subject, over all the subjects.
   * \param term Index of the break_point_term.
   * \return The distance; 0 when no subject has two different values.
   */
  double row_distance(int term) const {
    const vec& z = terms_[static_cast<std::size_t>(term)].z;
    vec gaps, own;
    for (const subject& s : subjects_) {
      own.clear();
      for (int j = 0; j < s.n_rows; ++j) own.push_back(z[static_cast<std::size_t>(model_->order[static_cast<std::size_t>(s.first + j)])]);
      std::sort(own.begin(), own.end());
      for (std::size_t j = 1; j < own.size(); ++j)
        if (own[j] > own[j - 1]) gaps.push_back(own[j] - own[j - 1]);
    }
    if (gaps.empty()) return 0.0;
    const auto middle = gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() / 2);
    std::nth_element(gaps.begin(), middle, gaps.end());
    return *middle;
  }
  /// \return Threads used by an evaluation.
  int n_threads() const { return memory_.n_threads; }

  /**
   * \brief Chooses the points of every subject at the outer vector `u`.
   * \param u Outer vector.
   * \param warm Whether the mixtures of the previous call are the start.
   * \param seed Seed; the same one gives the same points.
   */
  void place_points(const optimizers::optimizer_point& u, bool warm, std::uint64_t seed) {
    if (options_.route == break_point_route::merged_histories)
      place_nodes(u);
    else
      run(u, [&](worker& w, int g) { place_subject(w, g, warm, seed); });
    placed_ = true;
    if (options_.route == break_point_route::weighted_points) choose_carried(u);
    (void)value(u);
    for (std::size_t g = 0; g < reports_.size(); ++g)
      reports_[g].placed_share = options_.route != break_point_route::merged_histories ? reports_[g].effective_share : subjects_[g].narrow ? 1.0 : 0.0;
  }
  /// \brief Whether the points of the carried effects stay where they are: the gradient then has the second
  ///        derivatives of the likelihood as its own differences, but is not that of value().
  /// \param hold Whether they stay.
  void hold_points(bool hold) { hold_ = hold; }
  /// \return For each effect of a subject, whether its constant part moves the points.
  std::vector<bool> carried() const { return std::vector<bool>(carried_.get(), carried_.get() + dim_); }
  /// \brief As place_points(), with the seed of the options and no previous mixtures.
  void place_points(const optimizers::optimizer_point& u) { place_points(u, false, options_.seed); }

  /**
   * \brief Minus the marginal log-likelihood at `u`, or \f$+\infty\f$.
   * \param u Outer vector.
   */
  double value(const optimizers::optimizer_point& u) { return evaluate(u, nullptr); }
  /**
   * \brief The value and its gradient; the gradient is quiet NaN where the value is \f$+\infty\f$.
   * \param u Outer vector.
   * \param g Output, length n_outer().
   */
  double value_gradient(const optimizers::optimizer_point& u, const optimizers::optimizer_vector& g) {
    return evaluate(u, &g);
  }

  /**
   * \brief Second derivatives of the value at `u`, exact; the nodes or the points are held.
   *
   * The change of the prior law and of the rows of each subject along every entry of `u` is a direction of
   * break_point_positions_log_density_second() by merged histories, and of break_point_points_log_density_second() by
   * weighted points; to the pairs of directions it adds the gradient times the second derivatives of what moves in a
   * curved way. By points the derivative of an effect of carried() goes first through the rows and then through the law:
   * the matrix is the one of the differences of the gradient after `hold_points(true)`, made symmetric.
   * \param u Outer vector.
   * \param H Output, n_outer() by n_outer(), symmetric; quiet NaN where the value is not finite.
   */
  void second_derivatives(const optimizers::optimizer_point& u, double* H) {
    const bool points = options_.route == break_point_route::weighted_points;
    if (!placed_) detail_break_point_subjects::refuse("place_points() comes before the second derivatives");
    vec d1(hyper_.size()), d2(hyper_.size());
    for (std::size_t a = 0; a < d1.size(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a)), d2[a] = hyper_[a].map.inverse_d2(u(a));
    seconds_.assign(subjects_.size(), {});
    second_at_.assign(u.data(), u.data() + n_outer());
    run(u, [&](worker& w, int g) {
      subject_second& out = seconds_[static_cast<std::size_t>(g)];
      if (points)
        subject_second_by_points(w, g, d1.data(), d2.data(), out);
      else
        subject_second_derivatives(w, g, d1.data(), d2.data(), out);
    });
    const std::size_t A = static_cast<std::size_t>(n_outer());
    std::fill(H, H + A * A, 0.0);
    bool finite = true;
    for (const auto& p : seconds_) {
      finite = finite && p.finite;
      for (std::size_t i = 0, q = 0; i < p.entry.size(); ++i)
        for (std::size_t j = 0; j <= i; ++j, ++q) H[p.entry[i] * A + p.entry[j]] -= p.value[q];
    }
    for (std::size_t a = 0; a < A; ++a)
      for (std::size_t b = 0; b <= a; ++b)
        H[b * A + a] = H[a * A + b] = finite ? H[a * A + b] : std::numeric_limits<double>::quiet_NaN();
  }

  /**
   * \brief Sum over \f$k\f$ of the third derivatives of the value along each entry of `u` and twice along \f$r_k\f$.
   *
   * The directions move coefficients of the predictor of the term and of its positions only
   * (predictor_coefficients()): the mean of the effects and the predictor of the mean are linear in them, so
   * break_point_positions_log_density_third() and break_point_points_log_density_third() need no other derivative of
   * the model.
   * \param u Outer vector, the one of the last call of second_derivatives().
   * \param coefficients Positions of the coefficients among the global coordinates.
   * \param directions By rows, one for each of `coefficients`: its change along every direction.
   * \param T Output, length n_outer().
   */
  void third_derivatives(const optimizers::optimizer_point& u, const std::vector<int>& coefficients, const std::vector<double>& directions,
                         double* T) {
    const bool points = options_.route == break_point_route::weighted_points;
    const std::size_t A = static_cast<std::size_t>(n_outer()), m = coefficients.empty() ? 0 : directions.size() / coefficients.size();
    const vec moves = moves_along(u, coefficients, directions, m);
    vec d1(hyper_.size());
    for (std::size_t a = 0; a < d1.size(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a));
    run(u, [&](worker& w, int g) {
      if (points)
        subject_third_by_points(w, g, d1.data(), moves, static_cast<int>(m));
      else
        subject_third_derivatives(w, g, d1.data(), moves, static_cast<int>(m));
    });
    for (std::size_t a = 0; a < A; ++a) {
      T[a] = 0.0;
      for (std::size_t i = 0; i < subjects_.size(); ++i) T[a] -= subject_gradient_[i * A + a];
    }
  }

  /**
   * \brief Fourth derivatives of the value, twice along each of the directions \f$r_k\f$ of third_derivatives(), and the
   *        third derivatives with two of them.
   *
   * With \f$M\f$ the value, \f$a\f$ and \f$b\f$ entries of `u` and \f$t_k\f$ numbers. By weighted points they come from
   * break_point_points_log_density_fourth(), with the points held. By merged histories the changes of the prior law and of
   * the rows along the entries are directions of break_point_positions_log_density_fourth(), and to the pairs of entries
   * the function adds their second derivatives, as second_derivatives() does.
   * \param u Outer vector, the one of the last call of second_derivatives().
   * \param coefficients Positions of the coefficients among the global coordinates.
   * \param directions By rows, one for each of `coefficients`: its change along every direction.
   * \param star The numbers \f$t_k\f$, one for each direction.
   * \param third Output, \f$M[a, r_k, r_l]\f$, \f$k \ge l\f$, at \f$a\, m(m+1)/2 + k(k+1)/2 + l\f$, with \f$m\f$ directions.
   * \param pair Output, n_outer() by n_outer(): \f$\sum_k (M[a, b, r_k, r_k] - t_k\, M[a, b, r_k])\f$.
   */
  void fourth_derivatives(const optimizers::optimizer_point& u, const std::vector<int>& coefficients, const std::vector<double>& directions,
                          const std::vector<double>& star, double* third, double* pair) {
    const std::size_t A = static_cast<std::size_t>(n_outer()), m = star.size(), mm = m * (m + 1) / 2;
    const vec moves = moves_along(u, coefficients, directions, m);
    vec d1(hyper_.size()), d2(hyper_.size());
    for (std::size_t a = 0; a < d1.size(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a)), d2[a] = hyper_[a].map.inverse_d2(u(a));
    std::vector<vec> thirds(subjects_.size()), pairs(subjects_.size());
    run(u, [&](worker& w, int g) {
      vec &t = thirds[static_cast<std::size_t>(g)], &p = pairs[static_cast<std::size_t>(g)];
      if (options_.route == break_point_route::weighted_points)
        subject_fourth_by_points(w, g, d1.data(), d2.data(), moves, star, t, p);
      else
        subject_fourth_derivatives(w, g, d1.data(), d2.data(), moves, star, t, p);
    });
    std::fill(third, third + A * mm, 0.0);
    std::fill(pair, pair + A * A, 0.0);
    for (std::size_t g = 0; g < subjects_.size(); ++g) {
      const auto& entry = seconds_[g].entry;
      for (std::size_t i = 0, q = 0; i < entry.size(); ++i) {
        for (std::size_t k = 0; k < mm; ++k) third[entry[i] * mm + k] -= thirds[g][i * mm + k];
        for (std::size_t j = 0; j <= i; ++j, ++q) pair[entry[i] * A + entry[j]] -= pairs[g][q];
      }
    }
    for (std::size_t a = 0; a < A; ++a)
      for (std::size_t b = 0; b < a; ++b) pair[b * A + a] = pair[a * A + b];
  }

  /// \return What the entries of break_point_effect_moments are, in their order.
  std::vector<break_point_effect_place> effects() const {
    std::vector<break_point_effect_place> p;
    for (int l = 0; l < n_effects_; ++l) p.push_back({column_[static_cast<std::size_t>(l)], -1, -1});
    for (std::size_t t = 0; t < terms_.size(); ++t)
      for (std::size_t e = 0; e < terms_[t].group_effect.size(); ++e) p.push_back({terms_[t].group_effect[e], static_cast<int>(t), static_cast<int>(e)});
    return p;
  }
  /**
   * \brief Mean and covariance matrix of the effects of every subject given its response, by the route of the value.
   *
   * By the points they are weighted averages. By the merged histories, with \f$u \sim N(m, S)\f$ and \f$\ell\f$ the
   * log-density of the rows, before the probability of the order is taken away, the mean is
   * \f$m + S\,\partial\ell/\partial m\f$ and the mean of \f$(u - m)(u - m)^\top\f$ is \f$S + 2 S G S\f$, with
   * \f$G\f$ the symmetric matrix of the derivatives of \f$\ell\f$ in \f$S\f$. The effects of a subject without rows
   * have their own law, restricted to the order of the break-points.
   * \param u Outer vector; place_points() must have chosen the points at it or near it, as fit_break_points() does
   *   at the estimates.
   * \return One entry for each subject; quiet NaN where the log-density of the subject is not finite.
   */
  std::vector<break_point_effect_moments> effect_moments(const optimizers::optimizer_point& u) {
    if (!placed_) detail_break_point_subjects::refuse("place_points() comes before the moments of the effects");
    std::vector<break_point_effect_moments> out(subjects_.size());
    run(u, [&](worker& w, int g) { subject_moments(w, g, out[static_cast<std::size_t>(g)]); });
    return out;
  }

  /**
   * \brief Derivative of the mean of the effects of every subject given its response, less their constant part, in
   *        the outer vector, by the route of the value.
   *
   * With \f$u \sim N(m, S)\f$ and \f$\ell\f$ the log-density of the rows, by merged histories the mean less the
   * constant part is \f$b + S\,\partial\ell/\partial m\f$, with \f$b\f$ the mean of the law, and its derivative along
   * the entry \f$a\f$ is \f$b_a + S_a\,\partial\ell/\partial m + S\,\partial^2\ell/\partial m\,\partial a\f$, with
   * \f$b_a\f$ and \f$S_a\f$ the derivatives of the law; no inverse of \f$S\f$ enters, so it holds where a standard
   * deviation goes to zero. \f$\ell\f$ is taken before the probability of the order is taken away, as in
   * effect_moments(): that probability must not be added here. By weighted points it is
   * break_point_points_mean_derivatives().
   * By weighted points the derivative has the sampling error of the points, larger than that of the mean: some
   * hundredths of the largest derivative with 8192 points, for two positions that hardly vary.
   * \param u Outer vector; place_points() must have chosen the points at it or near it, as fit_break_points() does
   *   at the estimates.
   * \return One entry for each subject; quiet NaN where the log-density of the subject is not finite.
   */
  std::vector<break_point_effect_mean_derivatives> effect_mean_derivatives(const optimizers::optimizer_point& u) {
    const bool points = options_.route == break_point_route::weighted_points;
    if (!placed_) detail_break_point_subjects::refuse("place_points() comes before the derivatives of the effects");
    vec d1(hyper_.size()), d2(hyper_.size());
    for (std::size_t a = 0; a < d1.size(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a)), d2[a] = hyper_[a].map.inverse_d2(u(a));
    std::vector<break_point_effect_mean_derivatives> out(subjects_.size());
    run(u, [&](worker& w, int g) {
      break_point_effect_mean_derivatives& o = out[static_cast<std::size_t>(g)];
      if (points)
        subject_mean_by_points(w, g, d1.data(), o);
      else
        subject_mean_derivatives(w, g, d1.data(), d2.data(), o);
    });
    return out;
  }

 private:
  using vec = std::vector<double>;
  // The change of every global coordinate along each of m directions, one direction after another.
  vec moves_along(const optimizers::optimizer_point& u, const std::vector<int>& coefficients, const vec& directions, std::size_t m) const {
    if (second_at_.size() != static_cast<std::size_t>(n_outer()) || !std::equal(second_at_.begin(), second_at_.end(), u.data()))
      detail_break_point_subjects::refuse("second_derivatives() at the same point comes before the derivatives of higher order");
    const std::size_t G = static_cast<std::size_t>(view().n_global);
    vec moves(m * G, 0.0);
    for (std::size_t i = 0; i < coefficients.size(); ++i)
      for (std::size_t k = 0; k < m; ++k) moves[k * G + static_cast<std::size_t>(coefficients[i])] = directions[i * m + k];
    return moves;
  }
  using law_type = detail_break_point_subjects::subject_law;

  struct subject {
    int first = 0, n_rows = 0;      // units first .. first + n_rows of the sorted model
    std::vector<break_point_set> sets, order_sets;
    std::vector<law_type::piece> pieces;  // e holds the index of the term until a thread binds its own evaluator
    std::vector<int> term, at;            // for each piece: its penalty term; the coordinates of all of them
    int n_theta = 0;
    // Merged histories: the rows by increasing z, and the quadrature nodes of the positions.
    std::vector<int> by_z;
    vec z;
    std::vector<detail_break_point_subjects::position_nodes> nodes;  // one for each position; empty where they could not be placed
    bool narrow = false;          // whether their panels were narrow enough when they were placed
  };
  // What one thread owns.
  struct worker {
    std::vector<std::unique_ptr<penalty_evaluator>> evaluators;
    std::vector<law_type::piece> pieces;
    vec offset, shift, carry, d_offset, d_shift, d_theta, work;
    // Merged histories: the Gaussian law of the effects, packed by rows, the rows, and the derivatives in both.
    vec mean, covariance, y, variance, d_mean, d_covariance, d_y, d_variance, S, b, m1, m2;
    detail_break_point_subjects::panel_scratch panels;
  };

  // Second derivatives of the log-density of one subject in the outer entries that it reads, in increasing order.
  struct subject_second {
    std::vector<std::size_t> entry;
    vec value;  // packed by rows
    bool finite = true;
    // Of the log-density of the rows, then of the probability of the order: the value, the derivative along each
    // entry, and the second derivatives without those of the law and of the variances in the entries.
    struct part {
      double value = 0.0;
      vec first, second;
    };
    part parts[2];
  };

  detail_break_point_subjects::panel_rule panels_ = detail_break_point_subjects::fine_panels;

  const row_model* model_;
  std::vector<break_point_term> terms_;
  std::vector<penalty_term> penalties_;
  std::vector<penalty_hyperparameter> hyper_;
  break_point_subjects_options options_;
  // A design entry of a shared coefficient that is, over the units of one subject, `value` times the column of
  // `effect`: a part of the total effect of the subject, not of the offset. Effect -1: none.
  struct shared_part {
    int effect = -1, coefficient = 0;
    double value = 0.0;
  };
  std::vector<subject> subjects_;
  std::vector<shared_part> shared_;    // subjects x design entries
  std::vector<int> column_;            // for each effect of a subject, its column in the block, or -1
  std::vector<int> law_index_;         // for each column of the block, its place among the effects with a law
  std::vector<int> effect_predictor_;  // predictor of each of the first n_effects_ effects
  std::unique_ptr<bool[]> fixed_, carried_;
  bool any_carried_ = false, hold_ = false;
  vec placed_shift_;                   // subjects x effects: constant parts when the points were drawn
  std::vector<char> positive_;         // subjects x effects
  int n_effects_ = 0, dim_ = 0, n_law_ = 0, n_positions_ = 0;
  bool ordered_ = false;               // some set has two break-points or more
  bool placed_ = false;
  std::string no_histories_;
  std::vector<int> state_;             // merged histories: place of each effect after (level, slope)
  vec x_, z_;                          // designs of all the units, sorted
  std::vector<worker> workers_;
  vec points_, order_points_, log_g_, order_log_g_, mixtures_, order_mixtures_, subject_gradient_;
  std::vector<int> n_components_, order_components_;
  break_point_memory memory_;
  std::vector<break_point_subject_report> reports_;
  std::vector<subject_second> seconds_;  // of the last call of second_derivatives(), at second_at_
  vec second_at_;

  const row_model_view& view() const { return model_->view; }

  void check_model() const {
    using detail_break_point_subjects::refuse;
    const row_model_view& M = view();
    if constexpr (!Kokkos::SpaceAccessibility<Kokkos::HostSpace, row_model_view::mem>::accessible)
      refuse("the model lives on a device; this version runs on the host only");
    check_row_model_distrib<List>(*model_);
    if (detail_rows::model_distrib_is_vector<List>(*model_)) refuse("a vector response is not in this version");
    if (M.R > 4) refuse("more than 4 linear predictors");
    if (M.n_groupings != 1) refuse("the model must have one grouping, the subject");
    if (M.smooth_node >= 0 || M.has_response || M.has_contribution)
      refuse("a smooth of a value and a response through a node are not in this version");
    if (model_->rec.n_series > 0 || model_->latent.n_classes > 0 || !model_->chart_instances.empty())
      refuse("a recursion, a latent class and a coordinate chart are not in this version");
    if (terms_.empty()) refuse("no break-point");
    for (const auto& t : terms_) {
      const int i = static_cast<int>(&t - terms_.data());
      if (t.predictor < 0 || t.predictor >= M.R) refuse("a term enters a predictor that the model does not have", i);
      if (t.n_break_points < 1) refuse("a term without break-points", i);
      if (static_cast<int>(t.z.size()) != M.n) refuse("the explanatory variable of a term needs one value for each unit", i);
      const int b = break_point_effect_count(t.kind) + 1;
      if (static_cast<int>(t.group_effect.size()) != b * t.n_break_points) refuse("a term needs one group_effect for each effect", i);
      for (int e = 0; e < b * t.n_break_points; ++e) {
        if (t.group_effect[e] < -1 || t.group_effect[e] >= M.group_width) refuse("a group_effect outside the subject's block", i);
        if (t.group_effect[e] < 0 && e % b == b - 1)
          refuse("a position without an effect by subject: with points held fixed the likelihood would have kinks or jumps", i);
      }
      for (const auto& c : t.constants) {
        if (c.effect < 0 || c.effect >= b * t.n_break_points || c.coefficient < 0 || c.coefficient >= M.n_global)
          refuse("a constant part names an effect or a global coordinate that does not exist", i);
        if (!c.value.empty() && static_cast<int>(c.value.size()) != M.n_groups)
          refuse("a constant part needs one value for each subject", i);
      }
    }
  }

  // Effects of a subject: the columns of the block that the design reads, then those of the terms.
  void lay_out_effects() {
    using detail_break_point_subjects::refuse;
    const row_model_view& M = view();
    const int w = M.group_width;
    std::vector<int> predictor(static_cast<std::size_t>(w), -1);
    for (int i = 0; i < M.n; ++i)
      for (int e = 0; e < M.width; ++e) {
        const int s = M.design_slot(i, e) - M.n_global;
        if (s < 0) continue;
        int& p = predictor[static_cast<std::size_t>(s)];
        if (p >= 0 && p != M.entry_predictor(e)) refuse("an effect of the subject that enters two predictors is not in this version");
        p = M.entry_predictor(e);
      }
    std::vector<int> used(static_cast<std::size_t>(w), 0);
    for (int s = 0; s < w; ++s)
      if (predictor[static_cast<std::size_t>(s)] >= 0) {
        column_.push_back(s);
        effect_predictor_.push_back(predictor[static_cast<std::size_t>(s)]);
        ++used[static_cast<std::size_t>(s)];
      }
    n_effects_ = static_cast<int>(column_.size());
    for (const auto& t : terms_) {
      for (const int s : t.group_effect) {
        column_.push_back(s);
        if (s >= 0 && ++used[static_cast<std::size_t>(s)] > 1) refuse("a column of the subject's block has two roles", static_cast<int>(&t - terms_.data()));
      }
      n_positions_ += t.n_break_points;
      ordered_ = ordered_ || t.n_break_points > 1;
    }
    dim_ = static_cast<int>(column_.size());
    fixed_ = std::make_unique<bool[]>(static_cast<std::size_t>(dim_));
    carried_ = std::make_unique<bool[]>(static_cast<std::size_t>(dim_));
    law_index_.assign(static_cast<std::size_t>(w), -1);
    for (int i = 0; i < dim_; ++i) {
      const int s = column_[static_cast<std::size_t>(i)];
      fixed_[static_cast<std::size_t>(i)] = s < 0;
      if (s >= 0) law_index_[static_cast<std::size_t>(s)] = n_law_++;
    }
    for (int s = 0; s < w; ++s)
      if (used[static_cast<std::size_t>(s)] == 0) refuse("a column of the subject's block enters no predictor and no term");
  }

  void lay_out_subjects() {
    using detail_break_point_subjects::refuse;
    const row_model_view& M = view();
    subjects_.resize(static_cast<std::size_t>(M.n_groups));
    for (int b = 0; b < M.n_blocks; ++b) {
      subject& s = subjects_[static_cast<std::size_t>(M.block_groups(b, 0))];
      if (s.n_rows == 0) s.first = M.block_begin(b);
      if (s.first + s.n_rows != M.block_begin(b)) refuse("the units of a subject are not contiguous", -1, M.block_groups(b, 0));
      s.n_rows += M.block_end(b) - M.block_begin(b);
    }
    const std::size_t n = static_cast<std::size_t>(M.n);
    x_.assign(n * static_cast<std::size_t>(n_effects_), 0.0);
    std::vector<int> place(static_cast<std::size_t>(M.group_width), -1);
    for (int l = 0; l < n_effects_; ++l) place[static_cast<std::size_t>(column_[static_cast<std::size_t>(l)])] = l;
    for (int i = 0; i < M.n; ++i)
      for (int e = 0; e < M.width; ++e) {
        const int s = M.design_slot(i, e) - M.n_global;
        if (s >= 0) x_[static_cast<std::size_t>(i * n_effects_ + place[static_cast<std::size_t>(s)])] += M.design_value(i, e);
      }
    shared_.resize(static_cast<std::size_t>(M.n_groups) * static_cast<std::size_t>(M.width));
    for (int g = 0; g < M.n_groups; ++g)
      for (int e = 0; e < M.width; ++e)
        for (int l = 0; l < n_effects_ && shared_part_of(g, e).effect < 0; ++l)
          shared_[static_cast<std::size_t>(g * M.width + e)] = find_shared_part(subjects_[static_cast<std::size_t>(g)], e, l);
    for (const auto& t : terms_)
      for (std::size_t i = 0; i < n; ++i) z_.push_back(t.z[static_cast<std::size_t>(model_->order[i])]);
    for (auto& s : subjects_) {
      for (std::size_t k = 0; k < terms_.size(); ++k) {
        s.sets.push_back({terms_[k].kind, terms_[k].n_break_points, terms_[k].predictor, &z_[k * n] + s.first});
      }
    }
  }

  const shared_part& shared_part_of(int g, int e) const { return shared_[static_cast<std::size_t>(g * view().width + e)]; }
  // Points hold the total effects of a subject. A shared level left in the offset would move the units away from
  // points that are as close together as the subject's own data make them; in the total effect it moves the law only.
  shared_part find_shared_part(const subject& s, int e, int l) const {
    const row_model_view& M = view();
    if (M.entry_predictor(e) != effect_predictor_[static_cast<std::size_t>(l)]) return {};
    shared_part p;
    for (int i = s.first; i < s.first + s.n_rows; ++i) {
      const int q = M.design_slot(i, e);
      const double x = x_[static_cast<std::size_t>(i * n_effects_ + l)], v = q < 0 ? 0.0 : M.design_value(i, e);
      if (q >= M.n_global) return {};
      if (v == 0.0 && x == 0.0) continue;
      if (v == 0.0 || x == 0.0) return {};
      if (p.effect < 0) p = {l, q, v / x};
      if (q != p.coefficient || std::abs(v - p.value * x) > 1e-14 * std::abs(v)) return {};
    }
    return p;
  }

  void lay_out_laws() {
    using detail_break_point_subjects::refuse;
    const row_model_view& M = view();
    std::vector<int> covered(static_cast<std::size_t>(M.n_groups * M.group_width), 0);
    std::vector<int> read(hyper_.size(), 0);
    for (std::size_t t = 0; t < penalties_.size(); ++t) {
      const penalty_term& p = penalties_[t];
      const penalty_evaluator& e = *p.penalty;
      const int i = static_cast<int>(t);
      if (e.normalization() != penalty::penalty_normalization::proper) refuse("the law of the effects must be a proper density", -1, -1, i);
      if (e.kinks() != penalty::penalty_kink_geometry::none) refuse("a law with a kink is not in this version", -1, -1, i);
      if (e.beta_regularity() < 2 || e.theta_regularity() < 1) refuse("a law without two derivatives in the effects and one in its parameters", -1, -1, i);
      for (const int a : p.theta_source) {
        if (a >= static_cast<int>(hyper_.size())) refuse("a penalty reads a hyperparameter that does not exist", -1, -1, i);
        if (a >= 0) read[static_cast<std::size_t>(a)] = 1;
      }
      for (const auto& r : p.replicates) {
        int g = -1;
        std::vector<int> at;
        for (const int c : r) {
          const int k = c - M.n_global;
          if (k < 0) refuse("a penalty on a shared coefficient is not in this version", -1, -1, i);
          if (g >= 0 && k / M.group_width != g) refuse("a penalty that links two subjects is not in this version", -1, k / M.group_width, i);
          g = k / M.group_width;
          at.push_back(law_index_[static_cast<std::size_t>(k % M.group_width)]);
          if (++covered[static_cast<std::size_t>(k)] > 1) refuse("an effect of a subject with two laws", -1, g, i);
        }
        if (g < 0) continue;
        subject& s = subjects_[static_cast<std::size_t>(g)];
        s.pieces.push_back({nullptr, nullptr, s.n_theta});
        s.term.push_back(static_cast<int>(t));
        s.at.insert(s.at.end(), at.begin(), at.end());
        s.n_theta += e.theta_size();
      }
    }
    for (std::size_t k = 0; k < covered.size(); ++k)
      if (covered[k] == 0) refuse("an effect of a subject without a law", -1, static_cast<int>(k) / M.group_width);
    for (const int r : read)
      if (r == 0) refuse("a hyperparameter that no penalty reads");
  }

  // The rows of break_point_positions.hpp follow a level and a slope in z, with Gaussian effects and rows.
  std::string histories_refusal() {
    const row_model_view& M = view();
    const break_point_term& t = terms_[0];
    if (terms_.size() > 1) return "more than one term";
    if (t.n_break_points > 2) return "three or more break-points";
    if (M.has_weight) return "weights of the units";
    if (M.param_value[0] != t.predictor) return "a mean that is not the predictor of the term";
    std::vector<int> taken(2, 0);
    for (int l = 0; l < n_effects_; ++l) {
      if (effect_predictor_[static_cast<std::size_t>(l)] != t.predictor) return "an effect of the subject in another predictor";
      bool level = true, slope = true;
      for (int i = 0; i < M.n; ++i) {
        const double x = x_[static_cast<std::size_t>(i * n_effects_ + l)];
        level = level && x == 1.0;
        slope = slope && x == z_[static_cast<std::size_t>(i)];
      }
      if (!(level || slope) || taken[level ? 0 : 1]++ > 0) return "effects of the subject other than a level and a slope in the variable of the term";
      state_.push_back(level ? 0 : 1);
    }
    for (int e = n_effects_; e < dim_; ++e) state_.push_back(2 + e - n_effects_);
    for (const auto& p : penalties_) {
      const auto e = p.penalty->clone();
      vec theta = p.theta_value, b(static_cast<std::size_t>(e->dim())), d(static_cast<std::size_t>(e->tensor_size(3)), 0.0);
      for (std::size_t j = 0; j < theta.size(); ++j)
        if (p.theta_source[j] >= 0) theta[j] = hyper_[static_cast<std::size_t>(p.theta_source[j])].map.inverse(0.0);
      for (std::size_t j = 0; j < b.size(); ++j) b[j] = 1.0 + 0.1 * static_cast<double>(j);
      e->set_theta(theta.data());
      const int none[1] = {0};
      if (e->has_criterion_term() || e->beta_regularity() < 3 || !std::isfinite(e->value(b.data())) ||
          (e->derivative(3, 0, none, b.data(), d.data()) && std::any_of(d.begin(), d.end(), [](double q) { return q != 0.0; })))
        return "effects whose law is not Gaussian";
    }
    std::string why;
    with_rows(subjects_[0], [&]<class Rows>(const Rows& rows) {
      if constexpr (!Rows::gaussian) {
        why = "rows that are not of gaussian1_distrib";
      } else {
        const vec eta(static_cast<std::size_t>(M.R), 0.0);
        if ((rows.parameter(0, eta.data(), 1).support >> t.predictor) & 1u) why = "a standard deviation that reads the predictor of the term";
      }
    });
    return why;
  }
  void choose_route() {
    using detail_break_point_subjects::refuse;
    if (options_.n_points < 1 || options_.n_normals < 1) refuse("n_points and n_normals must be positive");
    if (options_.route == break_point_route::weighted_points) return;
    no_histories_ = histories_refusal();
    if (no_histories_.empty())
      options_.route = break_point_route::merged_histories;
    else if (options_.route == break_point_route::automatic)
      options_.route = break_point_route::weighted_points;
    else
      refuse("the merged histories do not take " + no_histories_ + ": ask for break_point_route::weighted_points");
  }

  break_point_design design(const subject& s, const worker& w, bool rows) const {
    break_point_design d;
    d.n_predictors = view().R;
    d.n_effects = n_effects_;
    d.n_rows = rows ? s.n_rows : 0;
    d.n_sets = static_cast<int>(s.sets.size());
    d.sets = s.sets.data();
    d.x = x_.data() + static_cast<std::ptrdiff_t>(s.first) * n_effects_;
    d.effect_predictor = effect_predictor_.data();
    d.offset = w.offset.data();
    d.shift = w.shift.data();
    d.fixed = fixed_.get();
    if (any_carried_) {
      d.carried = carried_.get();
      d.carry = w.carry.data();
      d.gap = gap_of(s);
    }
    return d;
  }

  // A fiftieth of the narrowest range of the explanatory variables of a subject.
  double gap_of(const subject& s) const {
    double gap = distrib::distrib_infinity;
    if (s.n_rows == 0) return 1.0;
    for (const auto& t : s.sets) {
      const auto [lo, hi] = std::minmax_element(t.z, t.z + s.n_rows);
      if (*hi > *lo) gap = std::min(gap, 0.02 * (*hi - *lo));
    }
    return std::isfinite(gap) ? gap : 1.0;
  }

  // The constant part of an effect moves the points where the derivative through the rows varies less over them than
  // the one through the law, as when the effect hardly varies among the subjects.
  void choose_carried(const optimizers::optimizer_point& u) {
    const std::size_t D = static_cast<std::size_t>(dim_), N = static_cast<std::size_t>(options_.n_points);
    any_carried_ = false;
    std::fill(carried_.get(), carried_.get() + D, false);
    vec by_law(subjects_.size() * D, 0.0), by_rows(subjects_.size() * D, 0.0);
    run(u, [&](worker& w, int g) {
      const subject& s = subjects_[static_cast<std::size_t>(g)];
      const std::size_t at = static_cast<std::size_t>(g);
      const law_type law = law_of(s, w);
      std::copy(w.shift.begin(), w.shift.end(), placed_shift_.begin() + static_cast<std::ptrdiff_t>(at * D));
      if (s.n_rows == 0) return;
      with_rows(s, [&](const auto& rows) {
        break_point_derivative_spread(design(s, w, true), rows, law, typename law_type::state_type{}, options_.n_points, &points_[at * N * D],
                                      &log_g_[at * N], &by_law[at * D], &by_rows[at * D], w.work.data());
      });
    });
    std::vector<char> smooth(D, 1);
    std::size_t at = static_cast<std::size_t>(n_effects_);
    for (const auto& t : terms_)
      for (int k = 0, b = break_point_effect_count(t.kind) + 1; k < t.n_break_points; ++k, at += static_cast<std::size_t>(b))
        if (t.kind != break_point_kind::slope) smooth[at + static_cast<std::size_t>(b) - 1] = 0;  // the position of a jump
    for (std::size_t i = 0; i < D; ++i) {
      double a = 0.0, b = 0.0;
      for (std::size_t g = 0; g < subjects_.size(); ++g) a += by_law[g * D + i], b += by_rows[g * D + i];
      carried_[i] = !fixed_[i] && smooth[i] && b < a;
      any_carried_ = any_carried_ || carried_[i];
    }
  }

  law_type law_of(const subject& s, worker& w) const {
    w.pieces = s.pieces;
    for (std::size_t k = 0, at = 0; k < s.pieces.size(); ++k) {
      w.pieces[k].e = w.evaluators[static_cast<std::size_t>(s.term[k])].get();
      w.pieces[k].at = s.at.data() + at;
      at += static_cast<std::size_t>(w.pieces[k].e->dim());
    }
    return {w.pieces.data(), static_cast<int>(w.pieces.size()), n_law_, s.n_theta};
  }

  void reserve() {
    int max_rows = 0, max_theta = 0;
    for (const auto& s : subjects_) {
      max_rows = std::max(max_rows, s.n_rows);
      max_theta = std::max(max_theta, s.n_theta);
    }
    const std::size_t R = static_cast<std::size_t>(view().R), D = static_cast<std::size_t>(dim_);
    const std::size_t G = subjects_.size(), N = static_cast<std::size_t>(options_.n_points);
    worker w0;
    const break_point_design d = subjects_.empty() ? break_point_design{} : design(subjects_[0], w0, false);
    law_type law;
    law.n = n_law_;
    law.n_theta = max_theta;
    const std::size_t work = std::max(break_point_points_work_size(d, law, options_.n_points),
                                      break_point_place_work_size(d, law, options_.fit) + 8 * D + D * (D + 1) + D * D);
    const std::size_t mixture = static_cast<std::size_t>(weighted_points_mixture_capacity(options_.fit)) *
                                static_cast<std::size_t>(weighted_points_component_size(n_positions_));
    const std::size_t rows = static_cast<std::size_t>(max_rows);
    memory_.n_threads = detail_break_point_subjects::host_exec().concurrency();
    memory_.per_thread = 8 * (2 * rows * R + 2 * D + static_cast<std::size_t>(max_theta) + work);
    const bool points = options_.route == break_point_route::weighted_points;
    memory_.points = 8 * G * ((points ? (ordered_ ? 2 : 1) * (N * (D + 1) + mixture) : 0) + static_cast<std::size_t>(n_outer()));
    check_memory();
    if (points) {
      points_.resize(G * N * D);
      log_g_.resize(G * N);
      mixtures_.resize(G * mixture);
      n_components_.resize(G, 0);
    }
    if (points && ordered_) {
      order_points_.resize(G * N * D);
      order_log_g_.resize(G * N);
      order_mixtures_.resize(G * mixture);
      order_components_.resize(G, 0);
    }
    placed_shift_.resize(G * D);
    subject_gradient_.resize(G * static_cast<std::size_t>(n_outer()));
    reports_.resize(G);
    workers_.resize(static_cast<std::size_t>(memory_.n_threads));
    for (auto& w : workers_) {
      w.evaluators.clear();
      for (const auto& p : penalties_) w.evaluators.push_back(p.penalty->clone());
      w.offset.resize(rows * R);
      w.d_offset.resize(rows * R);
      w.shift.resize(D);
      w.carry.resize(D);
      w.d_shift.resize(D);
      w.d_theta.resize(static_cast<std::size_t>(max_theta));
      w.work.resize(work);
    }
  }

  void check_memory() const {
    if (memory_.total() > options_.memory_limit)
      detail_break_point_subjects::refuse("the points of " + std::to_string(subjects_.size()) + " subjects take " +
                                          std::to_string(memory_.points) + " bytes and each of " + std::to_string(memory_.n_threads) +
                                          " threads " + std::to_string(memory_.per_thread) + ", above memory_limit (" +
                                          std::to_string(options_.memory_limit) + "): use fewer points or normals, or a larger limit");
  }

  // Offsets and constant parts of subject g at the outer vector u.
  void set_subject(worker& w, int g, const double* c) const {
    const row_model_view& M = view();
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    for (int j = 0; j < s.n_rows; ++j) {
      const int i = s.first + j;
      double* o = w.offset.data() + static_cast<std::ptrdiff_t>(j) * M.R;
      for (int r = 0; r < M.R; ++r) o[r] = M.has_offset ? M.offset(i, r) : 0.0;
      for (int e = 0; e < M.width; ++e) {
        const int q = M.design_slot(i, e);
        if (q >= 0 && q < M.n_global && shared_part_of(g, e).effect < 0) o[M.entry_predictor(e)] += M.design_value(i, e) * c[q];
      }
    }
    std::fill(w.shift.begin(), w.shift.end(), 0.0);
    for (int e = 0; e < M.width; ++e) {
      const shared_part& p = shared_part_of(g, e);
      if (p.effect >= 0) w.shift[static_cast<std::size_t>(p.effect)] += p.value * c[p.coefficient];
    }
    int at = n_effects_;
    for (const auto& t : terms_) {
      for (const auto& k : t.constants)
        w.shift[static_cast<std::size_t>(at + k.effect)] += (k.value.empty() ? 1.0 : k.value[static_cast<std::size_t>(g)]) * c[k.coefficient];
      at += static_cast<int>(t.group_effect.size());
    }
    for (std::size_t i = 0; i < w.carry.size(); ++i)
      w.carry[i] = hold_ || !any_carried_ ? 0.0 : w.shift[i] - placed_shift_[static_cast<std::size_t>(g) * w.carry.size() + i];
  }

  // Runs body(worker, subject) for every subject, the threads taking one subject at a time.
  template <class F>
  void run(const optimizers::optimizer_point& u, const F& body) {
    using host_exec = detail_break_point_subjects::host_exec;
    set_laws(u);
    const double* c = u.data() + n_hyperparameters();
    const Kokkos::Experimental::UniqueToken<host_exec> token;
    Kokkos::parallel_for(
        "laplace::engine::break_point_subjects",
        Kokkos::RangePolicy<host_exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_subjects()).set_chunk_size(1), [&](const int g) {
          const int id = token.acquire();
          worker& w = workers_[static_cast<std::size_t>(id)];
          set_subject(w, g, c);
          body(w, g);
          token.release(id);
        });
    host_exec().fence();
  }

  // Sets the hyperparameters of the outer vector u in the evaluators of every thread.
  void set_laws(const optimizers::optimizer_point& u) {
    vec theta;
    for (auto& w : workers_)
      for (std::size_t t = 0; t < penalties_.size(); ++t) {
        theta = penalties_[t].theta_value;
        for (std::size_t j = 0; j < theta.size(); ++j) {
          const int a = penalties_[t].theta_source[j];
          if (a >= 0) theta[j] = hyper_[static_cast<std::size_t>(a)].map.inverse(u(static_cast<std::size_t>(a)));
        }
        w.evaluators[t]->set_theta(theta.data());
      }
  }

  // Calls f(rows) with the rows of subject s, for the distrib and the number of predictors of the model.
  template <class F>
  void with_rows(const subject& s, const F& f) const {
    [&]<class... Ds>(distrib_list<Ds...>) {
      int k = 0;
      ((k++ == model_->distrib ? (with_rows_of<Ds>(s, f), true) : false) || ...);
    }(List{});
  }
  template <class D, class F>
  void with_rows_of(const subject& s, const F& f) const {
    using detail_break_point_subjects::subject_rows;
    if constexpr (distrib::multivariate_distrib<D>) {
      (void)s, (void)f;  // refused by check_model()
    } else {
      const D instance = detail_rows::model_instance<D>(*model_);
      switch (view().R) {
        case 1: f(subject_rows<D, 1>{view(), instance, s.first}); break;
        case 2: f(subject_rows<D, 2>{view(), instance, s.first}); break;
        case 3: f(subject_rows<D, 3>{view(), instance, s.first}); break;
        default: f(subject_rows<D, 4>{view(), instance, s.first}); break;
      }
    }
  }

  static constexpr double start_widening = 1.3;  // of the scales of the first round
  // Centre and scales of the law of subject g, for the first round of the fit: the medians of the penalties, or 0,
  // and the curvature there. An effect without a
  // constant part whose law gives no mass below 0 is drawn on the logarithmic scale.
  void start_of_law(const break_point_design& s, const law_type& law, bool* positive, double* centre, double* sd, double* work) const {
    const int n = n_law_, D = dim_;
    const typename law_type::state_type st{};
    double* b = work;
    double* g = b + n;
    double* H = g + n;
    double* L = H + n * (n + 1) / 2;
    double* t = L + n * (n + 1) / 2;
    double* w = t + n;
    std::fill(b, b + n, 0.0);
    for (int k = 0; k < law.n_pieces; ++k)
      if (law.pieces[k].e->start_value(t))
        for (int i = 0; i < law.pieces[k].e->dim(); ++i) b[law.pieces[k].at[i]] = t[i];
    for (int i = 0; i < D; ++i) {
      positive[i] = false;
      centre[i] = s.shift[i];
      sd[i] = 1.0;
    }
    const int none[1] = {0};
    if (!law.template value_dbeta_dk<1, 0>(st, b, none, g, w)) std::fill(g, g + n, 0.0);
    if (!law.template value_dbeta_dk<2, 0>(st, b, none, H, w)) std::fill(H, H + n * (n + 1) / 2, 0.0);
    if (law.template criterion_term_dbeta_dk<1, 0>(st, b, none, t, w))
      for (int i = 0; i < n; ++i) g[i] += t[i];
    if (law.template criterion_term_dbeta_dk<2, 0>(st, b, none, t, w))
      for (int i = 0; i < n; ++i) H[i * (i + 1) / 2 + i] += t[i];
    std::vector<double> scale(static_cast<std::size_t>(n), 1.0);
    for (int e = 0, i = 0; e < D; ++e) {
      if (fixed_[static_cast<std::size_t>(e)]) continue;
      const double keep = b[i];
      if (keep > 0.0 && s.shift[e] == 0.0) {
        b[i] = -1e-3 * keep;
        positive[e] = !std::isfinite(detail::break_point_minus_log_law(law, st, b, w));
        b[i] = keep;
      }
      if (positive[e]) scale[static_cast<std::size_t>(i)] = keep;
      centre[e] = positive[e] ? std::log(keep) : s.shift[e] + keep;
      ++i;
    }
    for (int i = 0, q = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j, ++q) {
        L[q] = H[q] * scale[static_cast<std::size_t>(i)] * scale[static_cast<std::size_t>(j)];
        if (i == j && scale[static_cast<std::size_t>(i)] != 1.0) L[q] += g[i] * scale[static_cast<std::size_t>(i)];
        H[q] = L[q];
      }
    const bool ok = detail_weighted_points::cholesky(L, n);
    for (int e = 0, i = 0; e < D; ++e) {
      if (fixed_[static_cast<std::size_t>(e)]) continue;
      double v = 1.0 / std::max(std::abs(H[i * (i + 1) / 2 + i]), 1e-12);
      if (ok) {  // the diagonal of the inverse: the squared length of L^-1 e_i
        v = 0.0;
        for (int a = i; a < n; ++a) {
          t[a] = a == i ? 1.0 : 0.0;
          for (int k = i; k < a; ++k) t[a] -= L[a * (a + 1) / 2 + k] * t[k];
          t[a] /= L[a * (a + 1) / 2 + a];
          v += t[a] * t[a];
        }
      }
      sd[e] = start_widening * std::sqrt(v);
      ++i;
    }
  }

  void place_subject(worker& w, int g, bool warm, std::uint64_t seed) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const law_type law = law_of(s, w);
    const typename law_type::state_type st{};
    const std::size_t G = subjects_.size(), D = static_cast<std::size_t>(dim_), N = static_cast<std::size_t>(options_.n_points);
    const std::size_t mixture = mixtures_.size() / G, at = static_cast<std::size_t>(g);
    const auto positive = std::make_unique<bool[]>(D);
    double* centre = w.work.data();
    double* sd = centre + D;
    double* work = sd + D;
    weighted_points_options o = options_.fit;
    if (warm) o.full_rounds = 1;
    // A seed of its own for each subject, so that their errors are independent.
    const std::uint64_t own = distrib::counter_uniform_source{seed, at}.urand64();
    const auto place = [&](const break_point_design& d, const auto& rows, int& n_components, double* mix, double* u, double* log_g,
                           std::uint64_t sd_seed) {
      start_of_law(d, law, positive.get(), centre, sd, work);
      n_components = break_point_place_points(d, rows, law, st, positive.get(), centre, sd, o, sd_seed, warm ? n_components : 0, mix,
                                              options_.n_points, u, log_g, work)
                         .n_components;
    };
    with_rows(s, [&](const auto& rows) {
      place(design(s, w, true), rows, n_components_[at], &mixtures_[at * mixture], &points_[at * N * D], &log_g_[at * N], own);
      if (ordered_)
        place(design(s, w, false), rows, order_components_[at], &order_mixtures_[at * mixture], &order_points_[at * N * D],
              &order_log_g_[at * N], own + 5000);
    });
  }

  // Adds to out sign times the derivatives of one part of the value of subject g, from those in its offsets, in the
  // constant part of its effects and in the parameters of its laws.
  void add_derivatives(const worker& w, int g, const double* map_d1, double sign, int n_rows, double* out) const {
    const row_model_view& M = view();
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    double* c_out = out + n_hyperparameters();
    for (int j = 0; j < n_rows; ++j)
      for (int e = 0; e < M.width; ++e) {
        const int q = M.design_slot(s.first + j, e);
        if (q >= 0 && q < M.n_global && shared_part_of(g, e).effect < 0)
          c_out[q] += sign * M.design_value(s.first + j, e) * w.d_offset[static_cast<std::size_t>(j * M.R + M.entry_predictor(e))];
      }
    for (int e = 0; e < M.width; ++e) {
      const shared_part& p = shared_part_of(g, e);
      if (p.effect >= 0) c_out[p.coefficient] += sign * p.value * w.d_shift[static_cast<std::size_t>(p.effect)];
    }
    int first = n_effects_;
    for (const auto& t : terms_) {
      for (const auto& k : t.constants)
        c_out[k.coefficient] += sign * (k.value.empty() ? 1.0 : k.value[static_cast<std::size_t>(g)]) * w.d_shift[static_cast<std::size_t>(first + k.effect)];
      first += static_cast<int>(t.group_effect.size());
    }
    for (std::size_t k = 0; k < s.pieces.size(); ++k) {
      const auto& source = penalties_[static_cast<std::size_t>(s.term[k])].theta_source;
      for (std::size_t j = 0; j < source.size(); ++j)
        if (source[j] >= 0) out[source[j]] += sign * map_d1[source[j]] * w.d_theta[static_cast<std::size_t>(s.pieces[k].theta) + j];
    }
  }

  // Mean and covariance of (level, slope, effects of the break-points) of one subject, from the second derivatives
  // of its quadratic penalties; zero for what has no law. Returns false when they are not positive definite.
  bool gaussian_law(worker& w, const law_type& law) const {
    const std::size_t n = static_cast<std::size_t>(n_law_), p0 = static_cast<std::size_t>(2 + dim_ - n_effects_);
    const typename law_type::state_type st{};
    const int none[1] = {0};
    w.mean.assign(p0, 0.0);
    w.covariance.assign(p0 * (p0 + 1) / 2, 0.0);
    w.b.assign(n, 0.0);
    w.m1.assign(n, 0.0);
    w.m2.assign(n * (n + 1) / 2, 0.0);
    (void)law.template value_dbeta_dk<1, 0>(st, w.b.data(), none, w.m1.data(), w.work.data());
    (void)law.template value_dbeta_dk<2, 0>(st, w.b.data(), none, w.m2.data(), w.work.data());
    if (!detail_weighted_points::cholesky(w.m2.data(), n_law_)) return false;
    const auto L = [&](std::size_t i, std::size_t j) { return w.m2[i * (i + 1) / 2 + j]; };
    w.S.assign(n * n, 0.0);
    for (std::size_t c = 0; c < n; ++c) {
      double* x = &w.S[c * n];
      x[c] = 1.0;
      for (std::size_t i = c; i < n; ++i) {
        for (std::size_t j = c; j < i; ++j) x[i] -= L(i, j) * x[j];
        x[i] /= L(i, i);
      }
      for (std::size_t i = n; i-- > 0;) {
        for (std::size_t j = i + 1; j < n; ++j) x[i] -= L(j, i) * x[j];
        x[i] /= L(i, i);
      }
    }
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) w.b[i] -= w.S[i * n + j] * w.m1[j];
    for (std::size_t e = 0, i = 0; e < static_cast<std::size_t>(dim_); ++e) {
      w.mean[static_cast<std::size_t>(state_[e])] = w.shift[e] + (fixed_[e] ? 0.0 : w.b[i]);
      if (fixed_[e]) continue;
      for (std::size_t f = 0, j = 0; f <= e; ++f)
        if (!fixed_[f]) w.covariance[packed(e, f)] = w.S[i * n + j++];
      ++i;
    }
    return true;
  }
  // Place in a packed covariance of the histories of the entry of effects e and f.
  std::size_t packed(std::size_t e, std::size_t f) const {
    const std::size_t a = static_cast<std::size_t>(std::max(state_[e], state_[f])), b = static_cast<std::size_t>(std::min(state_[e], state_[f]));
    return a * (a + 1) / 2 + b;
  }

  // The rows of a subject less what is not an effect, by increasing z, and their variances.
  template <class Rows>
  void histories_rows(const subject& s, const Rows& rows, worker& w) const {
    const std::size_t R = static_cast<std::size_t>(view().R), n = static_cast<std::size_t>(s.n_rows);
    w.y.resize(n);
    w.variance.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
      const int j = s.by_z[k];
      const double* eta = w.offset.data() + static_cast<std::size_t>(j) * R;
      const double sd = rows.parameter(j, eta, 1).v;
      w.y[k] = view().unit_record(s.first + j, 0) - eta[terms_[0].predictor];
      w.variance[k] = sd * sd;
    }
  }
  double position_sd(const worker& w, int k, double& mean) const {
    const std::size_t i = static_cast<std::size_t>(2 + (k + 1) * (break_point_effect_count(terms_[0].kind) + 1) - 1);
    mean = w.mean[i];
    return std::sqrt(w.covariance[i * (i + 1) / 2 + i]);
  }

  // The quadrature nodes of every subject at u, a set for each position over its mean plus or minus 10 standard
  // deviations, and the scratch they need.
  void place_nodes(const optimizers::optimizer_point& u) {
    const int K = terms_[0].n_break_points;
    set_laws(u);
    worker& w = workers_[0];
    std::size_t nodes = 0, work = 0, panels = 0;
    for (int g = 0; g < n_subjects(); ++g) {
      subject& s = subjects_[static_cast<std::size_t>(g)];
      s.nodes.clear();
      s.narrow = false;
      if (s.by_z.empty()) {
        const double* z = s.sets[0].z;
        for (int j = 0; j < s.n_rows; ++j) s.by_z.push_back(j);
        std::stable_sort(s.by_z.begin(), s.by_z.end(), [&](int a, int b) { return z[a] < z[b]; });
        for (const int j : s.by_z) s.z.push_back(z[j]);
      }
      set_subject(w, g, u.data() + n_hyperparameters());
      if (!gaussian_law(w, law_of(s, w))) continue;
      with_rows(s, [&](const auto& rows) { histories_rows(s, rows, w); });
      s.nodes.resize(static_cast<std::size_t>(K));
      bool usable = true;
      for (int k = 0; k < K; ++k) {
        auto& c = s.nodes[static_cast<std::size_t>(k)];
        double mean = 0.0;
        const double sd = position_sd(w, k, mean);
        c.lo = mean - 10.0 * sd;
        c.hi = mean + 10.0 * sd;
        usable = usable && c.lo < c.hi && std::isfinite(c.hi - c.lo);
      }
      if (!usable) {
        s.nodes.clear();
        continue;
      }
      break_point_nodes none[2];
      s.narrow = detail_break_point_subjects::divide_panels(positions_subject(s, w, none), s.nodes, ordered_, panels_.points,
                                                            panels_.limit, w.panels);
      std::size_t pairs = 1;
      for (const auto& c : s.nodes) {
        nodes += c.x.size();
        pairs *= c.x.size() / panels_.points;
      }
      panels = std::max(panels, pairs);
      work = std::max(work, break_point_positions_work_size(s.n_rows));
    }
    memory_.points = nodes * (2 * sizeof(double) + sizeof(int)) + 8 * subject_gradient_.size();
    memory_.per_thread = 8 * work + (sizeof(double) + 2) * panels;
    check_memory();
  }

  // Subject s with the law and the rows in w, and its nodes.
  break_point_subject positions_subject(const subject& s, const worker& w, break_point_nodes* nodes) const {
    break_point_subject b;
    b.kind = terms_[0].kind;
    b.n_break_points = terms_[0].n_break_points;
    b.n_rows = s.n_rows;
    b.z = s.z.data();
    b.y = w.y.data();
    b.variance = w.variance.data();
    b.mean = w.mean.data();
    b.covariance = w.covariance.data();
    for (std::size_t k = 0; k < s.nodes.size(); ++k)
      nodes[k] = {static_cast<int>(s.nodes[k].x.size()), s.nodes[k].x.data(), s.nodes[k].log_weight.data(), s.nodes[k].interval.data()};
    return b;
  }

  // The pairs of panels that the sums take, with the nodes held since they were placed: whether they still serve.
  bool held_panels(const break_point_subject& b, break_point_nodes* nodes, worker& w) const {
    using namespace detail_break_point_subjects;
    return choose_panels(b, nodes, ordered_, panels_.points, panels_.held_factor * panels_.limit, 30.0, laplace::engine::detail::break_point_negligible,
                         w.panels, nullptr);
  }

  // From the derivatives in the responses and the variances of the rows to those in their linear predictors.
  template <class Rows>
  void offset_derivatives(const subject& s, const Rows& rows, worker& w) const {
    const std::size_t R = static_cast<std::size_t>(view().R), mean_at = static_cast<std::size_t>(terms_[0].predictor);
    std::fill(w.d_offset.begin(), w.d_offset.end(), 0.0);
    for (std::size_t k = 0; k < s.by_z.size(); ++k) {
      const int j = s.by_z[k];
      const auto sd = rows.parameter(j, w.offset.data() + static_cast<std::size_t>(j) * R, 1);
      double* o = w.d_offset.data() + static_cast<std::size_t>(j) * R;
      for (std::size_t a = 0; a < R; ++a) o[a] = 2.0 * sd.v * sd.d1[a] * w.d_variance[k] - (a == mean_at ? w.d_y[k] : 0.0);
    }
  }

  template <class Add>
  void evaluate_histories(worker& w, int g, const law_type& law, bool gradient, const Add& add) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    break_point_subject_report& report = reports_[static_cast<std::size_t>(g)];
    report.log_density = -distrib::distrib_infinity;
    report.effective_share = 0.0;
    if (s.nodes.empty() || !gaussian_law(w, law)) return;
    const std::size_t n = static_cast<std::size_t>(s.n_rows);
    w.d_y.resize(n);
    w.d_variance.resize(n);
    w.d_mean.resize(w.mean.size());
    w.d_covariance.resize(w.covariance.size());
    with_rows(s, [&]<class Rows>(const Rows& rows) {
      if constexpr (Rows::gaussian) {
        histories_rows(s, rows, w);
        break_point_nodes nodes[4];
        const break_point_subject b = positions_subject(s, w, nodes);
        const bool narrow = held_panels(b, nodes, w);
        const break_point_gradient d{w.d_mean.data(), w.d_covariance.data(), w.d_y.data(), w.d_variance.data()};
        const auto law_derivatives = [&](double sign, int n_rows) {
          histories_law_gradient(w, law, s.n_theta);
          add(sign, n_rows);
        };
        report.log_density =
            gradient ? break_point_positions_log_density_gradient(b, nodes, panels_.points, w.panels.work.data(), d)
                     : break_point_positions_log_density(b, nodes, panels_.points, w.panels.work.data());
        // The nodes are good for the laws they were chosen for: not where the density has become much narrower, nor
        // outside their range.
        report.effective_share = s.narrow && narrow ? 1.0 : 0.0;
        for (int k = 0; k < b.n_break_points; ++k) {
          const auto& c = s.nodes[static_cast<std::size_t>(k)];
          double mean = 0.0;
          const double sd = position_sd(w, k, mean);
          if (mean - 7.0 * sd < c.lo || mean + 7.0 * sd > c.hi) report.effective_share = 0.0;
        }
        if (gradient) {
          offset_derivatives(s, rows, w);
          law_derivatives(1.0, s.n_rows);
        }
        if (!ordered_) return;
        report.log_density -=
            gradient ? break_point_positions_log_order_probability_gradient(b, nodes + 2, panels_.points, d)
                     : break_point_positions_log_order_probability(b, nodes + 2, panels_.points);
        if (gradient) law_derivatives(-1.0, 0);
      }
    });
  }

  // S m and S G S, with m the derivative in the mean of the effects that have a law and G the symmetric matrix of the
  // derivatives in their covariance matrix S; the packed derivative off the diagonal is that of both symmetric entries.
  void law_products(const worker& w, vec& Sm, vec& A) const {
    const std::size_t n = static_cast<std::size_t>(n_law_), D = static_cast<std::size_t>(dim_);
    vec m(n, 0.0), C(n * n, 0.0);
    for (std::size_t e = 0, i = 0; e < D; ++e) {
      if (fixed_[e]) continue;
      m[i] = w.d_mean[static_cast<std::size_t>(state_[e])];
      for (std::size_t f = 0, j = 0; f <= e; ++f) {
        if (fixed_[f]) continue;
        const double q = w.d_covariance[packed(e, f)];
        C[i * n + j] = C[j * n + i] = i == j ? q : 0.5 * q;
        ++j;
      }
      ++i;
    }
    vec SC(n * n, 0.0);
    Sm.assign(n, 0.0);
    A.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        Sm[i] += w.S[i * n + j] * m[j];
        for (std::size_t k = 0; k < n; ++k) SC[i * n + j] += w.S[i * n + k] * C[k * n + j];
      }
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t k = 0; k < n; ++k) A[i * n + j] += SC[i * n + k] * w.S[k * n + j];
  }

  // From the derivatives in the mean and the covariance to those in the constant part and in the parameters of the
  // laws: with H the second derivatives of the penalty and S = H^-1, dS = -S dH S and d(mean) = -S d(gradient).
  void histories_law_gradient(worker& w, const law_type& law, int n_theta) const {
    const std::size_t n = static_cast<std::size_t>(n_law_);
    const typename law_type::state_type st{};
    vec Sm, A;
    law_products(w, Sm, A);
    for (std::size_t e = 0; e < static_cast<std::size_t>(dim_); ++e) w.d_shift[e] = w.d_mean[static_cast<std::size_t>(state_[e])];
    for (int t = 0; t < n_theta; ++t) {
      const int idx[1] = {t};
      double v = 0.0;
      if (law.template value_dbeta_dk<1, 1>(st, w.b.data(), idx, w.m1.data(), w.work.data()))
        for (std::size_t i = 0; i < n; ++i) v -= Sm[i] * w.m1[i];
      if (law.template value_dbeta_dk<2, 1>(st, w.b.data(), idx, w.m2.data(), w.work.data()))
        for (std::size_t i = 0, q = 0; i < n; ++i)
          for (std::size_t j = 0; j <= i; ++j, ++q) v -= (i == j ? 1.0 : 2.0) * A[i * n + j] * w.m2[q];
      w.d_theta[static_cast<std::size_t>(t)] = v;
    }
  }

  // How the Gaussian law of the effects moves with the free hyperparameters. With g and H the first and second
  // derivatives of the penalty in the effects, at the mean m of the law, and S = H^-1, along the hyperparameter a:
  // dm = -S g_a and dS = -S H_a S.
  struct law_changes {
    vec g, H, dm, dS;  // for each hyperparameter: n, n x n, n, n x n
    vec g2, H2;        // for each pair a >= b: g_ab and H_ab, n and n x n
  };
  law_changes changes_of_law(const subject& s, worker& w, const law_type& law, const double* map_d1, const double* map_d2) const {
    const std::size_t n = static_cast<std::size_t>(n_law_), A = hyper_.size(), nn = n * n;
    const typename law_type::state_type st{};
    law_changes c;
    c.g.assign(A * n, 0.0), c.dm.assign(A * n, 0.0), c.H.assign(A * nn, 0.0), c.dS.assign(A * nn, 0.0);
    c.g2.assign(A * (A + 1) / 2 * n, 0.0), c.H2.assign(A * (A + 1) / 2 * nn, 0.0);
    const auto add = [&](double t, double* g, double* H) {  // t times the derivatives in w.m1 and w.m2
      for (std::size_t i = 0, q = 0; i < n; ++i) {
        g[i] += t * w.m1[i];
        for (std::size_t j = 0; j <= i; ++j, ++q) {
          H[i * n + j] += t * w.m2[q];
          if (j < i) H[j * n + i] += t * w.m2[q];
        }
      }
    };
    for (std::size_t k = 0; k < s.pieces.size(); ++k) {
      const auto& source = penalties_[static_cast<std::size_t>(s.term[k])].theta_source;
      for (std::size_t i = 0; i < source.size(); ++i) {
        if (source[i] < 0) continue;
        const std::size_t a = static_cast<std::size_t>(source[i]);
        int idx[2] = {s.pieces[k].theta + static_cast<int>(i), 0};
        if (!law.template value_dbeta_dk<1, 1>(st, w.b.data(), idx, w.m1.data(), w.work.data())) std::fill(w.m1.begin(), w.m1.end(), 0.0);
        if (!law.template value_dbeta_dk<2, 1>(st, w.b.data(), idx, w.m2.data(), w.work.data())) std::fill(w.m2.begin(), w.m2.end(), 0.0);
        add(map_d1[a], &c.g[a * n], &c.H[a * nn]);
        const std::size_t aa = a * (a + 1) / 2 + a;
        add(map_d2[a], &c.g2[aa * n], &c.H2[aa * nn]);
        for (std::size_t j = 0; j <= i; ++j) {
          if (source[j] < 0) continue;
          const std::size_t b = static_cast<std::size_t>(source[j]), top = std::max(a, b), low = std::min(a, b);
          idx[0] = s.pieces[k].theta + static_cast<int>(j);
          idx[1] = s.pieces[k].theta + static_cast<int>(i);
          if (!law.template value_dbeta_dk<1, 2>(st, w.b.data(), idx, w.m1.data(), w.work.data())) std::fill(w.m1.begin(), w.m1.end(), 0.0);
          if (!law.template value_dbeta_dk<2, 2>(st, w.b.data(), idx, w.m2.data(), w.work.data())) std::fill(w.m2.begin(), w.m2.end(), 0.0);
          // Two parameters of the law that are the same hyperparameter enter its second derivative twice.
          const double t = map_d1[a] * map_d1[b] * (a == b && i != j ? 2.0 : 1.0);
          add(t, &c.g2[(top * (top + 1) / 2 + low) * n], &c.H2[(top * (top + 1) / 2 + low) * nn]);
        }
      }
    }
    for (std::size_t a = 0; a < A; ++a) {
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) c.dm[a * n + i] -= w.S[i * n + j] * c.g[a * n + j];
      const vec SH = square_product(w.S.data(), &c.H[a * nn], n), SHS = square_product(SH.data(), w.S.data(), n);
      for (std::size_t i = 0; i < nn; ++i) c.dS[a * nn + i] = -SHS[i];
    }
    return c;
  }
  static vec square_product(const double* a, const double* b, std::size_t n) {
    vec c(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t k = 0; k < n; ++k)
        for (std::size_t j = 0; j < n; ++j) c[i * n + j] += a[i * n + k] * b[k * n + j];
    return c;
  }

  // The gradient in the mean and in S, left in w, times the second derivatives of both in the hyperparameters:
  // d2m = -S (H_a dm_b + H_b dm_a + g_ab) and d2S = S H_a S H_b S + S H_b S H_a S - S H_ab S. For each pair a >= b.
  vec law_curvature(const worker& w, const law_changes& c) const {
    const std::size_t n = static_cast<std::size_t>(n_law_), A = hyper_.size(), nn = n * n;
    vec Sm, G, out(A * (A + 1) / 2, 0.0);
    law_products(w, Sm, G);
    for (std::size_t a = 0, q = 0; a < A; ++a) {
      const vec GH = square_product(G.data(), &c.H[a * nn], n), GHS = square_product(GH.data(), w.S.data(), n);
      for (std::size_t b = 0; b <= a; ++b, ++q) {
        double v = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          double t = c.g2[q * n + i];
          for (std::size_t j = 0; j < n; ++j) {
            t += c.H[a * nn + i * n + j] * c.dm[b * n + j] + c.H[b * nn + i * n + j] * c.dm[a * n + j];
            v += 2.0 * GHS[i * n + j] * c.H[b * nn + j * n + i] - G[i * n + j] * c.H2[q * nn + i * n + j];
          }
          v -= Sm[i] * t;
        }
        out[q] = v;
      }
    }
    return out;
  }

  // The directions of subject g: what each outer entry changes in the mean and the covariance of its effects and in
  // its linear predictors.
  // Every entry that the subject reads is a direction, and the time grows with the square of their number.
  struct subject_directions {
    std::vector<std::size_t> entry;
    vec mean, covariance, eta;      // one direction after another
    vec y, variance, change, bend;  // change: of the standard deviation; bend: for each pair, its second derivative
  };
  subject_directions directions_of(const worker& w, const subject& s, int g, const law_changes& c) const {
    const row_model_view& M = view();
    subject_directions out;
    const std::size_t A = static_cast<std::size_t>(n_outer()), H0 = hyper_.size(), R = static_cast<std::size_t>(M.R);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), nl = static_cast<std::size_t>(n_law_);
    const std::size_t p0 = w.mean.size(), P = w.covariance.size();
    vec mean(A * p0, 0.0), covariance(A * P, 0.0), eta(A * n * R, 0.0);
    std::vector<char> reads(A, 0);
    for (std::size_t a = 0; a < H0; ++a) {
      for (std::size_t e = 0, i = 0; e < static_cast<std::size_t>(dim_); ++e) {
        if (fixed_[e]) continue;
        mean[a * p0 + static_cast<std::size_t>(state_[e])] = c.dm[a * nl + i];
        for (std::size_t f = 0, j = 0; f <= e; ++f)
          if (!fixed_[f]) covariance[a * P + packed(e, f)] = c.dS[(a * nl + i) * nl + j++];
        ++i;
      }
      reads[a] = 1;
    }
    const auto shift = [&](int coefficient, int effect, double value) {
      const std::size_t a = H0 + static_cast<std::size_t>(coefficient);
      mean[a * p0 + static_cast<std::size_t>(state_[static_cast<std::size_t>(effect)])] += value;
      if (value != 0.0) reads[a] = 1;
    };
    for (int e = 0; e < M.width; ++e) {
      const shared_part& p = shared_part_of(g, e);
      if (p.effect >= 0) {
        shift(p.coefficient, p.effect, p.value);
        continue;
      }
      for (std::size_t k = 0; k < n; ++k) {
        const int row = s.first + s.by_z[k], q = M.design_slot(row, e);
        if (q < 0 || q >= M.n_global) continue;
        const std::size_t a = H0 + static_cast<std::size_t>(q);
        eta[(a * n + k) * R + static_cast<std::size_t>(M.entry_predictor(e))] += M.design_value(row, e);
        reads[a] = 1;
      }
    }
    for (const auto& k : terms_[0].constants)
      shift(k.coefficient, n_effects_ + k.effect, k.value.empty() ? 1.0 : k.value[static_cast<std::size_t>(g)]);
    for (std::size_t a = 0; a < A; ++a)
      if (reads[a] != 0) out.entry.push_back(a);
    const std::size_t m = out.entry.size();
    for (std::size_t i = 0; i < m; ++i) {  // the entries that the subject reads, one after another
      const std::size_t a = out.entry[i];
      std::copy_n(mean.begin() + static_cast<std::ptrdiff_t>(a * p0), p0, mean.begin() + static_cast<std::ptrdiff_t>(i * p0));
      std::copy_n(covariance.begin() + static_cast<std::ptrdiff_t>(a * P), P, covariance.begin() + static_cast<std::ptrdiff_t>(i * P));
      std::copy_n(eta.begin() + static_cast<std::ptrdiff_t>(a * n * R), n * R, eta.begin() + static_cast<std::ptrdiff_t>(i * n * R));
    }
    mean.resize(m * p0), covariance.resize(m * P), eta.resize(m * n * R);
    out.mean = std::move(mean), out.covariance = std::move(covariance), out.eta = std::move(eta);
    return out;
  }
  // What the directions change in the rows, at the predictors in w.
  template <class Rows>
  void directions_of_rows(const worker& w, const subject& s, const Rows& rows, subject_directions& out) const {
    const std::size_t n = static_cast<std::size_t>(s.n_rows), R = static_cast<std::size_t>(view().R), m = out.entry.size();
    out.y.assign(m * n, 0.0), out.variance.assign(m * n, 0.0), out.change.assign(m * n, 0.0);
    out.bend.assign(m * (m + 1) / 2 * n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      const auto sd = rows.parameter(s.by_z[k], w.offset.data() + static_cast<std::size_t>(s.by_z[k]) * R, 1);
      const auto bend = [&](std::size_t r, std::size_t t) {
        return sd.d2[packed_pair(static_cast<int>(std::min(r, t)), static_cast<int>(std::max(r, t)), static_cast<int>(R))];
      };
      for (std::size_t i = 0; i < m; ++i) {
        const double* d = &out.eta[(i * n + k) * R];
        for (std::size_t r = 0; r < R; ++r) out.change[i * n + k] += sd.d1[r] * d[r];
        out.y[i * n + k] = -d[static_cast<std::size_t>(terms_[0].predictor)];
        out.variance[i * n + k] = 2.0 * sd.v * out.change[i * n + k];
      }
      for (std::size_t i = 0, q = 0; i < m; ++i)
        for (std::size_t j = 0; j <= i; ++j, ++q) {
          double t = out.change[i * n + k] * out.change[j * n + k];
          for (std::size_t r = 0; r < R; ++r)
            for (std::size_t l = 0; l < R; ++l) t += sd.v * out.eta[(i * n + k) * R + r] * bend(r, l) * out.eta[(j * n + k) * R + l];
          out.bend[q * n + k] = 2.0 * t;
        }
    }
  }

  void subject_second_derivatives(worker& w, int g, const double* map_d1, const double* map_d2, subject_second& out) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    if (s.n_rows == 0) return;
    const law_type law = law_of(s, w);
    out.finite = false;
    if (s.nodes.empty() || !gaussian_law(w, law)) return;
    const law_changes c = changes_of_law(s, w, law, map_d1, map_d2);
    subject_directions a = directions_of(w, s, g, c);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), p0 = w.mean.size(), P = w.covariance.size(), m = a.entry.size();
    out.entry = a.entry;
    out.value.assign(m * (m + 1) / 2, 0.0);
    w.d_y.resize(n);
    w.d_variance.resize(n);
    w.d_mean.resize(p0);
    w.d_covariance.resize(P);
    with_rows(s, [&]<class Rows>(const Rows& rows) {
      if constexpr (Rows::gaussian) {
        histories_rows(s, rows, w);
        directions_of_rows(w, s, rows, a);
        vec second(m * (m + 1) / 2);
        break_point_nodes nodes[4];
        const break_point_subject b = positions_subject(s, w, nodes);
        (void)held_panels(b, nodes, w);
        const break_point_directions along{static_cast<int>(m), a.mean.data(), a.covariance.data(), a.y.data(), a.variance.data()};
        const break_point_gradient d{w.d_mean.data(), w.d_covariance.data(), w.d_y.data(), w.d_variance.data()};
        vec work(break_point_positions_second_work_size(s.n_rows, static_cast<int>(m)));
        const auto add = [&](double sign, double value) {
          auto& part = out.parts[sign > 0.0 ? 0 : 1];
          part.value = value;
          part.second = second;
          part.first.assign(m, 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            double f = 0.0;
            for (std::size_t e = 0; e < p0; ++e) f += w.d_mean[e] * a.mean[i * p0 + e];
            for (std::size_t e = 0; e < P; ++e) f += w.d_covariance[e] * a.covariance[i * P + e];
            for (std::size_t k = 0; sign > 0.0 && k < n; ++k) f += w.d_y[k] * a.y[i * n + k] + w.d_variance[k] * a.variance[i * n + k];
            part.first[i] = f;
          }
          for (std::size_t q = 0; q < second.size(); ++q) out.value[q] += sign * second[q];
          const vec curvature = law_curvature(w, c);  // the hyperparameters are the first directions
          for (std::size_t q = 0; q < curvature.size(); ++q) out.value[q] += sign * curvature[q];
        };
        double v = break_point_positions_log_density_second(b, nodes, panels_.points, along, work.data(), d, second.data());
        add(1.0, v);
        for (std::size_t q = 0; q < second.size(); ++q)
          for (std::size_t k = 0; k < n; ++k) out.value[q] += w.d_variance[k] * a.bend[q * n + k];
        if (ordered_) {
          const double order = break_point_positions_log_order_probability_second(b, nodes + 2, panels_.points, along, work.data(), d, second.data());
          v -= order;
          add(-1.0, order);
        }
        out.finite = std::isfinite(v);
      }
    });
  }

  // What the entries of the outer vector that a subject reads change in its predictors, in the constant part of its
  // effects and in the parameters of their law, one entry after another.
  struct points_directions {
    vec eta, move, theta;
    std::vector<std::size_t> entry;
  };
  points_directions entry_directions(const subject& s, int g, const double* map_d1) const {
    const row_model_view& M = view();
    const std::size_t A = static_cast<std::size_t>(n_outer()), H0 = hyper_.size(), R = static_cast<std::size_t>(M.R);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), D = static_cast<std::size_t>(dim_), T = static_cast<std::size_t>(s.n_theta);
    points_directions o{vec(A * n * R, 0.0), vec(A * D, 0.0), vec(A * T, 0.0), {}};
    vec &eta = o.eta, &move = o.move, &theta = o.theta;
    std::vector<char> reads(A, 0);
    for (std::size_t k = 0; k < s.pieces.size(); ++k) {
      const auto& source = penalties_[static_cast<std::size_t>(s.term[k])].theta_source;
      for (std::size_t j = 0; j < source.size(); ++j)
        if (source[j] >= 0) {
          const std::size_t a = static_cast<std::size_t>(source[j]);
          theta[a * T + static_cast<std::size_t>(s.pieces[k].theta) + j] = map_d1[a];
          reads[a] = 1;
        }
    }
    const auto shift = [&](int coefficient, int effect, double value) {
      const std::size_t a = H0 + static_cast<std::size_t>(coefficient);
      move[a * D + static_cast<std::size_t>(effect)] += value;
      if (value != 0.0) reads[a] = 1;
    };
    for (int e = 0; e < M.width; ++e) {
      const shared_part& p = shared_part_of(g, e);
      if (p.effect >= 0) {
        shift(p.coefficient, p.effect, p.value);
        continue;
      }
      for (std::size_t k = 0; k < n; ++k) {
        const int row = s.first + static_cast<int>(k), q = M.design_slot(row, e);
        if (q < 0 || q >= M.n_global) continue;
        const std::size_t a = H0 + static_cast<std::size_t>(q);
        eta[(a * n + k) * R + static_cast<std::size_t>(M.entry_predictor(e))] += M.design_value(row, e);
        reads[a] = 1;
      }
    }
    int at = n_effects_;
    for (const auto& t : terms_) {
      for (const auto& k : t.constants)
        shift(k.coefficient, at + k.effect, k.value.empty() ? 1.0 : k.value[static_cast<std::size_t>(g)]);
      at += static_cast<int>(t.group_effect.size());
    }
    for (std::size_t a = 0; a < A; ++a)
      if (reads[a] != 0) o.entry.push_back(a);
    const std::size_t m = o.entry.size();
    for (std::size_t i = 0; i < m; ++i)  // the entries that the subject reads, one after another
      for (const auto& [v, size] : {std::pair<vec*, std::size_t>{&eta, n * R}, {&move, D}, {&theta, T}})
        std::copy_n(v->begin() + static_cast<std::ptrdiff_t>(o.entry[i] * size), size, v->begin() + static_cast<std::ptrdiff_t>(i * size));
    return o;
  }

  // The same by weighted points, held where they are.
  void subject_second_by_points(worker& w, int g, const double* map_d1, const double* map_d2, subject_second& out) {
    const row_model_view& M = view();
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    if (s.n_rows == 0) return;
    const law_type law = law_of(s, w);
    const std::size_t A = static_cast<std::size_t>(n_outer()), H0 = hyper_.size(), R = static_cast<std::size_t>(M.R);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), D = static_cast<std::size_t>(dim_), T = static_cast<std::size_t>(s.n_theta);
    points_directions moved = entry_directions(s, g, map_d1);
    const vec &eta = moved.eta, &move = moved.move, &theta = moved.theta;
    out.entry = std::move(moved.entry);
    const std::size_t m = out.entry.size(), N = static_cast<std::size_t>(options_.n_points);
    out.value.assign(m * (m + 1) / 2, 0.0);
    const break_point_points_directions along{static_cast<int>(m), eta.data(), move.data(), theta.data()};
    std::fill(w.carry.begin(), w.carry.end(), 0.0);
    with_rows(s, [&](const auto& rows) {
      vec work(break_point_points_second_work_size(design(s, w, true), law, options_.n_points, static_cast<int>(m)));
      vec d_theta(T), second(out.value.size());
      const auto add = [&](double sign, const break_point_design& d, const vec& points, const vec& log_g) {
        const std::size_t first = static_cast<std::size_t>(g) * N;
        const break_point_points_result r =
            break_point_points_log_density_second(d, rows, law, typename law_type::state_type{}, options_.n_points, &points[first * D], &log_g[first],
                                                  along, d_theta.data(), second.data(), work.data());
        out.finite = out.finite && std::isfinite(r.log_density);
        for (std::size_t i = 0, q = 0; i < m; ++i)
          for (std::size_t j = 0; j <= i; ++j, ++q) out.value[q] += sign * second[q];
        for (std::size_t i = 0; i < m && out.entry[i] < H0; ++i) {
          const std::size_t a = out.entry[i];
          for (std::size_t t = 0; t < T; ++t)
            if (theta[i * T + t] != 0.0) out.value[i * (i + 1) / 2 + i] += sign * map_d2[a] * d_theta[t];
        }
      };
      add(1.0, design(s, w, true), points_, log_g_);
      if (ordered_) add(-1.0, design(s, w, false), order_points_, order_log_g_);
    });
  }

  // The first and second derivatives of a part of the log-density along the directions of `moves`, from those in the
  // entries: the first, the second in each entry and each direction, by rows, and the second among directions, packed.
  void along_moves(const subject_second& known, const typename subject_second::part& part, const vec& moves, std::size_t m, vec& first,
                   vec& mixed, vec& second) const {
    const std::size_t entries = known.entry.size(), H0 = hyper_.size(), G = static_cast<std::size_t>(view().n_global);
    const auto move = [&](std::size_t k, std::size_t i) { return known.entry[i] < H0 ? 0.0 : moves[k * G + known.entry[i] - H0]; };
    first.assign(m, 0.0), mixed.assign(entries * m, 0.0), second.assign(m * (m + 1) / 2, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      for (std::size_t i = 0, q = 0; i < entries; ++i) {
        first[k] += move(k, i) * part.first[i];
        for (std::size_t j = 0; j <= i; ++j, ++q) {
          mixed[i * m + k] += move(k, j) * part.second[q];
          if (j < i) mixed[j * m + k] += move(k, i) * part.second[q];
        }
      }
      for (std::size_t l = 0; l <= k; ++l)
        for (std::size_t i = 0; i < entries; ++i) second[k * (k + 1) / 2 + l] += move(k, i) * mixed[i * m + l];
    }
  }
  // What the directions of `moves` change in the mean of the effects and in the responses of the subject.
  void moves_of(const subject& s, int g, const vec& moves, std::size_t m, std::size_t p0, vec& mean, vec& y) const {
    const row_model_view& M = view();
    const std::size_t n = static_cast<std::size_t>(s.n_rows);
    mean.assign(m * p0, 0.0), y.assign(m * n, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      const double* c = &moves[k * static_cast<std::size_t>(M.n_global)];
      const auto shift = [&](int effect, double value) { mean[k * p0 + static_cast<std::size_t>(state_[static_cast<std::size_t>(effect)])] += value; };
      for (int e = 0; e < M.width; ++e) {
        const shared_part& p = shared_part_of(g, e);
        if (p.effect >= 0) {
          shift(p.effect, p.value * c[p.coefficient]);
          continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
          const int row = s.first + s.by_z[i], q = M.design_slot(row, e);
          if (q < 0 || q >= M.n_global || c[q] == 0.0) continue;
          if (M.entry_predictor(e) != terms_[0].predictor)
            detail_break_point_subjects::refuse("third derivatives along a coefficient of another predictor");
          y[k * n + i] -= M.design_value(row, e) * c[q];
        }
      }
      for (const auto& t : terms_[0].constants)
        shift(n_effects_ + t.effect, (t.value.empty() ? 1.0 : t.value[static_cast<std::size_t>(g)]) * c[t.coefficient]);
    }
  }

  // The same along each of the m directions of `moves`; these do not move the parameters of the law.
  points_directions move_directions(const subject& s, int g, const vec& moves, std::size_t m) const {
    const row_model_view& M = view();
    const std::size_t n = static_cast<std::size_t>(s.n_rows), D = static_cast<std::size_t>(dim_), R = static_cast<std::size_t>(M.R);
    points_directions o{vec(m * n * R, 0.0), vec(m * D, 0.0), {}, {}};
    vec &eta = o.eta, &move = o.move;
    for (std::size_t k = 0; k < m; ++k) {
      const double* c = &moves[k * static_cast<std::size_t>(M.n_global)];
      for (int e = 0; e < M.width; ++e) {
        const shared_part& p = shared_part_of(g, e);
        if (p.effect >= 0) {
          move[k * D + static_cast<std::size_t>(p.effect)] += p.value * c[p.coefficient];
          continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
          const int row = s.first + static_cast<int>(i), q = M.design_slot(row, e);
          if (q >= 0 && q < M.n_global) eta[(k * n + i) * R + static_cast<std::size_t>(M.entry_predictor(e))] += M.design_value(row, e) * c[q];
        }
      }
      int at = n_effects_;
      for (const auto& t : terms_) {
        for (const auto& q : t.constants)
          move[k * D + static_cast<std::size_t>(at + q.effect)] += (q.value.empty() ? 1.0 : q.value[static_cast<std::size_t>(g)]) * c[q.coefficient];
        at += static_cast<int>(t.group_effect.size());
      }
    }
    return o;
  }

  // The same by weighted points, held where they are.
  void subject_third_by_points(worker& w, int g, const double* map_d1, const vec& moves, int directions) {
    const row_model_view& M = view();
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const std::size_t A = static_cast<std::size_t>(n_outer()), m = static_cast<std::size_t>(directions), R = static_cast<std::size_t>(M.R);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), D = static_cast<std::size_t>(dim_), first = static_cast<std::size_t>(g) * static_cast<std::size_t>(options_.n_points);
    double* out = &subject_gradient_[static_cast<std::size_t>(g) * A];
    std::fill(out, out + A, 0.0);
    if (n == 0) return;
    const law_type law = law_of(s, w);
    const points_directions moved = move_directions(s, g, moves, m);
    const break_point_points_directions along{directions, moved.eta.data(), moved.move.data(), nullptr};
    std::fill(w.carry.begin(), w.carry.end(), 0.0);
    with_rows(s, [&](const auto& rows) {
      vec work(break_point_points_third_work_size(design(s, w, true), law, options_.n_points, directions));
      const auto add = [&](double sign, const break_point_design& d, const vec& points, const vec& log_g) {
        (void)break_point_points_log_density_third(d, rows, law, typename law_type::state_type{}, options_.n_points, &points[first * D], &log_g[first],
                                                   along, w.d_offset.data(), w.d_shift.data(), w.d_theta.data(), work.data());
        add_derivatives(w, g, map_d1, sign, d.n_rows, out);
      };
      add(1.0, design(s, w, true), points_, log_g_);
      if (ordered_) add(-1.0, design(s, w, false), order_points_, order_log_g_);
    });
  }

  // subject_fourth_derivatives() by weighted points, held where they are.
  void subject_fourth_by_points(worker& w, int g, const double* map_d1, const double* map_d2, const vec& moves, const vec& star,
                                vec& third, vec& pair) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    if (s.n_rows == 0) return;
    const law_type law = law_of(s, w);
    const points_directions a = entry_directions(s, g, map_d1), r = move_directions(s, g, moves, star.size());
    const std::size_t e = a.entry.size(), m = star.size(), at = static_cast<std::size_t>(g) * static_cast<std::size_t>(options_.n_points);
    third.assign(e * (m * (m + 1) / 2), 0.0), pair.assign(e * (e + 1) / 2, 0.0);
    const break_point_points_directions entries{static_cast<int>(e), a.eta.data(), a.move.data(), a.theta.data()};
    const break_point_points_directions along{static_cast<int>(m), r.eta.data(), r.move.data(), nullptr};
    std::fill(w.carry.begin(), w.carry.end(), 0.0);
    with_rows(s, [&](const auto& typed) {
      const auto rows = detail_break_point_subjects::any_rows::of(typed);
      vec work(break_point_points_fourth_work_size(design(s, w, true), law, options_.n_points, entries.n_directions, along.n_directions));
      vec first(e), three(third.size()), four(pair.size());
      const auto add = [&](double sign, const break_point_design& d, const vec& points, const vec& log_g) {
        (void)break_point_points_log_density_fourth(d, rows, law, typename law_type::state_type{}, options_.n_points,
                                                    &points[at * static_cast<std::size_t>(dim_)], &log_g[at], entries, along, star.data(),
                                                    {first.data(), three.data(), four.data()}, work.data());
        for (std::size_t q = 0; q < third.size(); ++q) third[q] += sign * three[q];
        for (std::size_t q = 0; q < pair.size(); ++q) pair[q] += sign * four[q];
        // The parameters of the law follow the hyperparameters in a curved way.
        for (std::size_t i = 0; i < e && a.entry[i] < hyper_.size(); ++i)
          if (map_d1[a.entry[i]] != 0.0) pair[i * (i + 1) / 2 + i] += sign * map_d2[a.entry[i]] / map_d1[a.entry[i]] * first[i];
      };
      add(1.0, design(s, w, true), points_, log_g_);
      if (ordered_) add(-1.0, design(s, w, false), order_points_, order_log_g_);
    });
  }

  // `moves` has the change of every global coordinate along each of the m directions, one direction after another. The
  // result goes where the gradient of the subject goes.
  void subject_third_derivatives(worker& w, int g, const double* map_d1, const vec& moves, int directions) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const std::size_t A = static_cast<std::size_t>(n_outer()), m = static_cast<std::size_t>(directions);
    double* out = &subject_gradient_[static_cast<std::size_t>(g) * A];
    std::fill(out, out + A, 0.0);
    if (s.n_rows == 0) return;
    const law_type law = law_of(s, w);
    const subject_second& known = seconds_[static_cast<std::size_t>(g)];
    if (!known.finite || !gaussian_law(w, law)) {
      std::fill(out, out + A, std::numeric_limits<double>::quiet_NaN());
      return;
    }
    const std::size_t n = static_cast<std::size_t>(s.n_rows), p0 = w.mean.size();
    vec mean, y;
    moves_of(s, g, moves, m, p0, mean, y);
    const auto along_directions = [&](const auto& part, vec& first, vec& second) {
      vec mixed, all;
      along_moves(known, part, moves, m, first, mixed, all);
      second.assign(m, 0.0);
      for (std::size_t k = 0; k < m; ++k) second[k] = all[k * (k + 1) / 2 + k];
    };
    w.d_y.resize(n);
    w.d_variance.resize(n);
    w.d_mean.resize(p0);
    w.d_covariance.resize(w.covariance.size());
    with_rows(s, [&]<class Rows>(const Rows& rows) {
      if constexpr (Rows::gaussian) {
        histories_rows(s, rows, w);
        break_point_nodes nodes[4];
        const break_point_subject b = positions_subject(s, w, nodes);
        (void)held_panels(b, nodes, w);
        const break_point_directions along{directions, mean.data(), nullptr, y.data(), nullptr};
        const break_point_gradient d{w.d_mean.data(), w.d_covariance.data(), w.d_y.data(), w.d_variance.data()};
        vec work(break_point_positions_third_work_size(s.n_rows, directions)), first, second;
        along_directions(known.parts[0], first, second);
        break_point_positions_log_density_third(b, nodes, panels_.points, along, known.parts[0].value, first.data(), second.data(), work.data(), d);
        offset_derivatives(s, rows, w);
        histories_law_gradient(w, law, s.n_theta);
        add_derivatives(w, g, map_d1, 1.0, s.n_rows, out);
        if (!ordered_) return;
        along_directions(known.parts[1], first, second);
        break_point_positions_log_order_probability_third(b, nodes + 2, panels_.points, along, known.parts[1].value, first.data(), second.data(), work.data(), d);
        histories_law_gradient(w, law, s.n_theta);
        add_derivatives(w, g, map_d1, -1.0, 0, out);
      }
    });
  }

  // Of the log-density of subject g, in the pairs of entries of seconds_[g]: `pair` is the sum over the directions of the
  // fourth derivatives twice along each, less the third ones along the sum of star_k times the directions; `third` has
  // the third derivatives in one entry and along two directions, one entry after another.
  void subject_fourth_derivatives(worker& w, int g, const double* map_d1, const double* map_d2, const vec& moves, const vec& star,
                                  vec& third, vec& pair) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    if (s.n_rows == 0) return;
    const law_type law = law_of(s, w);
    const subject_second& known = seconds_[static_cast<std::size_t>(g)];
    const std::size_t m = star.size(), mm = m * (m + 1) / 2, e = known.entry.size(), pairs = e * (e + 1) / 2;
    third.assign(e * mm, 0.0), pair.assign(pairs, 0.0);
    if (!known.finite || !gaussian_law(w, law)) {
      std::fill(pair.begin(), pair.end(), std::numeric_limits<double>::quiet_NaN());
      return;
    }
    const law_changes c = changes_of_law(s, w, law, map_d1, map_d2);
    subject_directions a = directions_of(w, s, g, c);
    const std::size_t n = static_cast<std::size_t>(s.n_rows), p0 = w.mean.size();
    vec mean, y;
    moves_of(s, g, moves, m, p0, mean, y);
    w.d_y.resize(n);
    w.d_variance.resize(n);
    w.d_mean.resize(p0);
    w.d_covariance.resize(w.covariance.size());
    with_rows(s, [&]<class Rows>(const Rows& rows) {
      if constexpr (Rows::gaussian) {
        histories_rows(s, rows, w);
        directions_of_rows(w, s, rows, a);
        break_point_nodes nodes[4];
        const break_point_subject b = positions_subject(s, w, nodes);
        (void)held_panels(b, nodes, w);
        const break_point_gradient d{w.d_mean.data(), w.d_covariance.data(), w.d_y.data(), w.d_variance.data()};
        const int free = static_cast<int>(e), repeated = static_cast<int>(m);
        vec work(std::max(break_point_positions_fourth_work_size(s.n_rows, free, repeated), break_point_positions_third_work_size(s.n_rows, repeated)));
        vec first, mixed, second, twice(m), linear(m), three(e * mm), star3(pairs), four(pairs);
        for (std::size_t k = 0; k < m; ++k) linear[k] = -star[k];
        const auto add = [&](double sign) {
          const auto& part = known.parts[sign > 0.0 ? 0 : 1];
          along_moves(known, part, moves, m, first, mixed, second);
          for (std::size_t k = 0; k < m; ++k) twice[k] = second[k * (k + 1) / 2 + k];
          break_point_fourth_input in;
          in.free = {free, a.mean.data(), a.covariance.data(), a.y.data(), a.variance.data()};
          in.repeated = {repeated, mean.data(), nullptr, y.data(), nullptr};
          in.value = part.value;
          in.first_free = part.first.data();
          in.first = first.data();
          in.second_free = mixed.data();
          in.second = second.data();
          in.star = star.data();
          const break_point_fourth_output to{three.data(), star3.data(), four.data()};
          // The entries move the quantities of the subject in a curved way: their second derivatives, times the gradient
          // of the function that `pair` differentiates twice.
          if (sign > 0.0) {
            break_point_positions_log_density_fourth(b, nodes, panels_.points, in, work.data(), to);
            break_point_positions_log_density_third(b, nodes, panels_.points, in.repeated, part.value, first.data(), twice.data(), work.data(), d, linear.data());
          } else {
            break_point_positions_log_order_probability_fourth(b, nodes + 2, panels_.points, in, work.data(), to);
            break_point_positions_log_order_probability_third(b, nodes + 2, panels_.points, in.repeated, part.value, first.data(), twice.data(), work.data(), d, linear.data());
          }
          for (std::size_t q = 0; q < third.size(); ++q) third[q] += sign * three[q];
          for (std::size_t q = 0; q < pairs; ++q) pair[q] += sign * (four[q] - star3[q]);
          const vec curvature = law_curvature(w, c);
          for (std::size_t q = 0; q < curvature.size(); ++q) pair[q] += sign * curvature[q];
        };
        add(1.0);
        // The kernel moves the inverse of the variances and its product with the responses, not these, in a straight way.
        for (std::size_t i = 0, q = 0; i < e; ++i)
          for (std::size_t j = 0; j <= i; ++j, ++q)
            for (std::size_t k = 0; k < n; ++k) {
              const double vi = a.variance[i * n + k] / w.variance[k], vj = a.variance[j * n + k] / w.variance[k];
              pair[q] += w.d_variance[k] * (a.bend[q * n + k] - 2.0 * vi * vj * w.variance[k]) - w.d_y[k] * (vi * a.y[j * n + k] + vj * a.y[i * n + k]);
            }
        if (ordered_) add(-1.0);
      }
    });
  }

  void subject_moments(worker& w, int g, break_point_effect_moments& o) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const law_type law = law_of(s, w);
    const std::size_t D = static_cast<std::size_t>(dim_), N = static_cast<std::size_t>(options_.n_points), at = static_cast<std::size_t>(g);
    o.constant = w.shift;
    o.mean.assign(D, std::numeric_limits<double>::quiet_NaN());
    o.covariance.assign(D * (D + 1) / 2, std::numeric_limits<double>::quiet_NaN());
    if (options_.route == break_point_route::weighted_points) {
      with_rows(s, [&](const auto& rows) {
        o.effective_share = break_point_points_moments(design(s, w, true), rows, law, typename law_type::state_type{}, options_.n_points,
                                                       &points_[at * N * D], &log_g_[at * N], o.mean.data(), o.covariance.data(), w.work.data())
                                .effective_share;
      });
      return;
    }
    const break_point_subject_report kept = reports_[at];
    evaluate_histories(w, g, law, true, [&](double sign, int) {
      o.effective_share = reports_[at].effective_share;
      if (sign < 0.0 || !std::isfinite(reports_[at].log_density)) return;  // the probability of the order does not enter
      const std::size_t n = static_cast<std::size_t>(n_law_);
      vec Sm, A;
      law_products(w, Sm, A);
      std::fill(o.covariance.begin(), o.covariance.end(), 0.0);
      for (std::size_t e = 0, i = 0; e < D; ++e) {
        o.mean[e] = w.mean[static_cast<std::size_t>(state_[e])];
        if (fixed_[e]) continue;
        o.mean[e] += Sm[i];
        for (std::size_t f = 0, j = 0; f <= e; ++f)
          if (!fixed_[f]) {
            o.covariance[e * (e + 1) / 2 + f] = w.S[i * n + j] + 2.0 * A[i * n + j] - Sm[i] * Sm[j];
            ++j;
          }
        ++i;
      }
    });
    reports_[at] = kept;
  }

  void subject_mean_by_points(worker& w, int g, const double* map_d1, break_point_effect_mean_derivatives& o) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const law_type law = law_of(s, w);
    const std::size_t D = static_cast<std::size_t>(dim_), N = static_cast<std::size_t>(options_.n_points), at = static_cast<std::size_t>(g);
    points_directions moved = entry_directions(s, g, map_d1);
    const std::size_t m = moved.entry.size();
    o.value.assign(D * m, std::numeric_limits<double>::quiet_NaN());
    if (m == 0) {
      o.entry = std::move(moved.entry);
      return;
    }
    const break_point_points_directions along{static_cast<int>(m), moved.eta.data(), moved.move.data(), moved.theta.data()};
    with_rows(s, [&](const auto& typed) {
      const auto rows = detail_break_point_subjects::any_rows::of(typed);
      const break_point_design d = design(s, w, true);
      vec work(break_point_points_mean_derivatives_work_size(d, law, options_.n_points, static_cast<int>(m)));
      (void)break_point_points_mean_derivatives(d, rows, law, typename law_type::state_type{}, options_.n_points,
                                                &points_[at * N * D], &log_g_[at * N], along, o.value.data(), work.data());
    });
    o.entry = std::move(moved.entry);
  }

  void subject_mean_derivatives(worker& w, int g, const double* map_d1, const double* map_d2, break_point_effect_mean_derivatives& o) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const law_type law = law_of(s, w);
    const std::size_t D = static_cast<std::size_t>(dim_);
    if (s.nodes.empty() || !gaussian_law(w, law)) {
      o.entry = entry_directions(s, g, map_d1).entry;
      o.value.assign(D * o.entry.size(), std::numeric_limits<double>::quiet_NaN());
      return;
    }
    const law_changes c = changes_of_law(s, w, law, map_d1, map_d2);
    subject_directions a = directions_of(w, s, g, c);
    const std::size_t m = a.entry.size(), n = static_cast<std::size_t>(s.n_rows);
    const std::size_t p0 = w.mean.size(), P = w.covariance.size(), nl = static_cast<std::size_t>(n_law_);
    o.entry = a.entry;
    o.value.assign(D * m, std::numeric_limits<double>::quiet_NaN());
    if (m == 0) return;
    w.d_y.resize(n);
    w.d_variance.resize(n);
    w.d_mean.resize(p0);
    w.d_covariance.resize(P);
    with_rows(s, [&]<class Rows>(const Rows& rows) {
      if constexpr (Rows::gaussian) {
        histories_rows(s, rows, w);
        directions_of_rows(w, s, rows, a);
        const std::size_t total = m + nl;
        a.mean.resize(total * p0, 0.0);
        a.covariance.resize(total * P, 0.0);
        a.y.resize(total * n, 0.0);
        a.variance.resize(total * n, 0.0);
        for (std::size_t e = 0, i = 0; e < D; ++e) {
          if (fixed_[e]) continue;
          a.mean[(m + i) * p0 + static_cast<std::size_t>(state_[e])] = 1.0;
          ++i;
        }
        vec second(total * (total + 1) / 2);
        break_point_nodes nodes[4];
        const break_point_subject b = positions_subject(s, w, nodes);
        (void)held_panels(b, nodes, w);
        const break_point_directions along{static_cast<int>(total), a.mean.data(), a.covariance.data(), a.y.data(), a.variance.data()};
        const break_point_gradient d{w.d_mean.data(), w.d_covariance.data(), w.d_y.data(), w.d_variance.data()};
        vec work(break_point_positions_second_work_size(s.n_rows, static_cast<int>(total)));
        const double v = break_point_positions_log_density_second(b, nodes, panels_.points, along, work.data(), d, second.data());
        if (!std::isfinite(v)) return;
        vec l_m(nl, 0.0);
        for (std::size_t e = 0, i = 0; e < D; ++e) {
          if (fixed_[e]) continue;
          l_m[i++] = w.d_mean[static_cast<std::size_t>(state_[e])];
        }
        std::fill(o.value.begin(), o.value.end(), 0.0);
        for (std::size_t e = 0, i = 0; e < D; ++e) {
          if (fixed_[e]) continue;
          for (std::size_t col = 0; col < m; ++col) {
            double val = 0.0;
            for (std::size_t j = 0; j < nl; ++j)
              val += w.S[i * nl + j] * second[(m + j) * (m + j + 1) / 2 + col];
            if (a.entry[col] < hyper_.size()) {
              const std::size_t h = a.entry[col];
              val += c.dm[h * nl + i];
              for (std::size_t j = 0; j < nl; ++j) val += c.dS[(h * nl + i) * nl + j] * l_m[j];
            }
            o.value[e * m + col] = val;
          }
          ++i;
        }
      }
    });
  }

  void evaluate_subject(worker& w, int g, const double* map_d1, bool gradient) {
    const subject& s = subjects_[static_cast<std::size_t>(g)];
    const law_type law = law_of(s, w);
    const typename law_type::state_type st{};
    const std::size_t D = static_cast<std::size_t>(dim_), N = static_cast<std::size_t>(options_.n_points), at = static_cast<std::size_t>(g);
    double* out = &subject_gradient_[at * static_cast<std::size_t>(n_outer())];
    if (gradient) std::fill(out, out + n_outer(), 0.0);
    if (s.n_rows == 0) {  // no response, whatever its effects
      reports_[at] = {0.0, 1.0, reports_[at].placed_share};
      return;
    }
    const auto add = [&](double sign, int n_rows) { add_derivatives(w, g, map_d1, sign, n_rows, out); };
    if (options_.route == break_point_route::merged_histories) {
      evaluate_histories(w, g, law, gradient, add);
      return;
    }
    with_rows(s, [&](const auto& rows) {
      const auto part = [&](const break_point_design& d, const vec& u, const vec& log_g) {
        return break_point_points_log_density(d, rows, law, st, options_.n_points, &u[at * N * D], &log_g[at * N],
                                              gradient ? w.d_offset.data() : nullptr, w.d_shift.data(), w.d_theta.data(), w.work.data());
      };
      const break_point_points_result r = part(design(s, w, true), points_, log_g_);
      reports_[at].log_density = r.log_density;
      reports_[at].effective_share = r.effective_share;
      if (gradient) add(1.0, s.n_rows);
      if (ordered_) {
        const break_point_points_result q = part(design(s, w, false), order_points_, order_log_g_);
        reports_[at].log_density -= q.log_density;
        reports_[at].effective_share = std::min(r.effective_share, q.effective_share);
        if (gradient) add(-1.0, 0);
      }
    });
  }

  double evaluate(const optimizers::optimizer_point& u, const optimizers::optimizer_vector* g) {
    if (!placed_) detail_break_point_subjects::refuse("place_points() comes before the first evaluation");
    vec d1(hyper_.size());
    for (std::size_t a = 0; a < d1.size(); ++a) d1[a] = hyper_[a].map.inverse_d1(u(a));
    run(u, [&](worker& w, int i) { evaluate_subject(w, i, d1.data(), g != nullptr); });
    double v = 0.0;
    for (const auto& r : reports_) v -= r.log_density;
    if (!std::isfinite(v)) v = std::numeric_limits<double>::infinity();
    if (g != nullptr) {
      const std::size_t A = static_cast<std::size_t>(n_outer());
      for (std::size_t a = 0; a < A; ++a) {
        double t = 0.0;
        for (std::size_t i = 0; i < subjects_.size(); ++i) t -= subject_gradient_[i * A + a];
        (*g)(a) = std::isfinite(v) ? t : std::numeric_limits<double>::quiet_NaN();
      }
    }
    return v;
  }
};

}  // namespace laplace::engine
