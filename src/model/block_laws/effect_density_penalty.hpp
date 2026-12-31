// The penalty of effects joined through their scores, on the scale of the effects.
#pragma once

#include <laplace/distrib/multivariate_core.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace laplace::model::detail_block {

// Minus the log-density of the effects b themselves. `P` keeps the change of variable from the normal scores z(b) to b apart,
// as a term of the criterion, so that the integral is approximated on the scale of z; here it is in the penalty, and the
// approximation is on the scale of b, as for effects with separate laws. On z the approximate likelihood grows where the
// scale and the degrees of freedom of a Student t are small, and the estimates go there.
// With `on_scores` the logarithm of the change of variable from z to b is left out: the value is minus the log-density of the
// scores z at z(b), not minus a log-density of b, and its mode is the mode on z. For the criterion that integrates over
// points on z, which adds nothing for the change of variable.
template <class P>
struct effect_density_penalty : P {
  using state = typename P::state_type;
  // the highest total order in the effects and the hyperparameters; the criterion asks for a fifth only beside a penalty with kinks
  static constexpr int total_order = [] {
    if constexpr (requires { P::max_total_order; }) return std::min(P::max_total_order, 4);
    else return 4;
  }();
  static constexpr int beta_regularity = total_order;

  bool on_scores = false;

  explicit effect_density_penalty(const P& p, bool scores = false) : P(p), on_scores(scores) {}
  void criterion_term() const = delete;  // hides that of P: the engine must not add it again

  double value(const state& st, const double* b, double* w) const {
    const double v = P::value(st, b, w);
    if (on_scores) return v;
    return v < distrib::distrib_infinity ? v + P::criterion_term(st, b, w) : v;
  }

  template <int J, int K>
  bool value_dbeta_dk(const state& st, const double* b, const int* idx, double* out, double* w) const {
    if constexpr (J + K > total_order) {
      throw std::logic_error("block laws: joined effects have derivatives to total order " + std::to_string(total_order));
    } else if constexpr (J + K == 0) {
      out[0] = value(st, b, w);
      return true;
    } else {
      const bool written = P::template value_dbeta_dk<J, K>(st, b, idx, out, w);
      if (on_scores) return written;
      double change[P::max_dim];
      if (!P::template criterion_term_dbeta_dk<J, K>(st, b, idx, change, w)) return written;
      const int d = this->dim();
      if (!written) std::fill(out, out + distrib::sym_tensor_size(d, J), 0.0);
      if constexpr (J == 0) {
        out[0] += change[0];
      } else {  // a sum over the coordinates: its derivatives are at the tuples (k, ..., k)
        int t[J] = {};
        do {
          if (t[0] == t[J - 1]) *out += change[t[0]];
          ++out;
        } while (distrib::detail_mv::next_block_tuple(d, J, t));
      }
      return true;
    }
  }
};

}  // namespace laplace::model::detail_block
