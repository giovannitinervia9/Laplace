// Effects with laws of their own, joined by a Gaussian law of their normal scores.
#include "joined_laws.hpp"

namespace laplace::model::detail_block {
namespace {

struct gaussian_scores {
  template <class S>
  using of = distrib::mvgaussian1_distrib<S>;
  template <class S>
  static of<S> make(const S& matrix) {
    return of<S>(matrix);
  }
};

}  // namespace

penalty_pointer coupled_penalty(const std::vector<std::string>& laws, const structure_description& correlation,
                                bool on_scores) {
  return joined_penalty<gaussian_scores>(laws, correlation, on_scores);
}

}  // namespace laplace::model::detail_block
