// Effects with laws of their own, joined by a multivariate Student t law of their Student t scores.
#include "joined_laws.hpp"

#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

namespace laplace::model::detail_block {
namespace {

struct student_scores {
  template <class S>
  using of = penalty::student_score_coupling<distrib::mvstudent_t1_distrib<S>>;
  template <class S>
  static of<S> make(const S& matrix) {
    return of<S>(distrib::mvstudent_t1_distrib<S>(matrix));
  }
};

}  // namespace

penalty_pointer student_coupled_penalty(const std::vector<std::string>& laws, const structure_description& correlation,
                                        bool on_scores) {
  return joined_penalty<student_scores>(laws, correlation, on_scores);
}

}  // namespace laplace::model::detail_block
