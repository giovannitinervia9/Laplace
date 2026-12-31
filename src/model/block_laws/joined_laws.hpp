// The laws that a coupling of effects can join, and the penalty of effects joined by any coupling. Each coupling has its unit.
#pragma once

#include "effect_density_penalty.hpp"
#include "penalty_units.hpp"
#include "structure_types.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/distrib/log_weibull.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace laplace::model::detail_block {

// `Coupling` has the member type of<S>, the coupling whose matrix has the structure S.
template <class Coupling, class... D>
struct law_set {
  template <class S>
  static penalty_pointer joined(const S& matrix, const std::vector<int>& codes, bool on_scores) {
    using M = typename Coupling::template of<S>;
    using P = penalty::coded_normal_score_penalty<M, D...>;
    using on_effects = effect_density_penalty<P>;
    return std::make_shared<engine::penalty_evaluator_of<on_effects>>(
        on_effects(P(Coupling::make(matrix), codes.data(), static_cast<int>(codes.size()), D{}...), on_scores));
  }
};

// The place of a name is the code of its law in `laws_joined`.
inline constexpr std::array<std::string_view, 12> joined_law_names{
    "cauchy",      "gaussian1",  "gaussian2",  "gaussian3",  "gumbel",    "logistic",
    "pseudohuber", "skewnormal", "student_t1", "student_t2", "log_gamma1", "log_weibull"};
template <class Coupling>
using laws_joined = law_set<Coupling, distrib::cauchy_distrib, distrib::gaussian1_distrib, distrib::gaussian2_distrib,
                            distrib::gaussian3_distrib, distrib::gumbel_distrib, distrib::logistic_distrib,
                            distrib::pseudohuber_distrib, distrib::skewnormal_distrib, distrib::student_t1_distrib,
                            distrib::student_t2_distrib, distrib::log_gamma1_distrib, distrib::log_weibull_distrib>;

template <class Coupling>
penalty_pointer joined_penalty(const std::vector<std::string>& laws, const structure_description& correlation,
                               bool on_scores) {
  std::vector<int> codes;
  for (const std::string& law : laws) {
    const auto at = std::ranges::find(joined_law_names, law);
    if (at == joined_law_names.end())
      throw std::logic_error("block laws: the law " + law + " is not one that can be joined");
    codes.push_back(static_cast<int>(at - joined_law_names.begin()));
  }
  return with_correlation(correlation, static_cast<int>(laws.size()),
                          [&]<class S>(const S& matrix) { return laws_joined<Coupling>::joined(matrix, codes, on_scores); });
}

}  // namespace laplace::model::detail_block
