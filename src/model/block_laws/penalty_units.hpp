// The compiled penalties of blocks, one function per unit of src/model/block_laws. Private to that directory.
#pragma once

#include <laplace/engine/penalty_term.hpp>
#include <laplace/model/block_penalties.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_block {

using penalty_pointer = std::shared_ptr<const engine::penalty_evaluator>;

// The numbers that a penalty points to.
struct penalty_numbers {
  std::vector<double> location;  // one per row of the law, or empty for zero
  std::vector<double> weights;   // one per coordinate, or empty
  int size = 0;                  // the number of coefficients
  int difference_order = 0;      // 0 to 3
  bool free_location = false;    // the location is the first hyperparameter, and `location` is empty

  const double* location_or_null() const { return location.empty() ? nullptr : location.data(); }
};
using shared_numbers = std::shared_ptr<const penalty_numbers>;

// The penalty P, which owns the numbers that it points to: so every copy of its evaluator does. The engine reads a
// penalty by its members, which P gives.
template <class P>
struct owning_penalty : P {
  shared_numbers numbers;
  owning_penalty(const P& p, shared_numbers n) : P(p), numbers(std::move(n)) {}
};

template <class P>
penalty_pointer erased(const P& p, const shared_numbers& n) {
  using owner = owning_penalty<P>;
  return std::make_shared<engine::penalty_evaluator_of<owner>>(owner(p, n));
}

// mvgaussian1, mvgaussian2, mvpowerexp1, mvpowerexp2, mvstudent_t1 and mvstudent_t2 are the laws 0 to 5; Group is a structure_group.
template <int Law, int Group>
penalty_pointer elliptical_penalty(const structure_description& s, const shared_numbers& n);

// the laws of one number repeated over the coordinates, by law; null when the unit does not hold the law
penalty_pointer gaussian_penalty(const std::string& law, const shared_numbers& n);
penalty_pointer kinked_penalty(const std::string& law, const shared_numbers& n);
penalty_pointer smooth_penalty(const std::string& law, const shared_numbers& n);
penalty_pointer skewed_penalty(const std::string& law, const shared_numbers& n);
penalty_pointer nonconvex_penalty(const std::string& law, const shared_numbers& n);

// Laws of the coordinates, by their names in laplace/distrib/, joined by a Gaussian law of their normal scores with this
// correlation. The hyperparameters are all the parameters of each law, the location first, then those of the correlation.
// `on_scores`: without the change of variable from the scores to the coordinates (effect_density_penalty.hpp).
penalty_pointer coupled_penalty(const std::vector<std::string>& laws, const structure_description& correlation,
                                bool on_scores = false);
// The same laws joined by a Student t copula, whose degrees of freedom are the last hyperparameter.
penalty_pointer student_coupled_penalty(const std::vector<std::string>& laws, const structure_description& correlation,
                                        bool on_scores = false);

penalty_pointer quadratic_penalty(const std::vector<block_matrix>& matrices);

}  // namespace laplace::model::detail_block
