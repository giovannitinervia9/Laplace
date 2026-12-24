#pragma once
// The natural value of a parameter from the value of its equation.

#include <laplace/model/distrib_description.hpp>

namespace laplace::model {

/// \ingroup model_lowering
/// \brief A parameter on its natural scale, and how it moves with its equation.
struct natural_value {
  double value = 0.0;       ///< the parameter
  double derivative = 0.0;  ///< its derivative in the value of the equation
};

/// \ingroup model_lowering
/// \brief The value \f$v\f$ of a parameter whose link \f$g\f$ takes it to `eta`, \f$g(v) = \eta\f$, with \f$dv/d\eta\f$.
///
/// These are the numbers that the nodes of the engine compute.
/// \param link A map of one number.
/// \param eta The value of the equation.
/// \throw laplace::model::model_error For `alr`, which takes several shares together, for a name that is not that of a
///   map, and for numbers that define none.
natural_value link_value(const map_description& link, double eta);

}  // namespace laplace::model
