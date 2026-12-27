// Entering the kernels of the ordinal law in the catalogue of laplace::model: the unit that names
// LAPLACE_REGISTER_LAW_FORM("ordinal", ...) compiles them. A header of its own, since the units of the other laws do
// not need the ordinal law.
#pragma once

#include <laplace/distrib/ordinal.hpp>
#include <laplace/model/register_law.hpp>

#include <string>

namespace laplace::model::detail_register {

template <>
struct form_of<distrib::ordinal_distrib> {
  static constexpr int rank = 0;
  using law = distrib::ordinal_distrib;
  static distrib_form form() { return {}; }
  static law instance(const distrib_description& d, int dimension) {
    const ordinal_options o = d.ordinal.value_or(ordinal_options{});
    bijector::scalar_bijector_map link = bijector::scalar_bijector_map::logit;
    if (o.link.name == "logit") link = bijector::scalar_bijector_map::logit;
    else if (o.link.name == "probit") link = bijector::scalar_bijector_map::probit;
    else if (o.link.name == "cauchit") link = bijector::scalar_bijector_map::cauchit;
    else if (o.link.name == "cloglog") link = bijector::scalar_bijector_map::cloglog;
    else if (o.link.name == "loglog") link = bijector::scalar_bijector_map::loglog;
    else
      throw model_error(model_error_code::not_applicable, {},
                        "the compiled ordinal law has no link `" + o.link.name + "`");
    return law(dimension, o.type, link, o.reverse, 0.0);
  }
};

}  // namespace laplace::model::detail_register
