// From the scale of a Box-Cox or Yeo-Johnson transform back to that of the response. Private to src/model.
#pragma once

#include "row_gradients.hpp"

#include <laplace/model/description.hpp>

namespace laplace::model::detail_fit {

// The value h(u; e) of the response whose transform with exponent e is u. The transform reaches a bounded interval for some
// exponents, and the log-likelihood leaves to no response the probability that the law has outside: a u there gives the end of
// the response on that side, which is 0 or an infinity.
double response_of_transform(response_kind kind, double u, double exponent);

// The derivatives of h(u; e) in u and in e; NaN where h is an end of the response.
struct response_slopes {
  double in_transform = nan, in_exponent = nan;
};
response_slopes slopes_of_response(response_kind kind, double u, double exponent);

// The exponent of each row. `low` is a lowered model with such a response, its law written in its spec and its break-points
// added; it must outlive this.
class transform_exponent_rows {
 public:
  explicit transform_exponent_rows(const lowered_model& low);

  numbers at(const numbers& x) const;  // by row

  // The derivatives in the coefficients, by row; the arguments after `x` as for gradients_of_rows().
  std::vector<coefficient_weights> weights(const numbers& x, const std::vector<int>& subjects, bool effects_at_zero,
                                           const std::vector<std::vector<coefficient_weights>>& beside) const;

 private:
  lowered_model only_;  // the model whose one parameter is the exponent
  engine::row_model model_;
};

}  // namespace laplace::model::detail_fit
