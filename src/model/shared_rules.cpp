// The rules of shared_rules.hpp.
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <variant>

namespace laplace::model::detail_shared {

chosen_basis choose_basis(const smooth_margin& said, bool surface) {
  const auto bad = [](const std::string& what, const char* remedy = "") {
    throw model_error(model_error_code::invalid_number, {}, what, remedy);
  };
  chosen_basis m{.basis = said.basis.value_or(smooth_basis::bspline)};
  if (said.dimension && *said.dimension < 2)
    bad("a basis of one function has no curve", "Give a dimension of at least 2");
  // of the differential operator whose square is penalized
  const int order = !said.penalty                                              ? 0
                    : said.penalty->kind == smooth_penalty_kind::derivative    ? said.penalty->order
                    : said.penalty->kind == smooth_penalty_kind::oscillator    ? 2 * said.penalty->harmonics
                                                                               : 2 * said.penalty->harmonics + 1;
  if (order > detail_validate::operator_order_limit)
    bad("its penalty is on an operator of order " + std::to_string(order) + ", and those of the library have order " +
        std::to_string(detail_validate::operator_order_limit) + " at most");
  const int usual = surface ? 5 : 10;
  if (m.basis == smooth_basis::fourier) {
    m.dimension = said.dimension.value_or(std::max(surface ? 5 : 11, 2 * ((order + 1) / 2) + 1));
    if (m.dimension % 2 == 0)
      bad("a Fourier basis has the constant and pairs of a sine and a cosine, so its dimension is odd, not " +
          std::to_string(m.dimension));
  } else if (m.basis == smooth_basis::legendre) {
    m.dimension = said.dimension.value_or(std::max(usual, order + 1));
    m.degree = m.dimension - 1;
  } else {
    const int degree = std::max(3, order);
    m.degree = said.degree.value_or(said.dimension ? std::min(degree, *said.dimension - 1) : degree);
    m.dimension = said.dimension.value_or(std::max(usual, m.degree + 2));
    if (m.degree > detail_validate::spline_degree_limit)
      bad("its pieces have degree " + std::to_string(m.degree) + ", and the splines of the library have degree " +
          std::to_string(detail_validate::spline_degree_limit) + " at most");
  }
  if (!said.penalty && m.basis != smooth_basis::fourier && m.degree < 1)
    bad("pieces of degree 0 have no derivative to penalize", "Give a degree of at least 1");
  m.penalty = said.penalty.value_or(derivative_penalty(m.basis == smooth_basis::fourier ? 2 : std::min(2, m.degree)));
  return m;
}

chosen_basis choose_value_basis(const smooth_of_term_options& said) {
  const smooth_basis kind = said.basis.value_or(smooth_basis::bspline);
  if (kind != smooth_basis::bspline && kind != smooth_basis::legendre)
    throw model_error(model_error_code::unsupported_combination, {},
                      "a smooth of a value of the model has a B-spline or a Legendre basis, not a periodic one, in this version");
  const chosen_basis m = choose_basis({said.basis, said.dimension, said.degree, said.penalty}, false);
  if (m.degree >= detail_validate::active_function_limit)
    throw model_error(model_error_code::capacity_exceeded, {},
                      "the basis has " + std::to_string(m.degree + 1) + " functions that are not zero at a point, and the engine holds " +
                          std::to_string(detail_validate::active_function_limit),
                      "Use a B-spline, or a smaller dimension");
  return m;
}

constant_use find_constant(const std::vector<const model_term*>& equation, const data_table& data) {
  constant_use use;
  std::set<std::string> spanned;  // numeric columns, and "" for the constant
  std::set<std::string> with_effect;
  for (const model_term* t : equation) {
    const auto held = [&](const auto& matches) {  // a held coefficient spans nothing
      return !t->held_values.empty() ||
             std::ranges::any_of(t->held_coefficients, [&](const auto& h) { return matches(h.first); });
    };
    if (std::holds_alternative<intercept_content>(t->content) && !held([](const std::string&) { return true; }))
      spanned.insert("");
    const auto* linear = std::get_if<linear_content>(&t->content);
    if (!linear) continue;
    for (const std::string& name : linear->columns) {
      with_effect.insert(name);
      if (data.kind(name) == column_kind::numeric && !held([&](const std::string& label) { return label == name; }))
        spanned.insert(name);
      if (data.kind(name) == column_kind::factor && linear->options.coding == factor_coding::full &&
          !held([&](const std::string& label) { return label.starts_with(name + "["); }))
        spanned.insert("");
    }
  }
  for (const model_term* t : equation) {
    const std::string* by = nullptr;
    if (const auto* s = std::get_if<smooth_content>(&t->content)) by = &s->options.by;
    if (const auto* s = std::get_if<tensor_smooth_content>(&t->content)) by = &s->options.by;
    if (!by) continue;
    const bool levels = !by->empty() && data.kind(*by) == column_kind::factor;
    if (levels || !spanned.insert(*by).second) use.without_constant.push_back(t);
    if (levels && !with_effect.contains(*by)) use.without_effect.push_back(t);
  }
  use.constant = spanned.contains("");
  return use;
}

void check_box_cox(const response_description& r, const distrib_description& law) {
  const auto refuse = [](const std::string& what) {
    throw model_error(model_error_code::unsupported_combination, {},
                      "a Box-Cox response with " + what + ": the law is that of the transform, whose scale moves with "
                      "`exponent`",
                      "Transform the column before the model, or leave the transform out");
  };
  if (!r.entry_column.empty() || !r.exit_column.empty()) refuse("a limit of the observed values by row");
  if (law.truncation) refuse("a truncated law");
  if (!law.atoms.empty()) refuse("a point of mass");
}

}  // namespace laplace::model::detail_shared
