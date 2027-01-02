// The parameters of the law on the rows of a fit and on new ones.
#include "correlations.hpp"
#include "coefficient_curvature.hpp"
#include "effect_spread.hpp"
#include "predictive_quantile.hpp"
#include "response_transform.hpp"
#include "row_gradients.hpp"
#include "row_laws.hpp"
#include "../category_probabilities.hpp"
#include "../engine_map.hpp"
#include "../name_list.hpp"
#include "../shared_rules.hpp"

#include "../break_point_values.hpp"
#include "../lower_plain.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::numbers;
using texts = std::vector<std::string>;

using weights_of_rows = std::vector<detail_fit::coefficient_weights>;

// What was asked, a column at a time, on the rows that are used.
struct quantity_columns {
  texts name;                             // the simulation errors last
  std::vector<numbers> value;             // by row
  std::vector<std::vector<char>> reads;   // the parameters that the column is a function of; none for a simulation error
  std::vector<char> bounded;              // whether the column is bounded, so that every mean of it exists
  std::vector<weights_of_rows> gradient;  // by row, in the coefficients; empty when it was not asked
  std::vector<std::string> no_error_because;  // by row: why a gradient is NaN
  std::vector<weights_of_rows> link;      // by parameter and then by row, when their covariances are needed
  texts link_name;                        // parameter names for link_covariance(<a>, <b>), when these are asked
  std::vector<std::pair<std::size_t, double>> predictive;  // the columns of predictive quantiles, with their probabilities
  std::optional<detail_fit::uncertain_laws> uncertain;     // for them, without the covariances
};

void refuse_quantity(const std::string& text, const std::string& remedy = {}) {
  throw model_error(model_error_code::not_applicable, {}, text, remedy);
}

bool asks_predictive_quantile(const std::vector<predicted_quantity>& quantities) {
  return std::ranges::any_of(
      quantities, [](const predicted_quantity& q) { return q.kind == predicted_quantity_kind::predictive_quantile; });
}

bool predicts_quantile_of_law(const std::vector<predicted_quantity>& quantities) {
  return std::ranges::any_of(quantities, [](const predicted_quantity& q) { return q.kind == predicted_quantity_kind::quantile; });
}

// The refusals of a quantile or a predictive one.
void check_quantile(const fitted_model_data& f, const predicted_quantity& q, const engine::unit_law_abilities& can,
                    const std::string& law = {}) {
  if (!(q.argument >= 0.0 && q.argument <= 1.0))
    throw model_error(model_error_code::invalid_number, {},
                      "a quantile needs a probability from 0 to 1, and this is " + detail_names::number_text(q.argument));
  if (!can.quantiles)
    refuse_quantity((law.empty() ? detail_names::quoted(f.lowered.law.name) : law) +
                    " is a law of several numbers, and has no quantiles");
}

// The laws of the rows for predictive_quantiles_of(), without the covariances of the parameters. `read` and `link` as in
// quantities_of(): a parameter with a link value varies on that scale, another as the law reads it.
detail_fit::uncertain_laws uncertain_laws_of(const fitted_model_data& f, const detail_fit::unit_laws& laws,
                                             const std::vector<lowered_parameter>& parameters,
                                             const std::vector<numbers>& read, const std::vector<numbers>& link) {
  constexpr double infinite = std::numeric_limits<double>::infinity();
  detail_fit::uncertain_laws out{.operations = laws.operations, .law = laws.law, .units = laws.units};
  const std::vector<described_parameter> known = described_parameters(f.lowered.law);
  for (std::size_t p = 0; p < parameters.size(); ++p) {
    const lowered_parameter& parameter = parameters[p];
    const bool mapped = !link[p].empty() && !parameter.free_scale;
    out.link.push_back(mapped ? detail_lowering::map_from_law(parameter) : identity_map());
    out.value.push_back(mapped ? link[p] : read[p]);
    const auto domain = std::ranges::find_if(known, [&](const described_parameter& d) {
      return (d.bare_name.empty() ? d.name : d.bare_name) == parameter.name;
    });
    const bool bounded = !parameter.free_scale && !detail_lowering::reads_log_odds(parameter) && domain != known.end() &&
                         !domain->circular;
    out.lower.push_back(bounded ? domain->lower : -infinite);
    out.upper.push_back(bounded ? domain->upper : infinite);
  }
  return out;
}

// The columns of a mean, a variance, a quantile or a probability; `add` takes a name, the numbers, and (when `slopes` is
// true) the derivatives of the column in the parameters as the law reads them, n x P by rows.
template <class Add>
void add_quantity_of_law(const fitted_model_data& f, const predicted_quantity& q, const detail_fit::unit_laws& laws,
                         const detail_fit::margin_laws* margin, const Add& add, bool slopes) {
  using enum predicted_quantity_kind;
  const auto n = static_cast<std::size_t>(laws.units.n_units);
  const std::size_t P = n > 0 ? laws.units.parameters.size() / n : 0;
  const engine::unit_law_abilities can = laws.operations->abilities();
  const std::string law =
      margin ? "`copula`: the margin of " + detail_names::quoted(margin->column) + ", " +
                   detail_names::quoted(margin->name) + ","
             : detail_names::quoted(f.lowered.law.name);
  if (q.kind == mean || q.kind == variance) {
    const numbers m = detail_fit::means_and_variances(f, laws, law);
    const numbers dm = slopes && can.moment_derivatives
                           ? laws.operations->unit_mean_and_variance_derivatives(laws.law, laws.units)
                           : numbers{};
    const std::vector<std::string> engine =
        margin ? std::vector<std::string>{margin->column} : detail_fit::engine_coordinates(f.lowered);
    const std::vector<std::string>& names =
        margin || f.lowered.response_coordinates.empty() ? engine : f.lowered.response_coordinates;
    const std::size_t d = engine.size();
    const std::string what = q.kind == mean ? "mean" : "variance";
    for (const std::string& name : names) {
      const auto k = static_cast<std::size_t>(std::ranges::find(engine, name) - engine.begin()) + (q.kind == mean ? 0 : d);
      numbers one(n), slope;
      for (std::size_t i = 0; i < n; ++i) one[i] = m[2 * d * i + k];
      if (slopes) {
        if (can.moment_derivatives) {
          slope.resize(n * P);
          for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < P; ++j) slope[i * P + j] = dm[i * 2 * d * P + k * P + j];
        } else {
          slope.assign(n * P, detail_fit::nan);
        }
      }
      add(name.empty() ? what : what + "(" + name + ")", one, slope);
    }
    return;
  }
  const std::string value = detail_names::number_text(q.argument);
  const std::string suffix = margin ? "(" + margin->column + ")" : std::string{};
  if (q.kind == quantile) {
    check_quantile(f, q, can, law);
    const numbers values = laws.operations->unit_quantiles(laws.law, laws.units, numbers(n, q.argument));
    const numbers slope =
        slopes ? laws.operations->unit_quantile_derivatives(laws.law, laws.units, numbers(n, q.argument)) : numbers{};
    add("quantile(" + value + ")" + suffix, values, slope);
    return;
  }
  if (const char* const name = detail_shared::transform_name(f.description.content().response->kind))
    refuse_quantity(std::string("a response with a ") + name + " transform has no probability of a bound in this version",
                    "Ask for a quantile, or for the parameters, which are those of the transformed response");
  if (std::isnan(q.argument))
    throw model_error(model_error_code::invalid_number, {}, "the bound of a probability is NaN");
  if (!can.log_probabilities) refuse_quantity(law + " is a law of several numbers, and has no probability of one bound");
  const numbers p = laws.operations->unit_log_probabilities(laws.law, laws.units, numbers(n, q.argument));
  numbers one(n);
  for (std::size_t i = 0; i < n; ++i) one[i] = std::exp(p[4 * i + 1]);
  const numbers slope =
      slopes ? laws.operations->unit_probability_derivatives(laws.law, laws.units, numbers(n, q.argument)) : numbers{};
  add("probability(<=" + value + ")" + suffix, one, slope);
}

// The exponent of the transform of a response: its value in each row, and its derivatives in the coefficients when asked.
struct exponent_of_rows {
  numbers value;
  weights_of_rows gradient;
};

// Quantiles `v` of the law and their derivatives in its parameters, `slope` (empty: not asked), become those of a transformed
// response; gives the derivatives of the quantiles in the exponent.
numbers to_scale_of_response(response_kind kind, const numbers& exponent, numbers& v, numbers& slope) {
  const std::size_t n = v.size(), P = n > 0 ? slope.size() / n : 0;
  numbers in_exponent(n);
  for (std::size_t i = 0; i < n; ++i) {
    const detail_fit::response_slopes d = detail_fit::slopes_of_response(kind, v[i], exponent[i]);
    for (std::size_t j = 0; j < P; ++j) slope[i * P + j] *= d.in_transform;
    in_exponent[i] = d.in_exponent;
    v[i] = detail_fit::response_of_transform(kind, v[i], exponent[i]);
  }
  return in_exponent;
}

// `read` and `link` by parameter of `f.lowered`. `data`: as laws_of_rows() takes it; not set: the trials of a multinomial are
// not known. `exponent`: of a transformed response; not set: a file without it.
quantity_columns quantities_of(const fitted_model_data& f, std::vector<predicted_quantity> quantities,
                               const std::vector<numbers>& read, const std::vector<numbers>& link,
                               const std::optional<std::vector<numbers>>& data,
                               const std::optional<detail_fit::row_gradients>& of = {}, bool link_covariances = false,
                               const std::optional<exponent_of_rows>& exponent = {}) {
  if (quantities.empty()) quantities = {predicted_parameters()};
  const response_kind kind = f.description.content().response->kind;
  const char* const transform = detail_shared::transform_name(kind);
  if (transform && predicts_quantile_of_law(quantities) && !exponent)
    refuse_quantity("the fit was saved by a version of the library that did not keep the exponent of each row",
                    "Ask for the quantile in a prediction on the data of the fit, or fit the model again");
  const lowered_model& fitted = f.lowered;
  const std::vector<lowered_parameter> parameters = detail_fit::row_parameters(fitted);
  quantity_columns out;
  if (of) out.no_error_because = of->no_error_because;
  const bool predicts = asks_predictive_quantile(quantities);
  // `parameters` also has the exponent of a transform of the response, last, which the law does not read
  for (std::size_t p = 0; p < read.size() && (link_covariances || predicts); ++p) {
    if (link_covariances) out.link_name.push_back(detail_fit::column_name(parameters[p]));
    if (of) out.link.push_back(of->link[p].empty() ? of->read[p] : of->link[p]);
  }
  const auto add = [&](std::string name, const numbers& v, std::vector<char> reads, bool bounded = false) {
    out.name.push_back(std::move(name)), out.value.push_back(v), out.reads.push_back(std::move(reads)),
        out.bounded.push_back(bounded ? 1 : 0);
  };
  const std::vector<char> all(read.size(), 1);
  const auto differentiate = [&](std::size_t functions, const std::function<numbers(std::size_t)>& jacobian) {
    if (of) std::ranges::move(detail_fit::chain_of_rows(of->read, functions, jacobian), std::back_inserter(out.gradient));
  };
  std::optional<detail_fit::unit_laws> laws;
  std::optional<std::vector<detail_fit::margin_laws>> margins;
  for (const predicted_quantity& q : quantities) {
    if (q.kind >= predicted_quantity_kind::mean) {
      const auto run = [&](const detail_fit::unit_laws& source, const detail_fit::margin_laws* margin) {
        const auto n = static_cast<std::size_t>(source.units.n_units);
        const std::size_t first = margin ? margin->first : 0;
        const std::size_t own = margin ? (n > 0 ? source.units.parameters.size() / n : 0) : read.size();
        std::vector<char> reads(read.size(), 0);
        std::fill_n(reads.begin() + static_cast<std::ptrdiff_t>(first), own, 1);
        add_quantity_of_law(
            f, q, source, margin,
            [&](std::string name, numbers v, numbers slope) {
              numbers in_exponent;  // of a quantile, which is all that a transformed response has here
              if (transform) in_exponent = to_scale_of_response(kind, exponent->value, v, slope);
              add(std::move(name), v, reads, q.kind == predicted_quantity_kind::probability_at_most);
              if (!of) return;
              const std::size_t P = read.size();
              differentiate(1, [&](std::size_t i) {
                numbers row(P, 0.0);
                for (std::size_t j = 0; j < own; ++j) row[first + j] = slope[i * own + j];
                return row;
              });
              weights_of_rows& col = out.gradient.back();
              for (std::size_t i = 0; i < in_exponent.size(); ++i)
                for (const auto& [j, w] : exponent->gradient[i]) col[i][j] += in_exponent[i] * w;
              const char* reason =
                  q.kind == predicted_quantity_kind::quantile
                      ? "the quantile does not change smoothly with the parameters: a law of counts, a point of mass "
                        "there, or an end of the range"
                      : q.kind == predicted_quantity_kind::probability_at_most
                            ? "the derivative of the probability has not converged"
                            : "the mean or the variance is infinite, does not exist, or its derivative has not converged";
              for (std::size_t i = 0; i < v.size(); ++i) {
                bool has_nan = false;
                for (std::size_t j = 0; j < own; ++j)
                  if (std::isnan(slope[i * own + j])) has_nan = true;
                if (!has_nan) continue;
                col[i] = {{0, detail_fit::nan}};
                if (out.no_error_because[i].empty()) out.no_error_because[i] = reason;
              }
            },
            of.has_value());
      };
      if (!fitted.law.margins.empty()) {
        if (q.kind == predicted_quantity_kind::predictive_quantile)
          refuse_quantity("`copula` is a law of several numbers, and has no predictive quantiles in this version",
                          "Ask for the quantiles at the estimates");
        if (!margins) margins = detail_fit::margins_of_rows(f, read);
        for (const detail_fit::margin_laws& m : *margins) run(m.laws, &m);
        continue;
      }
      if (!data)
        throw model_error(model_error_code::missing_statement, {},
                          "the mean of the counts needs the number of trials of each row, the data field `size` of the law",
                          "Add its column to the new data, or ask for the probabilities of the categories");
      if (!laws) laws = detail_fit::laws_of_rows(f, read, *data);
      if (q.kind == predicted_quantity_kind::predictive_quantile) {  // computed with the covariances, in quantity_table()
        if (transform)
          refuse_quantity(std::string("a response with a ") + transform + " transform has no predictive quantiles in this version",
                          "Ask for the quantile at the estimates");
        check_quantile(f, q, laws->operations->abilities());
        const auto n = static_cast<std::size_t>(laws->units.n_units);
        out.predictive.emplace_back(out.name.size(), q.argument);
        add("predictive_quantile(" + detail_names::number_text(q.argument) + ")", numbers(n, detail_fit::nan), all);
        if (of) out.gradient.emplace_back(n);
        if (!out.uncertain) out.uncertain = uncertain_laws_of(f, *laws, parameters, read, link);
        continue;
      }
      run(*laws, nullptr);
      continue;
    }
    if (q.kind == predicted_quantity_kind::category_probabilities) {
      const std::vector<numbers> p = detail_fit::category_probabilities(fitted, read);
      for (std::size_t k = 0; k < p.size(); ++k) add("probability[" + fitted.response_coordinates[k] + "]", p[k], all, true);
      differentiate(p.size(), [&](std::size_t i) { return detail_fit::category_probability_derivatives(fitted, read, p, i); });
      continue;
    }
    if (q.kind == predicted_quantity_kind::correlations) {
      const model_content& content = f.description.content();
      const std::optional<block_law_table> matrix =
          detail_fit::response_matrix(*content.distrib, content.response->columns);
      if (!matrix)
        throw model_error(model_error_code::not_applicable, {}, "the law of the response has no correlations");
      const auto pairs = detail_fit::correlation_pairs(*matrix);
      const std::vector<numbers> values = detail_fit::correlations_of_rows(fitted, *matrix, read);
      for (std::size_t p = 0; p < pairs.size(); ++p)
        add("correlation(" + pairs[p].first + ", " + pairs[p].second + ")", values[p], all, true);
      differentiate(pairs.size(), [&](std::size_t i) { return detail_fit::correlation_derivatives(fitted, *matrix, read, i); });
      continue;
    }
    const bool natural = q.kind == predicted_quantity_kind::parameters;
    const std::vector<numbers> values = natural ? detail_fit::natural_values(parameters, read) : read;
    const std::size_t n = values.size();
    const numbers slope = natural && n > 0 && !values.front().empty() ? detail_fit::natural_derivatives(parameters, read, values, 0)
                                                                      : numbers{};
    for (std::size_t p = 0; p < n; ++p) {
      const std::string name = detail_fit::column_name(parameters[p]);
      std::vector<char> reads(n, 0);
      for (std::size_t other = 0; other < n; ++other) reads[other] = other == p || (!slope.empty() && slope[p * n + other] != 0.0);
      add(natural ? name : "link(" + name + ")", natural || link[p].empty() ? values[p] : link[p], std::move(reads));
      if (of && !natural) out.gradient.push_back(of->link[p].empty() ? of->read[p] : of->link[p]);
    }
    if (natural) differentiate(n, [&](std::size_t i) { return detail_fit::natural_derivatives(parameters, read, values, i); });
  }
  return out;
}

// The columns on `rows` of a table of `count` rows; the other rows are NaN. With `kind` each has its standard error.
result_table quantity_table(const fitted_model_data& f, quantity_columns q, std::int64_t count,
                            const std::vector<std::int64_t>& rows, std::optional<covariance_kind> kind = {}) {
  std::vector<result_column> columns;
  const auto on_all_rows = [&](const double* v, std::size_t n) {
    numbers all(static_cast<std::size_t>(count), detail_fit::nan);
    for (std::size_t i = 0; i < n; ++i) all[static_cast<std::size_t>(rows[i])] = v[i];
    return all;
  };
  const auto add_values = [&] {
    for (std::size_t c = 0; c < q.name.size(); ++c)
      columns.push_back({q.name[c], on_all_rows(q.value[c].data(), q.value[c].size())});
  };
  if (!kind) {
    add_values();
    return result_table(std::move(columns));
  }
  const auto is_predictive = [&](std::size_t c) { return std::ranges::count(q.predictive, c, &std::pair<std::size_t, double>::first) > 0; };
  // the predictive quantiles need the variances too, and these are the pairs of a link value with itself
  const auto first_partner = [&](std::size_t a) { return q.predictive.empty() ? a + 1 : a; };

  // one list of rows for all the columns, so that the curvature has one factor
  const std::size_t used = rows.size();
  weights_of_rows all_rows;
  for (const weights_of_rows& of_column : q.gradient) std::ranges::copy(of_column, std::back_inserter(all_rows));
  const std::size_t grad_rows = all_rows.size();
  const auto combine = [](const detail_fit::coefficient_weights& a, const detail_fit::coefficient_weights& b, double sign) {
    detail_fit::coefficient_weights out = a;
    for (const auto& [k, v] : b) out[k] += sign * v;
    return out;
  };
  if (used > 0) {
    for (std::size_t a = 0; a < q.link.size(); ++a) {
      for (std::size_t b = first_partner(a); b < q.link.size(); ++b) {
        for (std::size_t i = 0; i < used; ++i) all_rows.push_back(combine(q.link[a][i], q.link[b][i], 1.0));
        for (std::size_t i = 0; i < used; ++i) all_rows.push_back(combine(q.link[a][i], q.link[b][i], -1.0));
      }
    }
  }
  numbers error = detail_fit::standard_errors(f, all_rows, *kind);
  const bool joint = *kind == covariance_kind::with_criterion_uncertainty;
  const auto missing_reason = [&](const detail_fit::coefficient_weights& w) {
    if (f.certificate.state == certificate_state::not_converged) return "the fit has not converged";
    if (f.plan.route == fit_route::break_points && !f.lowered.break_points.empty() && !f.lowered.groupings.empty()) {
      const int first = f.lowered.groupings.front().first_coordinate;
      if (std::ranges::any_of(w, [&](const auto& e) { return e.second != 0.0 && e.first >= first; }))
        return detail_fit::no_effect_covariance;
    }
    return joint && !detail_fit::has_criterion_uncertainty(f)
               ? "the fit lacks the uncertainty of the numbers on the criterion"
               : "a coefficient that the row reads has no standard error";
  };
  texts because(used);
  for (std::size_t e = 0; e < grad_rows; ++e) {
    if (is_predictive(e / used)) continue;
    std::string why;
    if (std::ranges::any_of(all_rows[e], [](const auto& w) { return std::isnan(w.second); })) why = q.no_error_because[e % used];
    if (!why.empty()) error[e] = detail_fit::nan;
    else if (std::isnan(error[e]) && !std::isnan(q.value[e / used][e % used])) why = missing_reason(all_rows[e]);
    if (because[e % used].empty()) because[e % used] = std::move(why);
  }
  std::vector<result_column> covariance_columns;
  const std::size_t P = q.link.size();
  numbers covariance(q.predictive.empty() ? 0 : used * P * P, detail_fit::nan);
  std::size_t pair = 0;
  for (std::size_t a = 0; a < std::max(P, q.link_name.size()); ++a) {
    for (std::size_t b = first_partner(a); b < std::max(P, q.link_name.size()); ++b, ++pair) {
      numbers cov(used, detail_fit::nan);
      const std::size_t sum_at = grad_rows + (2 * pair) * used;
      const std::size_t diff_at = sum_at + used;
      for (std::size_t i = 0; i < used; ++i) {
        const bool nan_w = std::ranges::any_of(all_rows[sum_at + i], [](const auto& w) { return std::isnan(w.second); }) ||
                           std::ranges::any_of(all_rows[diff_at + i], [](const auto& w) { return std::isnan(w.second); });
        if (nan_w) {
          if (because[i].empty() && !q.no_error_because.empty()) because[i] = q.no_error_because[i];
          continue;
        }
        const double sp = error[sum_at + i], sm = error[diff_at + i];
        if (std::isnan(sp) || std::isnan(sm)) {
          if (because[i].empty()) because[i] = missing_reason(std::isnan(sp) ? all_rows[sum_at + i] : all_rows[diff_at + i]);
          continue;
        }
        cov[i] = (sp * sp - sm * sm) / 4.0;
        if (!covariance.empty()) covariance[(i * P + a) * P + b] = covariance[(i * P + b) * P + a] = cov[i];
      }
      if (a != b && !q.link_name.empty())
        covariance_columns.push_back(
            {"link_covariance(" + q.link_name[a] + ", " + q.link_name[b] + ")", on_all_rows(cov.data(), cov.size())});
    }
  }
  if (q.uncertain && used > 0) {
    q.uncertain->covariance = std::move(covariance);
    for (const auto& [c, probability] : q.predictive) {
      detail_fit::predictive_quantiles found = detail_fit::predictive_quantiles_of(*q.uncertain, probability);
      q.value[c] = std::move(found.value);
      for (std::size_t i = 0; i < used; ++i)
        if (because[i].empty()) because[i] = std::move(found.because[i]);
    }
  }
  add_values();
  for (std::size_t c = 0; c < q.reads.size(); ++c)
    if (!is_predictive(c))
      columns.push_back({q.name[c] + ".standard_error", on_all_rows(error.data() + c * used, error.empty() ? 0 : used)});
  std::ranges::move(covariance_columns, std::back_inserter(columns));
  texts text(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < used; ++i) text[static_cast<std::size_t>(rows[i])] = std::move(because[i]);
  columns.push_back({"covariance", texts(static_cast<std::size_t>(count), covariance_name(*kind))});
  columns.push_back({"no_error_because", std::move(text)});
  return result_table(std::move(columns));
}

constexpr int averaging_draws = 4000;

// Whether the mean of a column over the law of the effects, and that of its square, are finite. An effect with a heavy tail
// behind a log link has no finite mean, and a mean over draws would not show it. Along the normal scores z = t R e_k, the most
// likely ones with z_k = t (scores_through() for a Student t copula), the column times exp(-t^2 / 2) falls for large t when the mean is finite.
// ponytail: one effect of a level at a time; a sum of several effects whose tails are heavy only together is not found
struct mean_existence {
  std::vector<std::vector<char>> above, below;  // by column and row: the mean is infinite on this side
  std::vector<std::vector<char>> square;        // the mean of the square is infinite
};

mean_existence existing_means(const detail_fit::effect_spread& spread, const std::vector<char>& drawn,
                              const std::function<quantity_columns(const std::vector<numbers>&, bool)>& at) {
  constexpr double tail_near = 25.0, tail_far = 35.0;
  constexpr double tail_step = (tail_far * tail_far - tail_near * tail_near) / 2.0;
  const std::size_t R = spread.reached.size(), rows = spread.covariance.size();
  std::vector<numbers> added(R, numbers(rows, 0.0));
  const quantity_columns zero = at(added, false);
  const std::size_t count = zero.name.size();
  mean_existence out{std::vector<std::vector<char>>(count, std::vector<char>(rows, 0)),
                     std::vector<std::vector<char>>(count, std::vector<char>(rows, 0)),
                     std::vector<std::vector<char>>(count, std::vector<char>(rows, 0))};
  std::size_t total_effects = 0;
  for (const std::vector<detail_fit::level_law>& laws : spread.laws) total_effects += laws.front().location.size();
  const auto evaluate = [&](const std::vector<detail_fit::level_law>& laws, std::size_t first, std::size_t k, double sign, double t) {
    const std::size_t n = laws.front().location.size();
    numbers level_effects;
    std::vector<numbers> effects(total_effects, numbers(1, 0.0));  // by effect: one for every row, or one for each
    for (std::size_t j = 0; j < n; ++j) effects[first + j].clear();
    for (const detail_fit::level_law& law : laws) {
      detail_fit::effects_at_scores(law, detail_fit::scores_through(law, k, sign * t), level_effects);
      for (std::size_t j = 0; j < n; ++j) effects[first + j].push_back(level_effects[j]);
    }
    for (std::size_t r = 0; r < R; ++r)
      for (std::size_t i = 0; i < rows; ++i) {
        added[r][i] = 0.0;
        for (const auto& [effect, multiplier] : spread.reads[i * R + r]) added[r][i] += multiplier * effects[effect][effects[effect].size() == 1 ? 0 : i];
      }
    return at(added, false);
  };
  std::size_t first = 0;
  for (const std::vector<detail_fit::level_law>& laws : spread.laws) {
    const std::size_t n = laws.front().location.size();
    for (std::size_t k = 0; k < n; ++k)
      for (const double sign : {-1.0, 1.0}) {
        const quantity_columns near = evaluate(laws, first, k, sign, tail_near);
        const quantity_columns far = evaluate(laws, first, k, sign, tail_far);
        for (std::size_t c = 0; c < count; ++c) {
          if (!drawn[c] || zero.bounded[c]) continue;
          for (std::size_t i = 0; i < rows; ++i) {
            const double q0 = zero.value[c][i], q25 = near.value[c][i], q35 = far.value[c][i];
            const double a = q25 - q0, b = q35 - q0;
            if (b == 0.0) continue;
            if (!std::isfinite(b) || !std::isfinite(a)) {
              if (std::isinf(q35))
                (q35 > 0.0 ? out.above[c][i] : out.below[c][i]) = 1;
              else
                out.above[c][i] = out.below[c][i] = 1;
              out.square[c][i] = 1;
              continue;
            }
            const double g =
                a == 0.0 ? std::numeric_limits<double>::infinity() : std::log(std::abs(b)) - std::log(std::abs(a));
            if (g >= tail_step) (b > 0.0 ? out.above[c][i] : out.below[c][i]) = 1;
            if (2.0 * g >= tail_step) out.square[c][i] = 1;
          }
        }
      }
    first += n;
  }
  return out;
}

// The means of the columns over the law of the effects. `at` gives the columns with numbers added to the linear predictors, by
// predictor and row, with their gradients or without. A column that reads one linear predictor with only Gaussian effects is
// an integral over one number; the others are means over draws, with `<column>.simulation_error`.
quantity_columns averaged(const lowered_model& low, const detail_fit::effect_spread& spread, bool gradients,
                          const std::function<quantity_columns(const std::vector<numbers>&, bool)>& at) {
  const std::size_t R = spread.reached.size(), rows = spread.covariance.size();
  std::vector<numbers> added(R, numbers(rows, 0.0));
  quantity_columns out = at(added, false);
  const std::size_t count = out.name.size();
  std::vector<char> drawn(count, 0);
  for (std::size_t c = 0; c < count; ++c) {
    std::vector<char> of_column(R, 0);
    for (std::size_t p = 0; p < out.reads[c].size(); ++p)
      if (out.reads[c][p]) {
        const std::vector<char> one = detail_fit::predictors_of_value(low.spec, low.spec.param_value[p]);
        for (std::size_t r = 0; r < R; ++r) of_column[r] = of_column[r] || (one[r] && spread.reached[r]);
      }
    bool non_gaussian = false;
    for (std::size_t r = 0; r < R; ++r)
      if (of_column[r] && spread.by_draws[r]) non_gaussian = true;
    drawn[c] = std::ranges::count(of_column, 1) > 1 || non_gaussian;
    std::ranges::fill(out.value[c], 0.0);
  }
  if (gradients) {
    out.gradient.assign(count, weights_of_rows(rows));
    out.no_error_because.assign(rows, "");
  }

  if (std::ranges::count(drawn, 0) > 0) {
    double largest = 0.0;
    for (const numbers& v : spread.covariance)
      for (std::size_t r = 0; r < R; ++r) largest = std::max(largest, std::sqrt(v[r * R + r]));
    numbers weight;
    const numbers node = detail_fit::averaging_nodes(largest, weight);
    for (std::size_t k = 0; k < node.size(); ++k) {
      if (weight[k] == 0.0) continue;
      for (std::size_t r = 0; r < R; ++r)
        for (std::size_t i = 0; i < rows; ++i) added[r][i] = node[k] * std::sqrt(spread.covariance[i][r * R + r]);
      const quantity_columns one = at(added, gradients);
      if (gradients)
        for (std::size_t i = 0; i < rows; ++i)
          if (out.no_error_because[i].empty()) out.no_error_because[i] = one.no_error_because[i];
      for (std::size_t c = 0; c < count; ++c)
        for (std::size_t i = 0; i < rows && !drawn[c]; ++i) {
          out.value[c][i] += weight[k] * one.value[c][i];
          if (gradients)
            for (const auto& [j, w] : one.gradient[c][i]) out.gradient[c][i][j] += weight[k] * w;
        }
    }
  }
  if (std::ranges::count(drawn, 1) == 0) return out;

  std::vector<numbers> factor, squares(count, numbers(rows, 0.0));
  for (const numbers& v : spread.covariance) factor.push_back(detail_fit::factor_of(v, R));
  std::mt19937_64 bits(20261227), others(20261230);  // the same draws at every call and for every row
  const auto normal = [](std::mt19937_64& state) {   // one normal number from two uniform ones
    const auto uniform = [&] { return (static_cast<double>(state() >> 11) + 0.5) * 0x1p-53; };
    const double radius = std::sqrt(-2.0 * std::log(uniform()));
    return radius * std::cos(2.0 * std::numbers::pi * uniform());
  };
  numbers z(R), z_law, level_effects;
  std::vector<numbers> effects_drawn;  // by effect: one for every row, or one for each
  for (int draw = 1; draw <= averaging_draws; ++draw) {
    for (double& v : z) v = normal(bits);
    effects_drawn.clear();
    for (const std::vector<detail_fit::level_law>& laws : spread.laws) {
      const std::size_t first = effects_drawn.size(), n = laws.front().location.size();
      effects_drawn.resize(first + n);
      z_law.resize(detail_fit::numbers_of_level(laws.front(), n));
      for (double& v : z_law) v = normal(others);
      for (const detail_fit::level_law& law : laws) {
        detail_fit::effects_of_level(law, z_law, level_effects);
        for (std::size_t j = 0; j < n; ++j) effects_drawn[first + j].push_back(level_effects[j]);
      }
    }
    for (std::size_t r = 0; r < R; ++r)
      for (std::size_t i = 0; i < rows; ++i) {
        added[r][i] = 0.0;
        for (std::size_t k = 0; k <= r; ++k) added[r][i] += factor[i][r * R + k] * z[k];
        for (const auto& [effect, multiplier] : spread.reads[i * R + r]) added[r][i] += multiplier * effects_drawn[effect][effects_drawn[effect].size() == 1 ? 0 : i];
      }
    const quantity_columns one = at(added, false);
    for (std::size_t c = 0; c < count; ++c)
      for (std::size_t i = 0; i < rows && drawn[c]; ++i) {
        const double step = one.value[c][i] - out.value[c][i];
        out.value[c][i] += step / draw;
        squares[c][i] += step * (one.value[c][i] - out.value[c][i]);
      }
  }
  const std::optional<mean_existence> existence =
      spread.laws.empty() ? std::nullopt : std::optional<mean_existence>(existing_means(spread, drawn, at));
  constexpr double infinite = std::numeric_limits<double>::infinity();
  for (std::size_t c = 0; c < count; ++c) {
    if (!drawn[c]) continue;
    for (double& v : squares[c]) v = std::sqrt(v / (averaging_draws - 1.0) / averaging_draws);
    for (std::size_t i = 0; i < rows; ++i) {
      const bool above = existence && existence->above[c][i];
      const bool below = existence && existence->below[c][i];
      const bool square = existence && existence->square[c][i];
      if (above || below) {
        out.value[c][i] = above && below ? detail_fit::nan : above ? infinite : -infinite;
        squares[c][i] = detail_fit::nan;
      } else if (square) {
        squares[c][i] = infinite;
      }
      if (!gradients) continue;
      out.gradient[c][i][0] = detail_fit::nan;
      if (out.no_error_because[i].empty() || above || below)
        out.no_error_because[i] =
            above || below
                ? "the mean over the law of the effects is infinite or does not exist"
                : square ? "the square of the quantity has no finite mean over the law of the effects, so its simulation error "
                           "is not known"
                         : "a mean over draws of the effects has no standard error in this version";
    }
    out.name.push_back(out.name[c] + ".simulation_error");
    out.value.push_back(std::move(squares[c]));
  }
  return out;
}

}  // namespace

result_table fitted_model::fitted_value_table(const std::vector<predicted_quantity>& quantities) const {
  const fitted_model_data& f = *data_;
  if (asks_predictive_quantile(quantities))
    refuse_quantity("a predictive quantile needs the covariances of the parameters of each row, and the fit does not keep the "
                    "explanatory variables",
                    "Ask for it in a prediction on the data of the fit");
  std::optional<exponent_of_rows> exponent;
  if (detail_shared::transform_name(f.description.content().response->kind) &&
      std::ranges::find(f.rows.columns(), f.lowered.parameters.back().name, &result_column::name) != f.rows.columns().end())
    exponent = exponent_of_rows{f.rows.numbers(f.lowered.parameters.back().name), {}};
  return quantity_table(
      f, quantities_of(f, quantities, detail_fit::parameters_of_fit(f), f.link_values, f.observed.data, {}, false, exponent),
      f.data_rows, f.plan.rows);
}

result_table fitted_model::predict(const data_table& data, const prediction_request& request) const {
  const fitted_model_data& f = *data_;
  std::vector<std::string> names;
  for (const lowered_column& c : f.lowered.columns) names.push_back(c.name);
  std::vector<std::int64_t> rows = data.complete_rows(names);
  if (request.missing != missing_rule::drop_rows) rows = data.complete_rows({});  // the lowering names the first gap
  const std::size_t count = f.link_values.size();
  std::vector<numbers> read(count), link(count);
  const bool averages = request.effects == effect_reading::averaged_over_law;
  std::optional<covariance_kind> kind;
  const bool predicts = asks_predictive_quantile(request.quantities);
  if (request.standard_errors || request.covariance || request.link_covariances || predicts)
    kind = detail_fit::error_kind(f, request.covariance);
  if (request.link_covariances && averages)
    throw model_error(model_error_code::not_applicable, {},
                      "the link values averaged over the law of the effects have no covariance matrix here",
                      "Ask for it with the effects at zero or at their estimates");
  if (predicts && averages)
    refuse_quantity("a predictive quantile with the effects averaged over their law is not in this version",
                    "Ask for it with the effects at zero or at their estimates");
  if (kind && averages) {
    if (request.covariance == covariance_kind::with_criterion_uncertainty)
      throw model_error(model_error_code::not_applicable, {},
                        "the standard error of a mean over the law of the effects takes that law as known in this version",
                        "Ask for the covariance of kind `conditional`");
    kind = covariance_kind::conditional;
  }
  if (averages)
    for (const predicted_quantity& q : request.quantities)
      if (q.kind == predicted_quantity_kind::variance || q.kind == predicted_quantity_kind::quantile)
        throw model_error(model_error_code::not_applicable, {},
                          "the mean of a variance or of a quantile over the law of the effects is not that of the response",
                          "Ask for the mean and for probabilities of bounds, or simulate the response with new effects");
  std::optional<std::vector<numbers>> of_law = detail_fit::trials_of(f, data, rows);
  if (rows.empty()) {
    if (of_law) of_law->resize(f.observed.data.size());
    return quantity_table(f, quantities_of(f, request.quantities, read, link, of_law, {}, request.link_covariances, exponent_of_rows{}),
                          data.rows(), rows, kind);
  }

  const bool no_effects = request.effects != effect_reading::conditional;
  numbers x = f.x;
  if (no_effects)
    for (const lowered_grouping& g : f.lowered.groupings)
      std::fill_n(x.begin() + g.first_coordinate, g.levels.size() * static_cast<std::size_t>(g.width), 0.0);
  quantity_columns columns;
  try {
    lowered_model low = averages ? detail_lowering::lower_rows_at_any_level(f.description, f.lowered, data, rows)
                                 : lower_new_rows(f.description, f.lowered, data, rows,
                                                  no_effects ? new_level_rule::at_zero : request.new_levels);
    if (low.parameters != f.lowered.parameters)  // of a file that was changed
      throw std::invalid_argument("the parameters of the law are not those of the fit");
    if (!detail_fit::counts_categories(f.lowered.law)) of_law = detail_fit::law_data(low);
    std::optional<detail_fit::effect_spread> spread;
    if (averages) spread = detail_fit::spread_of_effects(f, low, data, rows);
    const std::vector<int> subjects = low.spec.group;
    detail_fit::add_break_points(low, x, true);
    detail_fit::mean_effects means;
    if (!averages) means = detail_fit::effects_at_mean(f, low, data, rows, no_effects);
    detail_fit::add_offsets(low.spec, means.added);
    if (kind != covariance_kind::with_criterion_uncertainty) means.weight.clear();  // the law of the effects is taken as known
    const detail_fit::law_of_new_rows law = detail_fit::write_law_of_new_rows(f, low);
    const auto at = [&](bool gradients) {
      engine::row_model model = engine::build_row_model(low.spec, law.parameters);
      engine::attach_law(model, *law.form.form.operations);
      const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(model, x);
      for (numbers& of_parameter : read) of_parameter.clear();
      for (std::size_t i = 0; i < v.parameters.size(); ++i) read[i % count].push_back(v.parameters[i]);
      link = detail_fit::link_values_of_rows(low, x, v.parameters);
      std::optional<detail_fit::row_gradients> of;
      if (gradients) of = detail_fit::gradients_of_rows(low, model, x, v.parameters, link, subjects, no_effects, means.weight);
      std::optional<exponent_of_rows> exponent;
      if (low.spec.response_value >= 0 && predicts_quantile_of_law(request.quantities)) {
        const detail_fit::transform_exponent_rows rows_of(low);
        exponent = exponent_of_rows{rows_of.at(x), {}};
        if (gradients) exponent->gradient = rows_of.weights(x, subjects, no_effects, means.weight);
      }
      return quantities_of(f, request.quantities, read, link, of_law, of, request.link_covariances, exponent);
    };
    if (!averages) {
      columns = at(kind.has_value());
    } else {
      // ponytail: the engine's model is built again at every point; a View of the offsets to write into if it is slow
      std::vector<numbers> before = low.spec.offset;
      before.resize(static_cast<std::size_t>(low.spec.n_predictors));
      for (numbers& v : before) v.resize(rows.size(), 0.0);
      columns = averaged(low, *spread, kind.has_value(), [&](const std::vector<numbers>& added, bool gradients) {
        low.spec.offset = before;
        for (std::size_t r = 0; r < added.size(); ++r)
          for (std::size_t i = 0; i < rows.size(); ++i) low.spec.offset[r][i] += added[r][i];
        return at(gradients);
      });
    }
  } catch (const std::logic_error& e) {
    detail_fit::throw_engine_refusal(e.what(), &f.lowered, rows);
  }
  return quantity_table(f, columns, data.rows(), rows, kind);
}

}  // namespace laplace::model
