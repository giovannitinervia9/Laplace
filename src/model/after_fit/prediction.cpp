// The parameters of the law on the rows of a fit and on new ones.
#include "correlations.hpp"
#include "coefficient_curvature.hpp"
#include "row_gradients.hpp"
#include "row_laws.hpp"
#include "../category_probabilities.hpp"

#include "../break_point_values.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::numbers;
using texts = std::vector<std::string>;

// the standard errors to compute, and from what; none: no gradients
struct asked_errors {
  covariance_kind kind = covariance_kind::with_criterion_uncertainty;
  std::optional<detail_fit::row_gradients> of{};
};

// `read` and `link` by parameter of `f.lowered`, on `rows` of a table of `count` rows; the other rows are NaN
result_table quantity_table(const fitted_model_data& f, std::vector<predicted_quantity> quantities,
                            std::int64_t count, const std::vector<std::int64_t>& rows, const std::vector<numbers>& read,
                            const std::vector<numbers>& link, const std::optional<asked_errors>& errors = {}) {
  if (quantities.empty()) quantities = {predicted_parameters()};
  const lowered_model& fitted = f.lowered;
  const std::vector<lowered_parameter> parameters = detail_fit::row_parameters(fitted);
  std::vector<result_column> columns;
  const auto on_all_rows = [&](const double* v, std::size_t n) {
    numbers all(static_cast<std::size_t>(count), detail_fit::nan);
    for (std::size_t i = 0; i < n; ++i) all[static_cast<std::size_t>(rows[i])] = v[i];
    return all;
  };
  const auto add = [&](std::string name, const numbers& v) { columns.push_back({std::move(name), on_all_rows(v.data(), v.size())}); };
  using weights_by_column = std::vector<std::vector<detail_fit::coefficient_weights>>;
  weights_by_column gradients;  // by column and row
  const bool with_errors = errors && errors->of;
  const auto differentiate = [&](std::size_t functions, const std::function<numbers(std::size_t)>& jacobian) {
    if (!with_errors) return;
    for (auto& of_rows : detail_fit::chain_of_rows(errors->of->read, functions, jacobian)) gradients.push_back(std::move(of_rows));
  };
  for (const predicted_quantity& q : quantities) {
    if (q.kind == predicted_quantity_kind::category_probabilities) {
      const std::vector<numbers> p = detail_fit::category_probabilities(fitted, read);
      for (std::size_t k = 0; k < p.size(); ++k) add("probability[" + fitted.response_coordinates[k] + "]", p[k]);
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
        add("correlation(" + pairs[p].first + ", " + pairs[p].second + ")", values[p]);
      differentiate(pairs.size(), [&](std::size_t i) { return detail_fit::correlation_derivatives(fitted, *matrix, read, i); });
      continue;
    }
    const bool natural = q.kind == predicted_quantity_kind::parameters;
    const std::vector<numbers> values = natural ? detail_fit::natural_values(parameters, read) : read;
    for (std::size_t p = 0; p < values.size(); ++p) {
      const std::string name = detail_fit::column_name(parameters[p]);
      add(natural ? name : "link(" + name + ")", natural || link[p].empty() ? values[p] : link[p]);
      if (with_errors && !natural) gradients.push_back(errors->of->link[p].empty() ? errors->of->read[p] : errors->of->link[p]);
    }
    if (natural)
      differentiate(values.size(), [&](std::size_t i) { return detail_fit::natural_derivatives(parameters, read, values, i); });
  }
  if (!errors) return result_table(std::move(columns));

  // one list of rows for all the columns, so that the curvature has one factor
  const std::size_t quantities_asked = columns.size(), used = rows.size();
  std::vector<detail_fit::coefficient_weights> all_rows;
  for (auto& of_rows : gradients) std::ranges::move(of_rows, std::back_inserter(all_rows));
  numbers error = detail_fit::standard_errors(f, all_rows, errors->kind);
  const bool joint = errors->kind == covariance_kind::with_criterion_uncertainty;
  texts because(used);
  for (std::size_t q = 0; q < error.size(); ++q) {
    std::string why;
    if (std::ranges::any_of(all_rows[q], [](const auto& w) { return std::isnan(w.second); }))
      why = errors->of->no_error_because[q % used];
    if (!why.empty()) error[q] = detail_fit::nan;
    else if (std::isnan(error[q]) && !std::isnan(std::get<numbers>(columns[q / used].values)[static_cast<std::size_t>(rows[q % used])]))
      why = f.certificate.state == certificate_state::not_converged ? "the fit has not converged"
            : joint && !detail_fit::has_criterion_uncertainty(f)
                ? "the fit lacks the uncertainty of the numbers on the criterion"
                : "a coefficient that the row reads has no standard error";
    if (because[q % used].empty()) because[q % used] = std::move(why);
  }
  for (std::size_t c = 0; c < quantities_asked; ++c)
    columns.push_back({columns[c].name + ".standard_error", on_all_rows(error.data() + c * used, error.empty() ? 0 : used)});
  texts text(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < used; ++i) text[static_cast<std::size_t>(rows[i])] = std::move(because[i]);
  columns.push_back({"covariance", texts(static_cast<std::size_t>(count), covariance_name(errors->kind))});
  columns.push_back({"no_error_because", std::move(text)});
  return result_table(std::move(columns));
}

}  // namespace

result_table fitted_model::fitted_value_table(const std::vector<predicted_quantity>& quantities) const {
  const fitted_model_data& f = *data_;
  std::vector<numbers> read;
  const std::vector<lowered_parameter> parameters = detail_fit::row_parameters(f.lowered);
  for (std::size_t p = 0; p < f.link_values.size(); ++p) {
    const std::string name = detail_fit::column_name(parameters[p]);
    const bool there = std::ranges::find(f.rows.columns(), name, &result_column::name) != f.rows.columns().end();
    read.push_back(there ? f.rows.numbers(name) : f.link_values[p]);
  }
  return quantity_table(f, quantities, f.data_rows, f.plan.rows, read, f.link_values);
}

result_table fitted_model::predict(const data_table& data, const prediction_request& request) const {
  const fitted_model_data& f = *data_;
  std::vector<std::string> names;
  for (const lowered_column& c : f.lowered.columns) names.push_back(c.name);
  std::vector<std::int64_t> rows = data.complete_rows(names);
  if (request.missing != missing_rule::drop_rows) rows = data.complete_rows({});  // the lowering names the first gap
  const std::size_t count = f.link_values.size();
  std::vector<numbers> read(count), link(count);
  std::optional<asked_errors> errors;
  if (request.standard_errors || request.covariance) errors = {detail_fit::error_kind(f, request.covariance)};
  if (rows.empty()) return quantity_table(f, request.quantities, data.rows(), rows, read, link, errors);

  const bool no_effects = request.effects == effect_reading::at_zero;
  numbers x = f.x;
  if (no_effects)
    for (const lowered_grouping& g : f.lowered.groupings)
      std::fill_n(x.begin() + g.first_coordinate, g.levels.size() * static_cast<std::size_t>(g.width), 0.0);
  try {
    lowered_model low = lower_new_rows(f.description, f.lowered, data, rows,
                                       no_effects ? new_level_rule::at_zero : request.new_levels);
    if (low.parameters != f.lowered.parameters)  // of a file that was changed
      throw std::invalid_argument("the parameters of the law are not those of the fit");
    const std::vector<int> subjects = low.spec.group;
    detail_fit::add_break_points(low, x, true);
    // the fit may have written its response in the windowed form, which is then the one to ask for
    const compiled_form_choice form =
        find_compiled_form(low.law, {.capabilities = f.form_request.capabilities, .windowed = low.windowed});
    // the law of a row alone: a class is drawn for each level, but its probabilities are those of the row's own weights
    low.spec.reduction = {}, low.spec.latent_classes = 0;
    if (low.spec.group_width == 0) low.spec.group.clear(), low.spec.n_groups = 0;  // levels without effects
    const int parameters = form.form.write_instance(low.law, low.spec.response_dimension, low.spec);
    engine::row_model model = engine::build_row_model(low.spec, parameters);
    engine::attach_law(model, *form.form.operations);
    const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(model, x);
    for (std::size_t i = 0; i < v.parameters.size(); ++i) read[i % count].push_back(v.parameters[i]);
    link = detail_fit::link_values_of_rows(low, x, v.parameters);
    if (errors) errors->of = detail_fit::gradients_of_rows(low, model, x, v.parameters, link, subjects, no_effects);
  } catch (const std::logic_error& e) {
    detail_fit::throw_engine_refusal(e.what(), &f.lowered, rows);
  }
  return quantity_table(f, request.quantities, data.rows(), rows, read, link, errors);
}

}  // namespace laplace::model
