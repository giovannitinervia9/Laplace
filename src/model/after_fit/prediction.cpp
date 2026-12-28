// The parameters of the law on the rows of a fit and on new ones.
#include "correlations.hpp"
#include "coefficient_curvature.hpp"
#include "effect_spread.hpp"
#include "row_gradients.hpp"
#include "row_laws.hpp"
#include "../category_probabilities.hpp"
#include "../name_list.hpp"

#include "../break_point_values.hpp"
#include "../lower_plain.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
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
  std::vector<weights_of_rows> gradient;  // by row, in the coefficients; empty when it was not asked
  std::vector<std::string> no_error_because;  // by row: why a gradient is NaN
};

void refuse_quantity(const std::string& text, const std::string& remedy = {}) {
  throw model_error(model_error_code::not_applicable, {}, text, remedy);
}

// The columns of a mean, a variance, a quantile or a probability; `add` takes a name and the numbers.
template <class Add>
void add_quantity_of_law(const fitted_model_data& f, const predicted_quantity& q, const detail_fit::unit_laws& laws,
                         const Add& add) {
  using enum predicted_quantity_kind;
  const auto n = static_cast<std::size_t>(laws.units.n_units);
  if (q.kind == mean || q.kind == variance) {
    const numbers m = detail_fit::means_and_variances(f, laws);
    const std::vector<std::string> engine = detail_fit::engine_coordinates(f.lowered);
    const std::size_t d = engine.size();
    const std::string what = q.kind == mean ? "mean" : "variance";
    for (const std::string& name : f.lowered.response_coordinates.empty() ? engine : f.lowered.response_coordinates) {
      const auto k = static_cast<std::size_t>(std::ranges::find(engine, name) - engine.begin()) + (q.kind == mean ? 0 : d);
      numbers one(n);
      for (std::size_t i = 0; i < n; ++i) one[i] = m[2 * d * i + k];
      add(name.empty() ? what : what + "(" + name + ")", one);
    }
    return;
  }
  const std::string value = detail_names::number_text(q.argument), law = detail_names::quoted(f.lowered.law.name);
  if (f.description.content().response->kind == response_kind::box_cox)
    refuse_quantity("a response with a Box-Cox transform has no quantiles and no probabilities in this version",
                    "Ask for the parameters, which are those of the transformed response");
  const engine::unit_law_abilities can = laws.operations->abilities();
  if (q.kind == quantile) {
    if (!(q.argument >= 0.0 && q.argument <= 1.0))
      throw model_error(model_error_code::invalid_number, {}, "a quantile needs a probability from 0 to 1, and this is " + value);
    if (!can.quantiles) refuse_quantity(law + " is a law of several numbers, and has no quantiles");
    add("quantile(" + value + ")", laws.operations->unit_quantiles(laws.law, laws.units, numbers(n, q.argument)));
    return;
  }
  if (std::isnan(q.argument))
    throw model_error(model_error_code::invalid_number, {}, "the bound of a probability is NaN");
  if (!can.log_probabilities) refuse_quantity(law + " is a law of several numbers, and has no probability of one bound");
  const numbers p = laws.operations->unit_log_probabilities(laws.law, laws.units, numbers(n, q.argument));
  numbers one(n);
  for (std::size_t i = 0; i < n; ++i) one[i] = std::exp(p[4 * i + 1]);
  add("probability(<=" + value + ")", one);
}

// `read` and `link` by parameter of `f.lowered`. `data`: as laws_of_rows() takes it; not set: the trials of a multinomial are
// not known.
quantity_columns quantities_of(const fitted_model_data& f, std::vector<predicted_quantity> quantities,
                               const std::vector<numbers>& read, const std::vector<numbers>& link,
                               const std::optional<std::vector<numbers>>& data,
                               const std::optional<detail_fit::row_gradients>& of = {}) {
  if (quantities.empty()) quantities = {predicted_parameters()};
  const lowered_model& fitted = f.lowered;
  const std::vector<lowered_parameter> parameters = detail_fit::row_parameters(fitted);
  quantity_columns out;
  if (of) out.no_error_because = of->no_error_because;
  const auto add = [&](std::string name, const numbers& v, std::vector<char> reads) {
    out.name.push_back(std::move(name)), out.value.push_back(v), out.reads.push_back(std::move(reads));
  };
  const std::vector<char> all(read.size(), 1);
  const auto differentiate = [&](std::size_t functions, const std::function<numbers(std::size_t)>& jacobian) {
    if (of) std::ranges::move(detail_fit::chain_of_rows(of->read, functions, jacobian), std::back_inserter(out.gradient));
  };
  std::optional<detail_fit::unit_laws> laws;
  for (const predicted_quantity& q : quantities) {
    if (q.kind >= predicted_quantity_kind::mean) {
      if (!data)
        throw model_error(model_error_code::missing_statement, {},
                          "the mean of the counts needs the number of trials of each row, the data field `size` of the law",
                          "Add its column to the new data, or ask for the probabilities of the categories");
      if (!laws) laws = detail_fit::laws_of_rows(f, read, *data);
      add_quantity_of_law(f, q, *laws, [&](std::string name, const numbers& v) {
        add(std::move(name), v, all);
        if (!of) return;
        // ponytail: no standard error; it needs the derivatives of the moments and of the probabilities in the parameters
        out.gradient.push_back(weights_of_rows(v.size(), {{0, detail_fit::nan}}));
        for (std::string& why : out.no_error_because)
          if (why.empty()) why = "a mean, a variance, a quantile and a probability of a bound have no standard error in this version";
      });
      continue;
    }
    if (q.kind == predicted_quantity_kind::category_probabilities) {
      const std::vector<numbers> p = detail_fit::category_probabilities(fitted, read);
      for (std::size_t k = 0; k < p.size(); ++k) add("probability[" + fitted.response_coordinates[k] + "]", p[k], all);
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
        add("correlation(" + pairs[p].first + ", " + pairs[p].second + ")", values[p], all);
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
result_table quantity_table(const fitted_model_data& f, const quantity_columns& q, std::int64_t count,
                            const std::vector<std::int64_t>& rows, std::optional<covariance_kind> kind = {}) {
  std::vector<result_column> columns;
  const auto on_all_rows = [&](const double* v, std::size_t n) {
    numbers all(static_cast<std::size_t>(count), detail_fit::nan);
    for (std::size_t i = 0; i < n; ++i) all[static_cast<std::size_t>(rows[i])] = v[i];
    return all;
  };
  for (std::size_t c = 0; c < q.name.size(); ++c) columns.push_back({q.name[c], on_all_rows(q.value[c].data(), q.value[c].size())});
  if (!kind) return result_table(std::move(columns));

  // one list of rows for all the columns, so that the curvature has one factor
  const std::size_t used = rows.size();
  weights_of_rows all_rows;
  for (const weights_of_rows& of_column : q.gradient) std::ranges::copy(of_column, std::back_inserter(all_rows));
  numbers error = detail_fit::standard_errors(f, all_rows, *kind);
  const bool joint = *kind == covariance_kind::with_criterion_uncertainty;
  texts because(used);
  for (std::size_t e = 0; e < error.size(); ++e) {
    std::string why;
    if (std::ranges::any_of(all_rows[e], [](const auto& w) { return std::isnan(w.second); })) why = q.no_error_because[e % used];
    if (!why.empty()) error[e] = detail_fit::nan;
    else if (std::isnan(error[e]) && !std::isnan(q.value[e / used][e % used]))
      why = f.certificate.state == certificate_state::not_converged ? "the fit has not converged"
            : joint && !detail_fit::has_criterion_uncertainty(f)
                ? "the fit lacks the uncertainty of the numbers on the criterion"
                : "a coefficient that the row reads has no standard error";
    if (because[e % used].empty()) because[e % used] = std::move(why);
  }
  for (std::size_t c = 0; c < q.reads.size(); ++c)
    columns.push_back({q.name[c] + ".standard_error", on_all_rows(error.data() + c * used, error.empty() ? 0 : used)});
  texts text(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < used; ++i) text[static_cast<std::size_t>(rows[i])] = std::move(because[i]);
  columns.push_back({"covariance", texts(static_cast<std::size_t>(count), covariance_name(*kind))});
  columns.push_back({"no_error_because", std::move(text)});
  return result_table(std::move(columns));
}

constexpr int averaging_draws = 4000;

// A factor of a covariance matrix by rows, below the diagonal: a direction without variance has a column of zeros.
numbers factor_of(numbers v, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    const double before = v[j * n + j];
    for (std::size_t k = 0; k < j; ++k) v[j * n + j] -= v[j * n + k] * v[j * n + k];
    v[j * n + j] = v[j * n + j] > 1e-12 * before ? std::sqrt(v[j * n + j]) : 0.0;
    for (std::size_t i = j + 1; i < n; ++i) {
      for (std::size_t k = 0; k < j; ++k) v[i * n + j] -= v[i * n + k] * v[j * n + k];
      v[i * n + j] = v[j * n + j] > 0.0 ? v[i * n + j] / v[j * n + j] : 0.0;
    }
  }
  return v;
}

// The means of the columns over the Gaussian law of the effects. `at` gives the columns with numbers added to the linear
// predictors, by predictor and row, with their gradients or without. A column that reads one linear predictor with effects is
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
    drawn[c] = std::ranges::count(of_column, 1) > 1;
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
  for (const numbers& v : spread.covariance) factor.push_back(factor_of(v, R));
  std::mt19937_64 bits(20261227);  // the same draws at every call and for every row
  const auto uniform = [&] { return (static_cast<double>(bits() >> 11) + 0.5) * 0x1p-53; };
  numbers z(R);
  for (int draw = 1; draw <= averaging_draws; ++draw) {
    for (double& v : z) {  // one normal number from two uniform ones
      const double radius = std::sqrt(-2.0 * std::log(uniform()));
      v = radius * std::cos(2.0 * std::numbers::pi * uniform());
    }
    for (std::size_t r = 0; r < R; ++r)
      for (std::size_t i = 0; i < rows; ++i) {
        added[r][i] = 0.0;
        for (std::size_t k = 0; k <= r; ++k) added[r][i] += factor[i][r * R + k] * z[k];
      }
    const quantity_columns one = at(added, false);
    for (std::size_t c = 0; c < count; ++c)
      for (std::size_t i = 0; i < rows && drawn[c]; ++i) {
        const double step = one.value[c][i] - out.value[c][i];
        out.value[c][i] += step / draw;
        squares[c][i] += step * (one.value[c][i] - out.value[c][i]);
      }
  }
  for (std::size_t c = 0; c < count; ++c) {
    if (!drawn[c]) continue;
    out.name.push_back(out.name[c] + ".simulation_error");
    for (double& v : squares[c]) v = std::sqrt(v / (averaging_draws - 1.0) / averaging_draws);
    out.value.push_back(std::move(squares[c]));
    if (!gradients) continue;
    for (std::size_t i = 0; i < rows; ++i) {
      out.gradient[c][i][0] = detail_fit::nan;
      if (out.no_error_because[i].empty())
        out.no_error_because[i] = "a mean over draws of the effects has no standard error in this version";
    }
  }
  return out;
}

// The trials of a multinomial on new rows, which its lowering leaves out: the column of `size`, or one for a response that is
// a factor. Not set: no such column. Another law has none.
std::optional<std::vector<numbers>> trials_of(const fitted_model_data& f, const data_table& data,
                                              const std::vector<std::int64_t>& rows) {
  if (f.lowered.law.name != "multinomial") return std::vector<numbers>{};
  const response_description& r = *f.description.content().response;
  const auto field = r.fields.find("size");
  if (field == r.fields.end()) return std::vector<numbers>{numbers(rows.size(), 1.0)};
  if (!data.has_column(field->second)) return {};
  numbers all(static_cast<std::size_t>(data.rows())), out;
  data.read_column(field->second, all);
  for (const std::int64_t i : rows) out.push_back(all[static_cast<std::size_t>(i)]);
  return std::vector<numbers>{std::move(out)};
}

}  // namespace

result_table fitted_model::fitted_value_table(const std::vector<predicted_quantity>& quantities) const {
  const fitted_model_data& f = *data_;
  return quantity_table(f, quantities_of(f, quantities, detail_fit::parameters_of_fit(f), f.link_values, f.observed.data),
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
  if (request.standard_errors || request.covariance) kind = detail_fit::error_kind(f, request.covariance);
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
                          "Ask for the mean and for probabilities of bounds");
  std::optional<std::vector<numbers>> of_law = trials_of(f, data, rows);
  if (rows.empty()) {
    if (of_law) of_law->resize(f.observed.data.size());
    return quantity_table(f, quantities_of(f, request.quantities, read, link, of_law), data.rows(), rows, kind);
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
    if (f.lowered.law.name != "multinomial") of_law = detail_fit::law_data(low);
    std::optional<detail_fit::effect_spread> spread;
    if (averages) spread = detail_fit::spread_of_effects(f, low, rows.size());
    const std::vector<int> subjects = low.spec.group;
    detail_fit::add_break_points(low, x, true);
    // the fit may have written its response in the windowed form, which is then the one to ask for
    const compiled_form_choice form =
        find_compiled_form(low.law, {.capabilities = f.form_request.capabilities, .windowed = low.windowed});
    // the law of a row alone: a class is drawn for each level, but its probabilities are those of the row's own weights
    low.spec.reduction = {}, low.spec.latent_classes = 0;
    if (low.spec.group_width == 0) low.spec.group.clear(), low.spec.n_groups = 0;  // levels without effects
    const int parameters = form.form.write_instance(low.law, low.spec.response_dimension, low.spec);
    const auto at = [&](bool gradients) {
      engine::row_model model = engine::build_row_model(low.spec, parameters);
      engine::attach_law(model, *form.form.operations);
      const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(model, x);
      for (numbers& of_parameter : read) of_parameter.clear();
      for (std::size_t i = 0; i < v.parameters.size(); ++i) read[i % count].push_back(v.parameters[i]);
      link = detail_fit::link_values_of_rows(low, x, v.parameters);
      std::optional<detail_fit::row_gradients> of;
      if (gradients) of = detail_fit::gradients_of_rows(low, model, x, v.parameters, link, subjects, no_effects);
      return quantities_of(f, request.quantities, read, link, of_law, of);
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
