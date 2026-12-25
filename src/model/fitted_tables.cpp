// The tables of a fit, and the functions of result_table and fitted_model.
#include "fit_setup.hpp"

#include "after_fit/row_laws.hpp"
#include "name_list.hpp"

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace laplace::model {

namespace detail_fit {

namespace {

using texts = std::vector<std::string>;

std::string component_name(const lowered_parameter& p) {
  return p.component > 0 ? p.name + "[" + std::to_string(p.component) + "]" : p.name;
}

struct table_writer {
  const fit_setup& s;
  const fit_outcome& o;
  const criterion_covariance& w;
  bool trusted;  // false: the search did not end well, and there are no standard errors
  std::set<int> boundary{o.boundary_index.begin(), o.boundary_index.end()};
  numbers estimate = o.x, error = numbers(o.x.size(), nan);
  texts state = texts(o.x.size(), "estimated");

  double error_of_u(std::size_t a) const {
    if (!trusted || w.entries.empty() || boundary.contains(static_cast<int>(a))) return nan;
    return std::sqrt(w.entries[a * (o.u.size() + 1)]);
  }

  void read_coordinates() {
    for (std::size_t j = 0; j < o.x.size(); ++j) {
      if (s.lowered.coordinates[j].negated) estimate[j] = 0.0 - estimate[j];
      if (!s.roles[j]) state[j] = "held";
      else if (o.at_kink[j]) state[j] = "at_kink";
      if (trusted && s.roles[j] == integrated) error[j] = std::sqrt(o.variance[j]);
    }
    for (const int j : o.undetermined) error[static_cast<std::size_t>(j)] = nan;
    for (std::size_t k = 0; k < s.on_criterion.size(); ++k) {
      const std::size_t a = s.penalties.coordinates.size() + k;
      const auto j = static_cast<std::size_t>(s.on_criterion[k]);
      error[j] = error_of_u(a);
      if (boundary.contains(static_cast<int>(a))) state[j] = "boundary";
    }
    for (std::size_t k = 0; k < s.centred.size(); ++k) {
      const centred_intercept& c = s.centred[k];
      const auto j = static_cast<std::size_t>(c.coordinate);
      for (const auto& [i, mean] : c.means) estimate[j] += mean * o.x[static_cast<std::size_t>(i)];
      if (std::isnan(error[j]) || k >= o.centred_variance.size()) continue;
      double v = o.centred_variance[k];
      const numbers& slope = o.centred_slope[k];
      if (!slope.empty() && w.entries.empty()) {
        error[j] = nan;
        continue;
      }
      for (std::size_t a = 0; a < slope.size(); ++a)
        for (std::size_t b = 0; b < slope.size(); ++b) v += slope[a] * w.entries.at(b * slope.size() + a) * slope[b];
      error[j] = std::sqrt(v);
    }
  }

  result_table coefficients(const std::vector<lowering_decision>& decisions) const {
    std::map<int, std::string> reason;  // of the coordinates that the lowering holds
    for (const lowering_decision& d : decisions)
      for (const int j : d.held) reason.emplace(j, d.text);
    texts equation, term, label, role, how, why;
    numbers value, errors;
    for (std::size_t j = 0; j < o.x.size(); ++j) {
      const lowered_coordinate& c = s.lowered.coordinates[j];
      value.push_back(estimate[j]), errors.push_back(error[j]), how.push_back(state[j]);
      equation.push_back(c.equation), term.push_back(c.term), label.push_back(c.label);
      role.push_back(!s.roles[j] ? "held" : s.roles[j] == integrated ? "integrated" : "on_criterion");
      const auto found = reason.find(static_cast<int>(j));
      why.push_back(s.roles[j] ? "" : found == reason.end() ? "The description holds it." : found->second);
    }
    return result_table({{"equation", equation}, {"term", term}, {"label", label}, {"estimate", value},
                         {"standard_error", errors}, {"role", role}, {"state", how}, {"held_because", why}});
  }

  result_table hyperparameters() const {
    texts equation, term, part, name, states, shared;
    numbers value, natural_error, free, free_error;
    for (const penalized_block& b : s.penalties.blocks)
      for (std::size_t k = 0; k < b.sources.size(); ++k) {
        const block_hyperparameter& h = b.table.hyperparameters[k];
        equation.push_back(b.equation), term.push_back(b.term), part.push_back(b.part), name.push_back(h.name);
        shared.push_back(h.setting.shared_name);
        const int a = b.sources[k].coordinate;
        if (a < 0) {
          value.push_back(b.sources[k].value.value_or(nan));
          free.push_back(hyperparameter_free_value(h, value.back()));
          natural_error.push_back(nan), free_error.push_back(nan);
          states.push_back("held");
          continue;
        }
        free.push_back(o.u[static_cast<std::size_t>(a)]);
        value.push_back(hyperparameter_natural_value(h, free.back()));
        free_error.push_back(error_of_u(static_cast<std::size_t>(a)));
        natural_error.push_back(free_error.back() * std::abs(hyperparameter_natural_derivative(h, free.back())));
        states.push_back(boundary.contains(a) ? "boundary" : "estimated");
      }
    return result_table({{"equation", equation}, {"term", term}, {"part", part}, {"name", name}, {"estimate", value},
                         {"standard_error", natural_error}, {"free_estimate", free}, {"free_standard_error", free_error},
                         {"state", states}, {"shared_name", shared}});
  }

  // A parameter is one number when its equation is a constant alone: no offset, no named value, no formula, no recursion.
  result_table constants(const model_description& model) const {
    const lowered_model& low = s.lowered;
    const bool vector = distrib_catalogue().entry(model.content().distrib->name).vector;
    std::set<std::string> locations;
    for (const described_parameter& p : described_parameters(
             *model.content().distrib, vector ? model.content().response->columns : texts{}))
      if (p.location) locations.insert(p.name);
    texts name, states;
    numbers value, errors;
    const auto add = [&](const std::string& called, double v, double e, const std::string& how) {
      if (std::ranges::find(name, called) != name.end()) return;  // the components share it
      name.push_back(called), value.push_back(v), errors.push_back(e), states.push_back(how);
    };
    for (std::size_t p = 0; p < low.parameters.size(); ++p) {
      const lowered_parameter& parameter = low.parameters[p];
      if (parameter.held) {
        add(parameter.name, *parameter.held, nan, "held");
        continue;
      }
      // the other parameters of a vector law and the shares have natural values that read several coordinates together
      if (parameter.link.name == "alr" || (vector && !locations.contains(parameter.name))) continue;
      const auto written = model.content().parameters.find(parameter.name);
      if (written != model.content().parameters.end()) {
        const auto own = written->second.components.find(parameter.component);
        const parameter_equation& e = own == written->second.components.end() ? written->second.equation : own->second;
        if (e.terms && e.terms->terms.size() > 1) continue;
      }
      std::vector<std::size_t> readers;
      for (std::size_t j = 0; j < low.coordinates.size(); ++j)
        if (std::ranges::find(low.coordinates[j].parameters, static_cast<int>(p)) != low.coordinates[j].parameters.end())
          readers.push_back(j);
      if (readers.size() != 1) continue;
      const std::size_t j = readers.front();
      const auto term = std::ranges::find_if(low.terms, [&](const lowered_term& t) {
        return t.grouping < 0 && t.first == static_cast<int>(j) && t.source &&
               std::holds_alternative<intercept_content>(t.source->content);
      });
      const std::string& equation = low.coordinates[j].equation;
      if ((equation != parameter.name && equation != component_name(parameter)) || term == low.terms.end()) continue;
      const natural_value v = link_value(parameter.link, estimate[j]);
      add(equation, v.value, error[j] * std::abs(v.derivative), state[j]);
    }
    return result_table({{"parameter", name}, {"estimate", value}, {"standard_error", errors}, {"state", states}});
  }
};

}  // namespace

void write_tables(const fit_setup& s, const fit_outcome& o, const criterion_covariance& w, fitted_model_data& d) {
  table_writer t{s, o, w, d.certificate.state != certificate_state::not_converged};
  t.read_coordinates();
  d.decisions = s.lowered.decisions;
  d.decisions.insert(d.decisions.end(), s.penalties.decisions.begin(), s.penalties.decisions.end());
  d.coefficients = t.coefficients(d.decisions);
  d.hyperparameters = t.hyperparameters();
  d.constants = t.constants(d.description);

  const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(s.model, o.x);
  const auto count = static_cast<std::size_t>(v.n_params);
  std::vector<result_column> columns{{"row", numbers()}};
  for (const std::int64_t r : d.plan.rows) std::get<numbers>(columns[0].values).push_back(static_cast<double>(r + 1));
  for (std::size_t p = 0; p < count; ++p) {
    const std::string& name = s.lowered.parameters.at(p).name;
    // those of the components come first, and the weights or the states after them
    if (s.lowered.law.components && (name == "component_weight" || name == "transition")) break;
    numbers one(v.log_density.size());
    for (std::size_t i = 0; i < one.size(); ++i) one[i] = v.parameters[i * count + p];
    columns.push_back({component_name(s.lowered.parameters[p]), std::move(one)});
  }
  columns.push_back({"log_density", v.log_density});
  d.rows = result_table(std::move(columns));
  d.link_values = link_values_of_rows(s.lowered, o.x, v.parameters);
}

}  // namespace detail_fit

// ---------------------------------------------------------------- result_table

result_table::result_table(std::vector<result_column> columns) : columns_(std::move(columns)) {
  std::set<std::string> names;
  const auto length = [](const result_column& c) { return std::visit([](const auto& v) { return v.size(); }, c.values); };
  for (const result_column& c : columns_) {
    if (!names.insert(c.name).second)
      throw model_error(model_error_code::duplicate_name, {.column = c.name},
                        "two columns of the table are called " + detail_names::quoted(c.name));
    if (length(c) != length(columns_.front()))
      throw model_error(model_error_code::length_mismatch, {.column = c.name},
                        "the column " + detail_names::quoted(c.name) + " has " + std::to_string(length(c)) +
                            " values and the first one " + std::to_string(length(columns_.front())));
  }
}

std::size_t result_table::row_count() const {
  return columns_.empty() ? 0 : std::visit([](const auto& v) { return v.size(); }, columns_.front().values);
}

const result_column& result_table::named(std::string_view column) const {
  std::vector<std::string> names;
  for (const result_column& c : columns_) {
    if (c.name == column) return c;
    names.push_back(c.name);
  }
  throw model_error(model_error_code::unknown_name, {.column = std::string(column)},
                    "there is no column " + detail_names::quoted(column) + "; the columns are " +
                        detail_names::listed_names(names, column));
}

const std::vector<std::string>& result_table::text(std::string_view column) const {
  const auto* v = std::get_if<std::vector<std::string>>(&named(column).values);
  if (!v)
    throw model_error(model_error_code::wrong_kind, {.column = std::string(column)},
                      "the column " + detail_names::quoted(column) + " has numbers", "Read it with `numbers()`");
  return *v;
}

const std::vector<double>& result_table::numbers(std::string_view column) const {
  const auto* v = std::get_if<std::vector<double>>(&named(column).values);
  if (!v)
    throw model_error(model_error_code::wrong_kind, {.column = std::string(column)},
                      "the column " + detail_names::quoted(column) + " has texts", "Read it with `text()`");
  return *v;
}

// ---------------------------------------------------------------- fitted_model

const result_table& fitted_model::coefficient_table() const { return data_->coefficients; }
const result_table& fitted_model::hyper_table() const { return data_->hyperparameters; }
const result_table& fitted_model::constant_parameter_table() const { return data_->constants; }
const result_table& fitted_model::row_table() const { return data_->rows; }
const fit_certificate& fitted_model::certificate() const { return data_->certificate; }
double fitted_model::conditional_log_likelihood() const { return data_->conditional_log_likelihood; }
const fitted_criterion& fitted_model::criterion() const { return data_->criterion; }
const model_description& fitted_model::description() const { return data_->description; }
const model_plan& fitted_model::plan() const { return data_->plan; }
const std::vector<lowering_decision>& fitted_model::lowering_decisions() const { return data_->decisions; }

fitted_likelihood fitted_model::log_likelihood() const {
  if (data_->criterion.kind == criterion_kind::laplace_marginal) return {likelihood_kind::marginal, -data_->criterion.value};
  return {likelihood_kind::conditional, data_->conditional_log_likelihood};
}

std::vector<start_value> start_from(const fitted_model& fit) {
  std::vector<start_value> out;
  const auto add = [&](const result_table& t, const char* label, const std::vector<std::string>* part) {
    for (std::size_t i = 0; i < t.row_count(); ++i) {
      if (t.text("state")[i] == "held") continue;
      const std::string prefix = part && !(*part)[i].empty() ? (*part)[i] + ", " : "";
      out.push_back({t.text("equation")[i], t.text("term")[i], prefix + t.text(label)[i], t.numbers("estimate")[i]});
    }
  };
  add(fit.coefficient_table(), "label", nullptr);
  add(fit.hyper_table(), "name", &fit.hyper_table().text("part"));
  return out;
}

}  // namespace laplace::model
