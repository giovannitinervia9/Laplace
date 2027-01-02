// The tables of a fit, and the functions of fitted_model.
#include "fit_setup.hpp"

#include "after_fit/response_transform.hpp"
#include "after_fit/row_laws.hpp"
#include "lower_latent.hpp"
#include "name_list.hpp"

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string_view>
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
  covariance_kind kind;  // of `error`; a fit with break-points has the conditional ones only
  std::set<int> boundary{o.boundary_index.begin(), o.boundary_index.end()};
  std::vector<numbers> equation_directions = [&] {
    std::vector<numbers> out;
    out.reserve(o.equation_ends.size());
    for (const equation_end& e : o.equation_ends) out.push_back(e.direction);
    return out;
  }();
  numbers estimate = o.x, error = numbers(o.x.size(), nan), conditional_error;
  texts state = texts(o.x.size(), "estimated");
  std::map<int, std::string> place_reason;  // by coordinate: why the place of a break-point has no step in the last fit

  double error_of_u(std::size_t a) const {
    if (!trusted || w.entries.empty() || boundary.contains(static_cast<int>(a)) || reaches_end(equation_directions, a)) return nan;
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
    for (const infinite_estimate& e : o.infinite) {
      const auto j = static_cast<std::size_t>(e.coordinate);
      error[j] = nan;
      state[j] = e.direction > 0 ? "to_plus_infinity" : "to_minus_infinity";
    }
    if (s.common_places)
      for (const common_place_search::place& p : s.common_places->places) {
        if (p.coordinate < 0) continue;
        const auto j = static_cast<std::size_t>(p.coordinate);
        estimate[j] = p.value;
        if (p.jump) state[j] = "between_values", place_reason[p.coordinate] = "Every place between two values of the column is the same fit.";
        if (p.at_limit) state[j] = "boundary", place_reason[p.coordinate] = "Its place is the last one that the search may reach.";
        else if (!p.located) state[j] = "not_located", place_reason[p.coordinate] = "The data do not locate it.";
      }
    for (const closed_component& c : o.closed)
      for (const int j : c.coordinates) error[static_cast<std::size_t>(j)] = nan, state[static_cast<std::size_t>(j)] = "boundary";
    for (std::size_t k = 0; k < o.centred.size(); ++k) {
      const centred_intercept& c = o.centred[k];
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
    conditional_error = error;
    if (kind == covariance_kind::with_criterion_uncertainty && !o.u.empty()) add_criterion_uncertainty();
  }

  // a positive effect is shown itself, not its logarithm; its error by the delta method
  void show_effects() {
    for (std::size_t j = 0; j < s.log_of_effect.size(); ++j) {
      if (!s.log_of_effect[j]) continue;
      estimate[j] = std::exp(estimate[j]);
      error[j] *= estimate[j], conditional_error[j] *= estimate[j];
    }
  }

  // the row of the derivative of the coefficients in u
  numbers slope_of(std::size_t j) const {
    numbers slope(o.u.size());
    for (std::size_t a = 0; a < slope.size(); ++a) slope[a] = o.mode_derivative[a * o.x.size() + j];
    return slope;
  }

  double form_of_u(const numbers& v, const numbers& z) const {  // v' W z
    double sum = 0.0;
    for (std::size_t a = 0; a < v.size(); ++a)
      for (std::size_t b = 0; b < v.size(); ++b) sum += v[a] * w.entries[b * v.size() + a] * z[b];
    return sum;
  }

  bool has_joint() const { return !w.entries.empty() && !o.mode_derivative.empty(); }

  // From the variances given u to those of P + J W J'. A coefficient on the criterion alone has its own already.
  void add_criterion_uncertainty() {
    if (!has_joint()) {
      std::ranges::fill(error, nan);
      return;
    }
    for (std::size_t j = 0; j < error.size(); ++j)
      if (!std::isnan(error[j]) && s.roles[j] == integrated) {
        const numbers slope = slope_of(j);
        error[j] = std::sqrt(o.variance[j] + form_of_u(slope, slope));
      }
    for (std::size_t k = 0; k < o.centred.size() && k < o.centred_variance.size(); ++k) {
      const auto j = static_cast<std::size_t>(o.centred[k].coordinate);
      if (std::isnan(error[j])) continue;
      numbers slope = slope_of(j);
      for (const auto& [i, mean] : o.centred[k].means) {
        const numbers one = slope_of(static_cast<std::size_t>(i));
        for (std::size_t a = 0; a < slope.size(); ++a) slope[a] += mean * one[a];
      }
      error[j] = std::sqrt(o.centred_variance[k] + form_of_u(slope, slope));
    }
  }

  result_table coefficients(const std::vector<lowering_decision>& decisions) const {
    std::map<int, std::string> reason = place_reason;  // and of the coordinates that the lowering holds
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
                         {"standard_error", errors}, {"covariance", texts(errors.size(), covariance_name(kind))},
                         {"role", role}, {"state", how}, {"held_because", why}});
  }

  result_table hyperparameters() const {
    texts equation, term, part, name, of_term, label, states, shared;
    numbers value, natural_error, free, free_error;
    for (const penalized_block& b : s.penalties.blocks)
      for (std::size_t k = 0; k < b.sources.size(); ++k) {
        const block_hyperparameter& h = b.table.hyperparameters[k];
        const hyperparameter_source& src = b.sources[k];
        if (!src.equation.empty()) {
          for (const equation_column& col : src.equation) {
            if (col.label.empty()) continue;
            equation.push_back(b.equation), term.push_back(b.term), part.push_back(b.part), name.push_back(h.name);
            of_term.push_back(col.term), label.push_back(col.label), shared.emplace_back();
            if (col.coordinate < 0) {
              value.push_back(col.value), free.push_back(col.value);
              natural_error.push_back(nan), free_error.push_back(nan);
              states.push_back("held");
              continue;
            }
            const auto a = static_cast<std::size_t>(col.coordinate);
            const double est = o.u[a], err = error_of_u(a);
            value.push_back(est), free.push_back(est);
            natural_error.push_back(err), free_error.push_back(err);
            states.push_back(reaches_end(equation_directions, a) ? "infinite" : boundary.contains(col.coordinate) ? "boundary" : "estimated");
          }
          continue;
        }
        equation.push_back(b.equation), term.push_back(b.term), part.push_back(b.part), name.push_back(h.name);
        of_term.emplace_back(), label.emplace_back(), shared.push_back(h.setting.shared_name);
        const int a = src.coordinate;
        if (a < 0) {
          value.push_back(src.value.value_or(nan));
          free.push_back(hyperparameter_free_value(h, value.back()));
          natural_error.push_back(nan), free_error.push_back(nan);
          states.push_back(h.setting.state == hyper_state::candidates ? "chosen" : "held");
          continue;
        }
        free.push_back(o.u[static_cast<std::size_t>(a)]);
        value.push_back(hyperparameter_natural_value(h, free.back()));
        free_error.push_back(error_of_u(static_cast<std::size_t>(a)));
        natural_error.push_back(free_error.back() * std::abs(hyperparameter_natural_derivative(h, free.back())));
        states.push_back(boundary.contains(a) ? "boundary" : "estimated");
      }
    return result_table({{"equation", equation}, {"term", term}, {"part", part}, {"name", name}, {"of_term", of_term},
                         {"label", label}, {"estimate", value}, {"standard_error", natural_error}, {"free_estimate", free},
                         {"free_standard_error", free_error}, {"state", states}, {"shared_name", shared}});
  }

  // A parameter is one number when its equation is a constant alone: no offset, no named value, no formula, no recursion.
  result_table constants(const model_description& model, covariance_kind of) const {
    const bool joint = of == covariance_kind::with_criterion_uncertainty;
    const numbers& coefficient_error = joint ? error : conditional_error;
    const lowered_model& low = s.lowered;
    const bool vector = distrib_catalogue().entry(model.content().distrib->name).vector;
    std::set<std::string> locations;
    for (const described_parameter& p : described_parameters(*model.content().distrib, low.response_coordinates))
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
      add(equation, v.value, coefficient_error[j] * std::abs(v.derivative), state[j]);
    }
    const auto is_mass = [](const lowered_parameter& p) { return p.link.name == "alr" && p.name.starts_with("mass_at_"); };
    if (low.law.components || std::ranges::any_of(low.parameters, is_mass)) {
      std::set<int> undetermined(o.undetermined.begin(), o.undetermined.end());
      for (const infinite_estimate& e : o.infinite) undetermined.insert(e.coordinate);
      const auto cov_of = [&](int i, int j) -> double {
        if (!trusted) return nan;
        const auto ui = static_cast<std::size_t>(i), uj = static_cast<std::size_t>(j);
        if (!s.roles[ui] || !s.roles[uj]) return 0.0;
        if (undetermined.contains(i) || undetermined.contains(j) || o.at_kink[ui] || o.at_kink[uj]) return nan;
        const double sign = low.coordinates[ui].negated != low.coordinates[uj].negated ? -1.0 : 1.0;
        if (joint && !o.u.empty()) {
          if (!has_joint()) return nan;
          const auto col = o.ratio_columns.find(i);
          const double given_u = s.roles[ui] != integrated || s.roles[uj] != integrated ? 0.0
                                 : col == o.ratio_columns.end()                         ? nan
                                                                                        : col->second[uj];
          return sign * (given_u + form_of_u(slope_of(ui), slope_of(uj)));
        }
        if (s.roles[ui] == on_criterion && s.roles[uj] == on_criterion) {
          if (w.entries.empty()) return nan;
          const auto pi = static_cast<std::size_t>(std::ranges::find(s.on_criterion, i) - s.on_criterion.begin());
          const auto pj = static_cast<std::size_t>(std::ranges::find(s.on_criterion, j) - s.on_criterion.begin());
          const std::size_t a = s.penalties.coordinates.size() + pi;
          const std::size_t b = s.penalties.coordinates.size() + pj;
          return sign * w.entries[b * o.u.size() + a];
        }
        if (s.roles[ui] == integrated && s.roles[uj] == integrated) {
          const auto col = o.ratio_columns.find(i);
          return col == o.ratio_columns.end() ? nan : sign * col->second[uj];
        }
        return nan;
      };
      // without `labels` the rows have the names of the equations, and the reference has none
      const auto add_ratio_set = [&](const std::vector<std::size_t>& params, texts labels, int reference_place) {
        const bool named = !labels.empty();
        std::vector<int> coords;
        coords.reserve(params.size());
        numbers ratios;
        ratios.reserve(params.size());
        for (const std::size_t p : params) {
          const lowered_parameter& param = low.parameters[p];
          described_parameter d;
          d.name = param.name, d.component = param.component, d.to = param.to;
          d.role = param.name == "component_weight" ? described_parameter_role::component_weight
                 : param.name == "transition"       ? described_parameter_role::transition
                 : is_mass(param)                   ? described_parameter_role::atom_mass
                                                    : described_parameter_role::initial_state;
          const detail_lowering::parameter_source src = detail_lowering::source_of(model.content(), d);
          if (src.terms && src.terms->terms.size() > 1) return;
          std::vector<std::size_t> readers;
          for (std::size_t j = 0; j < low.coordinates.size(); ++j)
            if (std::ranges::find(low.coordinates[j].parameters, static_cast<int>(p)) != low.coordinates[j].parameters.end())
              readers.push_back(j);
          if (readers.size() != 1) return;
          const std::size_t j = readers.front();
          const auto term = std::ranges::find_if(low.terms, [&](const lowered_term& t) {
            return t.grouping < 0 && t.first == static_cast<int>(j) && t.source &&
                   std::holds_alternative<intercept_content>(t.source->content);
          });
          if (term == low.terms.end()) return;
          coords.push_back(static_cast<int>(j));
          ratios.push_back(estimate[j]);
          if (!named) labels.push_back(low.coordinates[j].equation);
        }
        const std::size_t m = coords.size();
        numbers cov(m * m, nan);
        for (std::size_t c = 0; c < m; ++c)
          for (std::size_t b = 0; b < m; ++b) cov[c * m + b] = cov_of(coords[b], coords[c]);
        probability_estimates est = probabilities_of_ratios(ratios, cov);
        const bool all_held = std::ranges::all_of(coords, [&](int j) { return state[static_cast<std::size_t>(j)] == "held"; });
        const bool any_boundary =
            std::ranges::any_of(coords, [&](int j) { return state[static_cast<std::size_t>(j)] == "boundary"; });
        const std::string how = all_held ? "held" : any_boundary ? "boundary" : "estimated";
        if (all_held || any_boundary) std::ranges::fill(est.error, nan);
        for (int idx = 0; idx < static_cast<int>(labels.size()); ++idx) {
          const std::size_t at = idx == reference_place ? m
                               : idx < reference_place  ? static_cast<std::size_t>(idx)
                                                        : static_cast<std::size_t>(idx - 1);
          add(labels[static_cast<std::size_t>(idx)], est.value[at], est.error[at], how);
        }
      };
      const auto find_param = [&](std::string_view pname, int comp, int to) -> std::optional<std::size_t> {
        for (std::size_t p = 0; p < low.parameters.size(); ++p)
          if (low.parameters[p].name == pname && low.parameters[p].component == comp && low.parameters[p].to == to) return p;
        return std::nullopt;
      };
      std::map<int, std::vector<std::size_t>> masses;  // by component
      for (std::size_t p = 0; p < low.parameters.size(); ++p)
        if (is_mass(low.parameters[p])) masses[low.parameters[p].component].push_back(p);
      for (const auto& [component, params] : masses) add_ratio_set(params, {}, static_cast<int>(params.size()));
      const int K = low.law.components ? low.law.components->count : 0;
      if (K > 0 && low.law.components->kind != component_kind::hidden_states) {
        std::vector<std::size_t> params;
        texts labels;
        for (int k = 1; k < K; ++k)
          if (const auto p = find_param("component_weight", k, 0)) params.push_back(*p);
        for (int k = 1; k <= K; ++k) labels.push_back("component_weight[" + std::to_string(k) + "]");
        if (params.size() == static_cast<std::size_t>(K - 1)) add_ratio_set(params, labels, K - 1);
      } else if (K > 0) {
        for (int a = 1; a <= K; ++a) {
          std::vector<std::size_t> params;
          texts labels;
          for (int b = 1; b <= K; ++b) {
            labels.push_back("transition[" + std::to_string(a) + ", " + std::to_string(b) + "]");
            if (b == a) continue;
            if (const auto p = find_param("transition", a, b)) params.push_back(*p);
          }
          if (params.size() == static_cast<std::size_t>(K - 1)) add_ratio_set(params, labels, a - 1);
        }
        std::vector<std::size_t> initial;
        texts labels;
        for (int k = 1; k < K; ++k)
          if (const auto p = find_param("initial_state", k, 0)) initial.push_back(*p);
        for (int k = 1; k <= K; ++k) labels.push_back("initial_state[" + std::to_string(k) + "]");
        if (initial.size() == static_cast<std::size_t>(K - 1)) add_ratio_set(initial, labels, K - 1);
      }
    }
    return result_table({{"parameter", name}, {"estimate", value}, {"standard_error", errors},
                         {"covariance", texts(errors.size(), covariance_name(of))}, {"state", states}});
  }
};

}  // namespace

probability_estimates probabilities_of_ratios(const numbers& ratios, const numbers& covariance) {
  const std::size_t m = ratios.size();
  const std::size_t K = m + 1;
  double peak = 0.0;
  for (const double r : ratios)
    if (r > peak) peak = r;
  numbers p(K, 0.0);
  double total = 0.0;
  for (std::size_t a = 0; a < m; ++a) p[a] = std::exp(ratios[a] - peak), total += p[a];
  p[m] = std::exp(-peak), total += p[m];
  for (double& v : p) v /= total;

  numbers error(K, nan);
  if (covariance.size() == m * m) {
    for (std::size_t a = 0; a < K; ++a) {
      double var = 0.0;
      for (std::size_t c = 0; c < m; ++c) {
        const double dc = p[a] * ((a == c ? 1.0 : 0.0) - p[c]);
        for (std::size_t b = 0; b < m; ++b) {
          const double db = p[a] * ((a == b ? 1.0 : 0.0) - p[b]);
          var += db * dc * covariance[c * m + b];
        }
      }
      error[a] = var >= 0.0 ? std::sqrt(var) : (std::isnan(var) ? nan : 0.0);
    }
  }
  return {std::move(p), std::move(error)};
}

namespace {

// `first`, then a column for each of the `count` components from their probabilities by rows.
result_table probability_table(std::vector<result_column> first, const std::string& name, const numbers& by_rows, int count) {
  const auto K = static_cast<std::size_t>(count);
  for (std::size_t k = 0; k < K; ++k) {
    numbers one(by_rows.size() / K);
    for (std::size_t i = 0; i < one.size(); ++i) one[i] = by_rows[i * K + k];
    first.push_back({name + "[" + std::to_string(k + 1) + "]", std::move(one)});
  }
  return result_table(std::move(first));
}

// The logarithms of the probabilities of the latent classes in each row given the earlier rows of its level, in the
// order of the data. Stored as logarithms because the likelihood of a class along a long level underflows.
result_table earlier_class_weights(const lowered_model& lowered, const engine::row_model_spec& spec,
                                   const result_column& row, const engine::unit_law_values& v) {
  const int count = lowered.law.components->count;
  const auto K = static_cast<std::size_t>(count);
  const auto n = static_cast<std::size_t>(v.n_units);
  const auto P = static_cast<std::size_t>(v.n_params);
  const auto n_groups = static_cast<std::size_t>(spec.n_groups);
  numbers by_rows(n * K, nan);
  numbers running(n_groups * K, 0.0);
  std::vector<char> started(n_groups, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const auto g = static_cast<std::size_t>(spec.group[i]);
    double* const r = running.data() + g * K;
    if (!started[g]) {
      started[g] = 1;
      for (std::size_t k = 0; k + 1 < K; ++k) r[k] = v.parameters[i * P + P - (K - 1) + k];
      r[K - 1] = 0.0;
    }
    double m = r[0];
    bool any_nan = std::isnan(r[0]);
    for (std::size_t k = 1; k < K; ++k) {
      if (std::isnan(r[k])) any_nan = true;
      else if (r[k] > m) m = r[k];
    }
    if (any_nan || !std::isfinite(m)) {
      for (std::size_t k = 0; k < K; ++k) by_rows[i * K + k] = nan, r[k] = nan;
      continue;
    }
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) sum += std::exp(r[k] - m);
    const double T = m + std::log(sum);
    for (std::size_t k = 0; k < K; ++k) {
      const double lw = r[k] - T;
      by_rows[i * K + k] = lw;
      r[k] = lw + v.component_log_density[i * K + k];
    }
  }
  return probability_table({row}, "log_weight", by_rows, count);
}

std::vector<result_table> probability_tables(const lowered_model& lowered, const engine::row_model_spec& spec,
                                             const result_column& row, const engine::unit_law_values& v) {
  if (!lowered.law.components) return {};
  const component_description& c = *lowered.law.components;
  if (c.kind == component_kind::mixture)
    return {probability_table({row}, "component_probability", v.component_probability, c.count)};
  if (c.kind == component_kind::latent_classes) {
    const auto g = std::ranges::find(lowered.groupings, c.by, &lowered_grouping::factor);
    return {probability_table({{"grouping", texts(g->levels.size(), g->factor)}, {"level", g->levels}},
                              "component_probability", v.class_probability, c.count),
            earlier_class_weights(lowered, spec, row, v)};
  }
  std::vector<result_table> out;  // in the order of state_information
  for (const numbers* p : {&v.state_probability, &v.component_probability, &v.component_weight})
    out.push_back(probability_table({row}, "state_probability", *p, c.count));
  return out;
}

}  // namespace

void write_tables(const fit_setup& s, const fit_outcome& o, const criterion_covariance& w, fitted_model_data& d) {
  const covariance_kind kind = d.plan.route == fit_route::break_points ? covariance_kind::conditional
                                                                       : covariance_kind::with_criterion_uncertainty;
  table_writer t{s, o, w, d.certificate.state != certificate_state::not_converged, kind};
  t.read_coordinates();
  t.show_effects();
  d.decisions = s.lowered.decisions;
  d.decisions.insert(d.decisions.end(), s.penalties.decisions.begin(), s.penalties.decisions.end());
  d.coefficients = t.coefficients(d.decisions);
  d.hyperparameters = t.hyperparameters();
  d.constants = t.constants(d.description, kind);
  d.conditional_errors = t.conditional_error;
  d.constant_conditional_errors = t.constants(d.description, covariance_kind::conditional).numbers("standard_error");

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
  if (s.lowered.spec.response_value >= 0)  // the exponent of the transform of the response, which the law does not read
    columns.push_back({s.lowered.parameters.back().name, transform_exponent_rows(s.lowered).at(o.x)});
  columns.push_back({"log_density", v.log_density});
  for (result_column& c : recursion_coefficients_of_rows(s.lowered, o.x)) columns.push_back(std::move(c));
  d.probabilities = probability_tables(s.lowered, s.lowered.spec, columns[0], v);
  d.rows = result_table(std::move(columns));
  d.link_values = link_values_of_rows(s.lowered, o.x, v.parameters);
  d.observed = observed_of(s.lowered, v.transformed_response);
}

}  // namespace detail_fit

// ---------------------------------------------------------------- fitted_model

std::string covariance_name(covariance_kind kind) {
  return kind == covariance_kind::conditional ? "conditional" : "with_criterion_uncertainty";
}

namespace {

// a table of the fit with the standard errors of a kind
result_table with_errors(const fitted_model_data& f, const result_table& table, const std::vector<double>& conditional,
                         covariance_kind kind) {
  if (kind == covariance_kind::with_criterion_uncertainty) {
    refuse_break_points(f, "a standard error with the uncertainty of the numbers on the criterion",
                        "Ask for the covariance of kind `conditional`: every coefficient shared by the subjects is estimated "
                        "together with the hyperparameters");
    return table;
  }
  std::vector<result_column> columns = table.columns();
  for (result_column& c : columns) {
    if (c.name == "standard_error") c.values = conditional;
    if (c.name == "covariance") c.values = std::vector<std::string>(conditional.size(), covariance_name(kind));
  }
  return result_table(std::move(columns));
}

}  // namespace

const result_table& fitted_model::coefficient_table() const { return data_->coefficients; }
result_table fitted_model::coefficient_table(covariance_kind kind) const {
  return with_errors(*data_, data_->coefficients, data_->conditional_errors, kind);
}
result_table fitted_model::constant_parameter_table(covariance_kind kind) const {
  return with_errors(*data_, data_->constants, data_->constant_conditional_errors, kind);
}
const result_table& fitted_model::hyper_table() const { return data_->hyperparameters; }
const result_table& fitted_model::constant_parameter_table() const { return data_->constants; }
const result_table& fitted_model::row_table() const { return data_->rows; }
const result_table& fitted_model::subject_break_points() const { return data_->subject_break_points; }
const result_table& fitted_model::break_point_table() const { return data_->break_points; }
const result_table& fitted_model::selection_table() const { return data_->candidates; }
const result_table& fitted_model::selection_coefficient_table() const { return data_->candidate_coefficients; }
const std::optional<selection_summary>& fitted_model::selection() const { return data_->selection; }
const fit_certificate& fitted_model::certificate() const { return data_->certificate; }
double fitted_model::conditional_log_likelihood() const { return data_->conditional_log_likelihood; }
const fitted_criterion& fitted_model::criterion() const { return data_->criterion; }
const model_description& fitted_model::description() const { return data_->description; }
const model_plan& fitted_model::plan() const { return data_->plan; }
const std::vector<lowering_decision>& fitted_model::lowering_decisions() const { return data_->decisions; }

fitted_likelihood fitted_model::log_likelihood() const {
  if (data_->criterion.kind == criterion_kind::laplace_marginal)
    return {data_->criterion.options.integral_points > 0 ? likelihood_kind::marginal_numerical : likelihood_kind::marginal,
            data_->criterion.free_part_constant - data_->criterion.value};
  if (data_->plan.route == fit_route::break_points)
    return {likelihood_kind::marginal_numerical, -data_->criterion.value};
  return {likelihood_kind::conditional, data_->conditional_log_likelihood};
}

std::vector<start_value> start_from(const fitted_model& fit) {
  std::vector<start_value> out;
  const auto add = [&](const result_table& t, const char* label, const std::vector<std::string>* part,
                       const std::vector<std::string>* suffix) {
    for (std::size_t i = 0; i < t.row_count(); ++i) {
      if (t.text("state")[i] == "held" || t.text("state")[i] == "chosen") continue;
      const std::string prefix = part && !(*part)[i].empty() ? (*part)[i] + ", " : "";
      const std::string tail = suffix && !(*suffix)[i].empty() ? ": " + (*suffix)[i] : "";
      out.push_back({t.text("equation")[i], t.text("term")[i], prefix + t.text(label)[i] + tail, t.numbers("estimate")[i]});
    }
  };
  add(fit.coefficient_table(), "label", nullptr, nullptr);
  add(fit.hyper_table(), "name", &fit.hyper_table().text("part"), &fit.hyper_table().text("label"));
  return out;
}

}  // namespace laplace::model
