// The parameters of the components of a law, and the chain of the hidden states in the fields of row_recursion.
#include "lower_latent.hpp"
#include "name_list.hpp"

#include <laplace/engine/recursion_step.hpp>

#include <utility>
#include <variant>

namespace laplace::model::detail_lowering {

namespace {

std::string counted(const component_description& c) {
  return std::to_string(c.count) + (c.kind == component_kind::hidden_states ? " hidden states" : " latent classes");
}

// a constant alone, or a declared value that is one
bool is_constant(const model_content& m, const term_sum& sum) {
  if (sum.terms.size() != 1) return false;
  if (const auto* v = std::get_if<value_content>(&sum.terms.front().content)) return is_constant(m, m.values.at(v->value));
  return std::holds_alternative<intercept_content>(sum.terms.front().content);
}

std::string numbered(const std::string& name, int k) { return name + "[" + std::to_string(k) + "]"; }

}  // namespace

parameter_source source_of(const model_content& m, const described_parameter& p) {
  parameter_source out{p.name};
  const auto read = [&](const parameter_equation& e) {
    if (e.terms) out.terms = &*e.terms;
    if (e.link) out.link = &*e.link;
  };
  const auto component = [&](const parameter_description& d, bool own_coefficients) {
    const auto own = d.components.find(p.component);
    read(own != d.components.end() ? own->second : d.equation);
    if (own_coefficients || own != d.components.end()) out.equation = numbered(p.name, p.component);
  };
  switch (p.role) {
    case described_parameter_role::component_weight: component(m.component_weight, true); break;
    case described_parameter_role::initial_state: out.equation = numbered(p.name, p.component); break;
    case described_parameter_role::transition: {
      out.equation = p.name + "[" + std::to_string(p.component) + ", " + std::to_string(p.to) + "]";
      if (const auto at = m.transitions.find({p.component, p.to}); at != m.transitions.end()) out.terms = &at->second;
      break;
    }
    default: {
      auto at = m.parameters.find(p.name);
      if (at == m.parameters.end() && !p.bare_name.empty()) at = m.parameters.find(p.bare_name);
      if (at != m.parameters.end()) component(at->second, p.component > 0 && at->second.per_component);
    }
  }
  return out;
}

chain_plan plan_chain(const model_content& m) {
  chain_plan c;
  c.by_coordinate = true;
  for (const auto& [move, terms] : m.transitions) {
    if (is_constant(m, terms)) continue;
    c.by_coordinate = false;
    if (m.distrib->components->count == 2) continue;
    const std::string name = "transition[" + std::to_string(move.first) + ", " + std::to_string(move.second) + "]";
    throw model_error(model_error_code::unsupported_combination, {.parameter = name},
                      "equation of " + detail_names::quoted(name) + ": with " + counted(*m.distrib->components) +
                          " each move is a constant in this version",
                      "Leave the equation out, or use 2 hidden states");
  }
  return c;
}

namespace {

void check_limit(const component_description& c, const std::string& what, int needed, const std::string& things, int limit,
                 const char* remedy) {
  if (needed <= limit) return;
  throw model_error(model_error_code::capacity_exceeded, {},
                    what + " " + std::to_string(needed) + " " + things + ", " + std::to_string(c.count - 1) +
                        " of them for the probabilities of the " +
                        (c.kind == component_kind::hidden_states ? "states" : "classes") + ", and with " + counted(c) +
                        " the engine holds " + std::to_string(limit) + " in this version",
                    remedy);
}

}  // namespace

void check_latent_law(const component_description& c, int law) {
  check_limit(c, "the law has", law, "parameters", 8, "Use fewer components, or a law with fewer parameters");
}

void check_latent_predictors(const component_description& c, int predictors) {
  // the limits of build_row_model() for each kind; a chain of two states holds 4
  const bool wide = c.kind == component_kind::hidden_states && c.count > 2;
  check_limit(c, "the model needs", predictors, "linear predictors", wide ? 8 : 4,
              "Share a parameter between the components, or use fewer of them");
}

void write_chain(const chain_plan& c, std::vector<int> series, std::vector<double> order, engine::row_model_spec& s) {
  s.reduction.kind = engine::row_reduction_kind::recursion;
  engine::row_recursion& e = s.reduction.recursion;
  e.series = std::move(series), e.order = std::move(order);
  e.state_predictor = c.states.front();
  if (!c.start.empty()) e.start = engine::row_recursion_start::free;
  if (c.by_coordinate) {
    e.step = static_cast<int>(engine::recursion_step_kind::regime);
    e.filtered_predictors = c.states, e.step_slot = c.moves, e.start_slots = c.start;
  } else {
    e.step = static_cast<int>(engine::recursion_step_kind::regime2);
    e.step_value = c.moves;
    if (!c.start.empty()) e.start_slot = c.start.front();
  }
}

}  // namespace laplace::model::detail_lowering
