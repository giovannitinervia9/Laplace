// The recursion driven by scores of a description: which step of the engine it is, what that step cannot hold, on which
// scale its coefficients are, and the fields of row_recursion.
#include "lower_nonlinear.hpp"
#include "lower_recursion.hpp"
#include "name_list.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <set>
#include <utility>
#include <variant>

namespace laplace::model::detail_lowering {

using detail_names::quoted;
using engine::recursion_step_kind;

namespace {

// the capacities that build_row_model() enforces for a recursion
constexpr int predictor_limit = 4, short_lag_limit = 4, coefficient_limit = 16, state_limit = 8;

std::vector<int> sorted_lags(const std::map<std::string, std::vector<int>>& lags, const std::string& own) {
  const auto at = lags.find(own);
  std::vector<int> l = at == lags.end() ? std::vector<int>{1} : at->second;
  std::ranges::sort(l);
  return l;
}

bool first_lags(const std::vector<int>& sorted) {  // 1, 2, ..., as many as there are
  for (std::size_t k = 0; k < sorted.size(); ++k)
    if (sorted[k] != static_cast<int>(k) + 1) return false;
  return !sorted.empty();
}

std::string lag_text(const std::vector<int>& lags) {
  std::string t;
  for (std::size_t k = 0; k < lags.size(); ++k)
    t += (k == 0 ? "" : k + 1 == lags.size() ? " and " : ", ") + std::to_string(lags[k]);
  return t;
}

// the terms of an equation, each value read being replaced by its own
std::vector<const model_term*> expanded(const model_content& m, const term_sum& sum) {
  std::vector<const model_term*> terms;
  for (const model_term& t : sum.terms)
    if (const auto* v = std::get_if<value_content>(&t.content))
      std::ranges::copy(expanded(m, m.values.at(v->value)), std::back_inserter(terms));
    else
      terms.push_back(&t);
  return terms;
}

bool is_constant(const model_content& m, const step_coefficient& c) {
  if (!c.equation) return true;
  const std::vector<const model_term*> terms = expanded(m, *c.equation);
  return terms.size() == 1 && std::holds_alternative<intercept_content>(terms.front()->content);
}

std::string coefficient_name(bool of_level, const std::string& source, int lag) {
  return (of_level ? "xi[" : "kappa[") + (source.empty() ? "" : source + ", ") + std::to_string(lag) + "]";
}

class recursion_reader {
 public:
  recursion_reader(const model_content& m, const std::vector<lowered_parameter>& parameters, std::vector<int> predictors)
      : m_(m), parameters_(parameters) {
    r_.predictors = std::move(predictors);
  }

  void read(const score_driven_content& c, int parameter) {
    const score_driven_options& o = c.options;
    recursion_level level;
    const std::string& own = parameters_[static_cast<std::size_t>(parameter)].name;
    level.score_of[own].resize(static_cast<std::size_t>(o.score_lags.value_or(1)));
    level.level_of[own].resize(static_cast<std::size_t>(o.state_lags.value_or(1)));
    for (std::vector<int>* lags : {&level.score_of[own], &level.level_of[own]}) std::iota(lags->begin(), lags->end(), 1);
    r_.order = o.order, r_.series = o.series, r_.scaling = o.scaling;
    r_.levels.push_back({.parameter = parameter, .predictor = predictor_of(parameter, parameter),
                         .name = own, .start = o.start ? &*o.start : nullptr});
    add_coefficients({&level}, {&c.coefficients});
  }

  void read(const score_driven_recursion& d) {
    r_.order = d.order, r_.series = d.series, r_.scaling = d.scaling;
    std::vector<const recursion_level*> levels;
    std::vector<const std::map<std::string, term_sum>*> equations;
    for (std::size_t p = 0; p < parameters_.size(); ++p) {
      const auto at = d.levels.find(parameters_[p].name);
      if (at == d.levels.end()) continue;
      const recursion_level& l = at->second;
      const std::optional<recursion_start>& start = l.start ? l.start : d.start;
      r_.levels.push_back({.parameter = static_cast<int>(p), .predictor = predictor_of(static_cast<int>(p), static_cast<int>(p)), .name = at->first,
                           .inside = l.inside.terms.empty() ? nullptr : &l.inside, .start = start ? &*start : nullptr});
      levels.push_back(&l);
      equations.push_back(&l.coefficients);
    }
    add_coefficients(levels, equations);
  }

  recursion_plan finish(int predictors) {
    choose_start();
    find_stationary();
    choose_step(predictors);
    refuse_predictors(predictors);
    check_scales();
    return std::move(r_);
  }

 private:
  // the predictor to which a level adds its state, and of which a score is the derivative
  int predictor_of(int parameter, int level) const {
    const int predictor = r_.predictors[static_cast<std::size_t>(parameter)];
    const std::string& name = parameters_[static_cast<std::size_t>(parameter)].name;
    const std::string& of = parameters_[static_cast<std::size_t>(level)].name;
    if (predictor < 0)
      refuse_recursion(model_error_code::unsupported_combination, of, {},
                       "it needs the score of " + quoted(name) + ", whose equation has no term linear in its coefficients",
                       "Add a constant to the equation of " + quoted(name));
    for (std::size_t p = 0; p < parameters_.size(); ++p)
      if (static_cast<int>(p) != parameter && r_.predictors[p] == predictor)
        refuse_recursion(model_error_code::unsupported_combination, of, {},
                         "it needs the score of " + quoted(name) + ", whose linear terms are also those of " +
                             quoted(parameters_[p].name) + ", so the two scores are one");
    return predictor;
  }

  void add_coefficients(const std::vector<const recursion_level*>& levels,
                        const std::vector<const std::map<std::string, term_sum>*>& equations) {
    const auto add = [&](std::size_t k, int source, bool of_level, const std::vector<int>& lags) {
      const bool own = r_.levels[k].parameter == source;
      predictor_of(source, r_.levels[k].parameter);
      for (const int lag : lags) {
        step_coefficient c{.name = coefficient_name(of_level, own ? "" : parameters_[static_cast<std::size_t>(source)].name, lag),
                           .level = k, .source = source, .of_level = of_level, .lag = lag};
        if (const auto at = equations[k]->find(c.name); at != equations[k]->end()) c.equation = &at->second;
        r_.coefficients.push_back(std::move(c));
      }
    };
    for (std::size_t k = 0; k < levels.size(); ++k) {
      add(k, r_.levels[k].parameter, false, sorted_lags(levels[k]->score_of, r_.levels[k].name));
      add(k, r_.levels[k].parameter, true, sorted_lags(levels[k]->level_of, r_.levels[k].name));
    }
    for (const bool of_level : {false, true})
      for (std::size_t k = 0; k < levels.size(); ++k)
        for (std::size_t p = 0; p < parameters_.size(); ++p) {
          const auto& drivers = of_level ? levels[k]->level_of : levels[k]->score_of;
          if (static_cast<int>(p) != r_.levels[k].parameter && drivers.contains(parameters_[p].name))
            add(k, static_cast<int>(p), of_level, sorted_lags(drivers, parameters_[p].name));
        }
    for (std::size_t k = 0; k < levels.size(); ++k) {
      std::vector<std::string> names;
      for (const step_coefficient& c : r_.coefficients)
        if (c.level == k) names.push_back(c.name);
      if (names.empty())
        refuse_recursion(model_error_code::not_applicable, r_.levels[k].name, {},
                         "nothing moves the level: it has no lag of a score and none of a level",
                         "Give it a lag of a score or of a level");
      for (const auto& [name, equation] : *equations[k]) {
        if (std::ranges::find(names, name) == names.end())
          refuse_recursion(model_error_code::unknown_name, r_.levels[k].name, {},
                           "the recursion has no coefficient " + quoted(name) + "; its coefficients are " +
                               detail_names::listed_names(names, name));
        if (equation.terms.empty())
          refuse_recursion(model_error_code::missing_statement, r_.levels[k].name, name, "its equation has no terms",
                           "Give it a constant at least");
      }
    }
  }

  // the engine has one kind of start for all the levels
  void choose_start() {
    const auto kind = [](const step_level& l) { return l.start ? l.start->kind : recursion_start_kind::stationary; };
    r_.start = kind(r_.levels.front());
    for (const step_level& l : r_.levels)
      if (kind(l) != r_.start)
        refuse_recursion(model_error_code::unsupported_combination, l.name, "start",
                         "it is not of the same kind as that of the level of " + quoted(r_.levels.front().name) +
                             ", and the engine has one kind for all the levels",
                         "Give all the levels a stationary start, or all a given one, or all a free one");
  }

  std::vector<int> own_lags(std::size_t level, bool of_level) const {
    std::vector<int> lags;
    for (const step_coefficient& c : r_.coefficients)
      if (c.level == level && c.of_level == of_level && c.source == r_.levels[level].parameter) lags.push_back(c.lag);
    return lags;
  }

  // Without a circle among the levels, the recursion is stationary when each level is so by itself. That is the domain of
  // the chart for the lags 1 to q, and |xi| < 1 for one lag alone.
  void find_stationary() {
    for (std::size_t k = 0; k < r_.levels.size(); ++k) {
      const std::vector<int> lags = own_lags(k, true);
      r_.levels[k].stationary = !reads(k, k) && (lags.size() < 2 || first_lags(lags));
    }
  }

  void choose_step(int predictors) {
    for (step_coefficient& c : r_.coefficients) c.read = !is_constant(m_, c);
    const std::vector<int> score = own_lags(0, false), state = own_lags(0, true);
    const bool one_level = r_.levels.size() == 1 && !r_.levels.front().inside &&
                           score.size() + state.size() == r_.coefficients.size() && first_lags(score) && first_lags(state) &&
                           score.size() <= short_lag_limit && state.size() <= short_lag_limit;
    const auto varying = std::ranges::count(r_.coefficients, true, &step_coefficient::read);
    const bool pair = one_level && r_.coefficients.size() == 2;
    if (pair && varying > 0) {
      // `gas` always gives a predictor to both coefficients, and `gas_pq` only to the one with an equation
      const step_coefficient& other = r_.coefficients[r_.coefficients[0].read ? 1 : 0];
      const bool fits_alone =
          varying == 1 && predictors + 2 > predictor_limit &&
          (!other.equation || !std::holds_alternative<value_content>(other.equation->terms.front().content));
      if (!fits_alone) {
        r_.step = recursion_step_kind::gas;
        for (step_coefficient& c : r_.coefficients) c.read = true;
        return;
      }
    }
    // the own past states of a stationary level are on one scale: when one of them has an equation each needs a value
    for (std::size_t k = 0; k < r_.levels.size(); ++k) {
      if (!r_.levels[k].stationary || own_lags(k, true).size() <= 1) continue;
      const auto is_own_xi = [&](const step_coefficient& c) {
        return c.level == k && c.of_level && c.source == r_.levels[k].parameter;
      };
      if (std::ranges::any_of(r_.coefficients, [&](const step_coefficient& c) { return is_own_xi(c) && c.read; }))
        for (step_coefficient& c : r_.coefficients)
          if (is_own_xi(c)) c.read = true;
    }
    r_.step = one_level ? recursion_step_kind::gas_pq : recursion_step_kind::gas_joint;
    if (one_level) return;
    if (r_.coefficients.size() > coefficient_limit)
      refuse_recursion(model_error_code::capacity_exceeded, {}, {},
                       "the recursion has " + std::to_string(r_.coefficients.size()) + " coefficients and the engine holds " +
                           std::to_string(coefficient_limit),
                       {}, exceeded_capacity("recursion_coefficients", r_.coefficients.size(), coefficient_limit));
    std::vector<int> largest(r_.levels.size(), 0);
    for (const step_coefficient& c : r_.coefficients) largest[c.level] = std::max(largest[c.level], c.lag);
    if (const int states = std::accumulate(largest.begin(), largest.end(), 0); states > state_limit)
      refuse_recursion(model_error_code::capacity_exceeded, {}, {},
                       "the largest lags of the levels of the recursion sum to " + std::to_string(states) +
                           " and the engine holds " + std::to_string(state_limit),
                       {}, exceeded_capacity("recursion_states", states, state_limit));
  }

  void refuse_predictors(int predictors) const {
    const int more = static_cast<int>(std::ranges::count(r_.coefficients, true, &step_coefficient::read));
    if (predictors + more <= predictor_limit) return;
    std::vector<std::string> names;
    bool shared_scale = false;
    for (const step_coefficient& c : r_.coefficients) {
      if (!c.read) continue;
      names.push_back(quoted(r_.levels[c.level].name + "." + c.name));
      if (r_.step != recursion_step_kind::gas && c.of_level && c.source == r_.levels[c.level].parameter &&
          is_constant(m_, c))
        shared_scale = true;
    }
    std::string joined;
    for (std::size_t k = 0; k < names.size(); ++k)
      joined += (k == 0 ? "" : k + 1 == names.size() ? " and " : ", ") + names[k];
    refuse_recursion(
        model_error_code::capacity_exceeded, {}, {},
        "the model needs " + std::to_string(predictors + more) + " linear predictors and a score-driven recursion holds " +
            std::to_string(predictor_limit) + ": " + std::to_string(predictors) +
            " for the equations of the model and the parameters held" +
            (more > 0
                 ? ", and " + std::to_string(more) + " for the coefficients of the recursion that have an equation: " +
                       joined +
                       (shared_scale ? ". The coefficients of the past states of a level are on one scale, and each takes "
                                       "one when one of them has an equation"
                                     : "")
                 : ""),
        more > 0 && predictors <= predictor_limit ? "Leave the coefficients constant" : "",
        exceeded_capacity("linear_predictors", predictors + more, predictor_limit));
  }

  // whether level `from` is moved by level `to`, directly or through others
  bool reads(std::size_t from, std::size_t to) const {
    std::vector<std::size_t> open{from};
    std::set<std::size_t> seen;
    while (!open.empty()) {
      const std::size_t k = open.back();
      open.pop_back();
      for (const step_coefficient& c : r_.coefficients) {
        if (c.level != k || !c.of_level || c.source == r_.levels[k].parameter) continue;
        const auto next = static_cast<std::size_t>(
            std::ranges::find(r_.levels, c.source, &step_level::parameter) - r_.levels.begin());
        if (next == to) return true;
        if (seen.insert(next).second) open.push_back(next);
      }
    }
    return false;
  }

  void check_scales() {
    if (r_.step == recursion_step_kind::gas) return;
    for (std::size_t k = 0; k < r_.levels.size(); ++k) {
      if (!r_.levels[k].stationary) continue;
      const std::vector<int> lags = own_lags(k, true);
      for (const step_coefficient& c : r_.coefficients) {
        if (c.level != k || !c.of_level || c.source != r_.levels[k].parameter || !c.equation) continue;
        const auto refuse_held = [&] {
          refuse_recursion(model_error_code::not_applicable, r_.levels[k].name, c.name,
                           "it cannot be held alone: the " + std::to_string(lags.size()) + " coefficients of the past "
                           "states are on one scale, which keeps the recursion stationary");
        };
        if (is_constant(m_, c)) {
          const model_term& t = c.equation->terms.front();
          if (std::holds_alternative<value_content>(t.content))
            refuse_recursion(model_error_code::unsupported_combination, r_.levels[k].name, c.name,
                             "it is read from a declared value, and it is estimated on a scale of its own, which keeps the "
                             "recursion stationary",
                             "Write its equation here");
          if (lags.size() > 1 && (!t.held_values.empty() || !t.held_coefficients.empty())) refuse_held();
        } else if (lags.size() > 1) {
          for (const model_term* t : expanded(m_, *c.equation))
            if (std::holds_alternative<intercept_content>(t->content) &&
                (!t->held_values.empty() || !t->held_coefficients.empty()))
              refuse_held();
        }
      }
    }
  }

  const model_content& m_;
  const std::vector<lowered_parameter>& parameters_;
  recursion_plan r_;
};

}  // namespace

void refuse_recursion(model_error_code code, const std::string& parameter, const std::string& part,
                      const std::string& sentence, std::string remedy, exceeded_capacity capacity) {
  std::string where = parameter.empty() ? "" : "recursion of " + quoted(parameter);
  if (!part.empty()) where += part == "start" ? ", start" : part == "step" ? ", terms inside the step" : ", coefficient " + quoted(part);
  throw model_error(code, {.parameter = parameter, .capacity = std::move(capacity)},
                    where.empty() ? sentence : where + ": " + sentence, std::move(remedy));
}

std::optional<recursion_plan> plan_recursion(const model_content& m, const std::vector<lowered_parameter>& parameters,
                                             const std::vector<std::vector<const model_term*>>& equations,
                                             const std::vector<int>& predictors, const engine::row_model_spec& s) {
  recursion_reader reader(m, parameters, predictors);
  std::set<std::string> placed;
  std::size_t recursions = m.recursions.size();
  for (std::size_t p = 0; p < equations.size(); ++p)
    for (const model_term* t : equations[p]) {
      if (std::holds_alternative<score_driven_content>(t->content)) ++recursions;
      if (const auto* level = std::get_if<recursion_level_content>(&t->content); level && !placed.insert(level->level).second)
        refuse_recursion(model_error_code::contradictory_statement, level->level, {},
                         "its level is twice in the equation", "Keep one of them");
    }
  if (recursions == 0) return std::nullopt;
  if (recursions > 1)
    refuse_recursion(model_error_code::unsupported_combination, {}, {},
                     "the model has " + std::to_string(recursions) + " score-driven recursions and the engine holds one",
                     "Declare one recursion, with a level in each parameter");
  if (!m.recursions.empty()) reader.read(m.recursions.begin()->second);
  for (std::size_t p = 0; p < equations.size(); ++p)
    for (const model_term* t : equations[p])
      if (const auto* c = std::get_if<score_driven_content>(&t->content)) {
        const auto parameter = std::ranges::find(predictors, static_cast<int>(p)) - predictors.begin();
        if (!t->held_values.empty() || !t->held_coefficients.empty())
          refuse_recursion(model_error_code::not_applicable, parameters[static_cast<std::size_t>(parameter)].name, {},
                           "its coefficients are held in their own equations",
                           "Hold a coefficient in the recursion: give `kappa[1]`, for example, an equation whose constant is "
                           "held");
        reader.read(*c, static_cast<int>(parameter));
      }
  return reader.finish(s.n_predictors);
}

int add_coefficient_values(recursion_plan& r, engine::row_model_spec& s) {
  const int n = static_cast<int>(std::ranges::count(r.coefficients, true, &step_coefficient::read));
  if (n == 0) return 0;
  const int before = s.n_predictors;
  s.n_predictors += n;
  // the values of the nodes follow the predictors
  const auto move = [&](int& value) {
    if (value >= before) value += n;
  };
  for (int& v : s.param_value) move(v);
  for (engine::pointwise_node& node : s.nodes)
    for (int& v : node.input) move(v);
  for (engine::formula_node_spec& f : s.formulas)
    for (int& v : f.input) move(v);
  if (!s.offset.empty()) s.offset.resize(static_cast<std::size_t>(s.n_predictors));
  int next_predictor = before;
  for (step_coefficient& c : r.coefficients)
    if (c.read) c.value = c.predictor = next_predictor++;
  for (std::size_t k = 0; k < r.levels.size(); ++k) {
    if (!r.levels[k].stationary) continue;
    std::vector<step_coefficient*> own;
    for (step_coefficient& c : r.coefficients)
      if (c.level == k && c.of_level && c.source == r.levels[k].parameter && c.read) own.push_back(&c);
    if (own.empty()) continue;
    std::vector<int> r_value;
    r_value.reserve(own.size());
    for (step_coefficient* c : own) {
      engine::pointwise_node node;
      node.kind = engine::pointwise_node_kind::link;
      node.input[0] = c->predictor;
      node.link = bijector::scalar_bijector{bijector::scalar_bijector_map::atanh};
      s.nodes.push_back(node);
      c->value = s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
      r_value.push_back(c->value);
    }
    if (own.size() > 1) {
      // the coefficients of an autoregression with partial autocorrelations r1..rq (Durbin and Levinson)
      const std::size_t q = own.size();
      std::vector<std::string> phi;
      for (std::size_t m = 1; m <= q; ++m) {
        std::vector<std::string> next(m);
        for (std::size_t j = 0; j + 1 < m; ++j)
          next[j] = "(" + phi[j] + " - r" + std::to_string(m) + " * " + phi[m - 2 - j] + ")";
        next[m - 1] = "r" + std::to_string(m);
        phi = std::move(next);
      }
      for (std::size_t j = 0; j + 1 < q; ++j) {
        std::vector<std::string> names;
        std::vector<int> values;
        for (std::size_t m = 1; m <= q; ++m) {
          const std::string name = "r" + std::to_string(m);
          if (phi[j].find(name) != std::string::npos) {
            names.push_back(name);
            values.push_back(r_value[m - 1]);
          }
        }
        own[j]->value = add_formula(s, phi[j], names, values, {});
      }
      // the others start at zero, so that the first coefficient is then its partial autocorrelation
      own.front()->start.value = r_value.front();
    }
  }
  return n;
}

void write_recursion(const recursion_plan& r, std::vector<int> series, std::vector<double> order,
                     std::vector<double> start_given, engine::row_model_spec& s) {
  s.reduction.kind = engine::row_reduction_kind::recursion;
  engine::row_recursion& e = s.reduction.recursion;
  e.series = std::move(series), e.order = std::move(order);
  e.step = static_cast<int>(r.step);
  e.state_predictor = r.levels.front().predictor;
  e.score_power = r.scaling.value_or(0.0);
  e.start = r.start == recursion_start_kind::stationary ? engine::row_recursion_start::stationary
            : r.start == recursion_start_kind::free     ? engine::row_recursion_start::free
                                                        : engine::row_recursion_start::given;
  e.start_given = std::move(start_given);
  std::vector<const std::vector<double>*> of_series;  // each once, whichever levels read it
  for (const start_column& x : r.start_columns) {
    const auto at = std::ranges::find_if(of_series, [&](const auto* c) { return *c == x.value; });
    e.start_terms.push_back({static_cast<int>(x.level), static_cast<int>(at - of_series.begin()), x.slot});
    if (at == of_series.end()) of_series.push_back(&x.value);
  }
  e.n_start_covariates = static_cast<int>(of_series.size());
  for (std::size_t k = 0; !of_series.empty() && k < of_series.front()->size(); ++k)
    for (const auto* c : of_series) e.start_covariates.push_back((*c)[k]);
  if (r.step != recursion_step_kind::gas_joint) {
    e.level_slot = r.levels.front().constant_slot;
    e.start_slot = r.levels.front().start_slot;
  }
  const auto write_starts = [&] {
    if (std::ranges::any_of(r.coefficients, [](const step_coefficient& c) {
          return c.start.value >= 0 || c.start.on_coordinates;
        }))
      for (const step_coefficient& c : r.coefficients) e.step_start_value.push_back(c.start);
  };
  if (r.step == recursion_step_kind::gas) {
    e.step_value = {r.coefficients[0].value, r.coefficients[1].value};
    write_starts();
    return;  // its scale is that of the node
  }
  if (std::ranges::any_of(r.coefficients, &step_coefficient::read)) {
    for (const step_coefficient& c : r.coefficients) e.step_value.push_back(c.value);
    write_starts();
  }
  if (r.step == recursion_step_kind::gas_pq) {
    e.score_lags = static_cast<int>(std::ranges::count(r.coefficients, false, &step_coefficient::of_level));
    e.state_lags = static_cast<int>(r.coefficients.size()) - e.score_lags;
    for (const step_coefficient& c : r.coefficients) e.step_slot.push_back(c.slot);
  } else {
    for (const step_level& l : r.levels) e.filtered_predictors.push_back(l.predictor);
    std::vector<int> scores = e.filtered_predictors;  // the levels, then the parameters that only drive
    const auto score_index = [&](int parameter) {
      const int predictor = r.predictors[static_cast<std::size_t>(parameter)];
      const auto at = std::ranges::find(scores, predictor);
      if (at != scores.end()) return static_cast<int>(at - scores.begin());
      e.driver_predictors.push_back(predictor);
      scores.push_back(predictor);
      return static_cast<int>(scores.size()) - 1;
    };
    for (const step_coefficient& c : r.coefficients)
      e.terms.push_back({static_cast<int>(c.level),
                         c.of_level ? engine::row_recursion_source::level : engine::row_recursion_source::score,
                         score_index(c.source), c.lag, c.slot});
    if (std::ranges::any_of(r.levels, [](const step_level& l) { return l.constant_slot >= 0; }))
      for (const step_level& l : r.levels) e.level_slots.push_back(l.constant_slot);
    if (r.start == recursion_start_kind::free)
      for (const step_level& l : r.levels) e.start_slots.push_back(l.start_slot);

    std::vector<const std::vector<double>*> columns;  // each once, whichever levels read it
    for (const inside_column& x : r.inside) {
      const auto at = std::ranges::find_if(columns, [&](const auto* c) { return *c == x.value; });
      e.exog_terms.push_back({static_cast<int>(x.level), static_cast<int>(at - columns.begin()), x.slot});
      if (at == columns.end()) columns.push_back(&x.value);
    }
    e.n_exog = static_cast<int>(columns.size());
    for (std::size_t i = 0; i < e.order.size() && !columns.empty(); ++i)
      for (const auto* c : columns) e.exog.push_back((*c)[i]);
  }
  for (std::size_t k = 0; k < r.levels.size(); ++k) {
    if (!r.levels[k].stationary) continue;
    engine::row_coordinate_chart chart;
    chart.kind = engine::row_chart_kind::pacf_ar;
    bool any_read = false;
    for (const step_coefficient& c : r.coefficients)
      if (c.level == k && c.of_level && c.source == r.levels[k].parameter) {
        any_read = any_read || c.read;
        chart.slots.push_back(c.slot);
      }
    if (!any_read && !chart.slots.empty()) s.charts.push_back(std::move(chart));
  }
}

std::vector<std::string> recursion_sentences(const recursion_plan& r, const step_level& level, bool with_constant) {
  std::vector<std::string> out;
  if (!r.scaling) out.push_back("The scores of the recursion are not divided by a power of their information.");
  if (!level.start) out.push_back("The recursion begins at the value that it returns to.");
  if (r.start != recursion_start_kind::stationary)
    out.push_back(with_constant ? "The constant of the equation is added inside the step, because the recursion has a start "
                                  "of its own."
                                : "The step has no constant, because the equation has none.");
  std::vector<int> lags;
  bool read = false;
  for (const step_coefficient& c : r.coefficients)
    if (&r.levels[c.level] == &level && c.of_level && c.source == level.parameter) {
      lags.push_back(c.lag);
      read = read || c.read;
    }
  if (level.stationary) {
    if (!lags.empty()) {
      out.push_back("The coefficients of its own past states are estimated on a scale that keeps the recursion stationary.");
      if (lags.size() > 1 && read) {
        out.push_back(lags.size() == 2
                          ? "The equation of `xi[1]` moves `xi[1]` alone, and that of `xi[2]` moves both."
                          : "The equation of one of these coefficients moves some of the others too.");
        out.push_back("The coefficients of each row are those of a stationary recursion, but the level can still grow when "
                      "they change from row to row. If the values of " +
                      quoted(level.name) + " over the rows grow, keep these coefficients constant.");
      }
    }
  } else if (lags.size() > 1 && !first_lags(lags)) {
    out.push_back("Nothing keeps the recursion stationary, because its own past states enter at the lags " + lag_text(lags) +
                  ", which are not the first ones.");
  } else {
    out.push_back("Nothing keeps the recursion stationary, because its level and that of another parameter move each other.");
  }
  return out;
}

}  // namespace laplace::model::detail_lowering
