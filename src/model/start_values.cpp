// The starts of a lowered model (laplace/model/start_values.hpp). Every search is that of the engine for one formula: here
// the model is given the form that the search takes, on a copy of its specification.
#include <laplace/model/start_values.hpp>

#include "engine_map.hpp"
#include "lower_nonlinear.hpp"
#include "lower_plain.hpp"
#include "lower_recursion.hpp"
#include "name_list.hpp"

#include <laplace/engine/law_operations.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace laplace::model {
namespace {

namespace search = engine::detail_nonlinear_start;
using detail_names::number_text;
using detail_names::quoted;
using engine::pointwise_node_kind;
using numbers = std::vector<double>;

constexpr double none = std::numeric_limits<double>::quiet_NaN();

std::string place_text(const std::string& equation, const std::string& term) {
  return "equation of " + quoted(equation) + ", term " + quoted(term);
}

// the reason of a refusal of the engine, without the name of its function and its remedy
std::string reason_of(std::string text) {
  for (const std::string_view prefix : {"nonlinear_start_values: ", "add_formula_node: "})
    if (text.starts_with(prefix)) text.erase(0, prefix.size());
  if (const std::string_view remedy = "; give x0"; text.ends_with(remedy)) text.resize(text.size() - remedy.size());
  return text;
}

// Starts that give the components of a law the same parameters are of no use: the derivatives cannot separate them.
constexpr const char* no_component_starts = "the data give no starting values for the components of a law";
bool has_components(const lowered_model& m) {
  return std::ranges::any_of(m.parameters, [](const lowered_parameter& p) { return p.component > 0; });
}

// A formula written over the values and the data columns of a model.
struct written_formula {
  std::string text;
  std::vector<std::string> names;  // of its parameters
  std::vector<int> values;         // that feed them
  numbers fixed;                   // the parameters not to be searched; NaN: searched
};

class start_finder {
 public:
  start_finder(const lowered_model& lowered, const lowered_penalties& penalties, const row_model_builder& build)
      : low_(lowered), build_(build), nodes_(lowered.spec.nodes) {
    engine::row_model_spec& s = low_.spec;
    transformed_ = s.response_value >= 0;
    if (transformed_) {  // at exponent 1 Box-Cox is y - 1 and Yeo-Johnson is y
      const bool box_cox = node(s, s.response_value).kind == pointwise_node_kind::box_cox_of_data;
      s.response_value = s.contribution_value = -1;
      if (box_cox)
        for (double& y : s.y) y -= 1.0;
    }
    // The engine's start of the law takes no parameter fed by a formula, so a link stands there. Its value is never finite,
    // and nothing is placed on it, unless the formula is a sum of coefficients and smooths: then it leads to the first part.
    for (const int value : s.param_value) {
      const int end = end_of_links(value);
      if (!is_formula(end)) {
        settled_.insert(end);
        continue;
      }
      if (node(s, end).kind != pointwise_node_kind::formula) continue;  // it feeds another parameter too
      const std::vector<int>& parts = formula(end).input;
      const bool product = is_curve_by_number(end);
      const bool plain = product || (!is_term(end) && std::ranges::all_of(parts, [&](int v) {
                           return has_coefficients(v) || is_curve_by_number(v);
                         }));
      const auto first = product ? parts.end() : std::ranges::find_if(parts, [&](int v) { return has_coefficients(v); });
      const bool leads = plain && first != parts.end();
      engine::pointwise_node stand_in;
      stand_in.kind = pointwise_node_kind::link;
      stand_in.input[0] = leads ? *first : 0;
      stand_in.link = leads ? bijector::scalar_bijector{} : bijector::scalar_bijector::affine(0.0, 0.0);
      node(s, end) = stand_in;
      if (plain) {
        settled_.insert(parts.begin(), parts.end());
        for (const int part : parts)
          if (is_curve_by_number(part)) settled_.insert(formula(part).input.front());
      } else {
        roots_.push_back(end);
      }
    }
    model_ = build_(low_);
    starts_ = engine::row_model_start_values<engine::law_table>(model_);
    if (transformed_) start_exponent();
    if (searched()) prepare(penalties);
  }

  std::vector<numbers> run() {
    if (!searched()) return starts_;
    for (const lowered_nonlinear_term& t : low_.nonlinear_terms)
      for (const lowered_nonlinear_parameter& p : t.parameters)
        if (p.start) place(t, p);
    for (const int root : roots_) find(root);
    for (const lowered_nonlinear_term& t : low_.nonlinear_terms) {
      std::string without;
      for (const lowered_nonlinear_parameter& p : t.parameters)
        if (has_coefficients(p.value) && !known(p.value)) without += (without.empty() ? "" : ", ") + quoted(p.name);
      if (!without.empty())
        throw model_error(model_error_code::missing_statement, {.parameter = t.equation, .term = t.term},
                          place_text(t.equation, t.term) + ": the data give no starting value for " + without + " (" +
                              (reason_.empty() ? "no parameter of the law reads it, except inside a smooth of a value" : reason_) + ")",
                          "Give the `start` of each of these parameters");
    }
    if (low_.nonlinear_terms.empty() && !reason_.empty())  // a sum that reads a parameter of the law
      throw model_error(model_error_code::missing_statement, {},
                        "the data give no starting value for a sum that reads a value of the model (" + reason_ + ")",
                        "Give a start for its coefficients in the options of the fit");
    return starts_;
  }

  // a value of the model in every row, at the first start
  numbers values_at(int value) const {
    lowered_model at = low_;
    at.spec.nodes = nodes_;
    at.spec.param_value.front() = value;  // the engine reports the parameters of the law of every row
    at.spec.reduction = {};
    at.spec.latent_classes = 0;
    const engine::row_model m = build_(at);
    const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(m, starts_.front());
    numbers out(static_cast<std::size_t>(v.n_units));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = v.parameters[i * static_cast<std::size_t>(v.n_params)];
    return out;
  }

 private:
  // ---- the values of the model, by the nodes that the lowering wrote

  engine::pointwise_node& node(engine::row_model_spec& s, int value) const {
    return s.nodes[static_cast<std::size_t>(value - s.n_predictors)];
  }
  const engine::pointwise_node& node(int value) const {
    return nodes_[static_cast<std::size_t>(value - low_.spec.n_predictors)];
  }
  bool is(int value, pointwise_node_kind kind) const { return value >= low_.spec.n_predictors && node(value).kind == kind; }
  bool is_formula(int value) const { return is(value, pointwise_node_kind::formula); }
  const engine::formula_node_spec& formula(int value) const {
    return low_.spec.formulas[static_cast<std::size_t>(node(value).formula)];
  }
  int end_of_links(int value) const {
    while (is(value, pointwise_node_kind::link)) value = node(value).input[0];
    return value;
  }
  // the formula of a term of the description; the others are sums, and the curves of a value that a number multiplies
  bool is_term(int value) const {
    return std::ranges::find(low_.nonlinear_terms, value, &lowered_nonlinear_term::value) != low_.nonlinear_terms.end();
  }
  bool is_curve_by_number(int value) const {
    return is_formula(value) && !is_term(value) && formula(value).input.size() == 1;
  }
  bool searched() const { return !roots_.empty() || !low_.nonlinear_terms.empty(); }
  bool has_coefficients(int value) const {
    return value < low_.spec.n_predictors || is(value, pointwise_node_kind::smooth_of_value);
  }
  // it has a start, or no coefficient to look for
  bool known(int value) const {
    const int end = end_of_links(value);
    if (is_formula(end)) return std::ranges::all_of(formula(end).input, [&](int v) { return known(v); });
    return settled_.contains(end) || (end < low_.spec.n_predictors && predictor(end).coords.empty());
  }
  const search::predictor_columns& predictor(int value) const { return predictors_[static_cast<std::size_t>(value)]; }

  // ---- the specification that the searches read

  void start_exponent() {
    const int exponent = static_cast<int>(low_.parameters.size()) - 1;
    for (const lowered_term& t : low_.terms)
      if (t.grouping < 0 && t.source && std::holds_alternative<intercept_content>(t.source->content) &&
          low_.coordinates[static_cast<std::size_t>(t.first)].parameters == std::vector<int>{exponent})
        for (numbers& x : starts_) x[static_cast<std::size_t>(t.first)] = 1.0;
  }

  // The searches see the rows as if they were independent: a row without a response takes the response, and the data that
  // the law reads, of the row in the middle of those observed.
  void fill_missing_responses() {
    const std::vector<int>& silent = spec_.reduction.recursion.no_response;
    if (silent.empty()) return;
    std::vector<std::size_t> seen;
    for (std::size_t i = 0; i < silent.size(); ++i)
      if (silent[i] == 0) seen.push_back(i);
    const auto middle = seen.begin() + static_cast<std::ptrdiff_t>(seen.size() / 2);
    std::ranges::nth_element(seen, middle, {}, [&](std::size_t i) { return spec_.y[i]; });
    for (std::size_t i = 0; i < silent.size(); ++i) {
      if (silent[i] == 0) continue;
      spec_.y[i] = spec_.y[*middle];
      for (const int c : spec_.distrib_data) {
        numbers& column = spec_.data_column[static_cast<std::size_t>(c)];
        column[i] = column[*middle];
      }
    }
  }

  // Coefficients with a law leave the design, and held ones go to the offset of their predictor.
  void prepare(const lowered_penalties& penalties) {
    spec_ = low_.spec;
    fill_missing_responses();
    if (spec_.reduction.kind == engine::row_reduction_kind::recursion) spec_.reduction = {};
    rows_ = static_cast<int>(spec_.y.size()) / spec_.response_dimension;
    std::map<int, double> out;
    for (const penalized_block& b : penalties.blocks)
      for (const std::vector<int>& copy : b.replicates)
        for (const int c : copy) out[c] = 0.0;
    for (const std::vector<held_coordinate>* list : {&std::as_const(low_.held), &penalties.held})
      for (const held_coordinate& h : *list) {
        out[h.coordinate] = h.value;
        for (numbers& x : starts_) x[static_cast<std::size_t>(h.coordinate)] = h.value;
      }
    for (engine::design_entries& d : spec_.design)
      for (std::size_t k = 0; k < d.coefficient.size(); ++k) {
        const auto at = out.find(d.coefficient[k]);
        if (at == out.end()) continue;
        d.coefficient[k] = -1;
        if (at->second == 0.0) continue;
        spec_.offset.resize(static_cast<std::size_t>(spec_.n_predictors));
        numbers& offset = spec_.offset[static_cast<std::size_t>(d.predictor)];
        offset.resize(static_cast<std::size_t>(rows_));
        offset[k / static_cast<std::size_t>(d.width)] += at->second * d.value[k];
      }
    std::vector<int> all(static_cast<std::size_t>(rows_));
    std::iota(all.begin(), all.end(), 0);
    predictors_ = search::build_predictor_columns(spec_, std::vector<char>(static_cast<std::size_t>(spec_.n_global), 1),
                                                  numbers(starts_.front().size(), 0.0), all);
  }

  // ---- the starts of the description

  void place(const lowered_nonlinear_term& t, const lowered_nonlinear_parameter& p) {
    const auto refuse = [&](model_error_code code, const std::string& sentence) {
      throw model_error(code, {.parameter = t.equation, .term = t.term},
                        place_text(t.equation, t.term) + ": the start of " + quoted(p.name) + " " + sentence);
    };
    if (!has_coefficients(p.value))
      refuse(model_error_code::contradictory_statement,
             "has no coefficient to go to, because its equation is a formula, a curve, a parameter of the law or a sum with one of them");
    if (p.value < low_.spec.n_predictors && predictor(p.value).coords.empty())
      refuse(model_error_code::contradictory_statement,
             "has no coefficient to go to, because every coefficient of its equation is held or has a law");
    const double free = detail_lowering::engine_map(p.link).forward(*p.start);
    if (!std::isfinite(free))
      refuse(model_error_code::invalid_number, "is " + number_text(*p.start) + ", outside the domain of its link");
    const auto [at, added] = placed_.try_emplace(p.value, free, *p.start);
    if (!added && at->second.first != free)
      refuse(model_error_code::contradictory_statement, "differs from that of another parameter with the same equation");
    settled_.insert(p.value);
    for (numbers& x : starts_) search::place_value(model_, spec_, predictors_, {}, {}, x, p.value, free);
  }

  // The number that a known value has in every row, or none if the rows differ. `values` gets those of the rows.
  std::optional<double> constant(int value, numbers& values) const {
    if (const auto at = placed_.find(value); at != placed_.end()) return at->second.first;
    if (is(value, pointwise_node_kind::link))
      if (const auto at = placed_.find(node(value).input[0]); at != placed_.end()) {
        // the start itself, if the node is the link of its parameter: there and back is not exact
        const auto [free, start] = at->second;
        const double v = node(value).link.inverse(free);
        return std::abs(v - start) <= 1e-12 * std::abs(start) ? start : v;
      }
    values = values_at(value);
    if (std::ranges::all_of(values, [&](double v) { return v == values.front(); })) return values.front();
    return std::nullopt;
  }

  // ---- a search

  // The name that a formula gives to `value`, or its text in parentheses if it is a formula itself.
  std::string write(int value, written_formula& out, engine::row_model_spec& s) const {
    const int end = end_of_links(value);
    double fixed = none;
    if (known(value)) {
      numbers values;
      const std::optional<double> number = constant(value, values);
      if (!number || is_formula(end)) {
        if (values.empty()) values.assign(static_cast<std::size_t>(rows_), *number);
        s.data_column.push_back(std::move(values));
        return "d" + std::to_string(s.data_column.size() - 1);
      }
      fixed = *number;
    } else if (is_formula(value)) {
      return "(" + body(formula(value), out, s) + ")";
    } else if (is_formula(end)) {
      using map = bijector::scalar_bijector_map;
      const bijector::scalar_bijector& link = node(value).link;
      const std::string inner = write(node(value).input[0], out, s);
      if (link.map == map::log && !link.inverted) return "exp(" + inner + ")";
      if (link.map == map::logit && !link.inverted) return "plogis(" + inner + ")";
      throw std::invalid_argument("a formula is read through a link that is not the logarithm or the logit");
    }
    const std::string name = "v" + std::to_string(value);
    if (std::ranges::find(out.values, value) == out.values.end())
      out.names.push_back(name), out.values.push_back(value), out.fixed.push_back(fixed);
    return name;
  }

  // the text of a formula with the names above in the place of its own
  std::string body(const engine::formula_node_spec& f, written_formula& out, engine::row_model_spec& s) const {
    std::map<std::string, std::string> names;
    for (std::size_t j = 0; j < f.input.size(); ++j) names[f.param_names[j]] = write(f.input[j], out, s);
    for (std::size_t j = 0; j < f.data_names.size(); ++j) names[f.data_names[j]] = "d" + std::to_string(f.data_column[j]);
    std::string text;
    const auto part_of_name = [](char c) { return engine::detail_nonlinear::is_ident_cont(c) || c == '.'; };
    for (std::size_t i = 0; i < f.text.size();) {
      std::size_t end = i + 1;
      if (part_of_name(f.text[i]))  // a name, or a number such as 1.5e3
        while (end < f.text.size() && part_of_name(f.text[end])) ++end;
      const std::string word = f.text.substr(i, end - i);
      const auto at = names.find(word);
      text += at == names.end() ? word : at->second;
      i = end;
    }
    return text;
  }

  // Looks for the starts of the coefficients that the formula `root` reads and that have none.
  void find(int root) {
    if (known(root)) return;
    if (low_.spec.response_dimension > 1) {
      reason_ = "the search takes a response of one column";
      return;
    }
    engine::row_model_spec s = spec_;
    node(s, root) = node(root);
    try {
      const written_formula f = as_searched(root, s);
      numbers fixed = f.fixed;
      if (std::ranges::all_of(fixed, [](double v) { return std::isnan(v); })) fixed.clear();
      const std::vector<engine::nonlinear_start> found =
          engine::nonlinear_start_values<engine::law_table>(model_, s, root, {}, {.value = std::move(fixed)});
      if (found.size() > starts_.size()) starts_.resize(found.size(), starts_.back());
      std::vector<int> ends;
      for (const int value : f.values)
        if (!known(value)) ends.push_back(end_of_links(value));
      for (std::size_t k = 0; k < starts_.size(); ++k)
        for (const int end : ends)
          for (const int c : coordinates_of(end))
            starts_[k][static_cast<std::size_t>(c)] =
                found[std::min(k, found.size() - 1)].x[static_cast<std::size_t>(c)];
      settled_.insert(ends.begin(), ends.end());
    } catch (const model_error& e) {  // the text of a formula made of several
      if (reason_.empty()) reason_ = e.sentence();
    } catch (const std::invalid_argument& e) {
      if (reason_.empty()) reason_ = reason_of(e.what());
    }
  }

  // The formula that is the whole value of a sum when its other parts have no coefficient to look for and are zero, as the
  // state of a recursion and effects with a law: the search knows a named curve by its own formula only.
  int alone_in_sum(int value) const {
    if (is_term(value)) return value;
    int only = -1;
    for (const int part : formula(value).input) {
      numbers values;
      if (part < low_.spec.n_predictors && predictor(part).coords.empty() && constant(part, values) == 0.0) continue;
      if (only >= 0 || !is_formula(part)) return value;
      only = part;
    }
    return only < 0 ? value : only;
  }

  // The formula of the node `root` for the search: as it is, or with the formulas that it reads written inside, in `s`.
  written_formula as_searched(int root, engine::row_model_spec& s) const {
    const int source = alone_in_sum(root);
    const engine::formula_node_spec& own = formula(source);
    node(s, root).formula = node(source).formula;
    const search::curve_recognition curve = search::recognize_curve(own);
    written_formula out{own.text, own.param_names, own.input, {}};
    for (std::size_t j = 0; j < own.input.size(); ++j) {
      const int value = own.input[j];
      out.fixed.push_back(none);
      if (known(value) && !is_formula(end_of_links(value))) {
        numbers values;
        const std::optional<double> number = constant(value, values);
        if (number) {
          // the search reads the parameters of a named curve on their natural scale
          const auto at = placed_.find(value);
          out.fixed.back() = !(curve.is_table && curve.log_j[j]) ? *number : at != placed_.end() ? at->second.second : std::exp(*number);
          continue;
        }
      } else if (!is_formula(end_of_links(value))) {
        continue;
      }
      out = {};
      out.text = body(own, out, s);
      detail_lowering::add_formula(s, out.text, out.names, out.values, [](const std::string& name) { return std::stoi(name.substr(1)); });
      node(s, root).formula = static_cast<int>(s.formulas.size()) - 1;
      return out;
    }
    return out;
  }

  std::vector<int> coordinates_of(int end) const {
    if (end < low_.spec.n_predictors) return predictor(end).coords;
    std::size_t k = 0;  // the blocks of the smooths follow their nodes
    for (int v = low_.spec.n_predictors; v < end; ++v) k += is(v, pointwise_node_kind::smooth_of_value);
    const engine::smooth_of_value_block& b = low_.spec.smooths[k];
    std::vector<int> all(static_cast<std::size_t>(engine::smooth_of_value_node_type::dimension(b)));
    std::iota(all.begin(), all.end(), b.coefficient_first);
    return all;
  }

  lowered_model low_;  // its nodes as the engine's start of the law takes them
  const row_model_builder& build_;
  std::vector<engine::pointwise_node> nodes_;  // as lowered
  bool transformed_ = false;
  std::vector<int> roots_;  // the formulas that feed a parameter of the law, through links alone
  engine::row_model model_;
  std::vector<numbers> starts_;
  engine::row_model_spec spec_;  // that of the searches, without the formulas
  int rows_ = 0;
  std::vector<search::predictor_columns> predictors_;
  std::set<int> settled_;                             // predictors and smooths of a value that have a start
  std::map<int, std::pair<double, double>> placed_;   // the starts of the description, before the link and after it
  std::string reason_;                                // of the first search that failed
};

}  // namespace

std::vector<numbers> lowered_start_values(const lowered_model& lowered, const lowered_penalties& penalties,
                                          const row_model_builder& build) {
  if (has_components(lowered))
    throw model_error(model_error_code::missing_statement, {}, no_component_starts, "Give the starts of the coefficients in the options of the fit");
  return start_finder(lowered, penalties, build).run();
}

lowered_model lower_model_with_ranges(const model_description& model, const data_table& data,
                                      const std::vector<std::int64_t>& rows, const row_model_builder& build,
                                      const smooth_places& free_on_criterion) {
  detail_lowering::argument_ranges ranges;
  lowered_model low = detail_lowering::lower_with_ranges(model, data, rows, {}, &ranges, free_on_criterion);
  if (ranges.empty()) return low;

  const auto refuse = [](const std::string& equation, const std::string& term, const std::string& why) {
    throw model_error(model_error_code::missing_statement, {.parameter = equation, .term = term},
                      place_text(equation, term) + ": the basis needs the interval of its argument, and " + why, "Give `range`");
  };
  std::vector<lowering_decision> decisions;
  const auto& [first, second] = ranges.begin()->first;
  if (has_components(low)) refuse(first, second, no_component_starts);
  try {
    start_finder finder(low, lower_penalties(model, data, low), build);
    finder.run();
    std::size_t k = 0;
    for (const engine::pointwise_node& node : low.spec.nodes) {
      if (node.kind != pointwise_node_kind::smooth_of_value) continue;
      const lowered_smooth& s =
          *std::ranges::find(low.smooths, low.spec.smooths[k++].coefficient_first, &lowered_smooth::first);
      const auto at = ranges.find({s.equation, s.term});
      if (at == ranges.end()) continue;
      const numbers values = finder.values_at(node.input[0]);
      const auto [lower, upper] = std::ranges::minmax(values);
      const double length = upper - lower;
      if (!std::ranges::all_of(values, [](double v) { return std::isfinite(v); }) || !std::isfinite(length))
        refuse(s.equation, s.term, "at the starting values it is not finite in every row");
      if (!(length > 1e-8 * std::max(std::abs(lower), std::abs(upper))))
        refuse(s.equation, s.term, "at the starting values it is the same in every row");
      const value_range said = at->second;
      const double from = said.from.value_or(lower - 0.25 * length), to = said.to.value_or(upper + 0.25 * length);
      if (!(from < to))
        refuse(s.equation, s.term, "at the starting values it goes from " + number_text(lower) + " to " + number_text(upper) +
                                       ", all on the other side of the end that `range` gives");
      at->second = {from, to};
      const std::string missing = said.from ? "gives no upper end" : said.to ? "gives no lower end" : "is not given";
      decisions.push_back({s.equation, s.term,
                           "The option `range` " + missing + ": at the starting values the argument goes from " +
                               number_text(lower) + " to " + number_text(upper) + ", and a quarter of this length is added at " +
                               (said.from || said.to ? "that end." : "each end.")});
    }
  } catch (const std::invalid_argument& e) {
    refuse(first, second, "no starting values give it (" + reason_of(e.what()) + ")");
  }
  low = detail_lowering::lower_with_ranges(model, data, rows, ranges, nullptr, free_on_criterion);
  std::ranges::move(decisions, std::back_inserter(low.decisions));
  return low;
}

namespace detail_lowering {

std::vector<double> constant_weights(const std::vector<std::vector<double>>& columns) {
  if (columns.empty()) return {};
  const numbers ones(columns.front().size(), 1.0);
  double rss = 0.0;
  return search::start_least_squares(columns, ones, ones, rss);
}

}  // namespace detail_lowering

}  // namespace laplace::model
