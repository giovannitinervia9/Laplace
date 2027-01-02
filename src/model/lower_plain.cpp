// lower_plain_model(): the equations of a description as linear predictors, coordinates, groupings and design rows.
//
// One walk over the equations, in the order of the law's parameters, gives the coordinates without a grouping their
// numbers and the rows of every term. The coordinates of the groupings follow, and their number depends on the whole
// model, so their rows are kept aside and written at the end.
//
// lower_new_rows() is the same walk with a pointer to the model of the fit: what is chosen from the data comes from there.
#include "center_columns.hpp"
#include "engine_map.hpp"
#include "lower_latent.hpp"
#include "lower_nonlinear.hpp"
#include "lower_plain.hpp"
#include "lower_recursion.hpp"
#include "lower_response.hpp"
#include "lower_smooth.hpp"
#include "name_list.hpp"
#include "positive_effects.hpp"
#include "shared_rules.hpp"
#include "new_rows.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace laplace::model {
namespace {

using detail_lowering::engine_map;
using detail_names::quoted;
using numbers = std::vector<double>;

// a term where it stands: in the equation of a parameter, or in that of a value that the equation reads
struct placed_term {
  std::string equation;
  const model_term* term;
  bool operator<(const placed_term& o) const { return std::pair(equation, term) < std::pair(o.equation, o.term); }
  bool operator==(const placed_term&) const = default;
};

// a number per row that multiplies one coordinate of the level that `column` gives
struct level_rows {
  std::string factor, column;
  int place;
  numbers value;
};

// what a term adds to a linear predictor, whichever it is
struct term_rows {
  std::vector<engine::design_entries> design;
  std::vector<level_rows> levels;
  numbers offset;  // empty: none
  int first = 0, count = 0;  // its coordinates that belong to no grouping
  std::vector<int> shared;   // those of other terms that it reads as well
};

// the term is a node of the engine, not rows of the design
bool is_node(const model_term& t) {
  return std::holds_alternative<formula_content>(t.content) || std::holds_alternative<curve_content>(t.content) ||
         std::holds_alternative<smooth_of_content>(t.content) || std::holds_alternative<parameter_value_content>(t.content);
}

struct grouping_plan {
  std::string factor;
  int width = 0;
  std::vector<std::string> columns;  // that give the level of a row, in the order met
  std::vector<lowered_coordinate> places;  // of one level, the label being what follows that of the level
};

class plain_lowering {
 public:
  // `fitted`: the model whose choices are to be kept; none: they are made here. `ranges`, `assumed`: see lower_plain.hpp
  plain_lowering(const model_content& m, const data_table& data, const std::vector<std::int64_t>& rows,
                 const lowered_model* fitted = nullptr, new_level_rule new_levels = new_level_rule::refuse,
                 const detail_lowering::argument_ranges* ranges = nullptr, detail_lowering::argument_ranges* assumed = nullptr)
      : m_(m), data_(data), rows_(rows), fitted_(fitted), new_levels_(new_levels), ranges_(ranges), assumed_(assumed) {}

  // new rows of which only the law of the effects is read, the same for every level: a new level has the effects of the first
  plain_lowering& at_any_level() {
    any_level_ = true;
    return *this;
  }

  // new rows whose responses are drawn one after the other in each series: a recursion and hidden states are then lowered as
  // in the fit, and the rows marked here have no response (none: every row has one)
  plain_lowering& with_drawn_series(const std::vector<char>& no_response) {
    drawn_series_ = &no_response;
    return *this;
  }

  // the smooths whose free part is on the criterion
  plain_lowering& with_free_parts(const smooth_places& places) {
    free_parts_ = &places;
    return *this;
  }

  lowered_model run() {
    refuse_what_is_not_plain();
    if (fitted_) detail_lowering::check_new_columns(*fitted_, data_, rows_);
    out_.rows = rows_;
    lower_response();
    lower_parameters();
    find_recursion();
    find_constraints();
    std::vector<std::pair<int, const term_rows*>> placed;  // predictor, rows
    for (std::size_t p = 0; p < equations_.size(); ++p)
      for (const placed_term& t : equations_[p]) placed.emplace_back(static_cast<int>(p), &rows_of(t));
    place_positive_effects(placed);
    std::vector<std::pair<int, const term_rows*>> read = placed;
    if (recursion_) number_recursion(placed, read);
    if (chain_) number_chain(placed);
    number_break_points(placed, read);
    lower_value_smooths();
    out_.spec.n_global = static_cast<int>(out_.coordinates.size());
    for (const auto& [p, r] : placed) {
      for (engine::design_entries d : r->design) {
        d.predictor = p;
        out_.spec.design.push_back(std::move(d));
        note_change(r);
      }
      if (!r->offset.empty()) add_offset(p, r->offset);
    }
    if (m_.distrib->components && m_.distrib->components->kind == component_kind::latent_classes) set_classes();
    if (by_subject_ && !fitted_) drop_empty_levels();
    lower_groupings(placed);
    if (recursion_) finish_recursion();
    mark_rows_without_response();
    finish_break_points();
    find_parameters(read);
    if (fitted_) {
      if (out_.coordinates != fitted_->coordinates || out_.nonlinear_terms != fitted_->nonlinear_terms) another_model();
      out_.smooths = fitted_->smooths, out_.factors = fitted_->factors, out_.columns = fitted_->columns;
      out_.held = fitted_->held, out_.decisions = fitted_->decisions;
      out_.centered = fitted_->centered;
      detail_lowering::subtract_means(out_.spec, out_.terms, out_.centered);
      return std::move(out_);
    }
    for (const auto& [t, r] : term_rows_) hold_coefficients(t);
    for (std::size_t c = 0; c < out_.coordinates.size(); ++c) {
      const lowered_coordinate& coord = out_.coordinates[c];
      if (!coord.equation.empty()) continue;
      if (const auto b = m_.blocks.find(coord.term); b != m_.blocks.end())
        if (const auto h = b->second.held_coefficients.find(coord.label); h != b->second.held_coefficients.end())
          out_.held.push_back({static_cast<int>(c), h->second});
    }
    for (held_coordinate& h : out_.held)
      if (out_.coordinates[static_cast<std::size_t>(h.coordinate)].negated) h.value = 0.0 - h.value;
    std::ranges::sort(out_.held, {}, &held_coordinate::coordinate);
    return std::move(out_);
  }

 private:
  // ---- what is refused, and what is reported

  [[noreturn]] static void refuse(model_error_code code, const std::string& equation, const std::string& term,
                                  const std::string& sentence, std::string remedy = {},
                                  model_error_place at = {}) {
    std::string where = equation.empty() ? "" : "equation of " + quoted(equation);
    if (!term.empty()) where += (where.empty() ? "" : ", ") + ("term " + quoted(term));
    at.parameter = equation, at.term = term;
    throw model_error(code, std::move(at), where.empty() ? sentence : where + ": " + sentence, std::move(remedy));
  }
  [[noreturn]] static void not_plain(const std::string& what, const std::string& equation = {},
                                     const std::string& term = {}) {
    refuse(model_error_code::unsupported_combination, equation, term,
           what + " is not among the parts of a model whose parameters are sums of terms linear in their coefficients");
  }
  void decide(const std::string& equation, const std::string& term, std::string text, std::vector<int> held = {}) {
    out_.decisions.push_back({equation, term, std::move(text), std::move(held)});
  }

  [[noreturn]] static void another_model() {
    throw std::invalid_argument("lower_new_rows: `fitted` is not the lowering of `model`");
  }

  void refuse_what_is_not_plain() const {
    const bool hidden = m_.distrib && m_.distrib->components && m_.distrib->components->kind == component_kind::hidden_states;
    if (fitted_ && !drawn_series_ && !any_level_ && (fitted_->recursion || hidden))
      throw model_error(model_error_code::unsupported_combination, {},
                        std::string("new rows of a model with ") + (hidden ? "hidden states" : "a recursion") +
                            ": their state depends on the rows before them, and it is not computed in this version");
    if (rows_.empty()) throw model_error(model_error_code::missing_value, {}, "no row is given");
    if (!m_.response || !m_.distrib) throw model_error(model_error_code::missing_statement, {}, "the model has no response");
    const response_description& r = *m_.response;
    if (detail_shared::transform_name(r.kind)) detail_shared::check_transform(r, *m_.distrib);
    // the rules of the model, which the fit has kept, and of the data of the fit; check_new_columns() has those of new rows.
    // How many values a place needs is an option of the fit, which check() has applied: here the least that any fit may ask.
    if (!fitted_) detail_shared::check_break_points(m_, &data_, rows_, 1, [](const model_error& e) { throw e; });
  }

  // ---- the columns, at the rows kept

  // records a column that new rows need as well
  void needed(const std::string& name) {
    if (std::ranges::find(out_.columns, name, &lowered_column::name) == out_.columns.end()) {
      const column_kind kind = data_.kind(name);
      const bool matrix = kind == column_kind::dense_matrix || kind == column_kind::sparse_matrix;
      out_.columns.push_back({name, kind, data_.width(name), matrix ? data_.matrix_column_names(name) : std::vector<std::string>{}});
    }
  }
  const numbers& column(const std::string& name) {
    needed(name);
    return column_of_response(name);
  }
  // the same for the response, its limits and the weights, which new rows do not need
  const numbers& column_of_response(const std::string& name) {
    const auto [at, added] = columns_.try_emplace(name);
    if (added) {
      numbers all(static_cast<std::size_t>(data_.rows()));
      data_.read_column(name, all);
      for (const std::int64_t i : rows_) at->second.push_back(all[static_cast<std::size_t>(i)]);
    }
    return at->second;
  }
  std::vector<int> codes(const std::string& name) {
    needed(name);
    return codes_of_response(name);
  }
  std::vector<int> codes_of_response(const std::string& name) const {
    std::vector<std::int32_t> all(static_cast<std::size_t>(data_.rows()));
    data_.read_codes(name, all);
    std::vector<int> kept;
    for (const std::int64_t i : rows_) kept.push_back(all[static_cast<std::size_t>(i)]);
    return kept;
  }
  bool is_factor(const std::string& name) const { return data_.kind(name) == column_kind::factor; }

  // A factor that gives columns to the design: its levels with rows, and the place of each row among them.
  struct used_levels {
    std::vector<std::string> labels;
    std::vector<int> code;
  };
  // `known`: those of the fit; null: they are found
  used_levels levels_with_rows(const std::string& name, const placed_term& t, const std::vector<std::string>* known) {
    if (known) {
      used_levels u{*known, places_among(*known, name)};
      if (const auto at = std::ranges::find(u.code, -1); at != u.code.end()) {
        const auto i = static_cast<std::size_t>(at - u.code.begin());
        const std::string level = label_of(name, i);
        throw model_error(model_error_code::unknown_label,
                          {.parameter = t.equation, .term = identifier(t), .column = name, .level = level, .row = rows_[i] + 1},
                          "equation of " + quoted(t.equation) + ", term " + quoted(identifier(t)) + ": the level " + quoted(level) +
                              " of " + quoted(name) + " in row " + std::to_string(rows_[i] + 1) +
                              " has no coefficients, because no row of the fit had it");
      }
      return u;
    }
    used_levels u;
    u.code = codes(name);
    const std::vector<std::string>& all = data_.labels(name);
    std::vector<int> place(all.size(), -1);
    for (const int c : u.code) place[static_cast<std::size_t>(c)] = 0;
    std::string empty;
    for (std::size_t l = 0; l < all.size(); ++l) {
      if (place[l] < 0) {
        empty += (empty.empty() ? "" : ", ") + quoted(all[l]);
        continue;
      }
      place[l] = static_cast<int>(u.labels.size());
      u.labels.push_back(all[l]);
    }
    for (int& c : u.code) c = place[static_cast<std::size_t>(c)];
    if (!empty.empty())
      decide(t.equation, identifier(t), "The levels of " + quoted(name) + " without rows have no coefficients: " + empty + ".");
    return u;
  }

  // the place among `levels` of the level that `name` gives to each row, by label; -1: it is not there
  std::vector<int> places_among(const std::vector<std::string>& levels, const std::string& name) {
    std::map<std::string, int> place;
    for (std::size_t l = 0; l < levels.size(); ++l) place.emplace(levels[l], static_cast<int>(l));
    std::vector<int> of_code;
    for (const std::string& label : data_.labels(name)) {
      const auto at = place.find(label);
      of_code.push_back(at == place.end() ? -1 : at->second);
    }
    std::vector<int> places = codes(name);
    for (int& c : places) c = of_code[static_cast<std::size_t>(c)];
    return places;
  }
  std::string label_of(const std::string& name, std::size_t i) {
    return data_.labels(name)[static_cast<std::size_t>(codes(name)[i])];
  }

  // ---- the response and the parameters of its law

  void lower_response() {
    const response_description& r = *m_.response;
    engine::row_model_spec& s = out_.spec;
    out_.law = *m_.distrib;
    const distrib_catalogue_entry& entry = distrib_catalogue().entry(m_.distrib->name);
    const bool choices = entry.vector && !fitted_ && r.columns.size() == 1 && is_factor(r.columns[0]);
    if (entry.vector)
      out_.response_coordinates = fitted_ ? fitted_->response_coordinates : choices ? data_.labels(r.columns[0]) : r.columns;
    // the second column of a censored response is an end or an event
    const std::size_t dimension = entry.vector ? out_.response_coordinates.size() : 1;
    s.response_dimension = static_cast<int>(dimension);
    if (fitted_ && fitted_->spec.y.size() < dimension) another_model();
    std::vector<std::size_t> order(dimension);  // the reference of the shares is the last for the engine
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (!m_.distrib->reference.empty())
      std::ranges::stable_partition(order, [&](std::size_t k) { return out_.response_coordinates[k] != m_.distrib->reference; });
    const std::vector<int> choice = choices ? codes_of_response(r.columns[0]) : std::vector<int>{};
    for (std::size_t i = 0; i < rows_.size(); ++i)
      for (std::size_t k = 0; k < dimension; ++k)
        s.y.push_back(fitted_   ? fitted_->spec.y[k]
                      : choices ? (choice[i] == static_cast<int>(order[k]) ? 1.0 : 0.0)
                                : column_of_response(r.columns[order[k]])[i]);
    if (!m_.weights.empty() && !fitted_) s.weight = column_of_response(m_.weights);
    if (entry.vector && fitted_ && fitted_->windowed) return detail_lowering::lower_unobserved_rows(rows_.size(), out_);
    if (entry.vector && !fitted_ && r.kind == response_kind::joint)
      return detail_lowering::lower_joint_intervals(
          r, [this](const std::string& name) -> const numbers& { return column_of_response(name); }, out_);
    if (entry.vector) return;  // a multinomial law of size 0 reads the trials of a row from its counts, checked by validate()
    for (const distrib_data_field& field : entry.data_fields) {
      s.distrib_data.push_back(static_cast<int>(s.data_column.size()));
      s.data_column.push_back(column(r.fields.at(field.name)));
      if (fitted_ && field.name == "size") check_new_size(r.fields.at(field.name), s.data_column.back());
    }
    if (fitted_) {
      if (fitted_->windowed) detail_lowering::lower_unobserved_rows(rows_.size(), out_);
      if (drawn_series_)
        for (std::size_t i = 0; i < drawn_series_->size(); ++i)
          if ((*drawn_series_)[i]) s.y[i] = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    const bool exact = r.kind == response_kind::columns || detail_shared::transform_name(r.kind) != nullptr;
    if (!exact || !r.entry_column.empty() || !r.exit_column.empty())
      detail_lowering::lower_observed_intervals(
          r, [this](const std::string& name) -> const numbers& { return column_of_response(name); }, out_);
  }

  void check_new_size(const std::string& name, const numbers& size) const {
    for (std::size_t i = 0; i < size.size(); ++i)
      if (size[i] < 0.0 || size[i] != std::floor(size[i]))
        throw model_error(model_error_code::invalid_number, {.column = name, .row = rows_[i] + 1},
                          "`size` must be an integer from 0 on, and column " + quoted(name) + " is " +
                              detail_names::number_text(size[i]) + " in row " + std::to_string(rows_[i] + 1));
  }

  static const term_sum& constant() {
    static const term_sum sum{intercept_term()};
    return sum;
  }

  void lower_parameters() {
    distrib_description free = *m_.distrib;  // with every parameter, those held included
    free.parameters.clear();
    const bool vector = distrib_catalogue().entry(free.name).vector;
    // the parameters of a margin that are held are named `<coordinate>.<parameter>` as the others are
    std::map<std::string, hyper_setting> settings = m_.distrib->parameters;
    for (std::size_t k = 0; k < free.margins.size(); ++k) {
      for (const auto& [name, setting] : free.margins[k].parameters)
        settings.insert_or_assign(m_.response->columns.at(k) + "." + name, setting);
      free.margins[k].parameters.clear();
    }
    std::vector<described_parameter> table = described_parameters(free, out_.response_coordinates);
    if (free.atoms.size() > 1) {  // a user who adds a second point must see that the equations change their meaning
      std::string names;
      for (const described_parameter& p : table)
        if (p.role == described_parameter_role::atom_mass && p.component <= 1)
          names += (names.empty() ? "" : ", ") + quoted(p.name);
      decide({}, {}, "With more than one point of mass the equations of " + names + " have the link `alr`: each gives the "
                     "logarithm of the probability of its point over the probability left to the law. With one point it is "
                     "the logit of the probability.");
    }
    const bool transformed = detail_shared::transform_name(m_.response->kind) != nullptr;
    if (transformed) table.push_back(detail_lowering::transform_exponent(m_.response->kind));
    engine::row_model_spec& s = out_.spec;
    limited_ = !vector;
    predictor_limit_ = vector ? engine::row_vector_predictor_capacity : engine::row_predictor_capacity;
    // a parameter takes a predictor of its own, so the parameters of the law of a vector are at most the predictors
    const int parameter_limit = vector ? predictor_limit_ : std::min(predictor_limit_, engine::row_param_capacity);
    if (table.size() > static_cast<std::size_t>(parameter_limit))
      throw model_error(model_error_code::capacity_exceeded,
                        {.capacity = exceeded_capacity("law_parameters", table.size(), parameter_limit)},
                        "the law has " + std::to_string(table.size()) + " parameters, those held included, and the "
                        "engine holds " + std::to_string(parameter_limit));

    const auto named = [](const auto& map, const described_parameter& p) {
      const auto at = map.find(p.name);
      return at != map.end() || p.bare_name.empty() ? at : map.find(p.bare_name);
    };
    const std::optional<component_description>& components = m_.distrib->components;
    const bool chain = components && components->kind == component_kind::hidden_states;
    const auto is_law = [&](const described_parameter& p) {  // the moves and the first state are not in the law's parameters
      return p.role != described_parameter_role::transition && p.role != described_parameter_role::initial_state;
    };
    const auto n_law = static_cast<std::size_t>(std::ranges::count_if(table, is_law));
    if (chain)
      detail_lowering::check_chain_law(*components, static_cast<int>(n_law) + components->count - 1);
    if (chain) chain_ = detail_lowering::plan_chain(m_);
    std::map<std::string, std::size_t> met;  // the first parameter that reads an equation; components may share it
    std::pair<std::string, int> reader;      // the equation being read, and the component if it is of one alone
    // until all the predictors are met, the nodes are counted from the most that there can be
    s.n_predictors = predictor_limit_;
    out_.parameters.resize(table.size());
    s.param_value.assign(table.size(), -1);
    own_predictors_.assign(table.size(), -1);
    // the value that feeds a parameter; another equation may ask for it first
    const auto lower_parameter = [&](std::size_t index) {
      if (s.param_value[index] >= 0) return;
      const described_parameter& p = table[index];
      const detail_lowering::parameter_source source = detail_lowering::source_of(m_, p);
      const map_description link = source.link ? *source.link : p.default_link;
      // the matrix of a vector law, the shares and the points of mass are on their free scale inside the law
      const bool mass = p.role == described_parameter_role::atom_mass && p.default_link.name != "alr";
      if (mass && link != p.default_link && !detail_shared::is_mass_link(link))
        refuse(model_error_code::unsupported_combination, source.equation, {}, detail_shared::refused_mass_link(link),
               "Leave the link out");
      const bool own_scale =
          p.on_link_scale || p.default_link.name == "alr" || p.of_matrix || (mass && link == p.default_link);
      if (own_scale && link != p.default_link)
        refuse(model_error_code::unsupported_combination, source.equation, {},
               "the law takes it on the scale of " + quoted(p.default_link.name) + ", and no other link",
               p.on_link_scale ? "Give the link to the law" : "Leave the link out");
      lowered_parameter lowered{p.name, link, {}, p.component, p.to, own_scale};
      if (const auto [at, added] = met.try_emplace(source.equation, index); !added) {
        out_.parameters[index] = out_.parameters[at->second];
        out_.parameters[index].component = p.component;
        s.param_value[index] = s.param_value[at->second];
        return;
      }
      if (!is_law(p) && (chain_->by_coordinate || p.role == described_parameter_role::initial_state)) {
        out_.parameters[index] = std::move(lowered);  // a coordinate read by the step: number_chain()
        return;
      }
      if (const auto setting = named(settings, p); setting != settings.end()) {
        if (setting->second.state == hyper_state::candidates) not_plain("a parameter chosen among candidates", p.name);
        if (setting->second.state == hyper_state::hold) lowered.held = setting->second.values.at(0);
      }
      int value = -1;
      if (lowered.held) {
        // a held parameter is a predictor with an offset alone, on the scale that the law reads
        if (p.default_link.name == "alr") not_plain("a share held at a value", p.name);
        own_predictors_[index] = value = new_predictor({});
        add_offset(value, numbers(rows_.size(), own_scale ? engine_map(link).forward(*lowered.held) : *lowered.held));
        if (!own_scale) lowered.link = identity_map();
      } else {
        const std::vector<placed_term> terms = terms_of(source.terms ? *source.terms : constant(), source.equation);
        if (p.role == described_parameter_role::component_weight && components->kind == component_kind::latent_classes &&
            std::ranges::any_of(terms, [](const placed_term& t) { return is_node(*t.term); }))
          refuse(model_error_code::unsupported_combination, source.equation, {},
                 "the weight of a latent class is a sum of terms linear in their coefficients, without formulas, curves, "
                 "smooths of a value and values of parameters");
        const std::pair before = std::exchange(reader, {source.equation, source.equation == p.name ? 0 : p.component});
        value = value_of(terms, !components);  // only a recursion driven by scores needs a predictor for each parameter
        reader = before;
        own_predictors_[index] = linear_part(terms, value);
      }
      // the engine reads the logarithm of the probability of staying over that of the move
      s.param_value[index] = p.role == described_parameter_role::transition ? linked(value, affine_map(0.0, -1.0))
                             : own_scale                                    ? value
                                                                            : linked(value, detail_lowering::map_from_law(lowered));
      out_.parameters[index] = std::move(lowered);
    };
    natural_value_ = [&](const placed_term& t) {
      const auto& [name, component] = std::get<parameter_value_content>(t.term->content);
      auto at = std::ranges::find(table, name, &described_parameter::name);
      if (components && (component || detail_lowering::source_of(m_, *at).equation != name)) {
        // without a number, the component of the equation that reads it
        if (!component && (!reader.second || (t.equation != reader.first && !t.equation.starts_with(reader.first + "."))))
          refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
                 quoted(name) + " differs between the components, and an equation that they share reads it",
                 "Say which component is read, or give each component an equation of its own");
        const int read = component ? component : reader.second;
        at = std::ranges::find_if(table, [&](const described_parameter& p) { return p.name == name && p.component == read; });
      }
      if (at == table.end()) at = std::ranges::find(table, name, &described_parameter::bare_name);
      const auto index = static_cast<std::size_t>(at - table.begin());
      lower_parameter(index);
      if (detail_lowering::reads_log_odds(out_.parameters[index]))  // the probability itself, from the value of its equation
        return linked(s.nodes[static_cast<std::size_t>(s.param_value[index] - s.n_predictors)].input[0], out_.parameters[index].link);
      if (!out_.parameters[index].free_scale) return s.param_value[index];
      if (out_.parameters[index].link.name == "alr")
        refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
               quoted(name) + " is a share, which depends on the equations of all the shares, and cannot be read in this version");
      return linked(s.param_value[index], out_.parameters[index].link);
    };
    for (std::size_t index = 0; index < table.size(); ++index) {
      if (index == n_law)  // the predictors of the states follow those of the law
        for (int k = 1; k < components->count; ++k) chain_->states.push_back(new_predictor({}));
      lower_parameter(index);
    }
    number_values();
    parameter_values_ = s.param_value;
    if (chain_) {
      if (!chain_->by_coordinate) chain_->moves = {s.param_value[n_law], s.param_value[n_law + 1]};
      s.param_value.resize(n_law);
      s.param_value.insert(s.param_value.end(), chain_->states.begin(), chain_->states.end());
    }
    if (chain_)
      detail_lowering::check_chain_predictors(*components, s.n_predictors);
    if (transformed) detail_lowering::add_transform_nodes(s, m_.response->kind);
    check_nodes();
  }

  // ---- values: the linear predictors, then the nodes

  int new_predictor(std::vector<placed_term> terms) {
    if (equations_.size() == static_cast<std::size_t>(predictor_limit_))
      throw model_error(model_error_code::capacity_exceeded,
                        {.capacity = exceeded_capacity("linear_predictors",
                                                       std::numeric_limits<double>::quiet_NaN(), predictor_limit_)},
                        "the model needs more than " + std::to_string(predictor_limit_) +
                            " linear predictors, which is what the engine holds");
    equations_.push_back(std::move(terms));
    return static_cast<int>(equations_.size()) - 1;
  }

  // the value `v` through the inverse of a link, one node for all that read it
  int linked(int v, const map_description& link) {
    if (link.name == "identity") return v;
    for (const auto& [input, map, value] : links_)
      if (input == v && map == link) return value;
    engine::row_model_spec& s = out_.spec;
    engine::pointwise_node node;
    node.kind = engine::pointwise_node_kind::link;
    node.input[0] = v;
    node.link = engine_map(link);
    s.nodes.push_back(node);
    links_.emplace_back(v, link, s.n_predictors + static_cast<int>(s.nodes.size()) - 1);
    return std::get<2>(links_.back());
  }

  std::vector<placed_term> terms_of(const term_sum& sum, const std::string& equation) {
    std::vector<placed_term> terms;
    expand(sum, equation, terms);
    return terms;
  }

  // The value of a sum: a predictor for the terms linear in their coefficients, a node for each of the others, and one
  // more for their sum. The same sum is one value, but two parameters never share a predictor.
  int value_of(const std::vector<placed_term>& terms, bool of_parameter, bool argument = false) {
    const int value = value_of_sum(terms, of_parameter);
    detail_shared::read_equation read{{}, argument};
    for (const placed_term& t : terms) read.terms.push_back({t.term, t.equation});
    const auto same = std::ranges::find(read_equations_, read.terms, &detail_shared::read_equation::terms);
    if (same == read_equations_.end()) read_equations_.push_back(std::move(read));
    else same->argument = same->argument && argument;
    return value;
  }
  int value_of_sum(const std::vector<placed_term>& terms, bool of_parameter) {
    if (const auto at = values_.find(terms); at != values_.end())
      if (!of_parameter || std::ranges::any_of(terms, [&](const placed_term& t) { return is_node(*t.term) || is_positive(t); }) ||
          of_parameters_.insert(at->second).second)
        return at->second;
    std::vector<placed_term> linear, positive, nodes;
    for (const placed_term& t : terms) (is_node(*t.term) ? nodes : is_positive(t) ? positive : linear).push_back(t);
    int value = -1;
    if (nodes.empty() && positive.empty()) {
      value = new_predictor(terms);
      if (of_parameter) of_parameters_.insert(value);
    } else {
      std::vector<int> parts;
      if (!positive.empty()) parts.push_back(positive_node(linear, positive));
      else if (!linear.empty()) parts.push_back(value_of_sum(linear, false));
      for (const placed_term& t : nodes) parts.push_back(node_of(t));
      value = parts.size() == 1 ? parts.front()
                                : at_term(nodes.front(), [&] { return detail_lowering::add_sum(out_.spec, parts); });
    }
    values_.emplace(terms, value);
    return value;
  }

  // the predictor of the terms linear in their coefficients, to which a recursion adds its state; -1: there are none
  int linear_part(const std::vector<placed_term>& terms, int value) const {
    if (value < predictor_limit_) return value;
    std::vector<placed_term> linear;
    for (const placed_term& t : terms)
      if (!is_node(*t.term) && !is_positive(t)) linear.push_back(t);
    return linear.empty() ? -1 : values_.at(linear);
  }

  // ---- positive effects: the engine has b = log(u) for an effect u, whose value alone is a predictor, and a node adds the sum
  // of x exp(b) to the predictor of the linear terms

  bool is_positive(const placed_term& t) const { return detail_shared::has_positive_effects(m_, *t.term); }

  int positive_node(const std::vector<placed_term>& linear, const std::vector<placed_term>& positive) {
    const int rest = linear.empty() ? new_predictor({}) : value_of_sum(linear, false);
    std::vector<positive_effect_values> effects;
    for (const placed_term& t : positive) {
      const std::vector<int> columns = positive_columns(t);
      for (std::size_t k = 0; k < columns.size(); ++k) {
        const auto same = [&](const positive_place& one) { return one.term == t && one.effect == static_cast<int>(k); };
        auto at = std::ranges::find_if(positive_places_, same);
        if (at == positive_places_.end()) at = positive_places_.insert(at, {t, static_cast<int>(k), new_predictor({})});
        effects.push_back({.effect = at->predictor, .column = columns[k]});
      }
    }
    constexpr int limit = detail_shared::positive_effect_limit;
    if (effects.size() > static_cast<std::size_t>(limit))
      refuse(model_error_code::capacity_exceeded, positive.front().equation, {},
             "it has " + std::to_string(effects.size()) + " positive effects, and the engine holds " + std::to_string(limit) +
                 " in one equation",
             "Give a Gaussian law to some of them", {.capacity = exceeded_capacity("positive_effects", effects.size(), limit)});
    return add_positive_effects_node(out_.spec, rest, effects);
  }

  // the data column that multiplies each effect of the term; -1: it multiplies 1
  std::vector<int> positive_columns(const placed_term& t) {
    std::vector<int> out;
    if (const auto* r = std::get_if<random_content>(&t.term->content)) {
      for (const std::string& name : r->columns) out.push_back(name == "1" ? -1 : data_column(name));
    } else if (const auto* p = std::get_if<penalized_content>(&t.term->content)) {
      for (const std::string& name : p->columns) {
        if (data_.kind(name) == column_kind::numeric) {
          out.push_back(data_column(name));
          continue;
        }
        for (std::int64_t j = 0; j < data_.width(name); ++j) {  // filled with the rows of the term, once it has coordinates
          late_columns_.push_back({static_cast<int>(out_.spec.data_column.size()), t, static_cast<int>(out.size())});
          out.push_back(late_columns_.back().data);
          out_.spec.data_column.emplace_back();
        }
      }
    } else {
      const auto& c = std::get<block_coordinate_content>(t.term->content);
      if (c.subtracted)
        refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
               "a positive effect is subtracted from the equation, which is not in this version", "Add it");
      if (c.multipliers.size() < 2) {
        out.push_back(c.multipliers.empty() ? -1 : data_column(c.multipliers.front()));
      } else {
        std::string name;
        numbers product(rows_.size(), 1.0);
        for (const std::string& one : c.multipliers) {
          name += (name.empty() ? "" : " * ") + one;
          for (std::size_t i = 0; i < product.size(); ++i) product[i] *= column(one)[i];
        }
        const auto [at, added] = data_columns_.try_emplace(name, static_cast<int>(out_.spec.data_column.size()));
        if (added) out_.spec.data_column.push_back(std::move(product));
        out.push_back(at->second);
      }
    }
    return out;
  }

  // the rows of each effect in its own predictor, where it has the multiplier 1
  void place_positive_effects(std::vector<std::pair<int, const term_rows*>>& placed) {
    const numbers ones(rows_.size(), 1.0);
    for (const auto& [t, k, predictor] : positive_places_) {
      const term_rows& all = rows_of(t);
      term_rows& own = positive_rows_.emplace_back();
      if (all.levels.empty()) {
        own.first = all.first + k, own.count = 1;
        own.design.push_back(engine::design_column(0, ones, own.first));
      } else {
        own.levels.push_back(all.levels[static_cast<std::size_t>(k)]);
        own.levels.back().value = ones;
      }
      placed.emplace_back(predictor, &own);
    }
    for (const late_column& c : late_columns_) {
      const term_rows& all = rows_of(c.term);
      numbers& v = out_.spec.data_column[static_cast<std::size_t>(c.data)];
      v.assign(rows_.size(), 0.0);
      for (const engine::design_entries& d : all.design)
        for (std::size_t e = 0; e < d.value.size(); ++e)
          if (d.coefficient[e] == all.first + c.effect) v[e / static_cast<std::size_t>(d.width)] += d.value[e];
    }
  }

  // f(), whose model_error gets the place of the term
  template <class F>
  std::invoke_result_t<F> at_term(const placed_term& t, F&& f) {
    try {
      return f();
    } catch (const model_error& e) {
      if (!e.place().term.empty()) throw;
      refuse(e.code(), t.equation, identifier(t), e.sentence(), e.remedy(), e.place());
    } catch (const std::invalid_argument& e) {
      refuse(model_error_code::invalid_number, t.equation, identifier(t), e.what());
    }
  }

  // the name of the equation of a part of a term, such as `mu.Asym`
  std::string inner_equation(const placed_term& t, const std::string& part) {
    const std::string name = t.equation + "." + part;
    std::string unique = name;
    for (int k = 2; !inner_equations_.insert(unique).second; ++k) unique = name + " (" + std::to_string(k) + ")";
    return unique;
  }

  // the interval of the argument of a smooth of a value; none: nobody gives it
  std::optional<value_range> range_of(const placed_term& t, const smooth_of_term_options& options) {
    if (options.range && options.range->from && options.range->to) return options.range;
    if (fitted_) {
      const auto at = std::ranges::find_if(
          fitted_->smooths, [&](const lowered_smooth& s) { return s.equation == t.equation && s.term == identifier(t); });
      if (at == fitted_->smooths.end() || at->margins.size() != 1) another_model();
      return value_range{at->margins.front().lower, at->margins.front().upper};
    }
    const std::pair key{t.equation, identifier(t)};
    if (ranges_)
      if (const auto at = ranges_->find(key); at != ranges_->end()) return at->second;
    if (!assumed_) return std::nullopt;
    const value_range said = assumed_->try_emplace(key, options.range.value_or(value_range{})).first->second;
    // any interval with the end that is given: the caller lowers the model again once it knows the other
    if (said.from) return value_range{*said.from, *said.from + 1.0};
    if (said.to) return value_range{*said.to - 1.0, *said.to};
    return value_range{0.0, 1.0};
  }

  int node_of(const placed_term& t) {
    if (const auto at = node_values_.find(t); at != node_values_.end()) return at->second;
    int value = -1;
    if (const auto* f = std::get_if<formula_content>(&t.term->content)) {
      value = add_nonlinear(t, f->parameters, [&](const std::vector<int>& read, const auto&) {
        std::vector<int> natural;
        std::vector<std::string> names;
        for (std::size_t j = 0; j < read.size(); ++j) {
          names.push_back(f->parameters[j].name);
          natural.push_back(linked(read[j], f->parameters[j].link.value_or(identity_map())));
        }
        return detail_lowering::add_formula(out_.spec, f->text, names, natural,
                                            [&](const std::string& name) { return data_column(name); });
      });
    } else if (const auto* c = std::get_if<curve_content>(&t.term->content)) {
      std::vector<nonlinear_parameter>& all = curves_[t] = detail_lowering::curve_parameters(c->name);
      for (nonlinear_parameter& p : all)
        if (const auto said = std::ranges::find(c->parameters, p.name, &nonlinear_parameter::name); said != c->parameters.end()) {
          p.equation = said->equation, p.start = said->start;
          if (said->link) p.link = said->link;
        }
      value = add_nonlinear(t, all, [&](const std::vector<int>& read, const std::vector<bijector::scalar_bijector>& links) {
        std::vector<int> columns;
        for (const std::string& name : c->columns) columns.push_back(data_column(name));
        return detail_lowering::add_curve(out_.spec, c->name, read, links, columns);
      });
    } else if (const auto* smooth = std::get_if<smooth_of_content>(&t.term->content)) {
      detail_lowering::value_smooth made =
          at_term(t, [&] { return detail_lowering::make_value_smooth(smooth->options, range_of(t, smooth->options)); });
      const int argument = value_of(terms_of(smooth->argument, inner_equation(t, "argument")), false, true);
      if (!value_smooths_.empty() && out_.spec.response_dimension > 1)
        refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
               "it is the second smooth of a value of the model, and a model with the law of a vector takes one in this version");
      engine::pointwise_node node;
      node.kind = engine::pointwise_node_kind::smooth_of_value;
      node.input[0] = argument;
      out_.spec.nodes.push_back(node);
      value = out_.spec.n_predictors + static_cast<int>(out_.spec.nodes.size()) - 1;
      if (const std::string& by = smooth->options.by; !by.empty())
        value = at_term(t, [&] {
          return detail_lowering::add_formula(out_.spec, "curve * number", {"curve"}, {value},
                                              [&](const std::string&) { return data_column(by); });
        });
      // the argument may have a smooth of its own, which comes first among the nodes and here
      made.smooth.equation = t.equation, made.smooth.term = identifier(t), made.smooth.by = smooth->options.by;
      value_smooths_.emplace_back(t, std::move(made));
    } else {
      value = natural_value_(t);
    }
    node_values_.emplace(t, value);
    return value;
  }

  template <class Add>
  int add_nonlinear(const placed_term& t, const std::vector<nonlinear_parameter>& parameters, Add&& add) {
    lowered_nonlinear_term lowered{t.equation, identifier(t), -1, {}};
    std::vector<int> read;
    std::vector<bijector::scalar_bijector> links;
    for (const nonlinear_parameter& p : parameters) {
      read.push_back(value_of(terms_of(p.equation, inner_equation(t, p.name)), false));
      const map_description link = p.link.value_or(identity_map());
      // a link of a formula is a node as soon as it is read; the engine writes those of a curve
      if (std::holds_alternative<formula_content>(t.term->content)) linked(read.back(), link);
      links.push_back(engine_map(link));
      lowered.parameters.push_back({p.name, link, read.back(), p.start});
    }
    lowered.value = at_term(t, [&] { return add(read, links); });
    out_.nonlinear_terms.push_back(std::move(lowered));
    return out_.nonlinear_terms.back().value;
  }

  int data_column(const std::string& name) {
    engine::row_model_spec& s = out_.spec;
    const auto [at, added] = data_columns_.try_emplace(name, static_cast<int>(s.data_column.size()));
    if (added) s.data_column.push_back(column(name));
    return at->second;
  }

  // the nodes follow the predictors, whose number is known now
  void number_values() {
    engine::row_model_spec& s = out_.spec;
    const int from = s.n_predictors, shift = from - static_cast<int>(equations_.size());
    const auto renumber = [&](int& v) { v -= v >= from ? shift : 0; };
    for (engine::pointwise_node& node : s.nodes) renumber(node.input[0]);
    for (engine::formula_node_spec& f : s.formulas) std::ranges::for_each(f.input, renumber);
    std::ranges::for_each(s.param_value, renumber);
    for (lowered_nonlinear_term& t : out_.nonlinear_terms) {
      renumber(t.value);
      for (lowered_nonlinear_parameter& p : t.parameters) renumber(p.value);
    }
    s.n_predictors -= shift;
    if (!s.offset.empty()) s.offset.resize(equations_.size());
  }

  void check_nodes() {
    const engine::row_model_spec& s = out_.spec;
    if (!limited_ || s.nodes.size() <= static_cast<std::size_t>(engine::row_node_capacity)) return;
    const auto count = [&](engine::pointwise_node_kind kind) {
      return std::to_string(std::ranges::count(s.nodes, kind, &engine::pointwise_node::kind));
    };
    const char* const transform = detail_shared::transform_name(m_.response->kind);
    throw model_error(model_error_code::capacity_exceeded,
                      {.capacity = exceeded_capacity("nodes", s.nodes.size(), engine::row_node_capacity)},
                      "the model needs " + std::to_string(s.nodes.size()) + " nodes and the engine holds " +
                          std::to_string(engine::row_node_capacity) + ": " + count(engine::pointwise_node_kind::link) +
                          " for links, " + count(engine::pointwise_node_kind::formula) +
                          " for formulas, curves and sums that contain them, " +
                          count(engine::pointwise_node_kind::smooth_of_value) + " for smooths of a value" +
                          (s.response_value >= 0 ? std::string(", 2 for the ") + transform + " transform" : ""),
                      "Write a formula that is read by another inside it, or give a parameter the link `identity`");
  }

  void add_offset(int predictor, const numbers& v) {
    auto& offsets = out_.spec.offset;
    offsets.resize(static_cast<std::size_t>(out_.spec.n_predictors));
    numbers& o = offsets[static_cast<std::size_t>(predictor)];
    o.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) o[i] += v[i];
  }

  // the terms of an equation, each value read being replaced by its own terms
  void expand(const term_sum& sum, const std::string& equation, std::vector<placed_term>& terms) {
    for (const model_term& t : sum.terms) {
      if (const auto* v = std::get_if<value_content>(&t.content)) {
        expand(m_.values.at(v->value), v->value, terms);
        continue;
      }
      const placed_term one{equation, &t};
      if (!identifiers_.contains(one)) {
        const std::string name = term_identifier(t);
        std::string unique = name;
        for (int k = 2; !taken_.emplace(equation, unique).second; ++k) unique = name + " (" + std::to_string(k) + ")";
        identifiers_[one] = unique;
      }
      terms.push_back(one);
    }
  }
  const std::string& identifier(const placed_term& t) const { return identifiers_.at(t); }

  // ---- identifiability

  // Which smooths lose the constant.
  void find_constraints() {
    const detail_shared::constant_use use = detail_shared::find_constants(read_equations_, data_);
    for (const detail_shared::placed_term& t : use.without_constant) constrained_.insert({t.equation, t.term});
    for (const detail_shared::read_equation& e : read_equations_)
      for (const detail_shared::placed_term& t : e.terms)
        if (const std::string& curve = detail_shared::shared_curve_of(*t.term); !curve.empty()) {
          std::vector<placed_term>& places = places_of_curve_[curve];
          const placed_term one{t.equation, t.term};
          if (std::ranges::find(places, one) == places.end()) places.push_back(one);
        }
    for (const detail_shared::placed_term& t : use.without_effect) {
      const auto* s = std::get_if<smooth_content>(&t.term->content);
      const std::string& by = s ? s->options.by : std::get<tensor_smooth_content>(t.term->content).options.by;
      decide(t.equation, identifier({t.equation, t.term}),
             "The curves of the levels of " + quoted(by) + " have no constant of their own, and the equation has no "
             "effect of " + quoted(by) + ": add a linear term of this column if the levels differ in their mean.");
    }
  }

  // The coordinates of the smooths of a value, after those of the rows of the design. The engine evaluates the whole
  // basis, so the constant leaves it through a coefficient held at zero.
  void lower_value_smooths() {
    for (std::size_t k = 0; k < value_smooths_.size(); ++k) {
      auto& [t, made] = value_smooths_[k];
      lowered_smooth& s = made.smooth;
      std::vector<std::string> labels;
      for (int j = 1; j <= s.columns; ++j) labels.push_back("basis[" + std::to_string(j) + "]");
      s.first = made.block.coefficient_first = new_coordinates(t, labels);
      term_rows_[t].first = s.first, term_rows_[t].count = s.columns;
      report_margins(s);
      decide(s.equation, s.term, "Where the argument is outside this interval, the curve goes on as a straight line.");
      if (constrained_.contains(t)) {
        const int j = s.margins.front().basis == smooth_basis::legendre ? 0 : s.columns - 1;
        out_.held.push_back({s.first + j, 0.0});
        decide(s.equation, s.term, "The coefficient " + quoted(labels[static_cast<std::size_t>(j)]) + " is held at 0, because " +
                                       (s.by.empty() ? "the constant" : quoted(s.by)) +
                                       " is in the equation or belongs to another term.",
               {s.first + j});
      }
      out_.spec.smooths.push_back(made.block);
      if (made.knots) out_.value_bases.push_back(made.knots);
      out_.smooths.push_back(std::move(s));
    }
  }

  // ---- the rows of a term

  int new_coordinates(const placed_term& t, const std::vector<std::string>& labels) {
    const int first = static_cast<int>(out_.coordinates.size());
    for (const std::string& label : labels) out_.coordinates.push_back({t.equation, identifier(t), label});
    out_.terms.push_back({t.equation, identifier(t), first, static_cast<int>(labels.size()), -1, *t.term});
    return first;
  }

  // one coordinate per row and term: a second place of the same term, in a value, shares the first one's
  const term_rows& rows_of(const placed_term& t) {
    const auto [at, added] = term_rows_.try_emplace(t);
    if (added) at->second = std::visit([&](const auto& content) { return make_rows(content, t); }, t.term->content);
    return at->second;
  }

  template <class Content>
  term_rows make_rows(const Content&, const placed_term& t) {
    not_plain("a term of this kind", t.equation, identifier(t));
  }

  // a recursion adds its state to the predictor by itself
  term_rows make_rows(const score_driven_content&, const placed_term&) { return {}; }
  term_rows make_rows(const recursion_level_content&, const placed_term&) { return {}; }
  // nor has a break-point term rows of its own: see number_break_points()
  term_rows make_rows(const break_point_content&, const placed_term&) { return {}; }

  term_rows make_rows(const intercept_content&, const placed_term& t) {
    return numbered({{engine::design_column(0, numbers(rows_.size(), 1.0), 0)}, {"intercept"}}, t);
  }

  term_rows make_rows(const offset_content& c, const placed_term&) {
    term_rows out;
    out.offset = column(c.column);
    return out;
  }

  // the columns of a term, the coefficients being counted from zero as they are added
  struct column_rows {
    std::vector<engine::design_entries> design;
    std::vector<std::string> labels;
  };

  void add_columns(const std::string& name, column_rows& out) {
    needed(name);
    const int first = static_cast<int>(out.labels.size());
    const std::size_t n = rows_.size();
    if (data_.kind(name) == column_kind::numeric) {
      out.design.push_back(engine::design_column(0, column(name), first));
      out.labels.push_back(name);
      return;
    }
    const auto width = static_cast<std::size_t>(data_.width(name));
    const std::vector<std::string>* names = &data_.matrix_column_names(name);
    if (fitted_) {
      const auto at = std::ranges::find(fitted_->columns, name, &lowered_column::name);
      if (at == fitted_->columns.end()) another_model();
      names = &at->column_names;
    }
    if (!names->empty())
      out.labels.insert(out.labels.end(), names->begin(), names->end());
    else
      for (std::size_t j = 1; j <= width; ++j) out.labels.push_back(name + "[" + std::to_string(j) + "]");
    engine::design_entries d;
    if (data_.kind(name) == column_kind::dense_matrix) {
      numbers all(static_cast<std::size_t>(data_.rows()) * width);
      data_.read_matrix(name, all, matrix_order::row_major);
      d.width = static_cast<int>(width);
      for (const std::int64_t i : rows_)
        for (std::size_t j = 0; j < width; ++j) {
          d.value.push_back(all[static_cast<std::size_t>(i) * width + j]);
          d.coefficient.push_back(first + static_cast<int>(j));
        }
    } else {
      const sparse_rows all = data_.read_sparse_rows(name);
      const auto row = [&](std::int64_t i) {
        return std::pair(all.offsets[static_cast<std::size_t>(i)], all.offsets[static_cast<std::size_t>(i) + 1]);
      };
      for (const std::int64_t i : rows_) d.width = std::max(d.width, static_cast<int>(row(i).second - row(i).first));
      d.value.assign(n * static_cast<std::size_t>(d.width), 0.0);
      d.coefficient.assign(d.value.size(), -1);
      for (std::size_t i = 0; i < n; ++i) {
        const auto [from, to] = row(rows_[i]);
        std::size_t e = i * static_cast<std::size_t>(d.width);
        for (std::int64_t q = from; q < to; ++q, ++e) {
          d.value[e] = all.values[static_cast<std::size_t>(q)];
          d.coefficient[e] = first + static_cast<int>(all.indices[static_cast<std::size_t>(q)]);
        }
      }
    }
    out.design.push_back(std::move(d));
  }

  void add_factor(const std::string& name, factor_coding coding, const placed_term& t, column_rows& out) {
    const std::vector<std::string>* known = nullptr;
    if (fitted_) {
      const auto at = std::ranges::find_if(fitted_->factors, [&](const lowered_factor& f) {
        return f.equation == t.equation && f.term == identifier(t) && f.column == name;
      });
      if (at == fitted_->factors.end()) another_model();
      known = &at->levels;
    }
    const used_levels u = levels_with_rows(name, t, known);
    out_.factors.push_back({t.equation, identifier(t), name, u.labels, coding});
    const int first = static_cast<int>(out.labels.size()), L = static_cast<int>(u.labels.size());
    if (L < 2 && coding != factor_coding::full)
      refuse(model_error_code::not_identified, t.equation, identifier(t),
             "the factor " + quoted(name) + " has one level in the rows used: " + quoted(u.labels.front()));
    const int reference = coding == factor_coding::treatment ? 0 : coding == factor_coding::sum ? L - 1 : -1;
    for (int l = 0; l < L; ++l)
      if (l != reference) out.labels.push_back(name + "[" + u.labels[static_cast<std::size_t>(l)] + "]");
    engine::design_entries d;
    d.width = coding == factor_coding::sum ? L - 1 : 1;
    for (const int l : u.code)
      for (int e = 0; e < d.width; ++e) {
        const bool last_of_sum = coding == factor_coding::sum && l == reference;
        const bool filled = last_of_sum || (e == 0 && l != reference);
        d.value.push_back(last_of_sum ? -1.0 : filled ? 1.0 : 0.0);
        d.coefficient.push_back(last_of_sum ? first + e
                                : filled    ? first + l - (coding == factor_coding::treatment ? 1 : 0)
                                            : -1);
      }
    out.design.push_back(std::move(d));
    if (reference >= 0)
      decide(t.equation, identifier(t),
             coding == factor_coding::treatment
                 ? "The level " + quoted(u.labels.front()) + " of " + quoted(name) + " is the reference and has no coefficient."
                 : "The coefficients of " + quoted(name) + " sum to zero: that of the level " + quoted(u.labels.back()) +
                       " is minus the sum of the others.");
  }

  // gives the coefficients of a term their coordinates
  term_rows numbered(column_rows c, const placed_term& t) {
    term_rows out;
    if (!t.term->shared_coefficients.empty()) return numbered_with_shared(std::move(c), t);
    out.first = new_coordinates(t, c.labels), out.count = static_cast<int>(c.labels.size());
    for (engine::design_entries& d : c.design)
      for (int& k : d.coefficient)
        if (k >= 0) k += out.first;
    out.design = std::move(c.design);
    return out;
  }

  // The same when some coefficients have a shared name: the first of a name takes the coordinate, the others read it.
  term_rows numbered_with_shared(column_rows c, const placed_term& t) {
    const std::map<std::string, std::string>& shared = t.term->shared_coefficients;
    for (const auto& [label, name] : shared)
      if (std::ranges::find(c.labels, label) == c.labels.end())
        refuse(model_error_code::unknown_name, t.equation, identifier(t),
               "it has no coefficient " + quoted(label) + "; its coefficients are " + detail_names::listed_names(c.labels, label));
    term_rows out;
    const int first = static_cast<int>(out_.coordinates.size());
    std::vector<int> coordinate;  // of each coefficient
    std::vector<std::string> own;
    std::vector<std::pair<std::string, std::string>> read;  // label and name of those that have a coordinate already
    for (const std::string& label : c.labels) {
      const int next = first + static_cast<int>(own.size());
      const auto said = shared.find(label);
      if (said != shared.end()) {
        const auto [place, added] = shared_first_.try_emplace(said->second, next);
        if (!added) {
          coordinate.push_back(place->second);
          out.shared.push_back(place->second);
          read.emplace_back(label, said->second);
          continue;
        }
      }
      coordinate.push_back(next);
      own.push_back(label);
    }
    new_coordinates(t, own);
    lowered_term& lowered = out_.terms.back();
    if (own.empty()) lowered.first = coordinate.front();
    lowered.coordinates = coordinate;
    out.first = lowered.first, out.count = lowered.count;
    for (const auto& [label, name] : read) {
      const lowered_coordinate& at = out_.coordinates[static_cast<std::size_t>(shared_first_.at(name))];
      decide(t.equation, identifier(t),
             "The coefficient " + quoted(label) + " is " + quoted(at.label) + " of the term " + quoted(at.term) +
                 " in the equation of " + quoted(at.equation) + ", which has its row in the tables: both are " + quoted(name) + ".");
    }
    for (engine::design_entries& d : c.design) {
      for (int& k : d.coefficient)
        if (k >= 0) k = coordinate[static_cast<std::size_t>(k)];
      // a row names a coordinate once
      const auto width = static_cast<std::size_t>(d.width);
      for (std::size_t row = 0; row < d.coefficient.size(); row += width)
        for (std::size_t e = row + 1; e < row + width; ++e)
          for (std::size_t before = row; before < e && d.coefficient[e] >= 0; ++before)
            if (d.coefficient[before] == d.coefficient[e]) d.value[before] += d.value[e], d.value[e] = 0.0, d.coefficient[e] = -1;
    }
    out.design = std::move(c.design);
    return out;
  }

  term_rows make_rows(const linear_content& c, const placed_term& t) {
    column_rows r;
    for (const std::string& name : c.columns)
      if (is_factor(name))
        add_factor(name, c.options.coding.value_or(factor_coding::treatment), t, r);
      else
        add_columns(name, r);
    return numbered(std::move(r), t);
  }

  term_rows make_rows(const penalized_content& c, const placed_term& t) {
    column_rows r;
    for (const std::string& name : c.columns) add_columns(name, r);
    return numbered(std::move(r), t);
  }

  term_rows make_rows(const smooth_content& c, const placed_term& t) {
    const smooth_options& o = c.options;
    return smooth({{o.basis, o.dimension, o.degree, o.penalty, o.period, o.origin, o.range}}, {c.column}, o.by, t);
  }
  term_rows make_rows(const tensor_smooth_content& c, const placed_term& t) {
    std::vector<smooth_margin> margins = c.options.margins;
    margins.resize(c.columns.size());
    return smooth(margins, c.columns, c.options.by, t, c.options.common_to_margins);
  }

  term_rows smooth(const std::vector<smooth_margin>& margins, const std::vector<std::string>& names,
                   const std::string& by, const placed_term& t, bool common_to_margins = false) {
    std::vector<numbers> x;
    for (const std::string& name : names) x.push_back(column(name));
    const std::string& shared = detail_shared::shared_curve_of(*t.term);
    if (const auto at = curve_index_.find(shared); at != curve_index_.end()) return same_curve(out_.smooths[at->second], x, names.front(), t);
    const auto is_apart = [&](const placed_term& one) { return free_parts_->contains({one.equation, term_identifier(*one.term)}); };
    bool apart = !fitted_ && free_parts_ && is_apart(t);
    if (!shared.empty() && !fitted_)  // the values of all the places, those of this one first
      for (const placed_term& one : places_of_curve_.at(shared)) {
        if (one == t) continue;
        const numbers& others = column(std::get<smooth_content>(one.term->content).column);
        x.front().insert(x.front().end(), others.begin(), others.end());
        apart = apart || (free_parts_ && is_apart(one));
      }
    const bool by_factor = !by.empty() && is_factor(by);
    used_levels u;
    detail_lowering::smooth_rows r;
    if (fitted_) {
      const lowered_smooth* at = detail_lowering::smooth_of(*fitted_, t.equation, identifier(t));
      if (!at || at->margins.size() != x.size()) another_model();
      if (by_factor) u = levels_with_rows(by, t, &at->levels);
      r = {*at, detail_lowering::smooth_rows_at(*at, x, u.code)};
    } else {
      try {
        r = detail_lowering::make_smooth_rows(margins, x, constrained_.contains(t), common_to_margins,
                                              by_factor || apart || !shared.empty());
      } catch (const model_error& e) {
        refuse(e.code(), t.equation, identifier(t), e.sentence(), e.remedy(), e.place());
      } catch (const std::invalid_argument& e) {
        refuse(model_error_code::invalid_number, t.equation, identifier(t), e.what());
      }
    }
    lowered_smooth& s = r.smooth;
    for (std::size_t m = 0; m < names.size(); ++m) s.margins[m].column = names[m];
    s.equation = t.equation, s.term = identifier(t), s.by = by, s.also_at.clear();

    std::vector<std::string> labels;
    const auto add_labels = [&](const std::string& level) {
      const int free = std::max(s.free_columns, 0);
      for (int k = 1; k <= s.columns; ++k)
        labels.push_back(level + (k <= free ? "free[" + std::to_string(k) : "basis[" + std::to_string(k - free)) + "]");
    };
    const auto width = [&] { return static_cast<std::size_t>(r.rows.width); };
    if (by_factor) {
      if (!fitted_) u = levels_with_rows(by, t, nullptr);
      s.levels = u.labels, s.curves = static_cast<int>(u.labels.size());
    }
    const auto multiply = [&] {
      if (!by.empty() && !by_factor)
        for (std::size_t e = 0; e < r.rows.value.size(); ++e) r.rows.value[e] *= column(by)[e / width()];
    };
    multiply();
    if (apart) {
      if (const int curve = detail_lowering::separate_free_part(s, r.rows, u.code, s.curves); curve >= 0)
        refuse(model_error_code::not_identified, t.equation, identifier(t),
               "the rows" + (by_factor ? " of the level " + quoted(s.levels[static_cast<std::size_t>(curve)]) : std::string{}) +
                   " do not tell apart the functions that the penalty leaves free",
               by_factor ? "Give a penalty of a lower order, or leave out the rows of this level" : "Give a penalty of a lower order");
      r.rows = detail_lowering::smooth_rows_at(s, x, u.code);  // to the last bit those that new rows have
      multiply();
    }
    if (!shared.empty()) r.rows.value.resize(rows_.size() * width()), r.rows.coefficient.resize(rows_.size() * width());
    if (by_factor) {
      for (const std::string& level : u.labels) add_labels(by + "[" + level + "], ");
      for (std::size_t e = 0; e < r.rows.coefficient.size(); ++e)
        if (r.rows.coefficient[e] >= 0) r.rows.coefficient[e] += u.code[e / width()] * s.columns;
    } else {
      add_labels("");
    }
    report_margins(s);
    if (!shared.empty() && !s.transform.empty())
      decide(s.equation, s.term, "The basis is transformed so that the curve has mean zero over the values of all the columns that it is "
                                 "read at, because the constant belongs to other terms.");
    else
      report_constraint(s);
    if (apart && s.free_columns > 0) {
      const bool one = s.free_columns == 1;
      decide(s.equation, s.term, "Its penalty leaves " + (one ? "one function" : std::to_string(s.free_columns) + " functions") + " free: " +
                                     (one ? "its coefficient is" : "their coefficients are") + " on the criterion, and the other functions are "
                                     "orthogonal to " + (one ? "it" : "them") + " over the rows" + (by_factor ? " of each level." : "."));
    }
    term_rows out = numbered({{std::move(r.rows)}, std::move(labels)}, t);
    s.first = out_.terms.back().first;
    if (!shared.empty()) curve_index_[shared] = out_.smooths.size();
    out_.smooths.push_back(std::move(s));
    return out;
  }

  // The rows of a shared curve at the column of another term, which has no coordinates of its own.
  term_rows same_curve(lowered_smooth& s, const std::vector<numbers>& x, const std::string& name, const placed_term& t) {
    s.also_at.push_back({t.equation, identifier(t), name});
    term_rows out;
    out.design.push_back(detail_lowering::smooth_rows_at(s, x));
    for (int& k : out.design.front().coefficient)
      if (k >= 0) k += s.first;
    out.first = s.first;
    for (int k = 0; k < s.columns; ++k) out.shared.push_back(s.first + k);
    new_coordinates(t, {});
    out_.terms.back().first = s.first, out_.terms.back().coordinates = out.shared;
    decide(t.equation, identifier(t), "It is the curve " + quoted(s.term) + " of the equation of " + quoted(s.equation) +
                                          ", which has its rows in the tables, at the values of " + quoted(name) + ".");
    return out;
  }

  void report_margins(const lowered_smooth& s) {
    using detail_names::number_text;
    static const std::map<smooth_basis, std::string> names = {{smooth_basis::bspline, "B-spline"},
                                                              {smooth_basis::cyclic, "periodic B-spline"},
                                                              {smooth_basis::fourier, "Fourier"},
                                                              {smooth_basis::legendre, "Legendre"}};
    for (const lowered_margin& m : s.margins) {
      std::string text = "The basis of " + (m.column.empty() ? "the argument" : quoted(m.column)) + " is " + names.at(m.basis) + " with " +
                         std::to_string(m.dimension) + " functions";
      if (m.basis != smooth_basis::fourier) text += " of degree " + std::to_string(m.degree);
      text += " from " + number_text(m.lower) + " to " + number_text(m.upper) + "; its penalty is on ";
      if (m.penalty.kind == smooth_penalty_kind::derivative)
        text += "the derivative of order " + std::to_string(m.penalty.order) + ".";
      else if (m.penalty.kind == smooth_penalty_kind::difference)
        text += "the differences of order " + std::to_string(m.penalty.order) + " of its coefficients.";
      else
        text += "what is not a wave of period " + number_text(m.penalty.period) + " with " +
                std::to_string(m.penalty.harmonics) + (m.penalty.harmonics == 1 ? " frequency" : " frequencies") +
                (m.penalty.kind == smooth_penalty_kind::harmonic ? " and a constant." : ".");
      decide(s.equation, s.term, std::move(text));
    }
  }

  void report_constraint(const lowered_smooth& s) {
    const std::string other = s.by.empty() || !s.levels.empty() ? "the constant" : quoted(s.by);
    if (s.dropped_column >= 0)
      decide(s.equation, s.term, "Basis function " + std::to_string(s.dropped_column + 1) + " is left out, because " +
                                     other + " is in the equation or belongs to another term.");
    else if (!s.transform.empty() && !s.levels.empty())
      decide(s.equation, s.term, "The curve of each level of " + quoted(s.by) + " has mean zero over all the rows, those "
                                     "of the other levels included.");
    else if (!s.transform.empty())
      decide(s.equation, s.term, "The basis is transformed so that each curve sums to zero over the rows, because " +
                                     other + " is in the equation or belongs to another term.");
    else
      decide(s.equation, s.term, "The smooth keeps " + other + ", which no other term of the equation has.");
  }

  // ---- coordinates of the levels of a grouping

  // the places of a level given to a term or to a block; those of the first are zero
  int new_places(const std::string& factor, const std::string& equation, const std::string& term,
                 const std::vector<std::string>& names, const model_term* source) {
    grouping_plan& g = grouping(factor);
    const int first = g.width;
    for (const std::string& name : names) g.places.push_back({equation, term, name});
    g.width += static_cast<int>(names.size());
    out_.terms.push_back({equation, term, first, static_cast<int>(names.size()), 0, {}});
    if (source) out_.terms.back().source = *source;
    grouped_terms_.emplace_back(out_.terms.size() - 1, factor);
    return first;
  }
  grouping_plan& grouping(const std::string& factor) {
    const auto at = std::ranges::find(groupings_, factor, &grouping_plan::factor);
    if (at != groupings_.end()) return *at;
    return groupings_.emplace_back(grouping_plan{factor, 0, {}, {}});
  }
  level_rows on_level(const std::string& factor, const std::string& column, int place, numbers v) {
    std::vector<std::string>& columns = grouping(factor).columns;
    if (std::ranges::find(columns, column) == columns.end()) columns.push_back(column);
    return {factor, column, place, std::move(v)};
  }

  term_rows make_rows(const random_content& c, const placed_term& t) {
    std::vector<std::string> names;
    for (const std::string& name : c.columns) names.push_back(name == "1" ? "" : ", " + name);
    const int first = new_places(c.grouping, t.equation, identifier(t), names, t.term);
    term_rows out;
    for (std::size_t k = 0; k < c.columns.size(); ++k)
      out.levels.push_back(on_level(c.grouping, c.grouping, first + static_cast<int>(k),
                                    c.columns[k] == "1" ? numbers(rows_.size(), 1.0) : column(c.columns[k])));
    return out;
  }

  term_rows make_rows(const block_coordinate_content& c, const placed_term&) {
    const coefficient_block& b = m_.blocks.at(c.block);
    std::vector<std::string> names;
    for (int k = 1; k <= b.size; ++k) names.push_back(std::to_string(k));
    for (const block_coordinate& own : b.coordinates) names.push_back(own.name);
    const int size = static_cast<int>(names.size());
    const int place = static_cast<int>(std::ranges::find(names, c.coordinate) - names.begin());

    const auto [first, added] = block_first_.try_emplace(c.block, 0);
    if (added && b.by.empty()) {  // the whole block, where it is first read
      first->second = static_cast<int>(out_.coordinates.size());
      for (const std::string& label : detail_shared::coefficient_labels(b))
        out_.coordinates.push_back({"", c.block, label});
      out_.terms.push_back({"", c.block, first->second, b.copies * size});
    } else if (added) {
      for (std::string& name : names) name = ", " + name;
      first->second = new_places(b.by, "", c.block, names, nullptr);
    }

    numbers v(rows_.size(), c.subtracted ? -1.0 : 1.0);
    for (const std::string& name : c.multipliers)
      for (std::size_t i = 0; i < v.size(); ++i) v[i] *= column(name)[i];
    term_rows out;
    if (b.by.empty()) {
      out.first = first->second + std::max(c.copy - 1, 0) * size + place, out.count = 1;
      out.design.push_back(engine::design_column(0, v, out.first));
    } else {
      out.levels.push_back(
          on_level(b.by, c.index_column.empty() ? b.by : c.index_column, first->second + place, std::move(v)));
    }
    return out;
  }

  // the level of the grouping in each row, matched by label; -1: a new one, whose effects are zero
  std::vector<int> levels_by_label(const lowered_grouping& g) {
    std::vector<int> group = places_among(g.levels, g.column);
    if (any_level_) std::ranges::replace(group, -1, 0);
    const auto at = std::ranges::find(group, -1);
    if (at == group.end() || (fitted_ && new_levels_ == new_level_rule::at_zero)) return group;
    const auto i = static_cast<std::size_t>(at - group.begin());
    const std::string level = label_of(g.column, i);
    const std::string text = "the level " + quoted(level) + " of " + quoted(g.column);
    if (fitted_)
      throw model_error(model_error_code::unknown_label, {.column = g.column, .level = level, .row = rows_[i] + 1},
                        text + " in row " + std::to_string(rows_[i] + 1) + " is not a level of " + quoted(g.factor) + " in the fit",
                        "Predict with `new_levels = at_zero` to take its effects at zero");
    throw model_error(model_error_code::unknown_label, {.column = g.column, .level = level},
                      text + " is not a level of " + quoted(g.factor));
  }

  // the levels of a factor with a grouping, those without rows included (except with a break-point term)
  const std::vector<std::string>& levels_of(const std::string& factor) const {
    if (const auto at = kept_levels_.find(factor); at != kept_levels_.end()) return at->second;
    return fitted_ ? fitted_grouping(factor)->levels : data_.labels(factor);
  }
  void drop_empty_levels() {
    for (const grouping_plan& g : groupings_) {
      std::vector<std::int32_t> all(static_cast<std::size_t>(data_.rows()));
      data_.read_codes(g.factor, all);
      const std::vector<std::string>& labels = data_.labels(g.factor);
      std::vector<char> used(labels.size(), 0);
      for (const std::int64_t row : rows_) used[static_cast<std::size_t>(all[static_cast<std::size_t>(row)])] = 1;
      std::vector<std::string> kept;
      std::string empty;
      for (std::size_t l = 0; l < labels.size(); ++l) {
        if (!used[l]) {
          empty += (empty.empty() ? "" : ", ") + quoted(labels[l]);
          continue;
        }
        kept.push_back(labels[l]);
      }
      kept_levels_[g.factor] = std::move(kept);
      if (!empty.empty())
        decide({}, {},
               "The subjects of " + quoted(g.factor) +
                   " without rows have no effects, and the average positions of the break-points do not count them: " +
                   empty + ".");
    }
  }
  std::vector<lowered_grouping>::const_iterator fitted_grouping(const std::string& factor) const {
    const auto at = std::ranges::find(fitted_->groupings, factor, &lowered_grouping::factor);
    if (at == fitted_->groupings.end()) another_model();
    return at;
  }

  void lower_groupings(const std::vector<std::pair<int, const term_rows*>>& placed) {
    // the grouping with the most levels comes first, the one that the engine eliminates block by block
    if (fitted_)
      std::ranges::sort(groupings_, {}, [&](const grouping_plan& g) { return fitted_grouping(g.factor); });
    else
      std::ranges::stable_sort(groupings_, std::ranges::greater{},
                               [&](const grouping_plan& g) { return data_.labels(g.factor).size(); });
    std::map<std::pair<std::string, std::string>, int> index;  // factor and column, engine's grouping
    int coordinate = out_.spec.n_global;
    for (grouping_plan& g : groupings_) {
      // its own column is the first if any row reads it; otherwise the first that names its levels
      if (const auto own = std::ranges::find(g.columns, g.factor); own != g.columns.end())
        std::rotate(g.columns.begin(), own, own + 1);
      const std::vector<std::string>& levels = levels_of(g.factor);
      index[{g.factor, g.columns.front()}] = static_cast<int>(out_.groupings.size());
      out_.groupings.push_back({g.factor, g.columns.front(), levels, coordinate, g.width, -1});
      for (const std::string& level : levels)
        for (const lowered_coordinate& place : g.places)
          out_.coordinates.push_back({place.equation, place.term, g.factor + "[" + level + "]" + place.label});
      coordinate += static_cast<int>(levels.size()) * g.width;
    }
    const std::size_t owners = groupings_.size();
    for (std::size_t k = 0; k < owners; ++k)
      for (std::size_t c = 1; c < groupings_[k].columns.size(); ++c) {
        index[{groupings_[k].factor, groupings_[k].columns[c]}] = static_cast<int>(out_.groupings.size());
        lowered_grouping reader = out_.groupings[k];
        reader.column = groupings_[k].columns[c], reader.read_from = static_cast<int>(k);
        out_.groupings.push_back(std::move(reader));
      }
    const int count = static_cast<int>(out_.groupings.size());
    if (count > engine::row_grouping_capacity)
      throw model_error(model_error_code::capacity_exceeded,
                        {.capacity = exceeded_capacity("groupings", count, engine::row_grouping_capacity)},
                        "the model needs " + std::to_string(count) + " groupings, one for each column that gives the "
                        "level of a row, and the engine holds " + std::to_string(engine::row_grouping_capacity));
    if (owners > 1)
      decide({}, {}, "The grouping " + quoted(groupings_.front().factor) + " is the first of the model, because it has "
                     "the most levels.");
    for (const auto& [term, factor] : grouped_terms_) out_.terms[term].grouping = index.at({factor, column_of(factor)});

    engine::row_model_spec& s = out_.spec;
    std::vector<std::vector<int>> found;  // by grouping: the level of each row, -1 for a new one
    for (int k = 0; k < count; ++k) {
      const lowered_grouping& g = out_.groupings[static_cast<std::size_t>(k)];
      engine::row_grouping r;
      found.push_back(levels_by_label(g));
      // every row has a level for the engine; one whose own is new reads no coordinate of it. add_break_points() reads the
      // subjects first, and gives such a row its level
      const int lowest = k == 0 && by_subject_ ? -1 : 0;
      for (const int level : found.back()) r.group.push_back(std::max(level, lowest));
      r.n_groups = static_cast<int>(g.levels.size()), r.width = g.width, r.block = g.read_from;
      if (k == 0)
        s.group = std::move(r.group), s.n_groups = r.n_groups, s.group_width = r.width;
      else
        s.crossed.push_back(std::move(r));
    }
    for (int k = 0; k < count; ++k)
      for (const auto& [p, r] : placed)
        for (const level_rows& l : r->levels) {
          if (index.at({l.factor, l.column}) != k) continue;
          s.design.push_back(k == 0 ? engine::design_group_effect(s, p, l.value, l.place)
                                    : engine::design_crossed_effect(s, k, p, l.value, l.place));
          const std::vector<int>& level = found[static_cast<std::size_t>(k)];
          for (std::size_t i = 0; i < level.size(); ++i)
            if (level[i] < 0) s.design.back().coefficient[i] = -1;
          note_change(r);
        }
  }

  // ---- a recursion driven by scores

  static std::string part_of(const detail_lowering::step_level& l, const std::string& part) { return l.name + "." + part; }

  void find_recursion() {
    if (m_.distrib->components) {
      for (const std::vector<placed_term>& equation : equations_)
        for (const placed_term& t : equation)
          if (std::holds_alternative<score_driven_content>(t.term->content) ||
              std::holds_alternative<recursion_level_content>(t.term->content))
            refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
                   "a recursion driven by scores does not go with a mixture in this version");
      return;
    }
    std::vector<std::vector<const model_term*>> terms;
    for (const std::vector<placed_term>& equation : equations_) {
      terms.emplace_back();
      for (const placed_term& t : equation) terms.back().push_back(t.term);
    }
    recursion_ = detail_lowering::plan_recursion(m_, out_.parameters, terms, own_predictors_, out_.spec);
    if (recursion_ && out_.windowed && recursion_->scaling.value_or(0.0) != 0.0)
      detail_lowering::refuse_recursion(model_error_code::unsupported_combination, {}, {},
                                        "the scores of a recursion cannot be scaled when the response is censored or has limits by "
                                        "row, because its law has no expected information",
                                        "Leave `scaling` out");
    if (!recursion_) return;
    const int before = out_.spec.n_predictors;
    const int added = detail_lowering::add_coefficient_values(*recursion_, out_.spec);
    if (added == 0) return;
    for (lowered_nonlinear_term& t : out_.nonlinear_terms) {  // the nodes have moved
      t.value += added;
      for (lowered_nonlinear_parameter& p : t.parameters) p.value += p.value >= before ? added : 0;
    }
    parameter_values_ = out_.spec.param_value;
    check_nodes();
    for (const detail_lowering::step_coefficient& c : recursion_->coefficients) {
      if (c.predictor < 0) continue;
      expand(c.equation ? *c.equation : constant(), part_of(recursion_->levels[c.level], c.name), equations_.emplace_back());
      std::vector<detail_shared::placed_term>& read = read_equations_.emplace_back().terms;
      for (const placed_term& t : equations_.back()) read.push_back({t.term, t.equation});
    }
  }

  // Gives coordinates to the parts of the step. `placed` loses the constant that the step takes from a predictor; `read`
  // gains every part, with the predictor that its level enters.
  void number_recursion(std::vector<std::pair<int, const term_rows*>>& placed,
                        std::vector<std::pair<int, const term_rows*>>& read) {
    using detail_lowering::refuse_recursion;
    detail_lowering::recursion_plan& r = *recursion_;
    lowered_recursion& record = out_.recursion.emplace();
    const auto keep = [&](const term_rows& rows, int& slot, int predictor) {
      slots_.emplace_back(&rows, &slot);
      read.emplace_back(predictor, &rows);
    };
    for (auto& [p, rows] : read)  // the predictors of the coefficients move their levels
      for (const detail_lowering::step_coefficient& c : r.coefficients)
        if (c.predictor == p) {
          p = r.levels[c.level].predictor;
          break;
        }
    for (detail_lowering::step_level& l : r.levels) {
      const placed_term* constant_term = nullptr;
      for (const placed_term& t : equations_[static_cast<std::size_t>(l.predictor)])
        if (std::holds_alternative<intercept_content>(t.term->content)) constant_term = &t;
      record.levels.push_back({l.parameter, -1, l.stationary});
      if (r.start != recursion_start_kind::stationary && constant_term) {
        const term_rows& rows = rows_of(*constant_term);
        if (std::ranges::count(placed, &rows, [](const auto& p) { return p.second; }) > 1)
          refuse_recursion(model_error_code::unsupported_combination, l.name, "start",
                           "the constant of the equation is added inside the step, and another equation reads it too",
                           "Give each equation a constant of its own, or the recursion a stationary start");
        std::erase_if(placed, [&](const auto& p) { return p.second == &rows; });
        slots_.emplace_back(&rows, &l.constant_slot);
        record.levels.back().constant = rows.first;
      }
      for (std::string& s : detail_lowering::recursion_sentences(r, l, constant_term != nullptr)) decide(l.name, {}, std::move(s));
    }
    for (detail_lowering::step_coefficient& c : r.coefficients) {
      const detail_lowering::step_level& l = r.levels[c.level];
      const std::string equation = part_of(l, c.name);
      record.coefficients.push_back({c.name, equation, l.parameter, c.source, c.of_level, c.lag, -1, -1});
      if (c.predictor >= 0) {
        record.coefficients.back().predictor = c.predictor;
        continue;
      }
      const term_rows& rows = rows_of(terms_of(c.equation ? *c.equation : constant(), equation).front());
      record.coefficients.back().coordinate = rows.first;
      keep(rows, c.slot, l.predictor);
    }
    for (std::size_t k = 0; k < r.levels.size(); ++k)
      if (r.levels[k].inside) number_inside(k, terms_of(*r.levels[k].inside, part_of(r.levels[k], "step")), read);
    find_first_rows(r.series, r.order);
    if (r.start == recursion_start_kind::free)
      for (std::size_t k = 0; k < r.levels.size(); ++k) {
        detail_lowering::step_level& l = r.levels[k];
        const std::vector<placed_term> terms = terms_of(l.start->equation, part_of(l, "start"));
        if (const term_rows* one = one_start_of_series(l, terms))
          keep(*one, l.start_slot, l.predictor);
        else
          number_start(k, terms, read);
      }
  }

  void number_inside(std::size_t level, const std::vector<placed_term>& terms,
                     std::vector<std::pair<int, const term_rows*>>& read) {
    constexpr std::size_t limit = 16;  // of build_row_model()
    const detail_lowering::step_level& l = recursion_->levels[level];
    for (const placed_term& t : terms) {
      const auto* c = std::get_if<linear_content>(&t.term->content);
      if (!c)
        detail_lowering::refuse_recursion(model_error_code::unsupported_combination, l.name, "step",
                                          quoted(identifier(t)) + " is not a linear term, the only kind that the step holds");
      if (c->options.coding == factor_coding::full && std::ranges::any_of(c->columns, [&](const auto& x) { return is_factor(x); }))
        detail_lowering::refuse_recursion(model_error_code::not_identified, l.name, "step",
                                          quoted(identifier(t)) + " contains the constant, which is that of the equation",
                                          "Give the factor the coding `treatment` or `sum`");
      const term_rows& rows = rows_of(t);
      if (recursion_->inside.size() + static_cast<std::size_t>(rows.count) > limit)
        detail_lowering::refuse_recursion(
            model_error_code::capacity_exceeded, l.name, "step",
            "there are more than " + std::to_string(limit) + " coefficients, all the levels included, and the engine holds " +
                std::to_string(limit),
            {}, exceeded_capacity("recursion_columns", std::numeric_limits<double>::quiet_NaN(), limit));
      read.emplace_back(l.predictor, &rows);
      const std::size_t before = recursion_->inside.size();
      for (int k = 0; k < rows.count; ++k) recursion_->inside.push_back({level, numbers(rows_.size(), 0.0), rows.first + k});
      for (const engine::design_entries& d : rows.design)
        for (std::size_t e = 0; e < d.value.size(); ++e)
          if (d.coefficient[e] >= 0)
            recursion_->inside[before + static_cast<std::size_t>(d.coefficient[e] - rows.first)]
                .value[e / static_cast<std::size_t>(d.width)] += d.value[e];
    }
  }

  // the series counted from zero, without the levels that have no rows, and the row where each begins
  void find_first_rows(const std::string& series, const std::string& by) {
    series_.assign(rows_.size(), 0);
    if (!series.empty()) {
      const std::vector<int> code = codes(series);
      std::map<int, int> index;
      for (const int c : code) index[c] = 0;
      int next = 0;
      for (auto& [c, k] : index) k = next++;
      for (std::size_t i = 0; i < code.size(); ++i) series_[i] = index.at(code[i]);
    }
    const numbers& order = column(by);
    first_rows_.assign(static_cast<std::size_t>(*std::ranges::max_element(series_)) + 1, rows_.size());
    for (std::size_t i = 0; i < series_.size(); ++i) {
      std::size_t& first = first_rows_[static_cast<std::size_t>(series_[i])];
      if (first == rows_.size() || order[i] < order[first]) first = i;
    }
  }

  // The start of a level that is one coordinate for each series: a constant, an effect of the level of a factor, or a
  // coordinate of a block. Null for another equation, which number_start() takes.
  const term_rows* one_start_of_series(const detail_lowering::step_level& l, const std::vector<placed_term>& terms) {
    const auto all_ones = [](const numbers& v) { return std::ranges::all_of(v, [](double x) { return x == 1.0; }); };
    const auto* linear = terms.size() == 1 ? std::get_if<linear_content>(&terms.front().term->content) : nullptr;
    if (linear && linear->columns.size() == 1 && is_factor(linear->columns.front()) &&
        linear->options.coding == factor_coding::full) {
      const std::string& factor = linear->columns.front();
      const std::vector<int> code = codes(factor);
      const std::vector<std::string>& labels = data_.labels(factor);
      std::vector<char> begins(labels.size(), 0);
      for (const std::size_t i : first_rows_) begins[static_cast<std::size_t>(code[i])] = 1;
      if (const auto at = std::ranges::find(begins, 0); !fitted_ && at != begins.end())
        detail_lowering::refuse_recursion(model_error_code::not_identified, l.name, "start",
                                          "no series begins in the level " +
                                              quoted(labels[static_cast<std::size_t>(at - begins.begin())]) + " of " + quoted(factor) +
                                              ", whose start has no data",
                                          "Give the starts a law, with a random effect of `" + factor + "`");
      const auto [at, added] = term_rows_.try_emplace(terms.front());
      if (added)
        at->second.levels.push_back(
            on_level(factor, factor, new_places(factor, terms.front().equation, identifier(terms.front()), {""}, terms.front().term),
                     numbers(rows_.size(), 1.0)));
      return &at->second;
    }
    if (terms.size() == 1 && detail_shared::is_term_of_start(*terms.front().term)) {
      const term_rows& rows = rows_of(terms.front());
      const bool global = rows.offset.empty() && rows.levels.empty() && rows.count == 1 && rows.design.size() == 1 &&
                          all_ones(rows.design.front().value);
      const bool grouped = rows.offset.empty() && rows.design.empty() && rows.levels.size() == 1 && all_ones(rows.levels.front().value);
      if (global || grouped) return &rows;
    }
    return nullptr;
  }

  // The start of a level with explanatory variables: the constant, if there is one, is the start slot of the level, and every
  // other coordinate is multiplied by its value in the first row of the series.
  void number_start(std::size_t level, const std::vector<placed_term>& terms, std::vector<std::pair<int, const term_rows*>>& read) {
    using detail_lowering::refuse_recursion;
    detail_lowering::step_level& l = recursion_->levels[level];
    std::vector<numbers> free;  // the columns of the coefficients without a law, by series
    for (const placed_term& t : terms) {
      if (!detail_shared::is_term_of_start(*t.term))
        refuse_recursion(model_error_code::unsupported_combination, l.name, "start",
                         quoted(identifier(t)) + detail_shared::not_a_term_of_start);
      const auto* linear = std::get_if<linear_content>(&t.term->content);
      if (linear && linear->options.coding == factor_coding::full &&
          std::ranges::any_of(linear->columns, [&](const auto& x) { return is_factor(x); }))
        refuse_recursion(model_error_code::unsupported_combination, l.name, "start",
                         quoted(identifier(t)) + detail_shared::full_coding_in_start, detail_shared::full_coding_remedy);
      const term_rows& rows = rows_of(t);
      read.emplace_back(l.predictor, &rows);
      const bool estimated = t.term->held_values.empty() && t.term->held_coefficients.empty();
      if (std::holds_alternative<intercept_content>(t.term->content) && l.start_slot < 0) {
        l.start_slot = 0;  // taken; finish_recursion() writes its place
        slots_.emplace_back(&rows, &l.start_slot);
        if (estimated) free.emplace_back(first_rows_.size(), 1.0);
        continue;
      }
      bool changes = false;
      std::map<int, numbers> column_of_coordinate;
      for (const engine::design_entries& d : rows.design) {
        const std::size_t width = static_cast<std::size_t>(d.width);
        for (const int c : d.coefficient)
          if (c >= 0) column_of_coordinate.try_emplace(c, first_rows_.size(), 0.0);
        for (std::size_t i = 0; i < series_.size(); ++i) {
          const std::size_t k = static_cast<std::size_t>(series_[i]), first = first_rows_[k];
          for (std::size_t e = 0; e < width; ++e) {
            const std::size_t here = i * width + e, there = first * width + e;
            if (i == first && d.coefficient[here] >= 0) column_of_coordinate.at(d.coefficient[here])[k] += d.value[here];
            changes = changes || d.value[here] != d.value[there] || d.coefficient[here] != d.coefficient[there];
          }
        }
      }
      for (auto& [c, value] : column_of_coordinate) {
        if (linear && estimated) free.push_back(value);
        recursion_->start_columns.push_back({level, std::move(value), c});
      }
      for (const level_rows& g : rows.levels) {
        numbers value;
        for (const std::size_t first : first_rows_) value.push_back(g.value[first]);
        const std::vector<int> code = codes(g.column);
        for (std::size_t i = 0; i < series_.size(); ++i) {
          const std::size_t first = first_rows_[static_cast<std::size_t>(series_[i])];
          changes = changes || g.value[i] != g.value[first] || code[i] != code[first];
        }
        start_effects_.emplace_back(&g, recursion_->start_columns.size());
        recursion_->start_columns.push_back({level, std::move(value), -1});
      }
      if (changes)
        decide(l.name, {}, "The start of each series reads " + quoted(identifier(t)) +
                               " in its first row; the term has other values in the rows that follow.");
    }
    if (!fitted_ && !independent(std::move(free)))
      refuse_recursion(model_error_code::not_identified, l.name, "start",
                       "it is read in the first rows of the series, which are " + std::to_string(first_rows_.size()) +
                           ", and there its columns depend on each other, so that the data do not tell its coefficients apart",
                       "Leave a term out, or give the starts a law, with a random effect");
  }

  // whether no column is a combination of the others, by orthogonalization, twice for the rounding of the first
  static bool independent(std::vector<numbers> columns) {
    const auto dot = [](const numbers& a, const numbers& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.0); };
    for (std::size_t j = 0; j < columns.size(); ++j) {
      const double before = std::sqrt(dot(columns[j], columns[j]));
      for (int pass = 0; pass < 2; ++pass)
        for (std::size_t k = 0; k < j; ++k) {
          const double b = dot(columns[k], columns[j]);
          for (std::size_t i = 0; i < columns[j].size(); ++i) columns[j][i] -= b * columns[k][i];
        }
      const double after = std::sqrt(dot(columns[j], columns[j]));
      if (!(after > 1e-10 * before)) return false;
      for (double& v : columns[j]) v /= after;
    }
    return true;
  }

  // the local slot of an effect of a grouping
  int slot_of(const level_rows& l) const {
    int slot = out_.spec.n_global + l.place;
    for (const lowered_grouping& g : out_.groupings) {
      if (g.factor == l.factor && g.column == l.column) break;
      slot += g.width;
    }
    return slot;
  }

  // An equation without a constant has nowhere to put the start, so the coefficients nearest to a constant take it; with
  // none, such as random effects alone, the coefficient starts at zero on the scale of its equation.
  void place_coefficient_starts() {
    for (detail_lowering::step_coefficient& c : recursion_->coefficients) {
      if (c.predictor < 0 || c.source != recursion_->levels[c.level].parameter || c.lag != 1) continue;
      const std::vector<placed_term>& terms = equations_[static_cast<std::size_t>(c.predictor)];
      if (std::ranges::any_of(terms, [](const placed_term& t) {
            return std::holds_alternative<intercept_content>(t.term->content);
          }))
        continue;
      c.start.on_coordinates = true;
      std::map<int, numbers> by_coordinate;
      for (const placed_term& t : terms) {
        if (!std::holds_alternative<linear_content>(t.term->content) || !t.term->held_values.empty() ||
            !t.term->held_coefficients.empty())
          continue;
        for (const engine::design_entries& d : rows_of(t).design) {
          const auto width = static_cast<std::size_t>(d.width);
          for (std::size_t e = 0; e < d.value.size(); ++e)
            if (d.coefficient[e] >= 0) {
              numbers& col = by_coordinate.try_emplace(d.coefficient[e], rows_.size(), 0.0).first->second;
              col[e / width] += d.value[e];
            }
        }
      }
      if (by_coordinate.empty()) continue;
      std::vector<numbers> columns;
      columns.reserve(by_coordinate.size());
      for (auto& [coordinate, col] : by_coordinate) {
        c.start.coordinate.push_back(coordinate);
        columns.push_back(std::move(col));
      }
      c.start.weight = detail_lowering::constant_weights(columns);
    }
  }

  // the places of the coordinates in a block of the engine, once the groupings are known
  void finish_recursion() {
    for (const auto& [rows, slot] : slots_) {
      *slot = rows->levels.empty() ? rows->first : slot_of(rows->levels.front());
    }
    for (const auto& [effect, column] : start_effects_) recursion_->start_columns[column].slot = slot_of(*effect);
    numbers given;
    if (recursion_->start == recursion_start_kind::given) {
      for (const std::size_t first : first_rows_)
        for (const detail_lowering::step_level& l : recursion_->levels) given.push_back(column(l.start->column)[first]);
      for (const detail_lowering::step_level& l : recursion_->levels) {
        const numbers& v = column(l.start->column);
        for (std::size_t i = 0; i < v.size(); ++i)
          if (v[i] != v[first_rows_[static_cast<std::size_t>(series_[i])]]) {
            decide(l.name, {}, "The start of each series is the value of " + quoted(l.start->column) +
                                   " in its first row; the column has other values in the rows that follow.");
            break;
          }
      }
    }
    place_coefficient_starts();
    detail_lowering::write_recursion(*recursion_, series_, column(recursion_->order), std::move(given), out_.spec);
  }

  // a series goes on through the rows without a response; validate() keeps them only where that is allowed
  void mark_rows_without_response() {
    engine::row_model_spec& s = out_.spec;
    if (s.reduction.kind != engine::row_reduction_kind::recursion ||
        std::ranges::none_of(s.y, [](double v) { return std::isnan(v); }))
      return;
    for (const double v : s.y) s.reduction.recursion.no_response.push_back(std::isnan(v) ? 1 : 0);
  }

  // ---- break-points

  // Gives coordinates to the equations of the changes and of the positions; `read` gains them with the predictor that the term
  // enters. With places of each subject no row of the design reads them. With places common to all the rows `placed` gains
  // the changes and the positions.
  void number_break_points(std::vector<std::pair<int, const term_rows*>>& placed, std::vector<std::pair<int, const term_rows*>>& read) {
    for (std::size_t p = 0; p < equations_.size(); ++p)
      for (const placed_term& t : equations_[p]) {
        const auto* c = std::get_if<break_point_content>(&t.term->content);
        if (!c) continue;
        lowered_break_point b{t.equation, identifier(t), c->column, static_cast<int>(p), c->options.kind, c->options.count,
                              column(c->column), {}, {}};
        const std::vector<detail_shared::break_point_part> parts = detail_shared::break_point_parts(*c);
        const std::size_t block = parts.size() / static_cast<std::size_t>(b.count);
        b.common = detail_shared::is_common(m_, *c);
        by_subject_ = by_subject_ || !b.common;
        if (b.common) {
          b.changes.resize(static_cast<std::size_t>(b.count));
          b.same_equation = true;
          for (std::size_t e = block; e < parts.size(); ++e)
            b.same_equation = b.same_equation && (parts[e].is_position || *parts[e].equation == *parts[e - block].equation);
        }
        if (fitted_) {
          const auto k = out_.break_points.size();
          if (k >= fitted_->break_points.size()) another_model();
          b.places = fitted_->break_points[k].places, b.shares = fitted_->break_points[k].shares;
        }
        for (const detail_shared::break_point_part& part : parts) {
          const std::string equation = inner_equation(t, part.name);
          for (const placed_term& one : terms_of(*part.equation, equation)) {
            const term_rows& rows = rows_of(one);
            if (b.common) {
              placed.emplace_back(static_cast<int>(p), &rows);
              changes_[&rows] = {out_.break_points.size(), b.group_effect.size()};
            }
            read.emplace_back(static_cast<int>(p), &rows);
            break_point_reads_.push_back({out_.break_points.size(), static_cast<int>(b.group_effect.size()), &rows});
          }
          b.group_effect.push_back(-1);
        }
        out_.break_points.push_back(std::move(b));
      }
    if (by_subject_ && out_.spec.n_predictors > detail_shared::break_point_predictor_limit)
      throw model_error(model_error_code::capacity_exceeded,
                        {.capacity = exceeded_capacity("linear_predictors", out_.spec.n_predictors,
                                                       detail_shared::break_point_predictor_limit)},
                        "the model needs " + std::to_string(out_.spec.n_predictors) +
                            " linear predictors and one with a break-point term holds " +
                            std::to_string(detail_shared::break_point_predictor_limit));
  }

  // Records where the design has the last entry, when it is one of a change at a place common to all the rows.
  void note_change(const term_rows* rows) {
    const auto at = changes_.find(rows);
    if (at == changes_.end()) return;
    lowered_break_point& b = out_.break_points[at->second.first];
    const std::size_t block = b.group_effect.size() / static_cast<std::size_t>(b.count), part = at->second.second % block;
    lowered_break_point_change& change = b.changes[at->second.second / block];
    const int entry = static_cast<int>(out_.spec.design.size()) - 1;
    if (part + 1 == block) change.working_entry = entry;
    else if (b.kind == break_point_change::jump || part == 1) change.jump_entries.push_back(entry);
    else change.slope_entries.push_back(entry);
  }

  // The place of the effect of a subject, and the value that multiplies each shared coefficient in each subject: that of
  // its first row, the columns being constant within a subject. New rows have a value each.
  void finish_break_points() {
    if (!by_subject_) {
      for (const break_point_read& r : break_point_reads_)
        for (int k = r.rows->first; k < r.rows->first + r.rows->count; ++k)
          out_.break_points[r.term].constants.push_back({r.effect, k, {}});
      return;
    }
    const std::vector<int>& subject = out_.spec.group;
    std::vector<std::size_t> first(static_cast<std::size_t>(out_.spec.n_groups), rows_.size());
    if (fitted_) {
      first.resize(rows_.size());
      std::iota(first.begin(), first.end(), std::size_t{0});
    } else {
      for (std::size_t i = subject.size(); i-- > 0;) first[static_cast<std::size_t>(subject[i])] = i;
    }
    for (const break_point_read& r : break_point_reads_) {
      lowered_break_point& b = out_.break_points[r.term];
      if (!r.rows->levels.empty()) b.group_effect[static_cast<std::size_t>(r.effect)] = r.rows->levels.front().place;
      for (int k = r.rows->first; k < r.rows->first + r.rows->count; ++k) {
        numbers value(first.size(), 0.0);
        for (const engine::design_entries& d : r.rows->design)
          for (std::size_t g = 0; g < first.size(); ++g)
            for (std::size_t e = first[g] * static_cast<std::size_t>(d.width), end = e + static_cast<std::size_t>(d.width); e < end; ++e)
              if (d.coefficient[e] == k) value[g] += d.value[e];
        if (std::ranges::all_of(value, [](double v) { return v == 1.0; })) value.clear();
        b.constants.push_back({r.effect, k, std::move(value)});
      }
    }
  }

  // ---- latent classes and hidden states

  // The engine draws the class of each level of its first grouping, whose levels have no coordinates when no term has
  // effects of it.
  void set_classes() {
    const std::string& by = m_.distrib->components->by;
    grouping_plan& g = grouping(by);
    if (g.columns.empty()) g.columns = {by};
    if (g.columns != std::vector<std::string>{by})
      throw model_error(model_error_code::unsupported_combination, {.column = g.columns.back()},
                        "the levels of " + quoted(by) + " have latent classes, and their effects are read by " +
                            quoted(g.columns.back()) + " as well, which this version does not hold");
    out_.spec.reduction.kind = engine::row_reduction_kind::log_sum_exp;
    out_.spec.latent_classes = m_.distrib->components->count;
  }

  // Gives coordinates to the moves that are constants and to the first state, and writes the chain.
  void number_chain(const std::vector<std::pair<int, const term_rows*>>& placed) {
    const component_description& c = *m_.distrib->components;
    find_first_rows(c.series, c.order);
    const bool free = c.initial == chain_initial_law::free;
    if (free && first_rows_.size() < 2)
      refuse(model_error_code::not_identified, "initial_state[1]", {},
             "there is one series, and one first state says nothing of its probability",
             "Leave `initial` out, and the states have equal probabilities in the first row");
    for (std::size_t p = 0; p < out_.parameters.size(); ++p) {
      const lowered_parameter& a = out_.parameters[p];
      described_parameter d;
      d.name = a.name, d.component = a.component, d.to = a.to;
      const bool start = a.name == "initial_state";
      d.role = start ? described_parameter_role::initial_state : described_parameter_role::transition;
      if (!start && (a.to == 0 || !chain_->by_coordinate)) continue;
      const detail_lowering::parameter_source source = detail_lowering::source_of(m_, d);
      const placed_term t = terms_of(source.terms ? *source.terms : constant(), source.equation).front();
      const term_rows& rows = rows_of(t);
      if (std::ranges::any_of(placed, [&](const auto& other) { return other.second == &rows; }))
        refuse(model_error_code::unsupported_combination, t.equation, identifier(t),
               "a constant is read by a move between states and by an equation that is not of a move",
               "Give each its own constant");
      (start ? chain_->start : chain_->moves).push_back(rows.first);
      out_.coordinates[static_cast<std::size_t>(rows.first)].negated = !start;
      chain_reads_.emplace_back(p, rows.first);
    }
    if (!free) decide({}, {}, "The hidden states have equal probabilities in the first row of each series.");
    detail_lowering::write_chain(*chain_, series_, column(c.order), out_.spec);
  }

  // the parameters whose equations have each coordinate, whether or not a row reads it
  void find_parameters(const std::vector<std::pair<int, const term_rows*>>& placed) {
    // the parameters that each value reaches; a node reads earlier values only
    const engine::row_model_spec& spec = out_.spec;
    const int R = spec.n_predictors;
    static_assert(std::max(engine::row_param_capacity, engine::row_vector_predictor_capacity) <= 256);
    using parameter_set = std::bitset<256>;
    std::vector<parameter_set> reaches(static_cast<std::size_t>(R) + spec.nodes.size());  // one bit per parameter
    for (std::size_t p = 0; p < parameter_values_.size(); ++p)
      if (parameter_values_[p] >= 0)  // otherwise a coordinate that the step of a chain reads
        reaches[static_cast<std::size_t>(parameter_values_[p])].set(p);
    std::size_t smooth = value_smooths_.size();
    std::vector<parameter_set> read(out_.coordinates.size());
    for (std::size_t k = spec.nodes.size(); k-- > 0;) {
      const engine::pointwise_node& node = spec.nodes[k];
      const parameter_set bits = reaches[static_cast<std::size_t>(R) + k];
      if (node.kind == engine::pointwise_node_kind::formula)
        for (const int v : spec.formulas[static_cast<std::size_t>(node.formula)].input) reaches[static_cast<std::size_t>(v)] |= bits;
      else
        reaches[static_cast<std::size_t>(node.input[0])] |= bits;
      if (node.kind != engine::pointwise_node_kind::smooth_of_value) continue;
      const term_rows& own = term_rows_.at(value_smooths_[--smooth].first);
      for (int c = own.first; c < own.first + own.count; ++c) read[static_cast<std::size_t>(c)] |= bits;
    }
    for (const auto& [p, r] : placed) {
      const parameter_set bit = reaches[static_cast<std::size_t>(p)];
      for (int c = r->first; c < r->first + r->count; ++c) read[static_cast<std::size_t>(c)] |= bit;
      for (const int c : r->shared) read[static_cast<std::size_t>(c)] |= bit;
      for (const level_rows& l : r->levels) {
        const lowered_grouping& g = *std::ranges::find(out_.groupings, l.factor, &lowered_grouping::factor);
        for (std::size_t level = 0; level < g.levels.size(); ++level)
          read[static_cast<std::size_t>(g.first_coordinate + l.place) + level * static_cast<std::size_t>(g.width)] |= bit;
      }
    }
    for (const auto& [p, c] : chain_reads_) read[static_cast<std::size_t>(c)].set(static_cast<std::size_t>(p));
    for (std::size_t c = 0; c < read.size(); ++c)
      for (int p = 0; p < static_cast<int>(out_.parameters.size()); ++p)
        if (read[c].test(static_cast<std::size_t>(p))) out_.coordinates[c].parameters.push_back(p);
  }

  void hold_coefficients(const placed_term& t) {
    const std::vector<double>& all = t.term->held_values;
    if (all.empty() && t.term->held_coefficients.empty()) return;
    const auto value_of_engine = [&](double v) {
      if (!is_positive(t)) return v;
      if (!(v > 0.0) || !std::isfinite(v))
        refuse(model_error_code::invalid_number, t.equation, identifier(t),
               "its effects are positive, and one is held at " + detail_names::number_text(v));
      return std::log(v);
    };
    std::vector<int> own;  // the coordinates of the term
    std::vector<std::string> labels;
    for (std::size_t c = 0; c < out_.coordinates.size(); ++c)
      if (out_.coordinates[c].equation == t.equation && out_.coordinates[c].term == identifier(t))
        own.push_back(static_cast<int>(c)), labels.push_back(out_.coordinates[c].label);
    if (all.size() > 1 && all.size() != own.size())
      refuse(model_error_code::length_mismatch, t.equation, identifier(t),
             "it has " + std::to_string(own.size()) + (own.size() == 1 ? " coefficient" : " coefficients") +
                 " in the rows used, and " + std::to_string(all.size()) + " held values are given");
    if (!all.empty())
      for (std::size_t k = 0; k < own.size(); ++k) out_.held.push_back({own[k], value_of_engine(all[all.size() == 1 ? 0 : k])});
    for (const auto& [label, value] : t.term->held_coefficients) {
      const auto at = std::ranges::find(labels, label);
      if (at == labels.end() && t.term->shared_coefficients.contains(label)) continue;  // held where it has its coordinate
      if (at == labels.end())
        refuse(model_error_code::unknown_name, t.equation, identifier(t),
               "it has no coefficient " + quoted(label) + "; its coefficients are " +
                   detail_names::listed_names(labels, label));
      out_.held.push_back({own[static_cast<std::size_t>(at - labels.begin())], value_of_engine(value)});
    }
  }

  const std::string& column_of(const std::string& factor) { return grouping(factor).columns.front(); }

  const model_content& m_;
  const data_table& data_;
  const std::vector<std::int64_t>& rows_;
  const lowered_model* fitted_;
  const std::vector<char>* drawn_series_ = nullptr;
  new_level_rule new_levels_;
  bool any_level_ = false;
  const detail_lowering::argument_ranges* ranges_;
  detail_lowering::argument_ranges* assumed_;
  const smooth_places* free_parts_ = nullptr;
  lowered_model out_;
  std::vector<std::vector<placed_term>> equations_;  // one per linear predictor
  std::map<std::vector<placed_term>, int> values_;
  std::set<int> of_parameters_;  // the predictors that are the equation of a parameter
  std::map<placed_term, int> node_values_;
  std::vector<std::tuple<int, map_description, int>> links_;  // what is read, the link, its value
  std::vector<detail_shared::read_equation> read_equations_;  // the sums whose constant the data or a node see
  std::vector<std::pair<placed_term, detail_lowering::value_smooth>> value_smooths_;  // in the order of their nodes
  std::map<placed_term, std::vector<nonlinear_parameter>> curves_;  // with the equations left out, whose terms are read
  std::map<std::string, int> data_columns_;  // read by the nodes
  struct late_column {
    int data;
    placed_term term;
    int effect;
  };
  std::vector<late_column> late_columns_;
  struct positive_place {
    placed_term term;
    int effect;  // its number in the term
    int predictor;
  };
  std::vector<positive_place> positive_places_;  // in the order met
  std::list<term_rows> positive_rows_;
  std::set<std::string> inner_equations_;
  // what the engine holds: with one response its three capacities, with several the number of predictors alone
  int predictor_limit_ = engine::row_predictor_capacity;
  bool limited_ = true;
  std::vector<int> own_predictors_;  // of the parameters, by index: see linear_part()
  std::vector<int> parameter_values_;  // of the parameters of the law, then of the exponent of a transform
  std::function<int(const placed_term&)> natural_value_;  // of the parameter that a term reads
  std::map<std::string, numbers> columns_;
  std::map<placed_term, std::string> identifiers_;
  std::set<std::pair<std::string, std::string>> taken_;  // equation, identifier
  std::set<placed_term> constrained_;
  std::map<placed_term, term_rows> term_rows_;
  std::map<std::string, int> block_first_;  // the first coordinate, or place in a level
  std::map<std::string, int> shared_first_;  // by shared name, the coordinate
  std::map<std::string, std::vector<placed_term>> places_of_curve_;  // by the name of a shared curve
  std::map<std::string, std::size_t> curve_index_;  // by the same name, its place in out_.smooths
  std::vector<grouping_plan> groupings_;
  std::map<std::string, std::vector<std::string>> kept_levels_;
  std::vector<std::pair<std::size_t, std::string>> grouped_terms_;  // index in out_.terms, factor
  std::optional<detail_lowering::recursion_plan> recursion_;
  std::vector<std::pair<const term_rows*, int*>> slots_;  // of the recursion: a coordinate, and where its place goes
  std::vector<std::pair<const level_rows*, std::size_t>> start_effects_;  // the start columns that are effects of a grouping
  std::optional<detail_lowering::chain_plan> chain_;
  std::vector<std::pair<std::size_t, int>> chain_reads_;  // a parameter of the chain and its coordinate
  std::vector<int> series_;
  std::vector<std::size_t> first_rows_;  // by series
  struct break_point_read { std::size_t term; int effect; const term_rows* rows; };  // by index in out_.break_points
  std::vector<break_point_read> break_point_reads_;  // the terms of the equations of the break-points
  bool by_subject_ = false;                          // a break-point term has a place for each subject
  std::map<const term_rows*, std::pair<std::size_t, std::size_t>> changes_;  // common places: a term, its break-point term and effect
};

}  // namespace

lowered_model lower_plain_model(const model_description& model, const data_table& data,
                                const std::vector<std::int64_t>& rows) {
  return plain_lowering(model.content(), data, rows).run();
}

lowered_model detail_lowering::lower_with_ranges(const model_description& model, const data_table& data,
                                                 const std::vector<std::int64_t>& rows, const argument_ranges& ranges,
                                                 argument_ranges* assumed, const smooth_places& free_on_criterion) {
  return plain_lowering(model.content(), data, rows, nullptr, new_level_rule::refuse, &ranges, assumed)
      .with_free_parts(free_on_criterion)
      .run();
}

bool detail_lowering::is_log_of_effect(const model_content& m, const lowered_model& low, int coordinate) {
  for (const lowered_term& t : low.terms) {
    int k = coordinate - t.first;  // the place in the term
    if (t.grouping >= 0) {
      const lowered_grouping& g = low.groupings[static_cast<std::size_t>(t.grouping)];
      k = coordinate - g.first_coordinate;
      if (k < 0 || k >= static_cast<int>(g.levels.size()) * g.width) continue;
      k = k % g.width - t.first;
    }
    if (k < 0 || k >= t.count) continue;
    if (t.source) return detail_shared::has_positive_effects(m, *t.source);
    const coefficient_block& b = m.blocks.at(t.term);
    const int own = k % (b.size + static_cast<int>(b.coordinates.size())) - b.size;
    if (own >= 0 && b.coordinates[static_cast<std::size_t>(own)].law)
      return detail_shared::is_positive_law(*b.coordinates[static_cast<std::size_t>(own)].law);
    return b.law && detail_shared::is_positive_law(*b.law);
  }
  return false;
}

lowered_model detail_lowering::lower_rows_at_any_level(const model_description& model, const lowered_model& fitted,
                                                       const data_table& data, const std::vector<std::int64_t>& rows) {
  return plain_lowering(model.content(), data, rows, &fitted).at_any_level().run();
}

lowered_model detail_lowering::lower_drawn_series(const model_description& model, const lowered_model& fitted,
                                                  const data_table& data, const std::vector<std::int64_t>& rows,
                                                  new_level_rule new_levels, const std::vector<char>& no_response) {
  return plain_lowering(model.content(), data, rows, &fitted, new_levels).with_drawn_series(no_response).run();
}

lowered_model lower_new_rows(const model_description& model, const lowered_model& fitted, const data_table& data,
                             const std::vector<std::int64_t>& rows, new_level_rule new_levels) {
  return plain_lowering(model.content(), data, rows, &fitted, new_levels).run();
}

}  // namespace laplace::model
