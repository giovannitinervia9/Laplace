// lower_plain_model(): the equations of a description as linear predictors, coordinates, groupings and design rows.
//
// One walk over the equations, in the order of the law's parameters, gives the coordinates without a grouping their
// numbers and the rows of every term. The coordinates of the groupings follow, and their number depends on the whole
// model, so their rows are kept aside and written at the end.
#include "engine_map.hpp"
#include "lower_response.hpp"
#include "lower_smooth.hpp"
#include "name_list.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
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
};

struct grouping_plan {
  std::string factor;
  int width = 0;
  std::vector<std::string> columns;  // that give the level of a row, in the order met
  std::vector<lowered_coordinate> places;  // of one level, the label being what follows that of the level
};

class plain_lowering {
 public:
  plain_lowering(const model_content& m, const data_table& data, const std::vector<std::int64_t>& rows)
      : m_(m), data_(data), rows_(rows) {}

  lowered_model run() {
    refuse_what_is_not_plain();
    lower_response();
    lower_parameters();
    for (std::size_t p = 0; p < equations_.size(); ++p) find_constraints(equations_[p]);
    std::vector<std::pair<int, const term_rows*>> placed;  // predictor, rows
    for (std::size_t p = 0; p < equations_.size(); ++p)
      for (const placed_term& t : equations_[p]) placed.emplace_back(static_cast<int>(p), &rows_of(t));
    out_.spec.n_global = static_cast<int>(out_.coordinates.size());
    for (const auto& [p, r] : placed) {
      for (engine::design_entries d : r->design) {
        d.predictor = p;
        out_.spec.design.push_back(std::move(d));
      }
      if (!r->offset.empty()) add_offset(p, r->offset);
    }
    lower_groupings(placed);
    find_parameters(placed);
    for (const auto& [t, r] : term_rows_) hold_coefficients(t);
    std::ranges::sort(out_.held, {}, &held_coordinate::coordinate);
    return std::move(out_);
  }

 private:
  // ---- what is refused, and what is reported

  [[noreturn]] static void refuse(model_error_code code, const std::string& equation, const std::string& term,
                                  const std::string& sentence, std::string remedy = {}) {
    std::string where = equation.empty() ? "" : "equation of " + quoted(equation);
    if (!term.empty()) where += (where.empty() ? "" : ", ") + ("term " + quoted(term));
    throw model_error(code, {.parameter = equation, .term = term}, where.empty() ? sentence : where + ": " + sentence,
                      std::move(remedy));
  }
  [[noreturn]] static void not_plain(const std::string& what, const std::string& equation = {},
                                     const std::string& term = {}) {
    refuse(model_error_code::unsupported_combination, equation, term,
           what + " is not among the parts of a model whose parameters are sums of terms linear in their coefficients");
  }
  void decide(const std::string& equation, const std::string& term, std::string text) {
    out_.decisions.push_back({equation, term, std::move(text)});
  }

  void refuse_what_is_not_plain() const {
    if (rows_.empty()) throw model_error(model_error_code::missing_value, {}, "no row is given");
    if (!m_.response || !m_.distrib) throw model_error(model_error_code::missing_statement, {}, "the model has no response");
    const response_description& r = *m_.response;
    if (m_.distrib->components) not_plain("a law with components");
    if (r.kind == response_kind::box_cox) detail_lowering::check_box_cox(r, *m_.distrib);
    if (!m_.recursions.empty()) not_plain("a recursion");
  }

  // ---- the columns, at the rows kept

  const numbers& column(const std::string& name) {
    const auto [at, added] = columns_.try_emplace(name);
    if (added) {
      numbers all(static_cast<std::size_t>(data_.rows()));
      data_.read_column(name, all);
      for (const std::int64_t i : rows_) at->second.push_back(all[static_cast<std::size_t>(i)]);
    }
    return at->second;
  }
  std::vector<int> codes(const std::string& name) const {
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
  used_levels levels_with_rows(const std::string& name, const placed_term& t) {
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

  // ---- the response and the parameters of its law

  void lower_response() {
    const response_description& r = *m_.response;
    engine::row_model_spec& s = out_.spec;
    out_.law = *m_.distrib;
    // the second column of a censored response is an end or an event
    const std::size_t dimension = r.kind == response_kind::columns ? r.columns.size() : 1;
    s.response_dimension = static_cast<int>(dimension);
    for (std::size_t i = 0; i < rows_.size(); ++i)
      for (std::size_t k = 0; k < dimension; ++k) s.y.push_back(column(r.columns[k])[i]);
    if (!m_.weights.empty()) s.weight = column(m_.weights);
    const distrib_catalogue_entry& entry = distrib_catalogue().entry(m_.distrib->name);
    if (entry.vector) return;  // the size of a multinomial law is a constant of its instance
    for (const distrib_data_field& field : entry.data_fields) {
      s.distrib_data.push_back(static_cast<int>(s.data_column.size()));
      s.data_column.push_back(column(r.fields.at(field.name)));
    }
    const bool exact = r.kind == response_kind::columns || r.kind == response_kind::box_cox;
    if (!exact || !r.entry_column.empty() || !r.exit_column.empty())
      detail_lowering::lower_observed_intervals(
          r, [this](const std::string& name) -> const numbers& { return column(name); }, out_);
  }

  void lower_parameters() {
    static const term_sum constant{intercept_term()};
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
    std::vector<described_parameter> table =
        described_parameters(free, vector ? m_.response->columns : std::vector<std::string>{});
    const bool box_cox = m_.response->kind == response_kind::box_cox;
    if (box_cox) table.push_back(detail_lowering::box_cox_exponent());
    engine::row_model_spec& s = out_.spec;
    s.n_predictors = static_cast<int>(table.size());
    if (s.n_predictors > engine::row_predictor_capacity || s.n_predictors > engine::row_param_capacity)
      throw model_error(model_error_code::capacity_exceeded, {},
                        "the law has " + std::to_string(s.n_predictors) + " parameters, those held included, and the "
                        "engine holds " + std::to_string(std::min(engine::row_predictor_capacity, engine::row_param_capacity)));

    const auto named = [](const auto& map, const described_parameter& p) {
      const auto at = map.find(p.name);
      return at != map.end() || p.bare_name.empty() ? at : map.find(p.bare_name);
    };
    for (const described_parameter& p : table) {
      const int predictor = static_cast<int>(out_.parameters.size());
      const auto said = named(m_.parameters, p);
      const parameter_equation* e = said == m_.parameters.end() ? nullptr : &said->second.equation;
      const map_description link = e && e->link ? *e->link : p.default_link;
      // the matrix of a vector law, the shares and the points of mass are on their free scale inside the law
      const bool own_scale = p.default_link.name == "alr" || p.role == described_parameter_role::atom_mass ||
                             (vector && (!p.bare_name.empty() ? !p.location : p.name == "correlation"));
      if (own_scale && link != p.default_link)
        refuse(model_error_code::unsupported_combination, p.name, {},
               "the law takes it on the scale of " + quoted(p.default_link.name) + ", and no other link",
               "Leave the link out");
      lowered_parameter lowered{p.name, link, {}};
      if (const auto setting = named(settings, p); setting != settings.end()) {
        if (setting->second.state == hyper_state::candidates) not_plain("a parameter chosen among candidates", p.name);
        if (setting->second.state == hyper_state::hold) lowered.held = setting->second.values.at(0);
      }
      std::vector<placed_term>& equation = equations_.emplace_back();
      if (lowered.held) {
        // a held parameter is a predictor with an offset alone, on the scale that the law reads
        if (p.default_link.name == "alr") not_plain("a share held at a value", p.name);
        const double value = own_scale ? engine_map(link).forward(*lowered.held) : *lowered.held;
        add_offset(predictor, numbers(rows_.size(), value));
        if (!own_scale) lowered.link = identity_map();
      } else {
        expand(e && e->terms ? *e->terms : constant, p.name, equation);
      }
      int value = predictor;
      if (!own_scale && lowered.link.name != "identity") {
        engine::pointwise_node node;
        node.kind = engine::pointwise_node_kind::link;
        node.input[0] = predictor;
        node.link = engine_map(link);
        value = s.n_predictors + static_cast<int>(s.nodes.size());
        s.nodes.push_back(node);
      }
      s.param_value.push_back(value);
      out_.parameters.push_back(std::move(lowered));
    }
    if (box_cox) detail_lowering::add_box_cox_nodes(s);
    if (static_cast<int>(s.nodes.size()) > engine::row_node_capacity)
      throw model_error(model_error_code::capacity_exceeded, {},
                        "the links need " + std::to_string(s.nodes.size()) + " nodes and the engine holds " +
                            std::to_string(engine::row_node_capacity));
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

  // Every basis spans the constant. A smooth loses it when its equation has a constant or an earlier smooth without a
  // factor; one that a number multiplies spans that number instead. One curve per level of a factor always loses it.
  void find_constraints(const std::vector<placed_term>& equation) {
    std::set<std::string> spanned;  // numeric columns, and "" for the constant
    std::set<std::string> with_effect;
    for (const placed_term& t : equation) {
      const auto held = [&](const auto& matches) {  // a held coefficient spans nothing
        return !t.term->held_values.empty() ||
               std::ranges::any_of(t.term->held_coefficients, [&](const auto& h) { return matches(h.first); });
      };
      if (std::holds_alternative<intercept_content>(t.term->content) && !held([](const std::string&) { return true; }))
        spanned.insert("");
      const auto* linear = std::get_if<linear_content>(&t.term->content);
      if (!linear) continue;
      for (const std::string& name : linear->columns) {
        with_effect.insert(name);
        if (data_.kind(name) == column_kind::numeric && !held([&](const std::string& label) { return label == name; }))
          spanned.insert(name);
        if (is_factor(name) && linear->options.coding == factor_coding::full &&
            !held([&](const std::string& label) { return label.starts_with(name + "["); }))
          spanned.insert("");
      }
    }
    for (const placed_term& t : equation) {
      const std::string* by = nullptr;
      if (const auto* s = std::get_if<smooth_content>(&t.term->content)) by = &s->options.by;
      if (const auto* s = std::get_if<tensor_smooth_content>(&t.term->content)) by = &s->options.by;
      if (!by) continue;
      const bool levels = !by->empty() && is_factor(*by);
      if (levels || !spanned.insert(*by).second) constrained_.insert(t);
      if (levels && !with_effect.contains(*by))
        decide(t.equation, identifier(t),
               "The curves of the levels of " + quoted(*by) + " have no constant of their own, and the equation has no "
               "effect of " + quoted(*by) + ": add `linear_term(\"" + *by + "\")` if the levels differ in their mean.");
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
    const int first = static_cast<int>(out.labels.size());
    const std::size_t n = rows_.size();
    if (data_.kind(name) == column_kind::numeric) {
      out.design.push_back(engine::design_column(0, column(name), first));
      out.labels.push_back(name);
      return;
    }
    const auto width = static_cast<std::size_t>(data_.width(name));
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
    const used_levels u = levels_with_rows(name, t);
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
    out.first = new_coordinates(t, c.labels), out.count = static_cast<int>(c.labels.size());
    for (engine::design_entries& d : c.design)
      for (int& k : d.coefficient)
        if (k >= 0) k += out.first;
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
    return smooth({{o.basis, o.dimension, o.degree, o.penalty, o.period, o.origin}}, {c.column}, o.by, t);
  }
  term_rows make_rows(const tensor_smooth_content& c, const placed_term& t) {
    std::vector<smooth_margin> margins = c.options.margins;
    margins.resize(c.columns.size());
    return smooth(margins, c.columns, c.options.by, t);
  }

  term_rows smooth(const std::vector<smooth_margin>& margins, const std::vector<std::string>& names,
                   const std::string& by, const placed_term& t) {
    std::vector<numbers> x;
    for (const std::string& name : names) x.push_back(column(name));
    detail_lowering::smooth_rows r;
    try {
      r = detail_lowering::make_smooth_rows(margins, x, constrained_.contains(t));
    } catch (const model_error& e) {
      refuse(e.code(), t.equation, identifier(t), e.sentence(), e.remedy());
    } catch (const std::invalid_argument& e) {
      refuse(model_error_code::invalid_number, t.equation, identifier(t), e.what());
    }
    lowered_smooth& s = r.smooth;
    for (std::size_t m = 0; m < names.size(); ++m) s.margins[m].column = names[m];
    s.equation = t.equation, s.term = identifier(t), s.by = by;

    std::vector<std::string> labels;
    const auto add_labels = [&](const std::string& level) {
      for (int k = 1; k <= s.columns; ++k) labels.push_back(level + "basis[" + std::to_string(k) + "]");
    };
    const std::size_t width = static_cast<std::size_t>(r.rows.width);
    if (!by.empty() && is_factor(by)) {
      const used_levels u = levels_with_rows(by, t);
      s.levels = u.labels, s.curves = static_cast<int>(u.labels.size());
      for (const std::string& level : u.labels) add_labels(by + "[" + level + "], ");
      for (std::size_t e = 0; e < r.rows.coefficient.size(); ++e)
        if (r.rows.coefficient[e] >= 0) r.rows.coefficient[e] += u.code[e / width] * s.columns;
    } else {
      add_labels("");
      if (!by.empty())
        for (std::size_t e = 0; e < r.rows.value.size(); ++e) r.rows.value[e] *= column(by)[e / width];
    }
    report(s);
    term_rows out = numbered({{std::move(r.rows)}, std::move(labels)}, t);
    s.first = out_.terms.back().first;
    out_.smooths.push_back(std::move(s));
    return out;
  }

  void report(const lowered_smooth& s) {
    using detail_names::number_text;
    static const std::map<smooth_basis, std::string> names = {{smooth_basis::bspline, "B-spline"},
                                                              {smooth_basis::cyclic, "periodic B-spline"},
                                                              {smooth_basis::fourier, "Fourier"},
                                                              {smooth_basis::legendre, "Legendre"}};
    for (const lowered_margin& m : s.margins) {
      std::string text = "The basis of " + quoted(m.column) + " is " + names.at(m.basis) + " with " +
                         std::to_string(m.dimension) + " functions";
      if (m.basis != smooth_basis::fourier) text += " of degree " + std::to_string(m.degree);
      text += " from " + number_text(m.lower) + " to " + number_text(m.upper) + "; its penalty is on ";
      if (m.penalty.kind == smooth_penalty_kind::derivative)
        text += "the derivative of order " + std::to_string(m.penalty.order) + ".";
      else
        text += "what is not a wave of period " + number_text(m.penalty.period) + " with " +
                std::to_string(m.penalty.harmonics) + (m.penalty.harmonics == 1 ? " frequency" : " frequencies") +
                (m.penalty.kind == smooth_penalty_kind::harmonic ? " and a constant." : ".");
      decide(s.equation, s.term, std::move(text));
    }
    const std::string other = s.by.empty() || !s.levels.empty() ? "the constant" : quoted(s.by);
    if (s.dropped_column >= 0)
      decide(s.equation, s.term, "Basis function " + std::to_string(s.dropped_column + 1) + " is left out, because " +
                                     other + " is in the equation or belongs to another term.");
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
      for (int copy = 1; copy <= b.copies; ++copy)
        for (const std::string& name : names)
          out_.coordinates.push_back({"", c.block, (b.copies > 1 ? "copy[" + std::to_string(copy) + "], " : "") + name});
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

  // the level of `factor` in each row, given by `column` with labels of its own
  std::vector<int> levels_by_label(const std::string& factor, const std::string& column) const {
    std::vector<int> group = codes(column);
    if (column == factor) return group;
    const std::vector<std::string>&own = data_.labels(column), &levels = data_.labels(factor);
    for (int& g : group) {
      const auto at = std::ranges::find(levels, own[static_cast<std::size_t>(g)]);
      if (at == levels.end())
        throw model_error(model_error_code::unknown_label, {.column = column, .level = own[static_cast<std::size_t>(g)]},
                          "the level " + quoted(own[static_cast<std::size_t>(g)]) + " of " + quoted(column) +
                              " is not a level of " + quoted(factor));
      g = static_cast<int>(at - levels.begin());
    }
    return group;
  }

  void lower_groupings(const std::vector<std::pair<int, const term_rows*>>& placed) {
    // the grouping with the most levels comes first, the one that the engine eliminates block by block
    std::ranges::stable_sort(groupings_, std::ranges::greater{},
                             [&](const grouping_plan& g) { return data_.labels(g.factor).size(); });
    std::map<std::pair<std::string, std::string>, int> index;  // factor and column, engine's grouping
    int coordinate = out_.spec.n_global;
    for (grouping_plan& g : groupings_) {
      // its own column is the first if any row reads it; otherwise the first that names its levels
      if (const auto own = std::ranges::find(g.columns, g.factor); own != g.columns.end())
        std::rotate(g.columns.begin(), own, own + 1);
      const std::vector<std::string>& levels = data_.labels(g.factor);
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
      throw model_error(model_error_code::capacity_exceeded, {},
                        "the model needs " + std::to_string(count) + " groupings, one for each column that gives the "
                        "level of a row, and the engine holds " + std::to_string(engine::row_grouping_capacity));
    if (owners > 1)
      decide({}, {}, "The grouping " + quoted(groupings_.front().factor) + " is the first of the model, because it has "
                     "the most levels.");
    for (const auto& [term, factor] : grouped_terms_) out_.terms[term].grouping = index.at({factor, column_of(factor)});

    engine::row_model_spec& s = out_.spec;
    for (int k = 0; k < count; ++k) {
      const lowered_grouping& g = out_.groupings[static_cast<std::size_t>(k)];
      engine::row_grouping r;
      r.group = levels_by_label(g.factor, g.column);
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
        }
  }
  // the parameters whose equations have each coordinate, whether or not a row reads it
  void find_parameters(const std::vector<std::pair<int, const term_rows*>>& placed) {
    std::vector<std::uint32_t> read(out_.coordinates.size(), 0);  // one bit per predictor
    static_assert(engine::row_predictor_capacity <= 32);
    for (const auto& [p, r] : placed) {
      const std::uint32_t bit = std::uint32_t{1} << p;
      for (int c = r->first; c < r->first + r->count; ++c) read[static_cast<std::size_t>(c)] |= bit;
      for (const level_rows& l : r->levels) {
        const lowered_grouping& g = *std::ranges::find(out_.groupings, l.factor, &lowered_grouping::factor);
        for (std::size_t level = 0; level < g.levels.size(); ++level)
          read[static_cast<std::size_t>(g.first_coordinate + l.place) + level * static_cast<std::size_t>(g.width)] |= bit;
      }
    }
    for (std::size_t c = 0; c < read.size(); ++c)
      for (int p = 0; p < out_.spec.n_predictors; ++p)
        if ((read[c] >> p) & 1u) out_.coordinates[c].parameters.push_back(p);
  }

  void hold_coefficients(const placed_term& t) {
    const std::vector<double>& all = t.term->held_values;
    if (all.empty() && t.term->held_coefficients.empty()) return;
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
      for (std::size_t k = 0; k < own.size(); ++k) out_.held.push_back({own[k], all[all.size() == 1 ? 0 : k]});
    for (const auto& [label, value] : t.term->held_coefficients) {
      const auto at = std::ranges::find(labels, label);
      if (at == labels.end())
        refuse(model_error_code::unknown_name, t.equation, identifier(t),
               "it has no coefficient " + quoted(label) + "; its coefficients are " +
                   detail_names::listed_names(labels, label));
      out_.held.push_back({own[static_cast<std::size_t>(at - labels.begin())], value});
    }
  }

  const std::string& column_of(const std::string& factor) { return grouping(factor).columns.front(); }

  const model_content& m_;
  const data_table& data_;
  const std::vector<std::int64_t>& rows_;
  lowered_model out_;
  std::vector<std::vector<placed_term>> equations_;  // one per parameter
  std::map<std::string, numbers> columns_;
  std::map<placed_term, std::string> identifiers_;
  std::set<std::pair<std::string, std::string>> taken_;  // equation, identifier
  std::set<placed_term> constrained_;
  std::map<placed_term, term_rows> term_rows_;
  std::map<std::string, int> block_first_;  // the first coordinate, or place in a level
  std::vector<grouping_plan> groupings_;
  std::vector<std::pair<std::size_t, std::string>> grouped_terms_;  // index in out_.terms, factor
};

}  // namespace

lowered_model lower_plain_model(const model_description& model, const data_table& data,
                                const std::vector<std::int64_t>& rows) {
  return plain_lowering(model.content(), data, rows).run();
}

}  // namespace laplace::model
