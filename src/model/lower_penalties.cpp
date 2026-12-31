// lower_penalties(): the law, the coordinates and the hyperparameters of every group of coefficients with a law, and
// make_lowered_penalty_terms(), which hands them to the factory of block laws.
#include <laplace/model/penalty_lowering.hpp>

#include "hyper_equation.hpp"
#include "lower_hyper_equation.hpp"
#include "lower_plain.hpp"
#include "lower_smooth.hpp"
#include "matrix_factor.hpp"
#include "name_list.hpp"
#include "shared_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {
namespace {

using detail_names::quoted;
using code = model_error_code;
using numbers = std::vector<double>;
using names_list = std::vector<std::string>;

struct block_place {
  block_owner_kind owner = block_owner_kind::term;
  std::string equation, term;

  std::string text() const {
    if (owner == block_owner_kind::block) return "block " + quoted(term);
    if (owner == block_owner_kind::joined_terms) return "terms joined as " + quoted(term);
    return "equation of " + quoted(equation) + ", term " + quoted(term);
  }
  [[noreturn]] void refuse(code c, const std::string& sentence, std::string remedy = {}, model_error_place at = {}) const {
    at.parameter = equation, at.term = term;
    throw model_error(c, std::move(at), text() + ": " + sentence, std::move(remedy));
  }
  // runs `call`, whose errors do not know the place
  template <class F>
  auto placed(F&& call) const {
    try {
      return call();
    } catch (const model_error& e) {
      refuse(e.code(), e.sentence(), e.remedy(), e.place());
    }
  }
};

block_place place_of(const penalized_block& b) { return {b.owner, b.equation, b.term}; }

// An orthonormal basis of the columns added so far.
class column_span {
 public:
  bool contains(numbers v) const { return !remainder(v); }
  const std::vector<numbers>& basis() const { return basis_; }
  // false if the column was already in the span; `products`, one per column of basis() before the call, and the norm of what
  // the span left of the column, for v = sum of products times basis + left times the new column
  bool add(numbers v, numbers* products = nullptr, double* left = nullptr) {
    if (products) products->assign(basis_.size(), 0.0);
    if (!remainder(v, products, left)) return false;
    basis_.push_back(std::move(v));
    return true;
  }

 private:
  static double norm(const numbers& v) { return std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0)); }
  // takes the span out of `v` and scales what is left to norm one; false if nothing but rounding is left
  bool remainder(numbers& v, numbers* products = nullptr, double* left = nullptr) const {
    const double before = norm(v);
    for (int pass = 0; pass < 2; ++pass)
      for (std::size_t k = 0; k < basis_.size(); ++k) {
        const numbers& q = basis_[k];
        const double c = std::inner_product(v.begin(), v.end(), q.begin(), 0.0);
        if (products) (*products)[k] += c;
        for (std::size_t i = 0; i < v.size(); ++i) v[i] -= c * q[i];
      }
    const double after = norm(v);
    if (left) *left = after;
    if (!(after > 1e-8 * before)) return false;
    for (double& x : v) x /= after;
    return true;
  }
  std::vector<numbers> basis_;
};

class penalty_lowering {
 public:
  penalty_lowering(const model_content& m, const data_table& data, const lowered_model& lowered)
      : m_(m), data_(data), low_(lowered) {}

  lowered_penalties run() {
    static_assert(std::variant_size_v<term_content> == 16, "does the new kind of term have a penalty? If so, add it below");
    for (const lowered_term& t : low_.terms) {
      if (!t.source) {
        lower_block(t, m_.blocks.at(t.term));
      } else if (const auto* s = std::get_if<smooth_content>(&t.source->content)) {
        if (t.count == 0) continue;  // the curve of another term, which has the law
        lower_smooth(t, s->options.hyper, s->options.common_to_levels);
      } else if (const auto* s = std::get_if<tensor_smooth_content>(&t.source->content)) {
        lower_smooth(t, s->options.hyper, s->options.common_to_levels);
      } else if (const auto* s = std::get_if<smooth_of_content>(&t.source->content)) {
        // the whole basis, with the coefficient that the lowering holds: its value counts in the penalty of the curve
        lower_smooth(t, s->options.hyper);
      } else if (const auto* r = std::get_if<random_content>(&t.source->content)) {
        lower_random(t, *r);
      } else if (const auto* p = std::get_if<penalized_content>(&t.source->content)) {
        lower_penalized(t, *p);
      }
    }
    check_free_directions();
    read_hyperparameters();
    check_free_means();
    return std::move(out_);
  }

 private:
  // effects whose law across the levels is flat along the polynomials of degree below `order` in the place of a level
  struct flat_levels {
    std::size_t block;
    int order;
    std::string by, order_column;
    names_list levels;  // in the order of the replicate
  };

  // coefficients whose law has a matrix of the data that leaves some of their directions free
  struct flat_matrix {
    std::size_t block;
    std::string matrix;
    std::vector<numbers> free;  // a basis of those directions, in the order of a replicate
    std::string by;             // the levels are the coordinates of the law; empty: the coefficients of a term
    names_list levels;
  };

  struct known_matrix {
    std::vector<block_matrix> matrices;  // one, or none
    std::vector<numbers> free;
  };

  // the equations of the hyperparameters of a block
  struct block_equations {
    std::string by;
    std::vector<const term_sum*> of;  // one per hyperparameter; null: it has none
    std::vector<std::int64_t> rows;   // one per level that has rows
  };

  void decide(const block_place& at, std::string text, std::vector<int> held = {}) {
    out_.decisions.push_back({at.equation, at.term, std::move(text), std::move(held)});
  }

  penalized_block& add(const block_place& at, const block_description& description,
                       std::vector<std::vector<int>> replicates, names_list labels = {},
                       std::vector<block_matrix> matrices = {}, std::string part = {}) {
    penalized_block b{at.owner, at.equation, at.term, std::move(part), {}, std::move(replicates), std::move(labels),
                      std::move(matrices), {}};
    b.table = at.placed([&] { return describe_block_law(description); });
    return out_.blocks.emplace_back(std::move(b));
  }

  static distrib_description with_settings(distrib_description law, const hyper_settings& settings) {
    for (const auto& [name, setting] : settings) law.hyper(name, setting);
    return law;
  }

  static std::vector<int> consecutive(int first, int count) {
    std::vector<int> c(static_cast<std::size_t>(count));
    std::iota(c.begin(), c.end(), first);
    return c;
  }

  // the coordinates of a term, or of a copy of a block, in each level of its grouping
  std::vector<std::vector<int>> of_levels(const lowered_term& t) const {
    const lowered_grouping& g = low_.groupings[static_cast<std::size_t>(t.grouping)];
    std::vector<std::vector<int>> r;
    for (int level = 0; level < static_cast<int>(g.levels.size()); ++level)
      r.push_back(consecutive(g.first_coordinate + level * g.width + t.first, t.count));
    return r;
  }
  const names_list& levels_of(const lowered_term& t) const {
    return low_.groupings[static_cast<std::size_t>(t.grouping)].levels;
  }

  // ---- terms

  void lower_smooth(const lowered_term& t, const hyper_settings& hyper, bool common_to_levels = false) {
    const block_place at{block_owner_kind::term, t.equation, t.term};
    const auto s = std::ranges::find_if(low_.smooths, [&](const lowered_smooth& one) {
      return one.equation == t.equation && one.term == t.term;
    });
    std::vector<block_matrix> matrices;  // symmetric, so by rows and by columns are the same
    const std::vector<numbers> factors = detail_lowering::smooth_penalty_factors(*s);
    const int free = std::max(s->free_columns, 0), size = s->columns - free;  // the law is that of the last `size` coefficients
    const auto last = [&](const numbers& m, int skipped) {
      numbers kept;
      for (std::size_t j = static_cast<std::size_t>(skipped) * static_cast<std::size_t>(s->columns); j < m.size(); j += static_cast<std::size_t>(s->columns))
        kept.insert(kept.end(), m.begin() + static_cast<std::ptrdiff_t>(j) + free, m.begin() + static_cast<std::ptrdiff_t>(j) + s->columns);
      return kept;
    };
    for (std::size_t k = 0; k < s->penalty.size(); ++k) matrices.push_back({size, last(s->penalty[k], free), last(factors[k], 0)});
    names_list names, variables;
    for (int k = 1; k <= size; ++k) names.push_back("basis[" + std::to_string(k) + "]");
    if (matrices.size() > 1)
      for (const lowered_margin& m : s->margins) variables.push_back(m.column);
    const auto described = [&](const names_list& levels, const std::string& level) {
      const hyper_settings own = at.placed([&] { return detail_shared::curve_settings(hyper, variables, levels, level); });
      return block_description{.laws = {with_settings(named_distrib("quadratic"), own)}, .coordinates = names,
                               .matrices = static_cast<int>(matrices.size())};
    };
    std::vector<std::vector<int>> curves;
    for (int c = 0; c < s->curves; ++c) curves.push_back(consecutive(s->first + c * s->columns + free, size));
    if (common_to_levels) {
      add(at, described({}, {}), curves, s->levels, matrices);
      if (s->curves > 1) decide(at, "The " + std::to_string(s->curves) + " curves have one smoothing parameter.");
      return;
    }
    for (int c = 0; c < s->curves; ++c)
      add(at, described(s->levels, s->levels.empty() ? "" : s->levels[static_cast<std::size_t>(c)]),
          {curves[static_cast<std::size_t>(c)]}, {}, matrices,
          s->levels.empty() ? "" : s->by + "[" + s->levels[static_cast<std::size_t>(c)] + "]");
    if (s->curves > 1)
      decide(at, "Each of the " + std::to_string(s->curves) + " curves has a smoothing parameter of its own, unless its "
                 "setting is shared.");
  }

  void lower_random(const lowered_term& t, const random_content& c) {
    const block_place at{block_owner_kind::term, t.equation, t.term};
    distrib_description law = c.options.law.value_or(named_distrib("mvgaussian"));
    if (c.options.structure) law.structure = c.options.structure;
    law = with_settings(std::move(law), c.options.hyper);
    add(at, {.laws = {std::move(law)}, .coordinates = c.columns}, of_levels(t), levels_of(t));
  }

  void lower_penalized(const lowered_term& t, const penalized_content& c) {
    if (!c.joined_name.empty()) return lower_joined(c);
    const block_place at{block_owner_kind::term, t.equation, t.term};
    const penalized_term_options& o = c.options;
    if (!o.groups.empty()) return lower_groups(at, t, c);
    block_description b{.laws = {c.law}, .coordinates = {}, .difference_order = o.difference_order.value_or(0)};
    std::vector<int> coordinates;
    names_list left_out;
    for (int k = 0; k < t.count; ++k) {
      const std::string& label = low_.coordinates[static_cast<std::size_t>(t.first + k)].label;
      if (!o.weights.empty() && o.weights[static_cast<std::size_t>(k)] == 0.0) {
        left_out.push_back(label);
        continue;
      }
      coordinates.push_back(t.first + k), b.coordinates.push_back(label);
      if (!o.weights.empty()) b.weights.push_back(o.weights[static_cast<std::size_t>(k)]);
    }
    if (coordinates.empty())
      at.refuse(code::contradictory_statement, "every weight of the penalty is zero",
                "Use a linear term for these columns, which has no penalty");
    for (const std::string& label : left_out)
      decide(at, "The coefficient of " + quoted(label) + " has weight 0 and no penalty.");
    known_matrix known;
    if (c.law.name == "quadratic") {
      known.matrices = at.placed([&] { return std::vector{square_matrix(c.law.matrix)}; });
      known.free = add_factor(at, c.law.matrix, known.matrices.front());
    } else {
      known = known_precision(at, c.law, b.coordinates);
    }
    add(at, b, {coordinates}, {}, std::move(known.matrices));
    add_flat(c.law, std::move(known.free));
  }

  // one copy of the law per group, in a block for each number of coefficients that the groups have
  void lower_groups(const block_place& at, const lowered_term& t, const penalized_content& c) {
    const std::vector<int>& of_column = c.options.groups;
    std::map<std::size_t, std::pair<std::vector<std::vector<int>>, names_list>> by_size;
    for (int g = 1; g <= *std::ranges::max_element(of_column); ++g) {
      std::vector<int> own;
      for (int k = 0; k < t.count; ++k)
        if (of_column[static_cast<std::size_t>(k)] == g) own.push_back(t.first + k);
      auto& [replicates, labels] = by_size[own.size()];
      labels.push_back("group[" + std::to_string(g) + "]");
      replicates.push_back(std::move(own));
    }
    if (by_size.size() > 1 && c.law.name != "group_lasso")
      at.refuse(code::unsupported_combination,
                "its groups have different numbers of columns, and the law " + quoted(c.law.name) +
                    " has parameters that depend on that number",
                "Give the groups the same number of columns, or use the law `group_lasso`");
    if (c.options.difference_order || !c.options.weights.empty())
      at.refuse(code::unsupported_combination, "groups cannot be together with weights or differences in this version");
    for (auto& [size, group] : by_size) {
      names_list names;
      for (std::size_t k = 1; k <= size; ++k) names.push_back(std::to_string(k));
      known_matrix known = known_precision(at, c.law, names);
      const bool joint = !known.matrices.empty();
      const penalized_block& b =
          add(at, {.laws = {c.law}, .coordinates = std::move(names)}, std::move(group.first), std::move(group.second),
              std::move(known.matrices), by_size.size() == 1 ? "" : "groups of " + std::to_string(size));
      add_flat(c.law, std::move(known.free));
      if (!joint && b.table.laws.front().form != block_law_form::elliptical)
        at.refuse(code::not_applicable, "its columns are in groups, and the law " + quoted(c.law.name) +
                                            " gives independent coefficients, on which groups have no effect",
                  "Leave the groups out, or use a joint law such as `group_lasso`");
    }
  }

  // The coefficients of a column in every term with the name are one copy of the law.
  void lower_joined(const penalized_content& c) {
    if (!joined_.insert(c.joined_name).second) return;
    const block_place at{block_owner_kind::joined_terms, {}, c.joined_name};
    if (!c.options.weights.empty() || !c.options.groups.empty() || c.options.difference_order || c.law.name == "quadratic")
      at.refuse(code::unsupported_combination,
                "their law joins the coefficients of a column, and takes no weights, groups, differences or matrix");
    names_list equations, labels;
    std::vector<std::vector<int>> replicates;
    for (const lowered_term& t : low_.terms) {
      const auto* p = t.source ? std::get_if<penalized_content>(&t.source->content) : nullptr;
      if (!p || p->joined_name != c.joined_name) continue;
      equations.push_back(t.equation);
      replicates.resize(static_cast<std::size_t>(t.count));
      for (int k = 0; k < t.count; ++k) replicates[static_cast<std::size_t>(k)].push_back(t.first + k);
      if (equations.size() == 1)
        for (int k = 0; k < t.count; ++k) labels.push_back(low_.coordinates[static_cast<std::size_t>(t.first + k)].label);
    }
    known_matrix known = known_precision(at, c.law, equations);
    add(at, {.laws = {c.law}, .coordinates = equations}, std::move(replicates), std::move(labels), std::move(known.matrices));
    add_flat(c.law, std::move(known.free));
  }

  // ---- blocks

  void lower_block(const lowered_term& t, const coefficient_block& b) {
    if (detail_shared::is_flat(b)) return;  // no penalty
    const block_place at{block_owner_kind::block, {}, t.term};
    names_list names;
    for (int k = 1; k <= b.size; ++k) names.push_back(std::to_string(k));
    for (const block_coordinate& c : b.coordinates) names.push_back(c.name);
    if (b.across_levels) {
      hyper_settings settings;
      for (const auto& [name, said] : b.hyper) {
        if (detail_hyper::is_equation(said))
          at.refuse(code::unsupported_combination, "one copy of its law spans the levels, so its hyperparameter " +
                                                       quoted(name) + " cannot change with the level",
                    "Estimate it or hold it");
        settings.emplace(name, std::get<hyper_setting>(said));
      }
      return lower_across_levels(at, t, b, names, settings, detail_hyper::has_own_laws(b));
    }

    block_description d{.laws = {}, .coordinates = names};
    at.placed([&] { detail_hyper::give_laws(b, d); });
    if (t.grouping >= 0) {
      const penalized_block& added = add(at, d, of_levels(t), levels_of(t));
      std::vector<const term_sum*> equations;
      for (const block_hyperparameter& h : added.table.hyperparameters)
        equations.push_back(detail_hyper::equation_of(b, d, h));
      if (std::ranges::any_of(equations, [](const term_sum* e) { return e != nullptr; }))
        equations_.emplace(out_.blocks.size() - 1, block_equations{b.by, std::move(equations), {}});
      return;
    }
    const int size = static_cast<int>(names.size());
    std::vector<std::vector<int>> replicates;
    names_list labels;
    for (int copy = 0; copy < b.copies; ++copy) {
      replicates.push_back(consecutive(t.first + copy * size, size));
      if (b.copies > 1) labels.push_back("copy[" + std::to_string(copy + 1) + "]");
    }
    add(at, d, std::move(replicates), std::move(labels));
  }

  // One copy that spans the levels, for each coordinate of the block.
  void lower_across_levels(const block_place& at, const lowered_term& t, const coefficient_block& b, const names_list& names,
                           const hyper_settings& settings, bool own_laws) {
    const across_levels_description& across = *b.across_levels;
    distrib_description law = b.law.value_or(named_distrib("mvgaussian"));
    const bool independent = law.structure && law.structure->name == "diagonal";
    if (own_laws || law.name != "mvgaussian" || (law.structure && !independent && names.size() > 1))
      at.refuse(code::unsupported_combination, "its levels depend on each other, and the law of its coordinates is not "
                                               "Gaussian and independent",
                "Leave the law out, or use `mvgaussian` with the structure `diagonal`");
    if (names.size() > 1 && !independent)
      at.refuse(code::unsupported_combination,
                "its levels depend on each other, and so do its coordinates: the two together have no compiled penalty in "
                "this version",
                "Give the block the law `mvgaussian` with the structure `diagonal`, or a block for each coordinate");
    law = with_settings(std::move(law), settings);

    const names_list& levels = levels_of(t);
    const std::vector<int> order = across.order.empty() ? consecutive(0, static_cast<int>(levels.size()))
                                                        : ordered_levels(at, b.by, across.order, levels);
    names_list sorted;
    for (const int level : order) sorted.push_back(levels[static_cast<std::size_t>(level)]);
    const std::string& kind = across.structure.name;
    std::vector<block_matrix> matrices;
    const int flat = kind == "random_walk" ? across.structure.order : 0;
    std::vector<numbers> free;
    if (kind == "known_precision") {
      matrices = at.placed([&] { return std::vector{precision_of(across.structure.matrix, levels)}; });
      free = add_factor(at, across.structure.matrix, matrices.front());
      // rows that sum to zero only to ten digits, as when the matrix was rounded, are meant to
      if (rows_sum_to_zero(matrices.front())) {
        column_span span;
        for (const numbers& v : free) span.add(v);
        if (span.add(numbers(levels.size(), 1.0))) free = span.basis();
      }
    }

    const std::vector<std::vector<int>> own = of_levels(t);
    for (std::size_t j = 0; j < names.size(); ++j) {
      distrib_description one = law;
      one.structure = kind == "ar1_correlation" ? common_scale_structure(across.structure) : across.structure;
      if (names.size() > 1) {  // `sd[slope]` is the `sd` of the block of `slope`
        one.parameters.clear();
        std::size_t used = 0;
        for (const auto& [name, setting] : law.parameters) {
          const std::string suffix = "[" + names[j] + "]";
          const bool mine = name.ends_with(suffix);
          if (mine) one.hyper(name.substr(0, name.size() - suffix.size()), setting), ++used;
          else if (!name.ends_with("]") && !one.parameters.contains(name)) one.hyper(name, setting);
          else if (std::ranges::none_of(names, [&](const std::string& n) { return name.ends_with("[" + n + "]"); }))
            at.refuse(code::unknown_name, "it has no hyperparameter " + quoted(name));
        }
      }
      std::vector<int> replicate;
      for (const int level : order) replicate.push_back(own[static_cast<std::size_t>(level)][j]);
      add(at, {.laws = {std::move(one)}, .coordinates = sorted}, {std::move(replicate)}, {}, matrices,
          names.size() == 1 ? "" : names[j]);
      if (flat > 0) flat_.push_back({out_.blocks.size() - 1, flat, b.by, across.order, sorted});
      if (!free.empty()) flat_matrices_.push_back({out_.blocks.size() - 1, across.structure.matrix, free, b.by, sorted});
    }
  }

  // The levels sorted by the values of a column, which has one value in each.
  std::vector<int> ordered_levels(const block_place& at, const std::string& by, const std::string& column,
                                  const names_list& levels) {
    std::vector<int> order = consecutive(0, static_cast<int>(levels.size()));
    if (column == by) return order;
    const auto rows = static_cast<std::size_t>(data_.rows());
    std::vector<std::int32_t> level(rows);
    data_.read_codes(by, level);
    numbers value(rows);
    if (data_.kind(column) == column_kind::factor) {
      std::vector<std::int32_t> codes(rows);
      data_.read_codes(column, codes);
      for (std::size_t i = 0; i < rows; ++i) value[i] = codes[i] < 0 ? std::nan("") : codes[i];
    } else {
      data_.read_column(column, value);
    }
    numbers position(levels.size(), std::nan(""));
    for (std::size_t i = 0; i < rows; ++i)
      if (level[i] >= 0 && !std::isnan(value[i])) position[static_cast<std::size_t>(level[i])] = value[i];
    const auto at_level = [&](int g) { return position[static_cast<std::size_t>(g)]; };
    std::ranges::stable_sort(order, {}, at_level);
    for (std::size_t k = 2; k < order.size(); ++k) {
      const double step = at_level(order[k]) - at_level(order[k - 1]), first = at_level(order[1]) - at_level(order[0]);
      if (std::fabs(step - first) <= 1e-9 * std::fabs(first)) continue;
      decide(at, "The levels of " + quoted(by) + " are not equally spaced in " + quoted(column) + ", and their law uses the "
                 "order alone.");
      break;
    }
    return order;
  }

  // ---- matrices of the data

  block_matrix square_matrix(const std::string& name) const {
    const auto size = static_cast<int>(data_.auxiliary_rows(name));
    block_matrix m{size, numbers(static_cast<std::size_t>(size) * static_cast<std::size_t>(size))};
    data_.read_auxiliary_matrix(name, m.entries, matrix_order::row_major);
    return m;
  }

  // The precision with its rows in the order of the levels; validate() has compared the labels.
  block_matrix precision_of(const std::string& name, const names_list& levels) const {
    const std::vector<std::int64_t> row = data_.match_auxiliary_labels(name, levels);
    const block_matrix all = square_matrix(name);
    block_matrix m{all.size, numbers(all.entries.size())};
    const auto n = static_cast<std::size_t>(all.size);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        m.entries[i * n + j] = all.entries[static_cast<std::size_t>(row[i]) * n + static_cast<std::size_t>(row[j])];
    return m;
  }

  // The factor of a matrix of the data. A direction with almost no penalty may have been meant to be free, so the plan says it.
  // Returns the directions that it leaves free.
  std::vector<numbers> add_factor(const block_place& at, const std::string& name, block_matrix& m) {
    eigen_factor f = at.placed([&] { return factor_by_eigenvectors(m); });
    m.factor = std::move(f.rows);
    if (f.nearly_free > 0)
      decide(at, "The matrix " + quoted(name) + " leaves " + std::to_string(f.nearly_free) + (f.nearly_free == 1 ? " direction" : " directions") +
                 " almost without a penalty, at most 1e-10 of its largest entry but above the rounding. The penalty keeps " +
                 (f.nearly_free == 1 ? "it" : "them") + ": where no penalty is meant, the matrix must be zero up to rounding.");
    return std::move(f.free);
  }

  // The precision that the law of a penalized term reads, if any, with its rows in the order of the coordinates: by label,
  // or as they are when the matrix has no labels.
  known_matrix known_precision(const block_place& at, const distrib_description& law, const names_list& coordinates) {
    const std::string matrix = detail_shared::known_precision_matrix(law);
    if (matrix.empty()) return {};
    std::vector<block_matrix> read = at.placed([&] {
      return std::vector{data_.auxiliary_labels(matrix).empty() ? square_matrix(matrix) : precision_of(matrix, coordinates)};
    });
    std::vector<numbers> free = add_factor(at, matrix, read.front());
    return {std::move(read), std::move(free)};
  }

  // the last block has a law with a matrix that leaves these directions free
  void add_flat(const distrib_description& law, std::vector<numbers> free) {
    if (!free.empty())
      flat_matrices_.push_back({out_.blocks.size() - 1, law.name == "quadratic" ? law.matrix : detail_shared::known_precision_matrix(law),
                                std::move(free), {}, {}});
  }

  static bool rows_sum_to_zero(const block_matrix& m) {
    const auto n = static_cast<std::size_t>(m.size);
    double top = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      double sum = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        sum += m.entries[i * n + j];
        top = std::fmax(top, std::fabs(m.entries[i * n + j]));
      }
      worst = std::fmax(worst, std::fabs(sum));
    }
    return worst <= 1e-10 * top;
  }

  // ---- identifiability

  // the linear predictors of all the rows when the coordinates have the values `x`
  numbers predictors(const numbers& x) const {
    const engine::row_model_spec& s = low_.spec;
    const std::size_t n = s.y.size() / static_cast<std::size_t>(std::max(s.response_dimension, 1));
    numbers eta(n * static_cast<std::size_t>(s.n_predictors), 0.0);
    for (const engine::design_entries& d : s.design)
      for (std::size_t k = 0; k < d.value.size(); ++k)
        if (d.coefficient[k] >= 0)
          eta[static_cast<std::size_t>(d.predictor) * n + k / static_cast<std::size_t>(d.width)] +=
              d.value[k] * x[static_cast<std::size_t>(d.coefficient[k])];
    return eta;
  }

  // The coefficients that no matrix of the smooth penalizes: what the unit vectors add to the span of the rows.
  static std::vector<numbers> without_penalty(const lowered_smooth& s) {
    const auto n = static_cast<std::size_t>(s.columns);
    column_span span;
    for (const numbers& matrix : s.penalty)
      for (std::size_t j = 0; j < n; ++j) {
        const auto column = matrix.begin() + static_cast<std::ptrdiff_t>(j * n);
        span.add(numbers(column, column + static_cast<std::ptrdiff_t>(n)));
      }
    const std::size_t penalized = span.basis().size();
    for (std::size_t j = 0; j < n; ++j) {
      numbers unit(n, 0.0);
      unit[j] = 1.0;
      span.add(std::move(unit));
    }
    return {span.basis().begin() + static_cast<std::ptrdiff_t>(penalized), span.basis().end()};
  }

  // Ones in the linear predictors listed.
  numbers constant_in(const std::set<int>& predictors) const {
    const engine::row_model_spec& s = low_.spec;
    const std::size_t n = s.y.size() / static_cast<std::size_t>(std::max(s.response_dimension, 1));
    numbers eta(n * static_cast<std::size_t>(s.n_predictors), 0.0);
    for (const int p : predictors) std::fill_n(eta.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * n), n, 1.0);
    return eta;
  }

  // Two parts of a model give a constant that is in no design: a recursion with a free start, and a smooth of a value.
  void add_constants_outside_design(column_span& given, const std::vector<char>& without_law) const {
    const engine::row_model_spec& s = low_.spec;
    const auto free = [&](int c) { return c >= 0 && without_law[static_cast<std::size_t>(c)]; };
    // the coordinates of a place in the block of a unit, one or one per level
    const auto free_slot = [&](int slot) {
      if (slot < s.n_global) return free(slot);
      int first = s.n_global;
      for (const lowered_grouping& g : low_.groupings) {
        if (slot < first + g.width) {
          for (int level = 0; level < static_cast<int>(g.levels.size()); ++level)
            if (!free(g.first_coordinate + level * g.width + slot - first)) return false;
          return true;
        }
        first += g.width;
      }
      return false;
    };
    const auto terms_of = [&](const std::string& equation) {
      std::vector<const lowered_term*> all;
      for (const lowered_term& t : low_.terms)
        if (t.equation == equation) all.push_back(&t);
      return all;
    };

    // The level f(t+1) = w + xi f(t) + (scores) falls by c in every row when its start falls by c and w by c (1 - xi), so
    // that a constant of the predictor makes up for it. With an own lag above 1 the engine starts the older levels at zero,
    // and with a xi that varies no constant w does it: the rows then tell the two apart.
    if (low_.recursion && s.reduction.recursion.start == engine::row_recursion_start::free)
      for (std::size_t k = 0; k < low_.recursion->levels.size(); ++k) {
        const lowered_recursion_level& level = low_.recursion->levels[k];
        const std::vector<int>& starts = s.reduction.recursion.start_slots;
        bool moves = free(level.constant) && free_slot(starts.empty() ? s.reduction.recursion.start_slot : starts[k]);
        for (const lowered_recursion_coefficient& c : low_.recursion->coefficients) {
          if (!c.of_level || c.source != level.parameter) continue;
          const auto target = std::ranges::find(low_.recursion->levels, c.parameter, &lowered_recursion_level::parameter);
          moves = moves && c.lag == 1 && free(target->constant);
          if (c.coordinate < 0) {
            const auto of = terms_of(c.equation);
            moves = moves && of.size() == 1 && of.front()->source &&
                    std::holds_alternative<intercept_content>(of.front()->source->content);
          }
        }
        const std::vector<int>& filtered = s.reduction.recursion.filtered_predictors;
        if (moves) given.add(constant_in({filtered.empty() ? s.reduction.recursion.state_predictor : filtered[k]}));
      }

    // The curve of a value has a free constant, unless one of its coefficients is held or the penalty reaches it. A sum adds it to a predictor.
    int smooth = 0;
    for (std::size_t j = 0; j < s.nodes.size(); ++j) {
      if (s.nodes[j].kind != engine::pointwise_node_kind::smooth_of_value) continue;
      const engine::smooth_of_value_block& block = s.smooths[static_cast<std::size_t>(smooth++)];
      const int value = s.n_predictors + static_cast<int>(j);
      const auto own = std::ranges::find(low_.smooths, block.coefficient_first, &lowered_smooth::first);
      if (std::ranges::any_of(low_.held, [&](const held_coordinate& h) {
            return h.coordinate >= own->first && h.coordinate < own->first + own->columns;
          }))
        continue;
      const block_matrix penalty{own->columns, own->penalty.front()};  // which may reach the constant, as with waves
      if (block.basis == engine::smooth_basis_kind::legendre ? penalty.entries.front() != 0.0 : !rows_sum_to_zero(penalty))
        continue;
      std::set<int> predictors;
      bool added = std::ranges::find(s.param_value, value) == s.param_value.end();
      for (std::size_t r = 0; r < s.nodes.size(); ++r) {
        const engine::pointwise_node& node = s.nodes[r];
        if (node.kind != engine::pointwise_node_kind::formula) {
          for (int i = 0; i < node.n_inputs(); ++i) added = added && node.input[i] != value;
          continue;
        }
        const std::vector<int>& input = s.formulas[static_cast<std::size_t>(node.formula)].input;
        if (std::ranges::find(input, value) == input.end()) continue;
        const int reader = s.n_predictors + static_cast<int>(r);
        const bool sum = std::ranges::find(low_.nonlinear_terms, reader, &lowered_nonlinear_term::value) ==
                         low_.nonlinear_terms.end();
        const auto linear = std::ranges::find_if(input, [&](int v) { return v < s.n_predictors; });
        added = added && sum && linear != input.end();
        if (added) predictors.insert(*linear);
      }
      if (added && !predictors.empty()) given.add(constant_in(predictors));
    }
  }

  // The span of `vectors` with the coordinate j at zero.
  static void hold_coordinate(std::vector<numbers>& vectors, std::size_t j) {
    const auto top = std::ranges::max_element(vectors, {}, [&](const numbers& v) { return std::fabs(v[j]); });
    if (top == vectors.end() || std::fabs((*top)[j]) <= 1e-8) return;
    const numbers pivot = std::move(*top);
    vectors.erase(top);
    for (numbers& v : vectors) {
      const double ratio = v[j] / pivot[j];
      for (std::size_t i = 0; i < v.size(); ++i) v[i] -= ratio * pivot[i];
      v[j] = 0.0;
    }
  }

  // Of the directions that the matrix of a law leaves free, those whose predictors the span has already, or that no row
  // reads; the predictors of the others are added to the span.
  std::vector<numbers> given_already(const std::vector<numbers>& free, const std::vector<int>& replicate, column_span& given) const {
    const std::size_t first = given.basis().size();
    std::vector<numbers> own, already;  // own: what gives the columns of the span from `first` on, up to what it had before
    for (const numbers& v : free) {
      numbers x(low_.coordinates.size(), 0.0), products;
      for (std::size_t k = 0; k < replicate.size(); ++k) x[static_cast<std::size_t>(replicate[k])] = v[k];
      const numbers eta = predictors(x);
      // coefficients that only the start of a recursion reads are in no design, and nothing can be said of them here
      if (low_.recursion && std::ranges::all_of(eta, [](double e) { return e == 0.0; })) continue;
      double left = 0.0;
      const bool added = given.add(eta, &products, &left);
      numbers w = v;
      for (std::size_t k = 0; k < own.size(); ++k)
        for (std::size_t i = 0; i < w.size(); ++i) w[i] -= products[first + k] * own[k][i];
      if (added)
        for (double& e : w) e /= left;
      (added ? own : already).push_back(std::move(w));
    }
    return already;
  }

  // The directions that a known matrix leaves free, as those of a law across the levels in check_free_directions().
  void check_flat_matrix(const flat_matrix& f, column_span& given) {
    const penalized_block& b = out_.blocks[f.block];
    const block_place at = place_of(b);
    for (const std::vector<int>& replicate : b.replicates) {
      std::vector<numbers> free = f.free;
      for (const held_coordinate& h : low_.held)
        if (const auto j = std::ranges::find(replicate, h.coordinate); j != replicate.end())
          hold_coordinate(free, static_cast<std::size_t>(j - replicate.begin()));
      std::vector<numbers> already = given_already(free, replicate, given);
      if (already.empty()) continue;
      if (f.by.empty())
        at.refuse(code::not_identified,
                  "the matrix " + quoted(f.matrix) + " of its law leaves free " + std::to_string(f.free.size()) +
                      (f.free.size() == 1 ? " combination" : " combinations") +
                      " of the coefficients, and the rest of the model gives the same predictor already",
                  "Leave out the constant of the equation, or the columns that give it, or use a matrix without such combinations");
      while (!already.empty()) {
        const numbers& w = already.front();
        double top = 0.0;
        for (const double v : w) top = std::fmax(top, std::fabs(v));
        const auto j = static_cast<std::size_t>(std::ranges::find_if(w, [&](double v) { return std::fabs(v) >= 0.5 * top; }) - w.begin());
        const bool common = std::ranges::all_of(w, [&](double v) { return std::fabs(v - w.front()) <= 1e-6 * top; });
        out_.held.push_back({replicate[j], 0.0});
        decide(at, "The law across the levels of " + quoted(f.by) + " leaves " + (common ? "their common value" : "a combination of them") +
                       " free, and the rest of the model gives it already: the effect of the level " + quoted(f.levels[j]) +
                       (b.part.empty() ? "" : " in " + quoted(b.part)) + " is held at 0.",
               {replicate[j]});
        hold_coordinate(already, j);
      }
    }
  }

  // A law across the levels says nothing about some of their polynomials. Where the rest of the model gives a constant
  // that no law penalizes, the first level is held at zero, which changes no difference between levels; anything else that
  // two parts of the model give is refused.
  // ponytail: dense columns, rows times predictors times the coefficients without a law; blocks if that is ever large
  // The coefficients of a penalized term on differences are free along the same polynomials, and nothing is held for them.
  void check_free_directions() {
    const auto on_differences = [](const penalized_block& b) {
      return b.owner == block_owner_kind::term && b.table.difference_order > 0 && b.replicates.size() == 1;
    };
    const auto has_mean = [](const penalized_block& b) {
      return std::ranges::any_of(b.table.hyperparameters, &block_hyperparameter::location);
    };
    if (flat_.empty() && flat_matrices_.empty() && std::ranges::none_of(out_.blocks, on_differences) &&
        std::ranges::none_of(out_.blocks, has_mean))
      return;
    const std::size_t size = low_.coordinates.size();
    std::vector<char> without_law(size, 1);
    for (const held_coordinate& h : low_.held) without_law[static_cast<std::size_t>(h.coordinate)] = 0;
    for (const penalized_block& b : out_.blocks)
      for (const std::vector<int>& r : b.replicates)
        for (const int c : r) without_law[static_cast<std::size_t>(c)] = 0;

    const auto column = [&](int c) {
      numbers x(size, 0.0);
      x[static_cast<std::size_t>(c)] = 1.0;
      return predictors(x);
    };
    column_span& given = given_;
    for (int c = 0; c < low_.spec.n_global; ++c)
      if (without_law[static_cast<std::size_t>(c)]) given.add(column(c));
    for (const lowered_smooth& s : low_.smooths) {
      const auto own = [&](const held_coordinate& h) {
        return h.coordinate >= s.first && h.coordinate < s.first + s.columns * s.curves;
      };
      if (std::ranges::any_of(low_.held, own)) continue;  // its free part may be held: nothing is taken for granted
      const std::vector<numbers> free = without_penalty(s);
      for (int curve = 0; curve < s.curves; ++curve)
        for (const numbers& v : free) {
          numbers x(size, 0.0);
          std::ranges::copy(v, x.begin() + s.first + curve * s.columns);
          given.add(predictors(x));
        }
    }

    add_constants_outside_design(given, without_law);

    // the predictors when the coefficients are a polynomial of this degree in their place
    const auto polynomial = [&](const std::vector<int>& coordinates, int degree) {
      numbers x(size, 0.0);
      for (std::size_t k = 0; k < coordinates.size(); ++k)
        x[static_cast<std::size_t>(coordinates[k])] =
            std::pow(static_cast<double>(k) / static_cast<double>(coordinates.size()), degree);
      return predictors(x);
    };

    // coefficients that only the start of a recursion reads are in no design, and nothing can be said of them here
    const auto unseen = [&](const numbers& eta) {
      return low_.recursion && std::ranges::all_of(eta, [](double v) { return v == 0.0; });
    };

    for (const penalized_block& b : out_.blocks)
      for (int degree = 0; on_differences(b) && degree < b.table.difference_order; ++degree)
        if (const numbers eta = polynomial(b.replicates.front(), degree); !unseen(eta) && !given.add(eta))
          place_of(b).refuse(code::not_identified,
                             degree == 0 ? "a penalty on differences leaves the common value of the coefficients free, and "
                                           "the rest of the model gives the sum of their columns already"
                                         : "a penalty on differences of this order leaves free a polynomial of degree " +
                                               std::to_string(degree) + " in the place of the coefficients, which the rest "
                                               "of the model gives already",
                             "Leave out a column, or the constant of the equation");

    for (const flat_matrix& f : flat_matrices_) check_flat_matrix(f, given);

    for (const flat_levels& f : flat_) {
      const penalized_block& b = out_.blocks[f.block];
      const block_place at = place_of(b);
      const std::vector<int>& replicate = b.replicates.front();
      for (int degree = 0; degree < f.order; ++degree) {
        const numbers eta = polynomial(replicate, degree);
        if (unseen(eta)) continue;
        if (degree == 0 && given.contains(eta)) {
          out_.held.push_back({replicate.front(), 0.0});
          decide(at, "The law across the levels of " + quoted(f.by) + " leaves their common value free, and the rest of the "
                     "model gives it already: the effect of the level " + quoted(f.levels.front()) +
                     (b.part.empty() ? "" : " in " + quoted(b.part)) + " is held at 0.",
                 {replicate.front()});
          continue;
        }
        if (!given.add(eta))
          at.refuse(code::not_identified,
                    "its random walk leaves free a polynomial of degree " + std::to_string(degree) + " in the order of the "
                    "levels, which the rest of the model gives already",
                    "Remove the term in " + quoted(f.order_column) + ", or use a random walk of a lower order",
                    {.column = f.order_column});
      }
    }
  }

  // A mean of the effects that is estimated, or a coefficient of its equation, adds a column to the predictors: it is
  // refused where the rest of the model gives that column already.
  void check_free_means() {
    std::map<int, std::pair<const penalized_block*, numbers>> of_coordinate;  // the effects when one number of a mean is 1
    for (const penalized_block& b : out_.blocks)
      for (std::size_t k = 0; k < b.sources.size(); ++k) {
        const block_hyperparameter& h = b.table.hyperparameters[k];
        if (!h.location) continue;
        // the exponential of an effect with a law of positive values is no column of the predictor: only its shape tells the
        // mean from a constant
        if (detail_lowering::is_log_of_effect(m_, low_, b.replicates.front()[b.table.laws.size() == 1 ? 0 : static_cast<std::size_t>(h.law)])) continue;
        const auto add = [&](int coordinate, const numbers& weights) {
          if (coordinate < 0) return;
          auto& [first, x] = of_coordinate.try_emplace(coordinate, &b, numbers(low_.coordinates.size(), 0.0)).first->second;
          for (std::size_t g = 0; g < b.replicates.size(); ++g)
            for (std::size_t j = 0; j < b.replicates[g].size(); ++j)
              if (b.table.laws.size() == 1 || static_cast<std::size_t>(h.law) == j)
                x[static_cast<std::size_t>(b.replicates[g][j])] += weights.empty() ? 1.0 : weights[g];
        };
        add(b.sources[k].coordinate, {});
        for (const equation_column& c : b.sources[k].equation) add(c.coordinate, c.weights);
      }
    for (auto& [coordinate, of] : of_coordinate) {
      const numbers eta = predictors(of.second);
      if (std::ranges::all_of(eta, [](double v) { return v == 0.0; }) || given_.add(eta)) continue;
      const bool constant = std::ranges::all_of(eta, [&](double v) { return v == 0.0 || v == eta[0]; });
      const block_hyperparameter& mean = *std::ranges::find_if(of.first->table.hyperparameters, &block_hyperparameter::location);
      const bool of_logarithm = of.first->table.laws[static_cast<std::size_t>(mean.law)].law == "gaussian2";
      place_of(*of.first).refuse(
          code::not_identified,
          quoted(out_.coordinates[static_cast<std::size_t>(coordinate)].name) +
              ", which gives the mean of the effects, is estimated, and the rest of the model gives the same column to the "
              "predictor already: the two cannot be told apart",
          "Hold " + quoted(mean.name) + ", for example at " + (of_logarithm ? "0" : "1") + ", or leave out " +
              (constant ? "the constant" : "the terms of the equation that give this column"));
    }
  }

  // ---- hyperparameters

  // The first row of each level. The levels without rows leave the block: an equation has no value there. validate() has
  // refused those that rows read through another column.
  void find_level_rows(penalized_block& block, block_equations& e) {
    const block_place at = place_of(block);
    const names_list all = std::exchange(block.replicate_labels, {});
    const auto read = [&](const std::string& column) {
      std::vector<std::int32_t> level(static_cast<std::size_t>(data_.rows()));
      data_.read_codes(column, level);
      return level;
    };
    std::vector<std::int64_t> first(all.size(), -1);
    const std::vector<std::int32_t> level = read(e.by);
    for (const std::int64_t row : low_.rows)
      if (const auto g = level[static_cast<std::size_t>(row)]; g >= 0 && first[static_cast<std::size_t>(g)] < 0)
        first[static_cast<std::size_t>(g)] = row;

    names_list empty;
    std::vector<std::vector<int>> replicates = std::exchange(block.replicates, {});
    std::vector<int> held;
    for (std::size_t g = 0; g < all.size(); ++g) {
      if (first[g] >= 0) {
        e.rows.push_back(first[g]);
        block.replicates.push_back(std::move(replicates[g]));
        block.replicate_labels.push_back(all[g]);
        continue;
      }
      empty.push_back(all[g]);
      for (std::size_t j = 0; j < replicates[g].size(); ++j) {
        const std::size_t own = block.table.laws.size() > 1 ? j : 0;
        const block_law_entry& law = block.table.laws[own];
        double centre = law.location.empty() ? 0.0 : law.location[j - own];
        for (std::size_t k = 0; k < block.table.hyperparameters.size(); ++k) {
          const block_hyperparameter& h = block.table.hyperparameters[k];
          if (!h.location || static_cast<std::size_t>(h.law) != own) continue;
          if (e.of[k] || h.setting.state != hyper_state::hold)
            at.refuse(code::unsupported_combination,
                      "the level " + quoted(all[g]) + " of " + quoted(e.by) + " has no rows, and the mean of its effect, which " +
                          (e.of[k] ? "has an equation" : "is estimated") + ", has no value there",
                      "Remove the level from the factor");
          centre = hyperparameter_engine_value(h, h.setting.values.front());
        }
        out_.held.push_back({replicates[g][j], centre});
        held.push_back(replicates[g][j]);
      }
    }
    if (!empty.empty())
      decide(at, "The effects of the levels of " + quoted(e.by) + " without rows are held at the centre of their law, whose "
                 "hyperparameters have no value there: " + detail_names::listed_names(empty, empty.front()) + ".",
             std::move(held));
  }

  hyperparameter_source lower_equation(std::size_t b, std::size_t k, const block_equations& e) {
    const block_place at = place_of(out_.blocks[b]);
    const block_hyperparameter& h = out_.blocks[b].table.hyperparameters[k];
    detail_lowering::hyper_columns read =
        at.placed([&] { return detail_lowering::lower_hyper_equation(m_, data_, *e.of[k], h.name, e.rows); });
    for (const std::string& text : read.decisions) decide(at, text);
    if (h.meaning.starts_with("free coordinate"))
      decide(at, quoted(h.name) + " is a free coordinate of the matrix and not one of its entries: the coefficients of its "
                 "equation have no reading of their own.");
    hyperparameter_source source;
    for (const detail_lowering::hyper_column& c : read.columns) {
      if (!c.value.empty() && std::ranges::any_of(low_.coordinates, [&](const lowered_coordinate& other) {
            return other.equation == c.value;
          }))
        at.refuse(code::unsupported_combination, "the equation of " + quoted(h.name) + " reads the value " + quoted(c.value) +
                                                     ", which an equation of the model reads too: its coefficients would be "
                                                     "on the criterion and in the predictors at once",
                  "Declare another value with the same terms");
      const std::string label = c.value.empty() ? c.label : c.value + ": " + c.label;
      if (c.held) {
        source.equation.push_back({-1, *c.held, c.weights, c.term, label});
        continue;
      }
      const std::string& owner = c.value.empty() ? h.name : c.value;
      int coordinate = static_cast<int>(out_.coordinates.size());
      if (!c.value.empty()) coordinate = of_values_.try_emplace({c.value, c.term, c.label}, coordinate).first->second;
      if (coordinate == static_cast<int>(out_.coordinates.size()))
        out_.coordinates.push_back({owner + ": " + c.label, static_cast<int>(b), static_cast<int>(k), true});
      source.equation.push_back({coordinate, 1.0, c.weights, c.term, label});
    }
    out_.blocks[b].equation_models.push_back(std::move(read.model));
    return source;
  }

  void read_hyperparameters() {
    struct first_reader {
      const block_hyperparameter* parameter;
      hyperparameter_source source;
    };
    std::map<std::string, first_reader> shared;
    for (std::size_t b = 0; b < out_.blocks.size(); ++b) {
      penalized_block& block = out_.blocks[b];
      const block_place at = place_of(block);
      const auto with_equations = equations_.find(b);
      if (with_equations != equations_.end()) find_level_rows(block, with_equations->second);
      for (std::size_t k = 0; k < block.table.hyperparameters.size(); ++k) {
        const block_hyperparameter& h = block.table.hyperparameters[k];
        if (with_equations != equations_.end() && with_equations->second.of[k]) {
          block.sources.push_back(lower_equation(b, k, with_equations->second));
          continue;
        }
        const std::string& name = h.setting.shared_name;
        if (const auto first = shared.find(name); !name.empty() && first != shared.end()) {
          // validate() has refused settings with one name that differ
          at.placed([&] { check_shared_hyperparameters(*first->second.parameter, h); });
          block.sources.push_back(first->second.source);
          continue;
        }
        hyperparameter_source source;
        if (h.setting.state == hyper_state::hold) {
          source.value = h.setting.values.front();
        } else if (h.setting.state == hyper_state::estimate) {
          source.coordinate = static_cast<int>(out_.coordinates.size());
          out_.coordinates.push_back({name.empty() ? h.name : name, static_cast<int>(b), static_cast<int>(k)});
        }
        if (!name.empty()) shared.emplace(name, first_reader{&h, source});
        block.sources.push_back(source);
      }
    }
  }

  const model_content& m_;
  const data_table& data_;
  const lowered_model& low_;
  lowered_penalties out_;
  std::set<std::string> joined_;
  std::vector<flat_levels> flat_;
  std::vector<flat_matrix> flat_matrices_;
  column_span given_;  // the predictors given by what no law penalizes; made only where a check reads it
  std::map<std::size_t, block_equations> equations_;  // by block
  std::map<std::tuple<std::string, std::string, std::string>, int> of_values_;  // value, term and label: its coordinate
};

}  // namespace

lowered_penalties lower_penalties(const model_description& model, const data_table& data, const lowered_model& lowered) {
  return penalty_lowering(model.content(), data, lowered).run();
}

static std::vector<engine::penalty_term> terms_of_blocks(const lowered_penalties& penalties, int first_outer, bool on_scores) {
  std::vector<engine::penalty_term> terms;
  for (const penalized_block& b : penalties.blocks) {
    const block_place at = place_of(b);
    std::vector<int> outer;
    numbers natural;
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const hyperparameter_source& s = b.sources[k];
      if (s.coordinate < 0 && !s.value && s.equation.empty())
        at.refuse(code::missing_statement, "its hyperparameter " + quoted(b.table.hyperparameters[k].name) +
                                               " has candidate values, and none is chosen");
      // that of an equation is given with it below
      outer.push_back(!s.equation.empty() ? 0 : s.coordinate < 0 ? -1 : first_outer + s.coordinate);
      natural.push_back(s.value.value_or(std::numeric_limits<double>::quiet_NaN()));
    }
    auto own = at.placed([&] { return make_block_penalty_terms(b.table, b.replicates, outer, natural, b.matrices, on_scores); });
    if (std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty(); }))
      own = detail_lowering::terms_with_equations(b, std::move(own), first_outer,
                                                  first_outer + static_cast<int>(penalties.coordinates.size()));
    std::ranges::move(own, std::back_inserter(terms));
  }
  return terms;
}

std::vector<engine::penalty_term> make_lowered_penalty_terms(const lowered_penalties& penalties, int first_outer) {
  return terms_of_blocks(penalties, first_outer, false);
}

lowered_point_integral lower_point_integral(const lowered_penalties& penalties) {
  std::vector<block_law_table> tables;
  std::size_t effects = 0;
  for (const penalized_block& b : penalties.blocks) {
    if (const std::string why = why_no_points(b.table); !why.empty()) place_of(b).refuse(code::unsupported_combination, why);
    tables.push_back(b.table);
    effects += b.table.coordinates.size();
  }
  if (effects < 1 || effects > 2)
    throw model_error(code::unsupported_combination, {}, "the points integrate one or two effects for each level, and the model has " +
                                                             std::to_string(effects));
  const penalized_block &first = penalties.blocks.front(), &last = penalties.blocks.back();
  if (first.replicates.size() != last.replicates.size() || first.replicate_labels != last.replicate_labels)
    throw model_error(code::unsupported_combination, {}, "the points integrate the effects of one grouping, and the two terms have other levels");
  const score_form form = score_form_of(tables);
  lowered_penalties scores;
  scores.blocks.push_back(first);
  penalized_block& joined = scores.blocks.front();
  joined.table = form.table;
  joined.sources.clear();
  for (const auto& [block, row] : form.rows)
    joined.sources.push_back(block < 0 ? hyperparameter_source{.value = 0.0}
                                       : penalties.blocks[static_cast<std::size_t>(block)].sources[static_cast<std::size_t>(row)]);
  if (penalties.blocks.size() == 2)
    for (std::size_t g = 0; g < joined.replicates.size(); ++g)
      joined.replicates[g].insert(joined.replicates[g].end(), last.replicates[g].begin(), last.replicates[g].end());
  for (penalty_coordinate c : penalties.coordinates) {
    const auto at = std::ranges::find(form.rows, std::pair(c.block, c.hyperparameter));
    if (at == form.rows.end()) throw std::logic_error("the points do not read the hyperparameter " + c.name);
    c.block = 0;
    c.hyperparameter = static_cast<int>(at - form.rows.begin());
    scores.coordinates.push_back(std::move(c));
  }
  lowered_point_integral out;
  out.terms = terms_of_blocks(scores, 0, true);
  out.hyperparameters = lowered_outer_hyperparameters(scores);
  int next = 0;
  for (const block_law_entry& e : form.table.laws) {
    out.effects.law.push_back(effect_score_of_law(e.law));
    out.effects.theta_begin.push_back(next);
    next += out.effects.law.back()->n_params();
  }
  if (form.table.laws.size() == 2) out.effects.correlation = next;
  return out;
}

void bound_coupling_for_points(lowered_penalties& penalties) {
  for (penalized_block& b : penalties.blocks) {
    if (!has_student_coupling(b.table) || b.sources.back().coordinate < 0) continue;
    block_hyperparameter& nu = b.table.hyperparameters.back();
    nu.lower = least_coupling_nu_with_points;
    nu.default_link = nu.outer_map = lower_bounded_map(least_coupling_nu_with_points);
  }
}

std::vector<engine::penalty_hyperparameter> lowered_outer_hyperparameters(const lowered_penalties& penalties) {
  std::vector<engine::penalty_hyperparameter> all;
  for (const penalty_coordinate& c : penalties.coordinates)
    all.push_back(c.coefficient ? engine::penalty_hyperparameter{}
                                : engine_hyperparameter(penalties.blocks[static_cast<std::size_t>(c.block)]
                                                            .table.hyperparameters[static_cast<std::size_t>(c.hyperparameter)]));
  return all;
}

}  // namespace laplace::model
