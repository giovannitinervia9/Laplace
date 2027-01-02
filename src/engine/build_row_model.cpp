// The host functions that build a row_model from its specification, compiled once for every law: no law enters them. They
// allocate and copy arrays of the engine's own types, and in a CUDA build each such type makes nvcc compile kernels of
// Kokkos, in every source that holds the function.

#include <laplace/engine/row_kernels.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

namespace detail_formula_node {

std::vector<formula::graph_value> model_graph(int R, const std::vector<int>& smooth_nodes, const std::vector<pointwise_node>& nodes,
                                              const std::vector<formula_node_spec>& formulas,
                                              bool smooth_is_direction) {
  std::vector<formula::graph_value> g;
  g.reserve(static_cast<std::size_t>(R) + nodes.size());
  for (int r = 0; r < R; ++r) {
    formula::graph_value v;
    v.kind = formula::graph_value_kind::direction;
    g.push_back(std::move(v));
  }
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const auto& nd = nodes[k];
    formula::graph_value v;
    if (nd.kind == pointwise_node_kind::formula) {
      const auto& f = formulas[static_cast<std::size_t>(nd.formula)];
      v.kind = formula::graph_value_kind::formula;
      v.input = f.input;
      v.text = f.text;
      v.params = f.param_names;
      v.data = f.data_names;
      v.data_column = f.data_column;
    } else if (nd.kind == pointwise_node_kind::smooth_of_value) {
      if (smooth_is_direction) {
        v.kind = formula::graph_value_kind::direction;
      } else {
        v.kind = formula::graph_value_kind::smooth;
        v.input.push_back(nd.input[0]);
      }
    } else {
      v.kind = formula::graph_value_kind::library;
      const int ni = nd.n_inputs();
      v.input.reserve(static_cast<std::size_t>(ni));
      for (int j = 0; j < ni; ++j) v.input.push_back(nd.input[j]);
    }
    g.push_back(std::move(v));
  }
  return g;
}

// The direction of value v: a predictor is its own, the j-th smooth node is R + j; -1 for the other values.
int value_direction(int v, int R, const std::vector<int>& smooth_nodes) {
  if (v >= 0 && v < R) return v;
  for (std::size_t j = 0; j < smooth_nodes.size(); ++j)
    if (v == R + smooth_nodes[j]) return R + static_cast<int>(j);
  return -1;
}

// Substitutes a non-direct formula node into a direct program over the model's directions (predictors and,
// after them, the smooth nodes in their order). Keeps the original spec when the formula is already direct, has no
// substitute closure, depends on no direction, or depends on more than formula_node_input_capacity directions.
formula_node_spec substitute_formula(const std::vector<formula::graph_value>& graph, int R,
                                     const std::vector<int>& smooth_nodes, int root, const formula_node_spec& f) {
  auto direction_of = [&](int v) { return value_direction(v, R, smooth_nodes); };
  const int n = static_cast<int>(f.input.size());
  bool direct = true;
  int dir[formula_node_input_capacity] = {};
  for (int j = 0; j < n && direct; ++j) {
    dir[j] = direction_of(f.input[static_cast<std::size_t>(j)]);
    if (dir[j] < 0) direct = false;
    for (int l = 0; l < j && direct; ++l)
      if (dir[l] == dir[j]) direct = false;
  }
  if (direct || !f.substitute) return f;

  auto sp0 = f.substitute(graph, root, 0, 0, 0);
  const int nd = static_cast<int>(sp0.direction.size());
  if (nd == 0 || nd > formula_node_input_capacity) return f;

  formula_node_spec out;
  out.text = f.text;
  out.substituted = true;
  out.substitute = f.substitute;
  out.input.reserve(static_cast<std::size_t>(nd));
  for (int d : sp0.direction) out.input.push_back(d < R ? d : R + smooth_nodes[static_cast<std::size_t>(d - R)]);
  out.program[0] = std::move(sp0.program);
  out.program_columns[0] = std::move(sp0.data_column);
  out.leaves[0] = std::move(sp0.leaves);
  for (int K = 1; K <= 4; ++K) {
    auto sp = f.substitute(graph, root, 0, K, 0);
    out.program[static_cast<std::size_t>(K)] = std::move(sp.program);
    out.program_columns[static_cast<std::size_t>(K)] = std::move(sp.data_column);
    out.leaves[static_cast<std::size_t>(K)] = std::move(sp.leaves);
  }
  return out;
}

const formula_set* build_formula_set(const std::vector<formula_node_spec>& formulas, int R,
                                     const std::vector<int>& smooth_nodes, formula_storage& st, std::size_t free_bytes) {
  if (formulas.empty()) {
    st = formula_storage{};
    return nullptr;
  }
  const int E = R + static_cast<int>(smooth_nodes.size());
  auto direction_of = [&](int v) { return value_direction(v, R, smooth_nodes); };

  std::vector<formula::formula_instruction> all_ins;
  std::vector<double> all_con;
  std::vector<formula::formula_output> all_out;
  std::vector<formula::library_leaf> all_leaves;
  std::vector<int> all_ints;

  struct prog_offsets {
    std::size_t ins_off = 0, con_off = 0, col_off = 0, leaf_off = 0, pdir_off = 0, out_off = 0, so_off = 0;
    int n_ins = 0, n_con = 0, n_col = 0, n_leaf = 0, n_params = 0, n_out = 0, directions = 0;
    bool compiled = false;
  };
  struct form_offsets {
    int n_inputs = 0;
    bool direct = false;
    int input[formula_node_input_capacity] = {};
    prog_offsets prog[6];
  };
  std::vector<form_offsets> foffs(formulas.size());

  int max_slots = 0;
  for (std::size_t fi = 0; fi < formulas.size(); ++fi) {
    const auto& f = formulas[fi];
    auto& fo = foffs[fi];
    const bool is_unit = st.unit.active && static_cast<int>(fi) == st.unit.formula_index;
    const int n = is_unit ? 0 : static_cast<int>(f.input.size());
    fo.n_inputs = n;

    int dir[formula_node_input_capacity] = {};
    bool direct = true;
    if (!is_unit) {
      for (int j = 0; j < n; ++j) {
        fo.input[j] = f.input[static_cast<std::size_t>(j)];
        dir[j] = direction_of(fo.input[j]);
        if (dir[j] < 0) direct = false;
        for (int l = 0; l < j && direct; ++l)
          if (dir[l] == dir[j]) direct = false;
      }
    }
    fo.direct = direct;

    for (int K = 0; K <= 5; ++K) {
      const auto& pg = f.program[static_cast<std::size_t>(K)];
      auto& po = fo.prog[K];
      const bool compiled = is_unit ? (K >= 3 && pg.max_order == K) : (pg.max_order == K);
      po.compiled = compiled;
      if (pg.n_slots > max_slots) max_slots = pg.n_slots;

      po.ins_off = all_ins.size();
      po.n_ins = static_cast<int>(pg.instructions.size());
      all_ins.insert(all_ins.end(), pg.instructions.begin(), pg.instructions.end());

      po.con_off = all_con.size();
      po.n_con = static_cast<int>(pg.constants.size());
      all_con.insert(all_con.end(), pg.constants.begin(), pg.constants.end());

      const bool use_prog_cols = f.substituted || !f.leaves[K].empty();
      const auto& cols = use_prog_cols ? f.program_columns[K] : f.data_column;
      po.col_off = all_ints.size();
      po.n_col = static_cast<int>(cols.size());
      for (int col : cols) all_ints.push_back(col);

      const auto& lvs = f.leaves[K];
      po.leaf_off = all_leaves.size();
      po.n_leaf = static_cast<int>(lvs.size());
      all_leaves.insert(all_leaves.end(), lvs.begin(), lvs.end());

      if (is_unit) {
        po.directions = compiled ? st.unit.directions[K] : 0;
        const auto& pdir = st.unit.param_dir[K];
        po.pdir_off = all_ints.size();
        po.n_params = compiled ? static_cast<int>(pdir.size()) : 0;
        if (compiled) {
          for (int d : pdir) all_ints.push_back(d);
          po.so_off = all_ints.size();
          all_ints.push_back(-1);
          po.out_off = all_out.size();
          po.n_out = static_cast<int>(pg.outputs.size());
          for (const auto& out : pg.outputs) {
            formula::formula_output mapped = out;
            if (out.order == 0) {
              mapped.position = 0;
            } else {
              int t[5] = {};
              unrank_sorted_tuple(out.position, out.order, po.n_params, t);
              int d[5] = {};
              for (int j = 0; j < out.order; ++j) d[j] = pdir[static_cast<std::size_t>(t[j])];
              std::sort(d, d + out.order);
              mapped.position = detail_runtime::rt_block_offset(po.directions, out.order) +
                                detail_runtime::rt_packed_position(d, out.order, po.directions);
            }
            all_out.push_back(mapped);
          }
        }
      } else {
        po.directions = E;
        po.n_params = n;
        po.so_off = all_ints.size();
        const int so_len = detail_runtime::rt_value_stride(n, K);
        all_ints.resize(po.so_off + static_cast<std::size_t>(so_len), -1);
        for (const auto& out : pg.outputs) {
          const int flat = out.order == 0 ? 0 : detail_runtime::rt_block_offset(n, out.order) + out.position;
          all_ints[po.so_off + static_cast<std::size_t>(flat)] = out.slot;
        }
        if (direct) {
          po.out_off = all_out.size();
          po.n_out = static_cast<int>(pg.outputs.size());
          for (const auto& out : pg.outputs) {
            formula::formula_output mapped = out;
            if (out.order == 0) {
              mapped.position = 0;
            } else {
              int t[5] = {};
              unrank_sorted_tuple(out.position, out.order, n, t);
              int d[5] = {};
              for (int j = 0; j < out.order; ++j) d[j] = dir[t[j]];
              std::sort(d, d + out.order);
              mapped.position =
                  detail_runtime::rt_block_offset(E, out.order) + detail_runtime::rt_packed_position(d, out.order, E);
            }
            all_out.push_back(mapped);
          }
        }
      }
    }
  }

  int threads = 1;
  std::size_t thread_stride = 0;
  std::size_t slot_stride = 1;
  if constexpr (host_exec) {
    const Kokkos::Experimental::UniqueToken<exec, Kokkos::Experimental::UniqueTokenScope::Global> token;
    threads = std::max(1, static_cast<int>(token.size()));
    slot_stride = 1;
    thread_stride = static_cast<std::size_t>((max_slots + 15) / 16) * 16;
  } else {
    threads = std::max(1, static_cast<int>(exec().concurrency()));
    slot_stride = static_cast<std::size_t>(threads);
    thread_stride = 1;
  }

  const std::size_t total_slots = host_exec ? static_cast<std::size_t>(threads) * thread_stride
                                            : static_cast<std::size_t>(threads) * static_cast<std::size_t>(max_slots);
  if constexpr (!host_exec) {
    const std::size_t bytes = total_slots * sizeof(double);
    if (free_bytes > 0 && bytes > (free_bytes / 10) * 9) {
      const double mb = static_cast<double>(bytes) / 1e6;
      char buf[64];
      std::snprintf(buf, sizeof buf, "%.2f MB", mb);
      throw std::invalid_argument(std::string("build_formula_set: the formula slots need ") + buf +
                                  ", above 90 per cent of the device's free memory");
    }
  }

  st.instructions = copy_to_mem("laplace::engine::formula_instructions", all_ins);
  st.constants = copy_to_mem("laplace::engine::formula_constants", all_con);
  st.outputs = copy_to_mem("laplace::engine::formula_outputs", all_out);
  st.leaves = copy_to_mem("laplace::engine::formula_leaves", all_leaves);
  st.ints = copy_to_mem("laplace::engine::formula_ints", all_ints);

  st.formulas = Kokkos::View<formula_data*, mem>("laplace::engine::formula_data", formulas.size());
  auto hf = Kokkos::create_mirror_view(st.formulas);
  for (std::size_t fi = 0; fi < formulas.size(); ++fi) {
    const auto& fo = foffs[fi];
    const bool is_unit = st.unit.active && static_cast<int>(fi) == st.unit.formula_index;
    formula_data fd{};
    fd.n_inputs = fo.n_inputs;
    fd.direct = fo.direct;
    for (int j = 0; j < fo.n_inputs; ++j) fd.input[j] = fo.input[j];
    for (int K = 0; K <= 5; ++K) {
      const auto& po = fo.prog[K];
      auto& pd = fd.program[K];
      pd.instructions = po.n_ins > 0 ? st.instructions.data() + po.ins_off : nullptr;
      pd.constants = po.n_con > 0 ? st.constants.data() + po.con_off : nullptr;
      pd.columns = po.n_col > 0 ? st.ints.data() + po.col_off : nullptr;
      pd.leaves = po.n_leaf > 0 ? st.leaves.data() + po.leaf_off : nullptr;
      pd.param_directions = is_unit && po.n_params > 0 ? st.ints.data() + po.pdir_off : nullptr;
      pd.outputs = po.n_out > 0 ? st.outputs.data() + po.out_off : nullptr;
      pd.slot_of = po.compiled ? st.ints.data() + po.so_off : nullptr;
      pd.n_instructions = po.n_ins;
      pd.n_constants = po.n_con;
      pd.n_columns = po.n_col;
      pd.n_leaves = po.n_leaf;
      pd.n_params = po.n_params;
      pd.n_outputs = po.n_out;
      pd.directions = po.directions;
    }
    hf(fi) = fd;
  }
  Kokkos::deep_copy(st.formulas, hf);

  st.slots = Kokkos::View<double*, mem>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "laplace::engine::formula_slots"), total_slots);
  if constexpr (!host_exec) {
    st.locks = Kokkos::View<int*, mem>("laplace::engine::formula_locks", threads);
  } else {
    st.locks = Kokkos::View<int*, mem>();
  }

  st.R = R, st.smooth_nodes = smooth_nodes, st.smooth_node = smooth_nodes.empty() ? -1 : smooth_nodes[0];
  st.has_order5 = true;
  for (std::size_t fi = 0; fi < formulas.size(); ++fi) {
    if (st.unit.active && static_cast<int>(fi) == st.unit.formula_index) continue;
    st.has_order5 = st.has_order5 && formulas[fi].program[5].max_order == 5;
  }
  if (&formulas != &st.specs) st.specs = formulas;
  st.set = Kokkos::View<formula_set*, mem>("laplace::engine::formula_set", 1);
  auto hset = Kokkos::create_mirror_view(st.set);
  formula_set fs{};
  fs.formula = st.formulas.data();
  fs.slots = st.slots.data();
  fs.locks = host_exec ? nullptr : st.locks.data();
  fs.threads = threads;
  fs.thread_stride = thread_stride;
  fs.slot_stride = slot_stride;
  hset(0) = fs;
  Kokkos::deep_copy(st.set, hset);
  return st.set.data();
}

}  // namespace detail_formula_node

namespace detail_recursion {

// The specification s with one more unit before each series, for the start from the stationary law of a hidden Markov
// chain: a copy of the first unit of the series, placed after the units of the data, whose step gives the law of the
// first state (recursion_view::mark). copied receives the unit that each added one copies. The start becomes
// `stationary`: the state of an added unit is 0 and is not read.
template <class Spec>
Spec with_start_units(const Spec& s, std::vector<int>& copied) {
  const row_recursion& c = s.reduction.recursion;
  if (c.step == 3)
    refuse_recursion("regime2: the start from the stationary law is for regime (recursion_step_kind::regime), which with "
                     "two states and constant transition probabilities is the same chain");
  if (c.step != 4) refuse_recursion("the start from the stationary law is that of a hidden Markov chain (regime)");
  if (!c.coefficient_terms.empty())
    refuse_recursion("the transition probabilities read explanatory variables or random effects through "
                     "coefficient_terms, so the chain has no single stationary law: use the start `stationary` (equal "
                     "probabilities), `free` or `given`");
  if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
  if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
  if (s.response_dimension != 1) refuse_recursion("a hidden Markov chain needs one response per unit");
  const std::size_t n = s.y.size();
  if (c.series.size() != n || c.order.size() != n) refuse_recursion("series and order need one entry per unit");
  std::map<int, int> first;  // series -> its first unit
  for (std::size_t i = 0; i < n; ++i) {
    if (c.series[i] < 0) refuse_recursion("a series index below 0");
    if (!std::isfinite(c.order[i])) refuse_recursion("with the start from the stationary law the order must be finite");
    const auto at = first.emplace(c.series[i], static_cast<int>(i)).first;
    if (c.order[i] < c.order[static_cast<std::size_t>(at->second)]) at->second = static_cast<int>(i);
  }
  for (int slot : c.step_slot)
    if (slot >= s.n_global) {  // a coordinate of a grouping: the same one along the series
      const auto constant = [&](const std::vector<int>& group) {
        for (std::size_t i = 0; i < n && group.size() == n; ++i)
          if (group[i] != group[static_cast<std::size_t>(first.at(c.series[i]))]) return false;
        return true;
      };
      bool same = constant(s.group);
      for (const auto& g : s.crossed) same = same && constant(g.group);
      if (!same)
        refuse_recursion("a transition coordinate belongs to a grouping and the groups change within a series, so the "
                         "chain has no single stationary law: use the start `stationary` (equal probabilities), `free` "
                         "or `given`");
    }
  Spec t = s;
  copied.clear();
  for (const auto& [series, unit] : first) copied.push_back(unit);
  // columns of `width` numbers per unit, n units; one of another size is left as it is for the checks of the model
  const auto extend = [&](auto& v, std::size_t width) {
    if (width == 0 || v.size() != n * width) return;
    v.reserve(v.size() + copied.size() * width);
    for (int i : copied)
      for (std::size_t k = 0; k < width; ++k) v.push_back(v[static_cast<std::size_t>(i) * width + k]);
  };
  extend(t.y, 1), extend(t.weight, 1), extend(t.group, 1);
  for (auto& v : t.offset) extend(v, 1);
  for (auto& g : t.crossed) extend(g.group, 1);
  for (auto& v : t.data_column) extend(v, 1);
  for (auto& d : t.design) {
    extend(d.value, static_cast<std::size_t>(d.width));
    extend(d.coefficient, static_cast<std::size_t>(d.width));
  }
  row_recursion& r = t.reduction.recursion;
  extend(r.series, 1), extend(r.order, 1), extend(r.no_response, 1);
  extend(r.coefficient_covariates, static_cast<std::size_t>(std::max(r.n_coefficient_covariates, 0)));
  for (std::size_t k = 0; k < copied.size(); ++k) r.order[n + k] = -std::numeric_limits<double>::infinity();
  r.start = row_recursion_start::stationary;
  return t;
}

// The checks and the device data of a recursion, called by build_row_model once the units are sorted and blocked.
// gr: the groupings (each with a group per unit); order: the unit at each sorted position; bb, be: the blocks;
// n_added: how many of the last units with_start_units() added.
template <class Spec, class Grouping>
recursion_view build_recursion_view(const Spec& s, const std::vector<Grouping>& gr, const std::vector<int>& order,
                                    const std::vector<int>& bb, const std::vector<int>& be, int n_values, int L,
                                    recursion_series& host, int n_added) {
  recursion_view rv;
  const row_reduction& red = s.reduction;
  if (red.kind == row_reduction_kind::sum) return rv;
  if (red.kind != row_reduction_kind::recursion) refuse_recursion("weighted_sum is not in this version");
  const row_recursion& c = red.recursion;
  const int n = static_cast<int>(order.size());
  const int R = s.n_predictors;
  if (static_cast<int>(c.series.size()) != n || static_cast<int>(c.order.size()) != n)
    refuse_recursion("series and order need one entry per unit");
  if (!c.no_response.empty()) {
    if (static_cast<int>(c.no_response.size()) != n) refuse_recursion("no_response needs one entry per unit, or none");
    bool any = false;
    for (int k = 0; k < n; ++k) {
      if (c.no_response[k] != 0 && c.no_response[k] != 1) refuse_recursion("an entry of no_response must be 0 or 1");
      any = any || (k < n - n_added && c.no_response[k] == 0);
    }
    if (!any) refuse_recursion("no unit has a response (no_response is 1 everywhere)");
  }
  if (c.lag != 1) refuse_recursion("only lag 1 is in this version");
  if (c.state_predictor < 0 || c.state_predictor >= R) refuse_recursion("state_predictor must name a linear predictor");
  if (!std::isfinite(c.score_power)) refuse_recursion("score_power must be finite");
  if (c.start != row_recursion_start::stationary && c.start != row_recursion_start::free &&
      c.start != row_recursion_start::given)
    refuse_recursion("start must be stationary, free or given");
  if (c.step < 0 || c.step > 4)
    refuse_recursion("the step must be gas, gas_pq, gas_joint, regime2 or regime (recursion_step_kind)");
  if (c.step == 3) {
    if (c.score_power != 0.0)
      refuse_recursion("regime2 reads the unscaled score (the filtered probability less its prior): score_power must be 0");
    if (c.level_slot != -1) refuse_recursion("regime2 has no level: leave level_slot at -1");
    // the state is the predicted log-odds itself: nothing else may move the state's predictor
    for (const auto& d : s.design)
      if (d.predictor == c.state_predictor)
        refuse_recursion("regime2: the state's predictor carries the predicted log-odds alone; give it no design");
    if (!s.offset.empty() && !s.offset[static_cast<std::size_t>(c.state_predictor)].empty())
      for (double v : s.offset[static_cast<std::size_t>(c.state_predictor)])
        if (v != 0.0) refuse_recursion("regime2: the state's predictor carries the predicted log-odds alone; give it no offset");
  }
  if (c.step == 4) {
    const int Sn = static_cast<int>(c.filtered_predictors.size());
    if (Sn < 1 || Sn > 3) refuse_recursion("regime: 1 to 3 filtered_predictors (a chain of 2 to 4 states)");
    if (c.score_power != 0.0)
      refuse_recursion("regime reads the unscaled scores (the filtered law less its prior): score_power must be 0");
    if (c.state_predictor != c.filtered_predictors[0])
      refuse_recursion("regime requires state_predictor to equal filtered_predictors[0]");
    std::vector<bool> seen(static_cast<std::size_t>(R), false);
    for (int p : c.filtered_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a filtered_predictor must name a linear predictor");
      if (seen[static_cast<std::size_t>(p)]) refuse_recursion("filtered_predictors must not repeat a predictor");
      seen[static_cast<std::size_t>(p)] = true;
      for (const auto& d : s.design)
        if (d.predictor == p)
          refuse_recursion("regime: a state predictor carries its predicted log-ratio alone; give it no design");
      if (!s.offset.empty() && !s.offset[static_cast<std::size_t>(p)].empty())
        for (double v : s.offset[static_cast<std::size_t>(p)])
          if (v != 0.0)
            refuse_recursion("regime: a state predictor carries its predicted log-ratio alone; give it no offset");
    }
    if (!c.driver_predictors.empty() || !c.terms.empty() || !c.level_slots.empty() || c.n_exog != 0 ||
        !c.exog.empty() || !c.exog_terms.empty())
      refuse_recursion("regime has no drivers, terms, levels or exogenous terms");
    if (!c.step_value.empty())
      refuse_recursion("regime reads its transition coordinates from step_slot (and their explanatory variables from "
                       "coefficient_terms): leave step_value empty");
    if (static_cast<int>(c.step_slot.size()) != (Sn + 1) * Sn)
      refuse_recursion("regime: step_slot needs K (K - 1) local slots, the transition coordinates");
    for (int sl : c.step_slot)
      if (sl < 0 || sl >= L) refuse_recursion("a step slot must name a local slot");
    if (c.score_lags != 1 || c.state_lags != 1) refuse_recursion("score_lags and state_lags are read only by gas_pq");
    if (c.level_slot != -1 || c.start_slot != -1)
      refuse_recursion("regime has no level, and its free start reads start_slots: leave level_slot and start_slot at -1");
    if (c.start == row_recursion_start::free) {
      if (static_cast<int>(c.start_slots.size()) != Sn)
        refuse_recursion("with the free start, start_slots must have one entry per state component");
      for (int sl : c.start_slots)
        if (sl < 0 || sl >= L) refuse_recursion("a start_slots entry must name a local slot");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
      if (c.start == row_recursion_start::stationary && !c.start_given.empty())
        refuse_recursion("start_given is read only by the given start");
    }
  }
  const auto has_start_term = [&](int k) {
    for (const auto& st : c.start_terms)
      if (st.level == k) return true;
    return false;
  };
  if (c.start_terms.empty()) {
    if (c.n_start_covariates != 0 || !c.start_covariates.empty())
      refuse_recursion("start_covariates are read by start_terms, and there are none");
  } else {
    if (c.step > 2) refuse_recursion("start_terms are read by gas, gas_pq and gas_joint");
    if (c.start != row_recursion_start::free) refuse_recursion("start_terms are read only by the free start");
    const int n_start_levels = c.step == 2 ? static_cast<int>(c.filtered_predictors.size()) : 1;
    for (const auto& st : c.start_terms) {
      if (st.level < 0 || st.level >= n_start_levels) refuse_recursion("a start term must name a level");
      if (st.covariate < 0 || st.covariate >= c.n_start_covariates)
        refuse_recursion("a start term covariate must be in [0, n_start_covariates)");
      if (st.slot < 0 || st.slot >= L) refuse_recursion("a start term slot must name a local slot");
    }
    for (double v : c.start_covariates)
      if (!std::isfinite(v)) refuse_recursion("start_covariates values must be finite");
  }
  if (c.step != 2 && c.step != 4) {
    if (c.start == row_recursion_start::stationary) {
      if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
      if (c.level_slot != -1)
        refuse_recursion("with the stationary start the level is an intercept on the state's predictor "
                         "(omega = level x (1 - xi)): put the intercept in its design and leave level_slot at -1");
    } else if (c.start == row_recursion_start::free) {
      if ((c.start_slot < 0 && !(c.start_slot == -1 && has_start_term(0))) || c.start_slot >= L)
        refuse_recursion("start_slot must name a local slot");
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (c.start_slot != -1) refuse_recursion("start_slot is read only by the free start");
    }
    if (c.level_slot < -1 || c.level_slot >= L) refuse_recursion("level_slot must be -1 or name a local slot");
  }
  // gas_pq, gas_joint: whether coefficient e is read from a value; from_value checks the entries, of n_coef coefficients
  const auto from_value = [&](std::size_t e) { return !c.step_value.empty() && c.step_value[e] >= 0; };
  const auto check_step_values = [&](std::size_t n_coef) {
    if (!c.step_value.empty() && c.step_value.size() != n_coef)
      refuse_recursion("step_value must be empty or have one entry per coefficient of the step");
    for (int v : c.step_value)
      if (v < -1 || v >= n_values)
        refuse_recursion("a step value must name a value of the model, or be -1 for a coefficient read from its slot");
  };
  if (!c.step_start_value.empty()) {
    if (c.step == 3 || c.step == 4) refuse_recursion("step_start_value is not read by regime2 and regime");
    if (c.step_start_value.size() != c.step_value.size())
      refuse_recursion("step_start_value must be empty or have one entry per entry of step_value");
    for (std::size_t e = 0; e < c.step_start_value.size(); ++e) {
      const row_step_start_value& w = c.step_start_value[e];
      if (w.value < -1 || w.value >= n_values) refuse_recursion("a step start value must name a value of the model, or be -1");
      if (!from_value(e) && (w.value >= 0 || w.on_coordinates))
        refuse_recursion("a step start value is declared for a coefficient read from its slot");
      if (w.coordinate.size() != w.weight.size() || (!w.on_coordinates && !w.coordinate.empty()))
        refuse_recursion("a step start value needs one weight per coordinate, and on_coordinates to read them");
      for (int j : w.coordinate)
        if (j < 0 || j >= s.n_global) refuse_recursion("a step start value must name coordinates outside the groupings");
      for (double v : w.weight)
        if (!std::isfinite(v)) refuse_recursion("the weights of a step start value must be finite");
    }
  }
  const auto check_step_slot = [&](std::size_t e, int slot, const char* message) {
    if (from_value(e)) {
      if (slot != -1) refuse_recursion("a coefficient read from a value has slot -1");
    } else if (slot < 0 || slot >= L) {
      refuse_recursion(message);
    }
  };
  if (c.step == 0 || c.step == 3) {
    if (c.step_value.size() != 2)
      refuse_recursion(c.step == 0 ? "gas reads two step values (kappa, xi)"
                                   : "regime2 reads two step values (gamma_0, gamma_1)");
    for (int v : c.step_value)
      if (v < 0 || v >= n_values) refuse_recursion("a step value must name a value of the model");
    if (!c.step_slot.empty()) refuse_recursion("step_slot is read only by gas_pq");
    if (c.score_lags != 1 || c.state_lags != 1) refuse_recursion("score_lags and state_lags are read only by gas_pq");
  } else if (c.step == 1) {
    if (c.score_lags < 1 || c.score_lags > 4 || c.state_lags < 1 || c.state_lags > 4)
      refuse_recursion("score_lags and state_lags must be 1 to 4");
    if (static_cast<int>(c.step_slot.size()) != c.score_lags + c.state_lags)
      refuse_recursion("step_slot needs score_lags + state_lags local slots");
    check_step_values(c.step_slot.size());
    for (std::size_t e = 0; e < c.step_slot.size(); ++e)
      check_step_slot(e, c.step_slot[e], "a step slot must name a local slot");
  } else if (c.step == 2) {
    const int K_lev = static_cast<int>(c.filtered_predictors.size());
    const int J_drv = static_cast<int>(c.driver_predictors.size());
    if (K_lev < 1 || K_lev > 4) refuse_recursion("gas_joint requires 1 to 4 filtered_predictors");
    const int n_u = K_lev + J_drv;
    if (n_u > R) refuse_recursion("filtered_predictors and driver_predictors exceed the number of linear predictors");
    std::vector<bool> pred_seen(static_cast<std::size_t>(R), false);
    for (int p : c.filtered_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a filtered_predictor must name a linear predictor");
      if (pred_seen[static_cast<std::size_t>(p)])
        refuse_recursion("filtered_predictors and driver_predictors must not repeat a predictor");
      pred_seen[static_cast<std::size_t>(p)] = true;
    }
    for (int p : c.driver_predictors) {
      if (p < 0 || p >= R) refuse_recursion("a driver_predictor must name a linear predictor");
      if (pred_seen[static_cast<std::size_t>(p)])
        refuse_recursion("filtered_predictors and driver_predictors must not repeat a predictor");
      pred_seen[static_cast<std::size_t>(p)] = true;
    }
    if (c.state_predictor != c.filtered_predictors[0])
      refuse_recursion("gas_joint requires state_predictor to equal filtered_predictors[0]");
    if (!c.step_slot.empty()) refuse_recursion("gas_joint reads its coordinates from terms: leave step_slot empty");
    if (c.score_lags != 1 || c.state_lags != 1)
      refuse_recursion("score_lags and state_lags are not read by gas_joint: leave them at 1");
    if (c.level_slot != -1 || c.start_slot != -1)
      refuse_recursion("level_slot and start_slot are not read by gas_joint: use level_slots and start_slots");
    if (c.terms.empty() || c.terms.size() > 16) refuse_recursion("gas_joint requires 1 to 16 terms");
    check_step_values(c.terms.size());
    int Sk[4] = {0, 0, 0, 0};
    for (std::size_t e = 0; e < c.terms.size(); ++e) {
      const auto& tm = c.terms[e];
      if (tm.target < 0 || tm.target >= K_lev) refuse_recursion("a term target must name a level in [0, K)");
      if (tm.source_kind != row_recursion_source::level && tm.source_kind != row_recursion_source::score)
        refuse_recursion("a term source_kind must be level or score");
      if (tm.source_kind == row_recursion_source::level) {
        if (tm.source_index < 0 || tm.source_index >= K_lev)
          refuse_recursion("a level-source term's source_index must be in [0, K)");
      } else {
        if (tm.source_index < 0 || tm.source_index >= n_u)
          refuse_recursion("a score-source term's source_index must be in [0, K + J)");
      }
      if (tm.lag < 1 || tm.lag > 8) refuse_recursion("a term lag must be 1 to 8");
      check_step_slot(e, tm.slot, "a term slot must name a local slot");
      for (std::size_t e2 = 0; e2 < e; ++e2) {
        const auto& prev = c.terms[e2];
        if (prev.target == tm.target && prev.source_kind == tm.source_kind && prev.source_index == tm.source_index &&
            prev.lag == tm.lag)
          refuse_recursion("two terms share the same (target, source_kind, source_index, lag)");
      }
      if (tm.lag > Sk[tm.target]) Sk[tm.target] = tm.lag;
    }
    int S_tot = 0;
    for (int k = 0; k < K_lev; ++k) {
      if (Sk[k] == 0) refuse_recursion("every level must be targeted by at least one term");
      S_tot += Sk[k];
    }
    if (S_tot > 8) refuse_recursion("gas_joint total state dimension exceeds 8");
    if (!c.level_slots.empty() && static_cast<int>(c.level_slots.size()) != K_lev)
      refuse_recursion("level_slots must be empty or have one entry per level");
    for (int sl : c.level_slots) {
      if (sl < -1 || sl >= L) refuse_recursion("a level_slots entry must be -1 or name a local slot");
      if (c.start == row_recursion_start::stationary && sl != -1)
        refuse_recursion(
            "with the stationary start a constant level is an intercept on the level's predictor: put it in the design");
    }
    if (c.start == row_recursion_start::free) {
      if (static_cast<int>(c.start_slots.size()) != K_lev)
        refuse_recursion("with the free start, start_slots must have one entry per level");
      for (int k = 0; k < K_lev; ++k) {
        const int sl = c.start_slots[static_cast<std::size_t>(k)];
        if ((sl < 0 && !(sl == -1 && has_start_term(k))) || sl >= L)
          refuse_recursion("a start_slots entry must name a local slot");
      }
      if (!c.start_given.empty()) refuse_recursion("start_given is read only by the given start");
    } else {
      if (!c.start_slots.empty()) refuse_recursion("start_slots is read only by the free start");
      if (c.start == row_recursion_start::stationary && !c.start_given.empty())
        refuse_recursion("start_given is read only by the given start");
    }
    if (c.n_exog < 0) refuse_recursion("n_exog must be non-negative");
    if (c.exog.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(c.n_exog))
      refuse_recursion("exog must have n_units * n_exog entries");
    for (double v : c.exog)
      if (!std::isfinite(v)) refuse_recursion("exog values must be finite");
    if (c.exog_terms.size() > 16) refuse_recursion("gas_joint allows at most 16 exog_terms");
    for (const auto& et : c.exog_terms) {
      if (et.level < 0 || et.level >= K_lev) refuse_recursion("an exog term level must be in [0, K)");
      if (et.covariate < 0 || et.covariate >= c.n_exog)
        refuse_recursion("an exog term covariate must be in [0, n_exog)");
      if (et.slot < 0 || et.slot >= L) refuse_recursion("an exog term slot must name a local slot");
    }
  }
  if (c.n_coefficient_covariates < 0) refuse_recursion("n_coefficient_covariates must be non-negative");
  if (c.coefficient_covariates.size() !=
      static_cast<std::size_t>(n) * static_cast<std::size_t>(c.n_coefficient_covariates))
    refuse_recursion("coefficient_covariates must have n_units * n_coefficient_covariates entries");
  for (double v : c.coefficient_covariates)
    if (!std::isfinite(v)) refuse_recursion("coefficient_covariates values must be finite");
  if (!c.coefficient_terms.empty()) {
    if (c.step == 0 || c.step == 3)
      refuse_recursion("coefficient_terms are read by gas_pq, gas_joint and regime: gas and regime2 read their "
                       "coefficients from step_value, where a linear predictor carries the explanatory variables");
    const int n_coef = static_cast<int>(c.step == 2 ? c.terms.size() : c.step_slot.size());
    for (const auto& ct : c.coefficient_terms) {
      if (ct.coefficient < 0 || ct.coefficient >= n_coef)
        refuse_recursion("a coefficient term must name a coefficient of the step");
      if (c.step != 4 && from_value(static_cast<std::size_t>(ct.coefficient)))
        refuse_recursion("coefficient_terms on a coefficient read from a value: put the explanatory variables in the "
                         "value's linear predictor");
      if (ct.covariate < -1 || ct.covariate >= c.n_coefficient_covariates)
        refuse_recursion("a coefficient term covariate must be -1 or in [0, n_coefficient_covariates)");
      if (ct.slot < 0 || ct.slot >= L) refuse_recursion("a coefficient term slot must name a local slot");
    }
  }
  if (c.expected != row_leaf_matrix::expected_given_past)
    refuse_recursion("the expected information is expected_given_past; gauss_newton and complete_data are not in this "
                     "version");
  if (!s.weight.empty()) refuse_recursion("unit weights are not in this version");
  if (s.response_value >= 0) refuse_recursion("a response through a node is not in this version");
  for (const auto& nd : s.nodes)
    if (static_cast<int>(nd.kind) == 2) refuse_recursion("a smooth_of_value node is not in this version");  // pointwise_node_kind::smooth_of_value
  if (R > 8) refuse_recursion("at most 8 linear predictors in this version");
  if (R > 4 && c.step == 0)
    refuse_recursion("gas: at most 4 linear predictors; gas_pq with one lag of the score and one of the state takes up to "
                     "8 for a distrib whose recursion_max_predictors says so");
  if (R > 4 && c.step == 3)
    refuse_recursion("regime2: at most 4 linear predictors; regime with two states takes up to 8 for a distrib whose "
                     "recursion_max_predictors says so");
  int S = 0;
  for (int k : c.series) {
    if (k < 0) refuse_recursion("a series index below 0");
    S = std::max(S, k + 1);
  }
  if (c.start_covariates.size() != static_cast<std::size_t>(S) * static_cast<std::size_t>(c.n_start_covariates))
    refuse_recursion("start_covariates must have n_series * n_start_covariates entries");
  if (c.start == row_recursion_start::given) {
    const int K_lev = c.step == 2 || c.step == 4 ? static_cast<int>(c.filtered_predictors.size()) : 1;
    if (static_cast<int>(c.start_given.size()) != S * K_lev)
      refuse_recursion(c.step == 2 || c.step == 4 ? "start_given needs n_series * n_levels entries"
                                   : "start_given needs one entry per series");
    for (double v : c.start_given)
      if (!std::isfinite(v)) refuse_recursion("start_given must be finite");
  }
  std::vector<int> pos(n);
  for (int p = 0; p < n; ++p) pos[order[p]] = p;
  std::vector<std::vector<int>> members(S);
  for (int i = 0; i < n; ++i) members[c.series[i]].push_back(i);
  std::vector<int> sb(S + 1, 0), units;
  units.reserve(n);
  bool crossed = c.force_union;
  for (int k = 0; k < S; ++k) {
    auto& u = members[k];
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return c.order[a] < c.order[b]; });
    for (std::size_t t = 0; t < u.size(); ++t) {
      if (t > 0 && !(c.order[u[t - 1]] < c.order[u[t]])) refuse_recursion("two units of a series share an order");
      for (const auto& g : gr) crossed = crossed || g.group[u[t]] != g.group[u[0]];
      units.push_back(pos[u[t]]);
    }
    sb[k + 1] = static_cast<int>(units.size());
  }
  std::vector<int> blk(n);
  for (std::size_t b = 0; b < bb.size(); ++b)
    for (int p = bb[b]; p < be[b]; ++p) blk[p] = static_cast<int>(b);
  auto to_dev = [](const std::vector<int>& a, const char* name) {
    Kokkos::View<int*, Kokkos::HostSpace> h(name, a.size());
    for (std::size_t k = 0; k < a.size(); ++k) h(k) = a[k];
    return Kokkos::create_mirror_view_and_copy(mem(), h);
  };
  rv.n_series = S;
  rv.step = c.step;
  rv.state_predictor = c.state_predictor;
  rv.score_power = c.score_power;
  if (c.step == 1 || c.step == 2)
    for (std::size_t e = 0; e < c.step_value.size(); ++e) {
      rv.term_value[e] = c.step_value[e];
      rv.has_term_values = rv.has_term_values || c.step_value[e] >= 0;
    }
  if (c.step == 0 || c.step == 3) {
    rv.step_value[0] = c.step_value[0], rv.step_value[1] = c.step_value[1];
  } else if (c.step == 1) {
    rv.score_lags = c.score_lags;
    rv.state_lags = c.state_lags;
    rv.n_states = std::max(c.score_lags, c.state_lags);
    rv.n_step_slots = c.score_lags + c.state_lags;
    for (int k = 0; k < rv.n_step_slots; ++k) rv.step_slot[k] = c.step_slot[k];
    rv.n_levels = 1;
    rv.n_scores = 1;
    rv.score_predictor[0] = c.state_predictor;
    rv.n_terms = c.score_lags + c.state_lags;
    for (int i = 0; i < c.score_lags; ++i) {
      rv.term_target[i] = 0;
      rv.term_source_kind[i] = 1;
      rv.term_source[i] = 0;
      rv.term_lag[i] = i + 1;
      rv.term_slot[i] = c.step_slot[i];
    }
    for (int j = 0; j < c.state_lags; ++j) {
      const int e = c.score_lags + j;
      rv.term_target[e] = 0;
      rv.term_source_kind[e] = 0;
      rv.term_source[e] = 0;
      rv.term_lag[e] = j + 1;
      rv.term_slot[e] = c.step_slot[e];
    }
    rv.level_offset[0] = 0;
    rv.level_states[0] = rv.n_states;
    rv.level_slot_of[0] = c.level_slot;
    rv.start_slot_of[0] = c.start_slot;
  } else if (c.step == 4) {
    // the chain as S levels of one component each, scored at their own predictors, the K S transition coordinates
    // as the terms' slots (their targets and sources are not read: regime_step_type replaces gas_joint's step)
    const int Sn = static_cast<int>(c.filtered_predictors.size());
    rv.n_levels = Sn;
    rv.n_scores = Sn;
    rv.n_states = Sn;
    for (int k = 0; k < Sn; ++k) {
      rv.score_predictor[k] = c.filtered_predictors[k];
      rv.level_offset[k] = k;
      rv.level_states[k] = 1;
      rv.level_slot_of[k] = -1;
      rv.start_slot_of[k] = c.start == row_recursion_start::free ? c.start_slots[k] : -1;
    }
    rv.n_terms = (Sn + 1) * Sn;
    rv.n_step_slots = rv.n_terms;
    for (int e = 0; e < rv.n_terms; ++e) rv.term_slot[e] = c.step_slot[e];
  } else {
    const int K_lev = static_cast<int>(c.filtered_predictors.size());
    const int J_drv = static_cast<int>(c.driver_predictors.size());
    rv.n_levels = K_lev;
    rv.n_scores = K_lev + J_drv;
    for (int k = 0; k < K_lev; ++k) rv.score_predictor[k] = c.filtered_predictors[k];
    for (int j = 0; j < J_drv; ++j) rv.score_predictor[K_lev + j] = c.driver_predictors[j];
    rv.n_terms = static_cast<int>(c.terms.size());
    rv.n_step_slots = rv.n_terms;
    int Sk[4] = {0, 0, 0, 0};
    for (int e = 0; e < rv.n_terms; ++e) {
      const auto& tm = c.terms[e];
      rv.term_target[e] = tm.target;
      rv.term_source_kind[e] = static_cast<int>(tm.source_kind);
      rv.term_source[e] = tm.source_index;
      rv.term_lag[e] = tm.lag;
      rv.term_slot[e] = tm.slot;
      if (tm.lag > Sk[tm.target]) Sk[tm.target] = tm.lag;
    }
    int off = 0;
    for (int k = 0; k < K_lev; ++k) {
      rv.level_offset[k] = off;
      rv.level_states[k] = Sk[k];
      off += Sk[k];
    }
    rv.n_states = off;
    for (int k = 0; k < K_lev; ++k) {
      rv.level_slot_of[k] = c.level_slots.empty() ? -1 : c.level_slots[k];
      rv.start_slot_of[k] = c.start == row_recursion_start::free ? c.start_slots[k] : -1;
    }
    rv.n_exog = c.n_exog;
    rv.n_exog_terms = static_cast<int>(c.exog_terms.size());
    for (int t = 0; t < rv.n_exog_terms; ++t) {
      rv.exog_level[t] = c.exog_terms[t].level;
      rv.exog_covariate[t] = c.exog_terms[t].covariate;
      rv.exog_slot[t] = c.exog_terms[t].slot;
    }
    if (c.n_exog > 0) {
      Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hx(
          "laplace::engine::recursion_exog", n, c.n_exog);
      for (int i = 0; i < n; ++i)
        for (int col = 0; col < c.n_exog; ++col)
          hx(pos[i], col) = c.exog[static_cast<std::size_t>(i) * static_cast<std::size_t>(c.n_exog) + col];
      rv.exog = Kokkos::create_mirror_view_and_copy(mem(), hx);
    }
  }
  rv.n_coefficient_terms = static_cast<int>(c.coefficient_terms.size());
  if (rv.n_coefficient_terms > 0) {
    std::vector<int> cb(static_cast<std::size_t>(rv.n_terms) + 1, 0);
    Kokkos::View<int* [2], Kokkos::LayoutRight, Kokkos::HostSpace> ht("laplace::engine::recursion_coefficient_term",
                                                                      c.coefficient_terms.size());
    int q = 0;
    for (int e = 0; e < rv.n_terms; ++e) {
      for (const auto& ct : c.coefficient_terms)
        if (ct.coefficient == e) ht(q, 0) = ct.covariate, ht(q, 1) = ct.slot, ++q;
      cb[static_cast<std::size_t>(e) + 1] = q;
    }
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hc("laplace::engine::recursion_coefficient_covariate",
                                                                      n, c.n_coefficient_covariates);
    for (int i = 0; i < n; ++i)
      for (int col = 0; col < c.n_coefficient_covariates; ++col)
        hc(pos[i], col) = c.coefficient_covariates[static_cast<std::size_t>(i) *
                                                       static_cast<std::size_t>(c.n_coefficient_covariates) + col];
    rv.coefficient_begin = to_dev(cb, "laplace::engine::recursion_coefficient_begin");
    rv.coefficient_term = Kokkos::create_mirror_view_and_copy(mem(), ht);
    rv.coefficient_covariate = Kokkos::create_mirror_view_and_copy(mem(), hc);
  }
  rv.start = static_cast<int>(c.start);
  rv.start_slot = c.start_slot;
  rv.n_start_terms = static_cast<int>(c.start_terms.size());
  if (rv.n_start_terms > 0) {
    Kokkos::View<int* [3], Kokkos::LayoutRight, Kokkos::HostSpace> ht("laplace::engine::recursion_start_term",
                                                                      c.start_terms.size());
    for (int t = 0; t < rv.n_start_terms; ++t)
      ht(t, 0) = c.start_terms[t].level, ht(t, 1) = c.start_terms[t].covariate, ht(t, 2) = c.start_terms[t].slot;
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> hc("laplace::engine::recursion_start_covariate", S,
                                                                      c.n_start_covariates);
    for (int k = 0; k < S; ++k)
      for (int col = 0; col < c.n_start_covariates; ++col)
        hc(k, col) = c.start_covariates[static_cast<std::size_t>(k) * static_cast<std::size_t>(c.n_start_covariates) + col];
    rv.start_term = Kokkos::create_mirror_view_and_copy(mem(), ht);
    rv.start_covariate = Kokkos::create_mirror_view_and_copy(mem(), hc);
  }
  rv.level_slot = c.level_slot;
  if (c.start == row_recursion_start::given) {
    Kokkos::View<double*, Kokkos::HostSpace> h("laplace::engine::recursion_start_given", c.start_given.size());
    for (std::size_t k = 0; k < c.start_given.size(); ++k) h(k) = c.start_given[k];
    rv.start_given = Kokkos::create_mirror_view_and_copy(mem(), h);
  }
  rv.series_begin = to_dev(sb, "laplace::engine::series_begin");
  rv.units = to_dev(units, "laplace::engine::series_units");
  rv.block_of = to_dev(blk, "laplace::engine::block_of");
  if (n_added > 0 || !c.no_response.empty()) {
    std::vector<int> mark(static_cast<std::size_t>(n), 0);
    for (int k = 0; k < n; ++k)
      mark[static_cast<std::size_t>(pos[k])] = k >= n - n_added ? 1 : c.no_response.empty() || c.no_response[k] == 0 ? 0 : 2;
    rv.has_marks = true;
    rv.mark = to_dev(mark, "laplace::engine::unit_marks");
  }
  rv.stride = recursion_store_columns(R, rv.n_states, rv.n_step_slots, L, rv.n_levels).total;
  rv.store = Kokkos::View<double**, Kokkos::LayoutRight, mem>("laplace::engine::recursion_store", n, rv.stride);
  rv.crossed = crossed;
  host.begin = sb, host.units = units, host.block = blk;
  return rv;
}

// The slot set S_s of every series: the sorted global indices of the slots of its units' blocks. gi: blocks x L,
// the global index of each local slot of each block, -1 for a slot left unused.
std::vector<std::vector<int>> series_slot_sets(const recursion_series& h, const std::vector<int>& gi, int L) {
  const int S = static_cast<int>(h.begin.size()) - 1;
  std::vector<std::vector<int>> sets(S);
  for (int k = 0; k < S; ++k) {
    auto& a = sets[k];
    int last = -1;
    for (int j = h.begin[k]; j < h.begin[k + 1]; ++j) {
      const int b = h.block[h.units[j]];
      if (b == last) continue;
      last = b;
      for (int t = 0; t < L; ++t)
        if (gi[static_cast<std::size_t>(b) * L + t] >= 0) a.push_back(gi[static_cast<std::size_t>(b) * L + t]);
    }
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
  }
  return sets;
}

// The crossed route's device data from the slot sets and the numbered pairs (where: (column, row) -> position,
// column <= row; it holds every pair of every S_s).
void attach_series_slots(recursion_view& rv, const recursion_series& h, const std::vector<std::vector<int>>& sets,
                         const std::vector<int>& gi, int L, const std::map<std::pair<int, int>, int>& where) {
  const int S = static_cast<int>(sets.size());
  const int n = static_cast<int>(h.block.size());
  Kokkos::View<int*, Kokkos::HostSpace> sb("laplace::engine::series_slot_begin", S + 1);
  Kokkos::View<std::size_t*, Kokkos::HostSpace> pb("laplace::engine::series_pair_begin", S + 1);
  sb(0) = 0, pb(0) = 0;
  int ms = 0;
  for (int k = 0; k < S; ++k) {
    const int m = static_cast<int>(sets[k].size());
    ms = std::max(ms, m);
    sb(k + 1) = sb(k) + m;
    pb(k + 1) = pb(k) + static_cast<std::size_t>(m) * (m + 1) / 2;
  }
  Kokkos::View<int*, Kokkos::HostSpace> sl("laplace::engine::series_slots", std::max(sb(S), 1));
  Kokkos::View<int*, Kokkos::HostSpace> pp("laplace::engine::series_pair_position", std::max<std::size_t>(pb(S), 1));
  Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace> us("laplace::engine::unit_series_slot", std::max(n, 1),
                                                                 std::max(L, 1));
  for (int k = 0; k < S; ++k) {
    const auto& a = sets[k];
    const int m = static_cast<int>(a.size());
    for (int r = 0; r < m; ++r) {
      sl(sb(k) + r) = a[r];
      for (int c = 0; c <= r; ++c) pp(pb(k) + static_cast<std::size_t>(r) * (r + 1) / 2 + c) = where.at(std::make_pair(a[c], a[r]));
    }
    for (int j = h.begin[k]; j < h.begin[k + 1]; ++j) {
      const int i = h.units[j];
      const int b = h.block[i];
      for (int t = 0; t < L; ++t) {
        const int g = gi[static_cast<std::size_t>(b) * L + t];
        us(i, t) = g < 0 ? -1 : static_cast<int>(std::lower_bound(a.begin(), a.end(), g) - a.begin());
      }
    }
  }
  rv.max_slots = ms;
  rv.slot_begin = Kokkos::create_mirror_view_and_copy(mem(), sb);
  rv.slots = Kokkos::create_mirror_view_and_copy(mem(), sl);
  rv.pair_begin = Kokkos::create_mirror_view_and_copy(mem(), pb);
  rv.pair_position = Kokkos::create_mirror_view_and_copy(mem(), pp);
  rv.unit_slot = Kokkos::create_mirror_view_and_copy(mem(), us);
}

}  // namespace detail_recursion

namespace detail_latent {

[[noreturn]] void refuse_latent(const std::string& why) {
  throw std::invalid_argument("build_row_model: a latent class per group (row_reduction_kind::log_sum_exp): " + why);
}

// The checks that do not need the built view, and the blocks of each group. P: the distrib's parameters; R: the
// linear predictors; order: the unit at each sorted position; bb: the first sorted position of each block.
template <class Spec>
latent_view build_latent_view(const Spec& s, const std::vector<int>& order, const std::vector<int>& bb, int P, int R) {
  const int K = s.latent_classes;
  if (K < 2 || K > 6) refuse_latent("latent_classes must be 2 to 6");
  const int A0 = P - (K - 1);  // the first weight coordinate (mix_alr) among the distrib's parameters
  if (A0 < K || A0 % K != 0)
    refuse_latent("the distrib's parameters are not K components and K - 1 weights (a finite_mixture_distrib of "
                  "latent_classes components)");
  if (s.group.empty() || !s.crossed.empty())
    refuse_latent("the class is drawn once per group of the first grouping: give row_model_spec::group and no "
                  "crossed grouping");
  if (s.response_value >= 0) refuse_latent("a response through a node is not in this version");
  for (const auto& nd : s.nodes)
    if (nd.kind == pointwise_node_kind::smooth_of_value) refuse_latent("a smooth_of_value node is not in this version");
  const int n = static_cast<int>(order.size());
  // the weights are read at the first unit of each group: their predictors must not vary within a group
  for (int j = A0; j < P; ++j) {
    const int r = s.param_value[j];
    if (r < 0 || r >= R) refuse_latent("a weight coordinate (mix_alr) must be fed by a linear predictor");
    for (int i = 1; i < n; ++i) {
      const int u = order[i], v = order[i - 1];
      if (s.group[u] != s.group[v]) continue;
      if (!s.offset.empty() && !s.offset[r].empty() && s.offset[r][u] != s.offset[r][v])
        refuse_latent("the offset of a weight's predictor varies within a group");
      for (const auto& d : s.design) {
        if (d.predictor != r) continue;
        for (int e = 0; e < d.width; ++e) {
          const std::size_t pu = static_cast<std::size_t>(u) * d.width + e, pv = static_cast<std::size_t>(v) * d.width + e;
          if (d.coefficient[pu] != d.coefficient[pv] || d.value[pu] != d.value[pv])
            refuse_latent("the design of a weight's predictor varies within a group");
        }
      }
    }
  }
  latent_view lv;
  lv.n_classes = K, lv.n_groups = s.n_groups;
  const int Q = A0 / K;
  const int nn = static_cast<int>(s.nodes.size());
  Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace> hdir("latent_direction", K, R);
  Kokkos::View<unsigned*, Kokkos::HostSpace> hmask("latent_node_mask", K);
  int max_dir = 0;
  for (int k = 0; k < K; ++k) {
    std::vector<bool> pred(static_cast<std::size_t>(R), false);
    unsigned mask = 0u;
    for (int j = 0; j < Q; ++j) {
      const int v = s.param_value[k * Q + j];
      if (v < R) pred[static_cast<std::size_t>(v)] = true;
      else mask |= 1u << (v - R);
    }
    // every node input has a smaller value index, so one pass from the last node to the first closes the set
    for (int j = nn - 1; j >= 0; --j) {
      if (!((mask >> j) & 1u)) continue;
      const auto& nd = s.nodes[static_cast<std::size_t>(j)];
      if (nd.kind == pointwise_node_kind::formula) {
        for (int inp : s.formulas[static_cast<std::size_t>(nd.formula)].input) {
          if (inp < R) pred[static_cast<std::size_t>(inp)] = true;
          else mask |= 1u << (inp - R);
        }
      } else {
        for (int p = 0; p < nd.n_inputs(); ++p) {
          const int inp = nd.input[p];
          if (inp < R) pred[static_cast<std::size_t>(inp)] = true;
          else mask |= 1u << (inp - R);
        }
      }
    }
    int count = 0;
    for (int r = 0; r < R; ++r) hdir(k, r) = pred[static_cast<std::size_t>(r)] ? count++ : -1;
    if (count > latent_class_predictor_capacity)
      refuse_latent("class " + std::to_string(k) + " reads " + std::to_string(count) +
                    " linear predictors: at most " + std::to_string(latent_class_predictor_capacity) +
                    " in this version");
    if (count > max_dir) max_dir = count;
    hmask(k) = mask;
  }
  lv.n_directions = max_dir > 0 ? max_dir : 1;
  // a formula compiled directly over the R predictors is then read in its own layout
  if (lv.n_directions == R) {
    for (int k = 0; k < K; ++k)
      for (int r = 0; r < R; ++r)
        if (hdir(k, r) >= 0) hdir(k, r) = r;
  }
  lv.direction = Kokkos::create_mirror_view_and_copy(mem(), hdir);
  lv.node_mask = Kokkos::create_mirror_view_and_copy(mem(), hmask);

  Kokkos::View<int*, Kokkos::HostSpace> h("latent_group_block", s.n_groups + 1);
  const int nb = static_cast<int>(bb.size());
  int b = 0;
  for (int g = 0; g < s.n_groups; ++g) {
    h(g) = b;
    while (b < nb && s.group[order[bb[b]]] == g) ++b;
  }
  h(s.n_groups) = b;
  lv.group_block = Kokkos::create_mirror_view_and_copy(mem(), h);
  return lv;
}

}  // namespace detail_latent

namespace detail_smooths {

// Whether every channel k of the entry x[0..m-1] has k members of its own that move its argument (a matching)
bool entry_can_differ_from_zero(const int* x, int m, int R, int K, const std::vector<argument_reads>& reads) {
  int unit[5], n_unit = 0;  // the smooth of each member needed
  for (int j = 0; j < m; ++j) {
    if (x[j] < R) continue;
    for (int k = (x[j] - R) % K; k > 0; --k) {
      if (n_unit == m) return false;
      unit[n_unit++] = (x[j] - R) / K;
    }
  }
  int taken[5] = {-1, -1, -1, -1, -1};
  auto moves = [&](int s, int j) {
    const auto& a = reads[static_cast<std::size_t>(s)];
    return x[j] < R ? a.predictor[static_cast<std::size_t>(x[j])] != 0 : a.smooth[static_cast<std::size_t>((x[j] - R) / K)];
  };
  auto place = [&](auto&& self, int q, unsigned& seen) -> bool {
    for (int j = 0; j < m; ++j) {
      if ((seen >> j & 1u) || !moves(unit[q], j)) continue;
      seen |= 1u << j;
      if (taken[j] < 0 || self(self, taken[j], seen)) {
        taken[j] = q;
        return true;
      }
    }
    return false;
  };
  for (int q = 0; q < n_unit; ++q) {
    unsigned seen = 0;
    if (!place(place, q, seen)) return false;
  }
  return true;
}

// Builds the list of a pass of order K for S smooths over R predictors.
smooth_list_storage build_channel_list(int R, int S, int K, const std::vector<argument_reads>& reads) {
  using tuple = std::array<int, 5>;
  smooth_list_storage L;
  const int NB = R + S * K, E = R + S;
  std::map<tuple, int> at[6];
  auto find = [&](const tuple& t, int m) {
    const auto it = at[m].find(t);
    return it == at[m].end() ? -1 : it->second;
  };
  L.head.K = K, L.head.NB = NB;
  for (int m = 1; m <= K; ++m) {
    L.head.begin[m] = static_cast<int>(L.entry.size());
    auto add = [&](const int* x) {
      if (!entry_can_differ_from_zero(x, m, R, K, reads)) return;
      channel_entry e;
      e.order = m;
      tuple t{};
      bool predictors = true;
      for (int j = 0; j < m; ++j) e.x[j] = t[static_cast<std::size_t>(j)] = x[j], predictors = predictors && x[j] < R;
      if (predictors) e.eta_position = detail_runtime::rt_packed_position(x, m, E);
      for (int s = 0; s < S; ++s) {
        const auto& a = reads[static_cast<std::size_t>(s)];
        int own = -1, n_own = 0;
        bool zero = false;
        for (int j = 0; j < m; ++j) {
          if (x[j] < R) zero = zero || !a.predictor[static_cast<std::size_t>(x[j])];
          else if ((x[j] - R) / K == s) own = j, ++n_own;
          else zero = zero || !a.smooth[static_cast<std::size_t>((x[j] - R) / K)];
        }
        const int k = own < 0 ? -1 : (x[own] - R) % K;
        if (n_own > 1 || (k == 0 && m > 1)) zero = true;  // zeta_s is linear in c_s, and h_0 = 1 is constant
        e.rest[s] = -1;
        if (!zero && k > 0) {
          tuple r{};
          for (int j = 0, q = 0; j < m; ++j)
            if (j != own) r[static_cast<std::size_t>(q++)] = x[j];
          e.rest[s] = m > 1 ? find(r, m - 1) : -1;
          if (e.rest[s] < 0) zero = true;
        }
        e.channel[s] = static_cast<signed char>(zero ? -2 : k);
      }
      at[m][t] = static_cast<int>(L.entry.size());
      L.entry.push_back(e);
    };
    // the sorted tuples with at most m members needed in all: x[j ..] from base b, `need` members still allowed
    int x[5] = {};
    auto walk = [&](auto&& self, int j, int b, int need) -> void {
      if (j == m) return add(x);
      for (int q = b; q < NB; ++q) {
        const int k = q < R ? 0 : (q - R) % K;
        if (k > need) continue;
        x[j] = q;
        self(self, j + 1, q, need - k);
      }
    };
    walk(walk, 0, 0, m - 1);
    // the partitions of each entry whose blocks can all differ from zero, equal ones counted together
    for (int q = L.head.begin[m]; q < static_cast<int>(L.entry.size()); ++q) {
      std::map<std::vector<int>, int> count;
      int rg[5] = {};
      while (true) {
        int nb = 0;
        for (int i = 0; i < m; ++i) nb = std::max(nb, rg[i] + 1);
        std::vector<int> blocks;
        for (int j = 0; j < nb; ++j) {
          tuple t{};
          int c = 0;
          for (int i = 0; i < m; ++i)
            if (rg[i] == j) t[static_cast<std::size_t>(c++)] = L.entry[static_cast<std::size_t>(q)].x[i];
          const int p = find(t, c);
          bool any = p >= 0 && c == 1;
          for (int s = 0; p >= 0 && s < S; ++s) any = any || L.entry[static_cast<std::size_t>(p)].channel[s] != -2;
          if (!any) break;
          blocks.push_back(p);
        }
        if (static_cast<int>(blocks.size()) == nb) {
          std::sort(blocks.begin(), blocks.end());
          ++count[blocks];
        }
        int i = m - 1;  // the next restricted growth string
        for (; i > 0; --i) {
          int mx = 0;
          for (int h = 0; h < i; ++h) mx = std::max(mx, rg[h]);
          if (rg[i] <= mx) {
            ++rg[i];
            for (int h = i + 1; h < m; ++h) rg[h] = 0;
            break;
          }
        }
        if (i == 0) break;
      }
      L.entry[static_cast<std::size_t>(q)].term_begin = static_cast<int>(L.term.size());
      for (const auto& [blocks, c] : count) {
        partition_term t;
        t.coefficient = c, t.n = static_cast<int>(blocks.size());
        for (int j = 0; j < t.n; ++j) t.block[j] = blocks[static_cast<std::size_t>(j)];
        L.term.push_back(t);
      }
      L.entry[static_cast<std::size_t>(q)].term_end = static_cast<int>(L.term.size());
    }
  }
  for (int m = K + 1; m < 7; ++m) L.head.begin[m] = static_cast<int>(L.entry.size());
  return L;
}

void smooth_storage::copy_to_device() {
  auto h = Kokkos::create_mirror_view(device);
  h(0) = host;
  Kokkos::deep_copy(device, h);
}

void prepare_smooth_list(smooth_storage* st, int K) {
  if (!st || st->host.list[K].K == K) return;
  const smooth_list_storage L = build_channel_list(st->R, st->host.n, K, st->reads);
  st->entry[K] = detail_formula_node::copy_to_mem("laplace::engine::smooth_entries", L.entry);
  st->term[K] = detail_formula_node::copy_to_mem("laplace::engine::smooth_terms", L.term);
  st->host.list[K] = L.head;
  st->host.list[K].entry = st->entry[K].data(), st->host.list[K].term = st->term[K].data();
  st->copy_to_device();
}

// The smooths of a model at build time: what each argument depends on, and the lists of orders 1 and 2 of the row kernels
std::shared_ptr<smooth_storage> make_smooth_storage(int R, const std::vector<pointwise_node>& nodes,
                                                    const std::vector<formula_node_spec>& formulas,
                                                    const std::vector<int>& smooth_nodes,
                                                    const std::vector<smooth_of_value_block>& blocks) {
  if (R < 0) throw std::invalid_argument("make_smooth_storage: a negative number of predictors");
  auto st = std::make_shared<smooth_storage>();
  st->R = R;
  st->host.n = static_cast<int>(smooth_nodes.size());
  std::vector<argument_reads> value(static_cast<std::size_t>(R) + nodes.size());  // of every value of the model
  for (auto& v : value) v.predictor.assign(static_cast<std::size_t>(R), 0);
  for (int r = 0; r < R; ++r) value[static_cast<std::size_t>(r)].predictor[static_cast<std::size_t>(r)] = 1;
  int s = 0;
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const auto& nd = nodes[k];
    auto& v = value[static_cast<std::size_t>(R) + k];
    auto read = [&](int from) {
      const auto& u = value[static_cast<std::size_t>(from)];
      for (std::size_t r = 0; r < v.predictor.size(); ++r) v.predictor[r] = v.predictor[r] || u.predictor[r];
      for (std::size_t j = 0; j < u.smooth.size(); ++j) v.smooth[j] = v.smooth[j] || u.smooth[j];
    };
    if (nd.kind == pointwise_node_kind::formula) {
      for (int from : formulas[static_cast<std::size_t>(nd.formula)].input) read(from);
    } else {
      for (int j = 0; j < nd.n_inputs(); ++j) read(nd.input[j]);
    }
    st->host.of_node[k] = -1;
    if (nd.kind != pointwise_node_kind::smooth_of_value) continue;
    st->reads.push_back(v);  // of the argument: the smooth itself is added below
    st->host.block[s] = blocks[static_cast<std::size_t>(s)];
    st->host.node[s] = static_cast<int>(k), st->host.of_node[k] = s;
    st->host.columns += smooth_of_value_node_type::row_width(blocks[static_cast<std::size_t>(s)]);
    for (bool q : v.smooth) st->host.reads_smooth[s] = st->host.reads_smooth[s] || q;
    v.smooth[static_cast<std::size_t>(s++)] = true;
  }
  st->device = Kokkos::View<smooth_set*, smooth_storage::mem>("laplace::engine::smooth_set", 1);
  prepare_smooth_list(st.get(), 1);
  prepare_smooth_list(st.get(), 2);
  return st;
}

}  // namespace detail_smooths

namespace detail_recursion {

// The checks of a recursion's coefficient terms that need the groupings and the charts of the built model
void check_coefficient_slots(const row_model_spec& s, const row_model& m) {
  if (m.rec.n_series == 0) return;
  const auto& V = m.view;
  for (const auto& ct : s.reduction.recursion.coefficient_terms) {
    if (ct.slot >= V.n_global && V.grouping_groups[V.slot_grouping(ct.slot)] == 0)
      refuse_recursion("a coefficient term slot of a grouping that reads another grouping's coordinates");
    for (const auto& ch : s.charts)
      for (int sl : ch.slots)
        if (sl == ct.slot || sl == m.rec.term_slot[ct.coefficient])
          refuse_recursion("a chart on a coefficient that has coefficient_terms: the chart keeps constant "
                           "coefficients in the stationary region, which says nothing of coefficients that vary by unit");
  }
}

}  // namespace detail_recursion

namespace detail_chart {

void build_chart_instances(const row_model_spec& s, row_model& m) {
  if (s.charts.empty()) return;
  const auto& V = m.view;
  const int L = V.n_local();
  std::vector<int> slot_owner(static_cast<std::size_t>(L), -1);
  for (int c = 0; c < static_cast<int>(s.charts.size()); ++c) {
    auto refuse = [&](const std::string& what) {
      throw std::invalid_argument("row model: chart " + std::to_string(c) + ": " + what);
    };
    const auto& ch = s.charts[static_cast<std::size_t>(c)];
    if (ch.kind != row_chart_kind::pacf_ar) refuse("unknown kind");
    const int q = static_cast<int>(ch.slots.size());
    if (q < 1 || q > 8) refuse("it needs 1 to 8 slots");
    std::vector<int> seen(static_cast<std::size_t>(L), 0);
    bool any_global = false, any_group = false;
    for (int sl : ch.slots) {
      if (sl < 0 || sl >= L) refuse("a slot outside the block's local slots");
      if (seen[static_cast<std::size_t>(sl)]) refuse("a slot appears twice");
      seen[static_cast<std::size_t>(sl)] = 1;
      if (sl < V.n_global) any_global = true;
      else any_group = true;
    }
    if (any_global && any_group) refuse("slots of the global block and of a grouping");
    int grouping = -1;
    if (any_group) {
      for (int sl : ch.slots) {
        const int k = V.slot_grouping(sl);
        if (grouping < 0) grouping = k;
        else if (grouping != k) refuse("slots of two groupings");
      }
      if (V.grouping_groups[grouping] == 0)
        refuse("a grouping that reads another grouping's coordinates");
    }
    for (int sl : ch.slots)
      if (slot_owner[static_cast<std::size_t>(sl)] >= 0)
        refuse("a slot of chart " + std::to_string(slot_owner[static_cast<std::size_t>(sl)]) + " too");
    for (int sl : ch.slots) slot_owner[static_cast<std::size_t>(sl)] = c;
    if (any_global) {
      row_chart_instance inst;
      inst.kind = ch.kind;
      inst.chart = c;
      inst.coordinates = ch.slots;
      m.chart_instances.push_back(std::move(inst));
    } else {
      const int k = grouping;
      for (int g = 0; g < V.grouping_groups[k]; ++g) {
        row_chart_instance inst;
        inst.kind = ch.kind;
        inst.chart = c;
        inst.coordinates.resize(static_cast<std::size_t>(q));
        for (int a = 0; a < q; ++a)
          inst.coordinates[static_cast<std::size_t>(a)] =
              V.grouping_coordinate[k] + g * V.grouping_width[k] +
              (ch.slots[static_cast<std::size_t>(a)] - V.grouping_slot[k]);
        m.chart_instances.push_back(std::move(inst));
      }
    }
  }
}

}  // namespace detail_chart

namespace detail_row_model {

// build_row_model() on the units of s, the last copied.size() of which with_start_units() added
row_model build_units(const row_model_spec& s, int P, int rows_per_block, const std::vector<int>& copied) {
  using V = row_model_view;
  const int resp_dim = s.response_dimension;
  if (resp_dim < 1) refuse("response_dimension must be at least 1");
  if (s.y.size() % static_cast<std::size_t>(resp_dim) != 0)
    refuse("y must have response_dimension values for every unit");
  const int n = static_cast<int>(s.y.size() / static_cast<std::size_t>(resp_dim)), R = s.n_predictors,
            nn = static_cast<int>(s.nodes.size());
  for (int j = 0; resp_dim > 1 && n > 0 && j < resp_dim; ++j) {
    int i = 0;
    while (i < n && std::isnan(s.y[static_cast<std::size_t>(i) * resp_dim + j])) ++i;
    if (i == n) refuse("component " + std::to_string(j) + " of the response is missing (NaN) in every unit");
  }
  const auto check_capacity = [&](int count, const char* what, int limit, const char* name) {
    if (count > limit)
      refuse("the model needs " + std::to_string(count) + " " + what + ", and the engine holds " + std::to_string(limit) +
             " with " + (resp_dim > 1 ? "a vector response" : "one response") + " (" + name + ")");
  };
  if (R < 1) refuse("the model needs at least one linear predictor");
  if (P < 1 || static_cast<int>(s.param_value.size()) != P)
    refuse("param_value names " + std::to_string(s.param_value.size()) + " values, and the distrib has " +
           std::to_string(P) + " parameters");
  if (resp_dim > 1) {
    check_capacity(R, "linear predictors", row_vector_predictor_capacity, "row_vector_predictor_capacity");
  } else {
    check_capacity(P, "parameters of the distrib", row_param_capacity, "row_param_capacity");
    check_capacity(R, "linear predictors", row_predictor_capacity, "row_predictor_capacity");
    check_capacity(nn, "nodes", row_node_capacity, "row_node_capacity");
  }
  const bool wide = P > row_param_capacity || R > row_predictor_capacity || nn > row_node_capacity ||
                    detail_scratch::force_wide_layer;
  if (rows_per_block < 1) refuse("rows_per_block must be positive");
  const bool grouped = !s.group.empty();
  const int least_width = s.reduction.kind == row_reduction_kind::log_sum_exp ? 0 : 1;  // a latent class needs no effects
  if (grouped && (static_cast<int>(s.group.size()) != n || s.n_groups < 1 || s.group_width < least_width))
    refuse(least_width == 1 ? "a grouping needs a group for every unit, n_groups >= 1 and group_width >= 1"
                            : "a latent class per group needs a group for every unit, n_groups >= 1 and group_width >= 0");
  if (!grouped && (s.n_groups != 0 || s.group_width != 0)) refuse("group coordinates without a grouping");
  if (!grouped && !s.crossed.empty()) refuse("a crossed grouping without a first grouping");
  // the groupings: the first, then the crossed ones
  std::vector<row_grouping> gr;
  if (grouped) gr.push_back({s.group, s.n_groups, s.group_width});
  for (const auto& c : s.crossed) {
    if (static_cast<int>(c.group.size()) != n || c.n_groups < 1 || c.width < 1)
      refuse("a crossed grouping needs a group for every unit, n_groups >= 1 and width >= 1");
    const int j = c.block;
    if (j >= static_cast<int>(gr.size()) || j < -1 || (j >= 0 && gr[j].block >= 0))
      refuse("a crossed grouping's block must be -1 or an earlier grouping that owns its coordinates");
    if (j >= 0 && (gr[j].n_groups != c.n_groups || gr[j].width != c.width))
      refuse("a grouping that reads another's block must have its n_groups and width");
    gr.push_back(c);
  }
  bool any_reader = false;
  for (const auto& c : gr) any_reader = any_reader || c.block >= 0;
  const int K = static_cast<int>(gr.size());
  if (K > row_grouping_capacity) refuse("more than " + std::to_string(row_grouping_capacity) + " groupings");
  if (!s.weight.empty() && static_cast<int>(s.weight.size()) != n) refuse("weight must have n entries");
  if (!s.offset.empty() && static_cast<int>(s.offset.size()) != R) refuse("offset must have one column per predictor");
  for (const auto& o : s.offset)
    if (!o.empty() && static_cast<int>(o.size()) != n) refuse("an offset column must have n entries");
  for (const auto& c : s.data_column)
    if (static_cast<int>(c.size()) != n) refuse("a data column must have n entries");
  const int n_values = R + nn;
  int n_smooths = 0;
  for (int k = 0; k < nn; ++k) {
    const auto& nd = s.nodes[k];
    for (int p = 0; p < nd.n_inputs(); ++p)
      if (nd.input[p] < 0 || nd.input[p] >= R + k) refuse("node " + std::to_string(k) + " reads a value that is not earlier");
    if (declare_node(nd).reads_data_column &&
        (nd.data_column < 0 || nd.data_column >= static_cast<int>(s.data_column.size())))
      refuse("node " + std::to_string(k) + " reads no data column");
    if (declare_node(nd).data_column_positive)
      for (double t : s.data_column[nd.data_column])
        if (!(t > 0.0)) refuse("node " + std::to_string(k) + " reads a data column with a value that is not > 0");
    if (nd.kind == pointwise_node_kind::smooth_of_value) {
      const std::string w = "node " + std::to_string(k) + " (smooth_of_value) ";
      if (n_smooths == static_cast<int>(s.smooths.size())) refuse(w + "has no block in smooths");
      const smooth_of_value_block& sb = s.smooths[static_cast<std::size_t>(n_smooths)];
      if (sb.basis == smooth_basis_kind::bspline && sb.spline.knots == nullptr) refuse(w + "has no knots");
      if (smooth_of_value_node_type::row_width(sb) > smooth_row_capacity)
        refuse(w + "has more than " + std::to_string(smooth_row_capacity) + " active columns");
      if (sb.coefficient_first < 0 || sb.coefficient_first + smooth_of_value_node_type::dimension(sb) > s.n_global)
        refuse(w + "has coefficients outside the global coordinates");
      for (int l = 0; l < n_smooths; ++l) {
        const smooth_of_value_block& o = s.smooths[static_cast<std::size_t>(l)];
        if (sb.coefficient_first < o.coefficient_first + smooth_of_value_node_type::dimension(o) &&
            o.coefficient_first < sb.coefficient_first + smooth_of_value_node_type::dimension(sb))
          refuse(w + "shares coefficients with an earlier smooth");
      }
      ++n_smooths;
    }
    if (nd.kind == pointwise_node_kind::formula) {
      if (nd.formula < 0 || nd.formula >= static_cast<int>(s.formulas.size()))
        refuse("node " + std::to_string(k) + " (formula) names a formula that does not exist");
      const auto& fs = s.formulas[static_cast<std::size_t>(nd.formula)];
      const std::string w = "node " + std::to_string(k) + " (formula \"" + fs.text + "\") ";
      if (static_cast<int>(fs.input.size()) > formula_node_input_capacity)
        refuse(w + "has more than " + std::to_string(formula_node_input_capacity) + " inputs");
      for (int K = 0; K <= 5; ++K) {
        const auto& pg = fs.program[static_cast<std::size_t>(K)];
        if (K == 5 && pg.max_order != 5 && fs.compile) continue;  // compiled on its first use
        if (static_cast<int>(fs.input.size()) != pg.n_params)
          refuse(w + "program[" + std::to_string(K) + "] parameter count does not match input");
        if (static_cast<int>(fs.data_column.size()) != pg.n_data)
          refuse(w + "program[" + std::to_string(K) + "] data count does not match data_column");
        if (pg.max_order != K)
          refuse(w + "program[" + std::to_string(K) + "] does not have max_order " + std::to_string(K));
      }
      for (int inp : fs.input)
        if (inp < 0 || inp >= R + k) refuse(w + "reads a value that is not earlier");
      for (int col : fs.data_column)
        if (col < 0 || col >= static_cast<int>(s.data_column.size()))
          refuse(w + "reads a data column that does not exist");
    }
  }
  if (n_smooths != static_cast<int>(s.smooths.size())) refuse("smooths has more blocks than the model has smooth_of_value nodes");
  if (n_smooths > 1 && resp_dim > 1) refuse("several smooth_of_value nodes with a multivariate distrib are not in this version");
  for (int v : s.param_value)
    if (v < 0 || v >= n_values) refuse("param_value names a value that does not exist");
  const bool resp = s.response_value >= 0;
  if (s.response_value < -1 || s.contribution_value < -1) refuse("response_value and contribution_value are -1 or a value");
  if (resp) {
    if (s.response_value < R || s.response_value >= n_values) refuse("response_value must name a node's output");
    if (P + 2 > row_param_capacity)  // param_value holds theta, the response and the contribution
      refuse("a response through a node needs P + 2 <= " + std::to_string(row_param_capacity) + " inputs");
    for (const auto& nd : s.nodes)
      if (nd.kind == pointwise_node_kind::smooth_of_value)
        refuse("a response through a node in a model with a smooth_of_value node is not in this version");
  }
  if (s.contribution_value >= 0 && (!resp || s.contribution_value >= n_values))
    refuse("contribution_value must name a value, in a model with a response_value");
  const int data_capacity = std::max(row_data_capacity, resp_dim);  // a vector law may read one number per component
  if (static_cast<int>(s.distrib_data.size()) > data_capacity)
    refuse("distrib_data names more than " + std::to_string(data_capacity) + " data fields");
  for (int c : s.distrib_data)
    if (c < 0 || c >= static_cast<int>(s.data_column.size())) refuse("distrib_data names a data column that does not exist");

  // the units sorted by their tuple of groups, and the blocks of one tuple
  for (const auto& c : gr)
    for (int i = 0; i < n; ++i)
      if (c.group[i] < 0 || c.group[i] >= c.n_groups) refuse("a group outside [0, n_groups)");
  auto same_tuple = [&](int a, int b) {
    for (const auto& c : gr)
      if (c.group[a] != c.group[b]) return false;
    return true;
  };
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    for (const auto& c : gr)
      if (c.group[a] != c.group[b]) return c.group[a] < c.group[b];
    return false;
  });
  std::vector<int> bb, be;
  for (int i = 0; i < n;) {
    int j = i;
    while (j < n && j - i < rows_per_block && same_tuple(order[i], order[j])) ++j;
    bb.push_back(i), be.push_back(j);
    i = j;
  }
  const int nb = static_cast<int>(bb.size());

  row_model m;
  m.order = order;
  m.copied_unit = copied;
  m.distrib = s.distrib;
  m.distrib_instance = s.distrib_instance;
  V& v = m.view;
  v.n = n, v.R = R, v.P = P, v.n_nodes = nn;
  v.n_global = s.n_global, v.n_groups = s.n_groups, v.group_width = s.group_width;
  v.n_blocks = nb;
  // the groupings, their slots, coordinates and regions of the information
  v.n_groupings = K;
  {
    int coord = s.n_global, slot = s.n_global, info = s.n_global * (s.n_global + 1) / 2;
    for (int k = 0; k < K; ++k) {
      const int w = gr[k].width, j = gr[k].block;
      v.grouping_groups[k] = j < 0 ? gr[k].n_groups : 0, v.grouping_width[k] = w;
      v.grouping_coordinate[k] = j < 0 ? coord : v.grouping_coordinate[j], v.grouping_slot[k] = slot, v.grouping_information[k] = info;
      if (j < 0) coord += gr[k].n_groups * w;
      slot += w, info += gr[k].n_groups * (w * (w + 1) / 2 + w * s.n_global);
    }
    v.information_size = info;
  }
  // the pairs of groups met by a block, for each pair of groupings
  const int npair = K * (K - 1) / 2;
  auto bgr = Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace>("block_groups", nb, std::max(K, 1));
  auto bpr = Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace>("block_pairs", nb, std::max(npair, 1));
  std::vector<std::vector<std::pair<int, int>>> pairs(V::pair_capacity);
  {
    std::vector<std::map<std::pair<int, int>, int>> seen(V::pair_capacity);
    for (int b = 0; b < nb; ++b) {
      const int u = order[bb[b]];
      for (int k = 0; k < K; ++k) bgr(b, k) = gr[k].group[u];
      for (int k = 1; k < K; ++k)
        for (int l = 0; l < k; ++l) {
          const int p = V::pair_index(l, k);
          const auto key = std::make_pair(gr[l].group[u], gr[k].group[u]);
          auto it = seen[p].find(key);
          if (it == seen[p].end()) {
            it = seen[p].emplace(key, static_cast<int>(pairs[p].size())).first;
            pairs[p].push_back(key);
          }
          bpr(b, p) = it->second;
        }
    }
    for (int k = 1; k < K; ++k)
      for (int l = 0; l < k; ++l) {
        const int p = V::pair_index(l, k);
        v.pair_information[p] = v.information_size;
        v.information_size += static_cast<int>(pairs[p].size()) * gr[l].width * gr[k].width;
      }
  }
  // the coordinates of every position of the information
  m.information_row.assign(v.information_size, -1), m.information_column.assign(v.information_size, -1);
  {
    int q = 0;
    for (int r = 0; r < s.n_global; ++r)
      for (int c = 0; c <= r; ++c, ++q) m.information_row[q] = r, m.information_column[q] = c;
    for (int k = 0; k < K; ++k) {
      const int w = gr[k].width;
      for (int g = 0; g < gr[k].n_groups; ++g) {
        const int first = v.grouping_coordinate[k] + g * w;
        for (int j = 0; j < w; ++j)
          for (int l = 0; l <= j; ++l, ++q) m.information_row[q] = first + j, m.information_column[q] = first + l;
        for (int j = 0; j < w; ++j)
          for (int c = 0; c < s.n_global; ++c, ++q) m.information_row[q] = first + j, m.information_column[q] = c;
      }
    }
    for (int k = 1; k < K; ++k)
      for (int l = 0; l < k; ++l)
        for (const auto& [gl, gk] : pairs[V::pair_index(l, k)])
          for (int jl = 0; jl < gr[l].width; ++jl)
            for (int jk = 0; jk < gr[k].width; ++jk, ++q) {
              // the coordinate of k is the later one: it is the row
              m.information_row[q] = v.grouping_coordinate[k] + gk * gr[k].width + jk;
              m.information_column[q] = v.grouping_coordinate[l] + gl * gr[l].width + jl;
            }
  }
  int W = 0;
  for (const auto& d : s.design) {
    if (d.predictor < 0 || d.predictor >= R) refuse("a design block feeds a predictor that does not exist");
    if (d.width < 1 || d.value.size() != static_cast<std::size_t>(n) * d.width || d.coefficient.size() != d.value.size())
      refuse("a design block must have n x width values and coefficients");
    W += d.width;
  }
  v.width = W;

  const int RS = resp_dim + static_cast<int>(s.distrib_data.size());
  auto rec = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>("record", n, RS);
  auto w = Kokkos::View<double*, Kokkos::HostSpace>("weight", s.weight.empty() ? 0 : n);
  auto off = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>("offset", s.offset.empty() ? 0 : n, R);
  auto dv = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>("design_value", n, W);
  auto ds = Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace>("design_slot", n, W);
  auto ep = Kokkos::View<int*, Kokkos::HostSpace>("entry_predictor", W);
  const int C = static_cast<int>(s.data_column.size());
  auto dc = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>("data", n, C);
  const std::vector<int>& silent = s.reduction.recursion.no_response;  // checked by build_recursion_view()
  double observed = 0.0;  // the first observed response, in place of a NaN at a unit without one
  if (s.reduction.kind == row_reduction_kind::recursion && silent.size() == static_cast<std::size_t>(n) && resp_dim == 1)
    for (int u = n - 1; u >= 0; --u)
      if (silent[u] == 0) observed = s.y[u];
  for (int i = 0; i < n; ++i) {
    const int u = order[i];
    for (int j = 0; j < resp_dim; ++j) rec(i, j) = s.y[static_cast<std::size_t>(u) * resp_dim + j];
    if (s.reduction.kind == row_reduction_kind::recursion && silent.size() == static_cast<std::size_t>(n) &&
        silent[u] != 0 && std::isnan(rec(i, 0)))
      rec(i, 0) = observed;
    for (int j = 0; j < RS - resp_dim; ++j) rec(i, resp_dim + j) = s.data_column[s.distrib_data[j]][u];
    if (!s.weight.empty()) w(i) = s.weight[u];
    if (!s.offset.empty())
      for (int r = 0; r < R; ++r) off(i, r) = s.offset[r].empty() ? 0.0 : s.offset[r][u];
    for (int c = 0; c < C; ++c) dc(i, c) = s.data_column[c][u];
    int e = 0;
    for (const auto& d : s.design)
      for (int j = 0; j < d.width; ++j, ++e) {
        const int c = d.coefficient[static_cast<std::size_t>(u) * d.width + j];
        int slot = -1;
        if (c >= 0 && c < s.n_global) slot = c;
        else if (c >= 0) {
          for (int k = 0; k < K && slot < 0; ++k) {
            const int first = v.grouping_coordinate[k] + gr[k].group[u] * gr[k].width;
            if (c >= first && c < first + gr[k].width) slot = v.grouping_slot[k] + (c - first);
          }
          if (slot < 0)
            refuse("unit " + std::to_string(u) + " reads coordinate " + std::to_string(c) +
                   ", which is neither global nor of one of its groups");
        }
        dv(i, e) = d.value[static_cast<std::size_t>(u) * d.width + j];
        ds(i, e) = slot;
        if (i == 0) ep(e) = d.predictor;
      }
  }
  // the position table: with a grouping that reads another's block (or on request), the positions of the
  // information are the global pairs met by the blocks, sorted by column then row. A slot of grouping k is unused
  // in a block where an earlier grouping reads the same group of the same block (the coefficients map to the
  // earlier one's slots), and its pairs get -1. A recursion whose series cross a grouping takes the table too, with
  // the clique of each series' slot set among the pairs.
  detail_recursion::recursion_series rs;
  if (s.reduction.kind == row_reduction_kind::log_sum_exp) m.latent = detail_latent::build_latent_view(s, order, bb, P, R);
  else m.rec = detail_recursion::build_recursion_view(s, gr, order, bb, be, R + nn, v.n_local(), rs,
                                                      static_cast<int>(copied.size()));
  m.step_start_value = s.reduction.recursion.step_start_value;
  if (any_reader || s.force_position_table || m.rec.crossed) {
    const int L = v.n_local();
    auto pt = Kokkos::View<int**, Kokkos::LayoutRight, Kokkos::HostSpace>("position_table", nb, std::max(L * (L + 1) / 2, 1));
    auto owner = [&](int k) { return gr[k].block >= 0 ? gr[k].block : k; };
    std::vector<int> gi(static_cast<std::size_t>(nb) * L);
    std::map<std::pair<int, int>, int> where;  // (column, row) -> position
    for (int b = 0; b < nb; ++b)
      for (int t = 0; t < L; ++t) {
        int g = t;
        if (t >= s.n_global) {
          const int k = v.slot_grouping(t);
          g = v.grouping_coordinate[k] + bgr(b, k) * gr[k].width + (t - v.grouping_slot[k]);
          for (int l = 0; l < k; ++l)
            if (owner(l) == owner(k) && bgr(b, l) == bgr(b, k)) g = -1;
        }
        gi[static_cast<std::size_t>(b) * L + t] = g;
        if (g >= 0)
          for (int c = 0; c <= t; ++c) {
            const int h = gi[static_cast<std::size_t>(b) * L + c];
            if (h >= 0) where.emplace(std::make_pair(std::min(g, h), std::max(g, h)), 0);
          }
      }
    std::vector<std::vector<int>> sets;
    if (m.rec.crossed) {  // z_t depends on every coordinate that an earlier unit of its series reads
      sets = detail_recursion::series_slot_sets(rs, gi, L);
      for (const auto& a : sets)
        for (std::size_t r = 0; r < a.size(); ++r)
          for (std::size_t c = 0; c <= r; ++c) where.emplace(std::make_pair(a[c], a[r]), 0);
    }
    m.information_row.clear(), m.information_column.clear();
    for (auto& [key, q] : where) {
      q = static_cast<int>(m.information_row.size());
      m.information_column.push_back(key.first), m.information_row.push_back(key.second);
    }
    for (int b = 0; b < nb; ++b)
      for (int r = 0; r < L; ++r)
        for (int c = 0; c <= r; ++c) {
          const int g = gi[static_cast<std::size_t>(b) * L + r], h = gi[static_cast<std::size_t>(b) * L + c];
          pt(b, r * (r + 1) / 2 + c) = g < 0 || h < 0 ? -1 : where.at(std::make_pair(std::min(g, h), std::max(g, h)));
        }
    v.information_size = static_cast<int>(where.size());
    v.has_position_table = true;
    v.position_table = Kokkos::create_mirror_view_and_copy(V::mem(), pt);
    if (m.rec.crossed) detail_recursion::attach_series_slots(m.rec, rs, sets, gi, L, where);
  }
  v.has_weight = !s.weight.empty();
  v.has_offset = !s.offset.empty();
  v.unit_record_size = RS;
  if (s.distrib_instance.check_records != nullptr) {
    // the bytes of a trivially copyable law, at an address aligned for any type
    std::vector<std::max_align_t> law(s.distrib_instance.bytes.size() / sizeof(std::max_align_t) + 1);
    std::memcpy(law.data(), s.distrib_instance.bytes.data(), s.distrib_instance.bytes.size());
    s.distrib_instance.check_records(law.data(), n, RS, rec.data(), order.data());
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < RS; ++j) v.has_missing = v.has_missing || std::isnan(rec(i, j));
  v.unit_record = Kokkos::create_mirror_view_and_copy(V::mem(), rec);
  v.weight = Kokkos::create_mirror_view_and_copy(V::mem(), w);
  v.offset = Kokkos::create_mirror_view_and_copy(V::mem(), off);
  v.design_value = Kokkos::create_mirror_view_and_copy(V::mem(), dv);
  v.design_slot = Kokkos::create_mirror_view_and_copy(V::mem(), ds);
  v.entry_predictor = Kokkos::create_mirror_view_and_copy(V::mem(), ep);
  v.data = Kokkos::create_mirror_view_and_copy(V::mem(), dc);
  const auto to_dev = [](const std::vector<int>& a, const char* name) {
    Kokkos::View<int*, Kokkos::HostSpace> h(name, a.size());
    for (std::size_t k = 0; k < a.size(); ++k) h(k) = a[k];
    return Kokkos::create_mirror_view_and_copy(V::mem(), h);
  };
  v.block_begin = to_dev(bb, "block_begin");
  v.block_end = to_dev(be, "block_end");
  // whether every slot is fed by one entry, the same in every unit: the information of four units is then added together
  if constexpr (std::is_same_v<V::mem, Kokkos::HostSpace>) {
    const int L = v.n_local();
    std::vector<int> entry(static_cast<std::size_t>(L), -1), predictor(static_cast<std::size_t>(L), 0);
    bool once = W == L && n > 0 && n_smooths == 0 && L >= detail_rows::fewest_slots_summed_together;
    for (int e = 0; once && e < W; ++e) {
      const int slot = ds(0, e);
      once = slot >= 0 && entry[static_cast<std::size_t>(slot)] < 0;
      for (int i = 1; once && i < n; ++i) once = ds(i, e) == slot;
      if (once) entry[static_cast<std::size_t>(slot)] = e, predictor[static_cast<std::size_t>(slot)] = ep(e);
    }
    if (once) v.rows_together = true, v.slot_entry = to_dev(entry, "slot_entry"), v.slot_predictor = to_dev(predictor, "slot_predictor");
  }
  v.block_groups = Kokkos::create_mirror_view_and_copy(V::mem(), bgr);
  v.block_pairs = Kokkos::create_mirror_view_and_copy(V::mem(), bpr);

  std::vector<int> smooth_nodes;
  for (int k = 0; k < nn; ++k) {
    if (!wide) v.nodes[k] = s.nodes[k];
    if (s.nodes[k].kind == pointwise_node_kind::smooth_of_value) smooth_nodes.push_back(k);
  }
  if (n_smooths > 0) {
    std::vector<smooth_of_value_block> blocks = s.smooths;
    std::vector<double> knots;
    std::vector<std::size_t> first_knot;
    for (const auto& sb : blocks) {
      first_knot.push_back(knots.size());
      if (sb.basis == smooth_basis_kind::bspline)
        knots.insert(knots.end(), sb.spline.knots, sb.spline.knots + sb.spline.dim + sb.spline.degree + 1);
    }
    if (!knots.empty()) m.smooth_knots = detail_formula_node::copy_to_mem("laplace::engine::smooth_knots", knots);
    for (std::size_t j = 0; j < blocks.size(); ++j)
      if (blocks[j].basis == smooth_basis_kind::bspline) blocks[j].spline.knots = m.smooth_knots.data() + first_knot[j];
    v.n_smooths = n_smooths, v.smooth_node = smooth_nodes[0], v.smooth = blocks[0];
    if (s.response_dimension == 1)  // the passes of a vector response read no list
      m.smooth_storage = detail_smooths::make_smooth_storage(R, s.nodes, s.formulas, smooth_nodes, blocks);
    if (n_smooths > 1 || (m.smooth_storage && detail_scratch::force_smooth_list)) {
      v.smooths = m.smooth_storage->device.data(), v.host_smooths = &m.smooth_storage->host;
    }
  }
  if (!s.formulas.empty()) {
    m.formula_storage = std::make_shared<detail_formula_node::formula_storage>();
    auto& st = *m.formula_storage;
    st.orig_specs = s.formulas;
    st.nodes = s.nodes;
    st.param_value = s.param_value;
    st.formula_roots.assign(s.formulas.size(), -1);
    for (int k = 0; k < nn; ++k) {
      if (s.nodes[k].kind == pointwise_node_kind::formula)
        st.formula_roots[static_cast<std::size_t>(s.nodes[k].formula)] = R + k;
    }
    const auto graph = detail_formula_node::model_graph(R, smooth_nodes, s.nodes, s.formulas, true);
    std::vector<formula_node_spec> run_specs = s.formulas;
    for (std::size_t fi = 0; fi < run_specs.size(); ++fi) {
      if (st.formula_roots[fi] >= 0)
        run_specs[fi] =
            detail_formula_node::substitute_formula(graph, R, smooth_nodes, st.formula_roots[fi], s.formulas[fi]);
    }
    const int E = R + n_smooths;
    bool has_sub = false;
    for (const auto& f : s.formulas)
      if (f.substitute) has_sub = true;
    const bool want_unit = has_sub && !resp && s.contribution_value < 0 && m.rec.n_series == 0 &&
                           m.latent.n_classes == 0 && !v.smooths && E <= 8;  // several smooths: the chain rule at every order
    if (want_unit) {
      v.unit_formula = static_cast<int>(run_specs.size());
      st.unit.active = true;
      st.unit.formula_index = v.unit_formula;
      formula_node_spec empty_unit;
      empty_unit.substituted = true;
      run_specs.push_back(std::move(empty_unit));
    }
    v.formulas = detail_formula_node::build_formula_set(run_specs, R, smooth_nodes, st,
                                                        detail_scratch::device_free_bytes());
  }
  if (wide) {
    m.wide_layer = std::make_shared<row_model::wide_layer_storage>();
    auto& st = *m.wide_layer;
    st.param_value = Kokkos::View<int*, V::mem>("laplace::engine::wide_param_value", P);
    st.nodes = Kokkos::View<pointwise_node*, V::mem>("laplace::engine::wide_nodes", nn);
    st.host_param_value = Kokkos::create_mirror_view(st.param_value);
    st.host_nodes = Kokkos::create_mirror_view(st.nodes);
    for (int j = 0; j < P; ++j) st.host_param_value(j) = s.param_value[j];
    for (int k = 0; k < nn; ++k) st.host_nodes(k) = s.nodes[k];
    Kokkos::deep_copy(st.param_value, st.host_param_value);
    Kokkos::deep_copy(st.nodes, st.host_nodes);
    v.has_wide_layer = true;
    v.wide = {st.param_value.data(), st.nodes.data(), st.host_param_value.data(), st.host_nodes.data()};
  } else {
    for (int j = 0; j < P; ++j) v.param_value[j] = static_cast<signed char>(s.param_value[j]);
  }
  if (resp) {  // the response is the distrib's input P in the node layer; the contribution (P + 1) a step of the layer
    v.has_response = true, v.has_contribution = s.contribution_value >= 0;
    v.param_value[P] = static_cast<signed char>(s.response_value);
    v.param_value[P + 1] = static_cast<signed char>(v.has_contribution ? s.contribution_value : s.response_value);
  }
  m.scratch_memory_limit = s.scratch_memory_limit;
  v.device_stack_memory_share = s.device_stack_memory_share;
  v.scratch_memory_limit = s.scratch_memory_limit;
  // the largest row kernel (the information) on the scratch route must fit the device
  // (a model with a wide layer runs none of them: the passes of a vector response check their own memory)
  if (!wide && m.latent.n_classes == 0 && (v.n_local() > row_stack_local_capacity || row_runtime_layer(v)))
    detail_scratch::check_scratch("build_row_model", "information kernel of this model (" + std::to_string(v.n_local()) +
                                  " local slots)", row_block_scratch_bytes(v, row_quantity::observed_information),
                                  v.n_blocks, v.n_coordinates(), s.scratch_memory_limit);
  if (m.rec.crossed && m.rec.max_slots > row_stack_local_capacity)
    detail_scratch::check_scratch("build_row_model", "recursion's series pass (" + std::to_string(m.rec.max_slots) +
                                  " series slots)", sizeof(double) * static_cast<std::size_t>(
                                  detail_recursion::recursion_series_doubles(m.rec.max_slots, v.n_local(), R, true)),
                                  m.rec.n_series, v.n_coordinates(), s.scratch_memory_limit);
  if (m.latent.n_classes > 0 && wide)
    detail_latent::refuse_latent("more than " + std::to_string(row_predictor_capacity) + " linear predictors, " +
                                 std::to_string(row_param_capacity) + " distribution parameters or " +
                                 std::to_string(row_node_capacity) + " nodes are not in this version");
  if (m.latent.n_classes > 0 &&
      (v.n_local() > row_stack_local_capacity || v.width > detail_latent::latent_entry_capacity))
    detail_scratch::check_scratch("build_row_model",
                                  "information pass of the latent classes (" + std::to_string(v.n_local()) +
                                      " local slots)",
                                  sizeof(double) * detail_latent::latent_inner_doubles(
                                                       m.latent.n_classes, v.n_local(), v.width, true, true),
                                  m.latent.n_groups, v.n_coordinates(), s.scratch_memory_limit);
  // the vector route (gas_pq, gas_joint, regime) compiles its passes at R <= 8 and reads no run-time layer
  const bool vector_route = m.rec.step == 1 || m.rec.step == 2 || m.rec.step == 4;
  if (m.rec.n_series > 0 && row_runtime_layer(v) && !(vector_route && v.n_inputs() <= 8 && v.smooth_node < 0))
    detail_recursion::refuse_recursion("the node layer's run-time form (more than 8 distrib inputs) is not in this version");
  detail_recursion::check_coefficient_slots(s, m);
  detail_chart::build_chart_instances(s, m);
  return m;
}

}  // namespace detail_row_model

row_model build_row_model(const row_model_spec& s, int P, int rows_per_block) {
  std::vector<int> copied;
  if (s.reduction.kind != row_reduction_kind::recursion || s.reduction.recursion.start != row_recursion_start::stationary_law)
    return detail_row_model::build_units(s, P, rows_per_block, copied);
  const row_model_spec extended = detail_recursion::with_start_units(s, copied);
  return detail_row_model::build_units(extended, P, rows_per_block, copied);
}

namespace detail_vector {

detail_formula_node::formula_data host_formula_data(const row_model_view& M, int index) {
  Kokkos::View<const detail_formula_node::formula_set*, row_model_view::mem, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      d_set(M.formulas, 1);
  Kokkos::View<detail_formula_node::formula_set*, Kokkos::HostSpace> h_set("laplace::engine::host_formula_set", 1);
  Kokkos::deep_copy(h_set, d_set);
  Kokkos::View<const detail_formula_node::formula_data*, row_model_view::mem, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      d_fd(h_set(0).formula + index, 1);
  Kokkos::View<detail_formula_node::formula_data*, Kokkos::HostSpace> h_fd("laplace::engine::host_formula_data", 1);
  Kokkos::deep_copy(h_fd, d_fd);
  return h_fd(0);
}

}  // namespace detail_vector

}  // namespace laplace::engine
