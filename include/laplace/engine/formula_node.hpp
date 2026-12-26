#pragma once

// Compiled formula nodes for the engine's row kernels (laplace::engine): host specification,
// input linearity declaration, device-resident program buffers, and per-thread slot acquisition.

#include <laplace/engine/detail/runtime_chain_rule.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/formula/evaluate.hpp>
#include <laplace/formula/program.hpp>
#include <laplace/formula/substitute.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_nodes
 * \brief Host specification of a compiled formula node.
 *
 * Holds the formula expression text, the model value indices read by its parameters, the data
 * columns read by its data names, and the compiled programs: `program[K]` gives the derivatives of
 * orders 0 through `K`. The program of order 5, which only an outer pass of order 5, or of order 4 with a
 * recursion, reads, may be left empty: that pass then has it compiled by `compile` the first time it runs
 * on the model.
 *
 * \see pointwise_node, declare_formula_input(), add_formula_node(), \ref engine
 */
struct formula_node_spec {
  std::string text;                                  ///< the formula, for messages
  std::vector<int> input;                            ///< value index read by each parameter, in program order
  std::vector<int> data_column;                      ///< data column read by each data name
  std::vector<std::string> param_names;              ///< parameter name of each input, as written
  std::vector<std::string> data_names;               ///< data name of each column, as written
  std::array<formula::formula_program, 6> program;   ///< program[K]: orders 0 to K; program[5] may be empty
  std::vector<formula::library_leaf> leaves[6];      ///< library/smooth leaves of program[K]; empty as written
  std::vector<int> program_columns[6];               ///< per-order data columns when substituted or carrying leaves
  bool substituted = false;                          ///< true when compiled by substitution over the model graph
  std::function<formula::formula_program(int)> compile;  ///< compiles the program of orders 0 to K, called with K = 5
  std::function<formula::substituted_program(const std::vector<formula::graph_value>&, int root, int n_channels,
                                             int max_order, int min_order)>
      substitute;  ///< compiles a substituted program from the model graph
};

namespace detail_formula_node {

using exec = Kokkos::DefaultExecutionSpace;
using mem = exec::memory_space;
inline constexpr bool host_exec = Kokkos::SpaceAccessibility<Kokkos::HostSpace, mem>::accessible;

// Inverts the lexicographic packed position `pos` of a sorted k-tuple over n variables into out[0..k-1].
inline void unrank_sorted_tuple(int pos, int k, int n, int* out) {
  int t[5] = {0, 0, 0, 0, 0};
  for (int idx = 0;; ++idx) {
    if (idx == pos) {
      for (int j = 0; j < k; ++j) out[j] = t[j];
      return;
    }
    int u = k - 1;
    while (u >= 0 && t[u] == n - 1) --u;
    if (u < 0) return;
    ++t[u];
    for (int l = u + 1; l < k; ++l) t[l] = t[u];
  }
}

// Controls when the observed outer passes use the compiled unit program:
// 0 automatic, 1 never, 2 every order 3..5. Automatic: in a model with a smooth of a value, orders 3 and 4, on the host
// only when the two constants below allow it, otherwise the pass over the list of the entries of the smooth
// (detail/smooth_set.hpp), which compiles nothing;
// without such a smooth (benchmarks/engine_formula_routes.cpp), orders 3..5 on the run-time form of the node layer,
// otherwise order 5 only, since the chain rule is as fast at order 3 and, on some models, faster at order 4.
inline int unit_program_mode = 0;

// With a smooth of a value, the host takes the program from this many units on, and only when the unit reads at most
// this many linear predictors. Compiling takes longer the more instructions the program has, and these grow fast with
// the predictors. Measured at order 4 with 8 threads (benchmarks/engine_unit_program_rows.cpp): the units that repay the
// compilation in a fit of 8 passes are 11 to 16 for each instruction (3 to 6 with one thread), that is
//   c exp(-b t), 3 predictors, 1477 instructions, compiled in 0.2 s: about 2e4 units;
//   logistic curve with 4 parameters, 5 predictors, 12740 instructions, 2.7 s: about 1.5e5 units.
// Whole fits at 1e5 units, chain rule and program: 7.13 and 5.11 s for the first, 22.2 and 23.0 s for the second.
// So at 1e5 units the second loses at most a few per cent, and gains with more; with more predictors than it has, a fit
// could lose many seconds, and the chain rule stays.
inline constexpr int unit_program_smooth_rows = 100000;
inline constexpr int unit_program_smooth_predictors = 5;

inline bool wants_unit_program(bool smooth, bool runtime, int order, int units, int predictors) {
  if (order < 3 || order > 5) return false;
  if (unit_program_mode == 1) return false;
  if (unit_program_mode == 2) return true;
  constexpr bool on_host = Kokkos::SpaceAccessibility<Kokkos::HostSpace, exec::memory_space>::accessible;
  if (smooth)
    return order < 5 &&
           (!on_host || (units >= unit_program_smooth_rows && predictors <= unit_program_smooth_predictors));
  return runtime || order == 5;
}

struct program_data {
  const formula::formula_instruction* instructions = nullptr;
  const double* constants = nullptr;
  const int* columns = nullptr;
  const formula::library_leaf* leaves = nullptr;
  const int* param_directions = nullptr;  // unit program only: direction index of each parameter slot
  const formula::formula_output* outputs = nullptr;  // direct programs only: position is flat offset over directions
  const int* slot_of = nullptr;  // by flat offset over n inputs, orders 0..K; -1: zero; null: not compiled
  int n_instructions = 0;
  int n_constants = 0;
  int n_columns = 0;
  int n_leaves = 0;
  int n_params = 0;
  int n_outputs = 0;
  int directions = 0;  // number of variables over which direct outputs are laid out (E for a node, NB for a unit)
};

struct formula_data {
  int n_inputs = 0;
  bool direct = false;  // every input is a distinct direction of the node layer
  int input[formula_node_input_capacity] = {};
  program_data program[6];
};

struct formula_set {
  const formula_data* formula = nullptr;
  double* slots = nullptr;
  int* locks = nullptr;  // device only
  int threads = 0;
  std::size_t thread_stride = 0;
  std::size_t slot_stride = 1;  // slot j of thread t at slots[t * thread_stride + j * slot_stride]
};

struct unit_program_meta {
  bool active = false;
  int formula_index = -1;
  int directions[6] = {};         // NB for each compiled order K
  std::vector<int> param_dir[6];  // direction index of each parameter for each compiled order K
};

struct formula_storage {
  std::vector<formula_node_spec> orig_specs;  // specs as written by the user
  std::vector<formula_node_spec> specs;       // specs as run (including the unit program entry when active)
  std::vector<pointwise_node> nodes;          // model nodes, for on-demand graph builds
  std::vector<int> param_value;               // model param_value, for unit program builds
  std::vector<int> formula_roots;             // graph value index of each user formula
  unit_program_meta unit;
  int R = 0, smooth_node = -1;  // the first smooth
  std::vector<int> smooth_nodes;
  bool has_order5 = false;
  Kokkos::View<formula::formula_instruction*, mem> instructions;
  Kokkos::View<double*, mem> constants;
  Kokkos::View<formula::formula_output*, mem> outputs;
  Kokkos::View<formula::library_leaf*, mem> leaves;
  Kokkos::View<int*, mem> ints;
  Kokkos::View<formula_data*, mem> formulas;
  Kokkos::View<double*, mem> slots;
  Kokkos::View<int*, mem> locks;
  Kokkos::View<formula_set*, mem> set;
};

struct formula_slots {
  double* p;
  std::size_t stride;
  LAPLACE_HD double& operator[](int j) const {
    if constexpr (host_exec) {
      return p[j];
    } else {
      return p[static_cast<std::size_t>(j) * stride];
    }
  }
};

template <class T>
Kokkos::View<T*, mem> copy_to_mem(const char* label, const std::vector<T>& v) {
  Kokkos::View<T*, mem> d(label, v.size());
  if (!v.empty()) {
    auto h = Kokkos::create_mirror_view(d);
    for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
  }
  return d;
}

// Builds the value graph of a model from the user-written formula specs.
inline std::vector<formula::graph_value> model_graph(int R, const std::vector<int>& smooth_nodes, const std::vector<pointwise_node>& nodes,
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
inline int value_direction(int v, int R, const std::vector<int>& smooth_nodes) {
  if (v >= 0 && v < R) return v;
  for (std::size_t j = 0; j < smooth_nodes.size(); ++j)
    if (v == R + smooth_nodes[j]) return R + static_cast<int>(j);
  return -1;
}

// Substitutes a non-direct formula node into a direct program over the model's directions (predictors and,
// after them, the smooth nodes in their order). Keeps the original spec when the formula is already direct, has no
// substitute closure, depends on no direction, or depends on more than formula_node_input_capacity directions.
inline formula_node_spec substitute_formula(const std::vector<formula::graph_value>& graph, int R,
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

inline const formula_set* build_formula_set(const std::vector<formula_node_spec>& formulas, int R,
                                            const std::vector<int>& smooth_nodes, formula_storage& st, std::size_t free_bytes = 0) {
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

// the execution space whose thread index is read on the host; not exec itself, which has none on a device
using slot_exec = std::conditional_t<host_exec, exec, Kokkos::DefaultHostExecutionSpace>;

LAPLACE_HD int acquire_slots(const formula_set& s, int i) {
  if constexpr (host_exec) {
    (void)s, (void)i;
    return static_cast<int>(slot_exec::impl_hardware_thread_id());
  } else {
    int t = (i / 16) % s.threads;
    while (Kokkos::atomic_compare_exchange(&s.locks[t], 0, 1) != 0) t = (t + 1) % s.threads;
    Kokkos::load_fence();
    return t;
  }
}

LAPLACE_HD void release_slots(const formula_set& s, int t) {
  if constexpr (!host_exec) {
    Kokkos::store_fence();
    Kokkos::atomic_store(&s.locks[t], 0);
  } else {
    (void)s, (void)t;
  }
}

LAPLACE_HD formula_slots slots_for(const formula_set& s, int t) {
  return {s.slots + static_cast<std::size_t>(t) * s.thread_stride, s.slot_stride};
}

// Compiles missing formula programs needed by an outer pass of the given order: order 5 of the
// model's formula nodes (when order == 5, or order == 4 with a recursion) and the unit's log-density
// program of this order (when observed, the model has a unit_formula, and wants_unit_program holds).
// The formula_set that the view points at stays where it is and is overwritten, so every copy of the
// view and of the model sees the new programs.
template <class Model>
void prepare_formula_programs(const Model& m, int order, bool observed, std::size_t free_bytes = 0) {
  if (!m.formula_storage) return;
  formula_storage& st = *m.formula_storage;
  const bool need_order5 = !st.has_order5 && (order == 5 || (order == 4 && m.rec.n_series > 0));
  const bool need_unit =
      observed && st.unit.active && order >= 3 && order <= 5 &&
      wants_unit_program(st.smooth_node >= 0, row_runtime_layer(m.view), order, m.view.n, m.view.R) &&
      st.specs[static_cast<std::size_t>(st.unit.formula_index)].program[static_cast<std::size_t>(order)].max_order !=
          order;
  if (!need_order5 && !need_unit) return;

  if (need_order5) {
    std::vector<formula::graph_value> graph;
    for (std::size_t fi = 0; fi < st.orig_specs.size(); ++fi) {
      auto& f = st.specs[fi];
      if (f.program[5].max_order == 5) continue;
      if (f.substituted) {
        if (graph.empty()) graph = model_graph(st.R, st.smooth_nodes, st.nodes, st.orig_specs, true);
        auto sp = st.orig_specs[fi].substitute(graph, st.formula_roots[fi], 0, 5, 0);
        f.program[5] = std::move(sp.program);
        f.program_columns[5] = std::move(sp.data_column);
        f.leaves[5] = std::move(sp.leaves);
      } else {
        f.program[5] = f.compile(5);
      }
    }
  }

  if (need_unit) {
    auto graph = model_graph(st.R, st.smooth_nodes, st.nodes, st.orig_specs, false);
    formula::graph_value last;
    last.kind = formula::graph_value_kind::library;
    last.input = st.param_value;
    const int root = static_cast<int>(graph.size());
    graph.push_back(std::move(last));
    const int n_channels = st.smooth_node >= 0 ? order : 0;
    const int NB = st.R + n_channels;
    const auto* sub = &st.orig_specs[0].substitute;
    for (const auto& orig : st.orig_specs) {
      if (orig.substitute) {
        sub = &orig.substitute;
        break;
      }
    }
    if (*sub) {
      auto sp = (*sub)(graph, root, n_channels, order, 3);
      auto& uf = st.specs[static_cast<std::size_t>(st.unit.formula_index)];
      uf.program[static_cast<std::size_t>(order)] = std::move(sp.program);
      uf.program_columns[static_cast<std::size_t>(order)] = std::move(sp.data_column);
      uf.leaves[static_cast<std::size_t>(order)] = std::move(sp.leaves);
      st.unit.directions[order] = NB;
      st.unit.param_dir[order] = std::move(sp.direction);
    }
  }

  formula_storage next;
  next.orig_specs = st.orig_specs;
  next.nodes = st.nodes;
  next.param_value = st.param_value;
  next.formula_roots = st.formula_roots;
  next.unit = st.unit;
  build_formula_set(st.specs, st.R, std::vector<int>(st.smooth_nodes), next, free_bytes);
  Kokkos::deep_copy(st.set, next.set);
  next.set = st.set;
  st = std::move(next);
}

}  // namespace detail_formula_node

/**
 * \ingroup engine_nodes
 * \brief Returns the declaration of input `j` of a compiled formula node, on the host.
 *
 * Returns a default `node_input_declaration` with `linearity = node_linearity::linear` when no
 * order-2 output of `f.program[2]` involves parameter `j` in its sorted pair, and
 * `node_linearity::nonlinear` otherwise. Throws `std::invalid_argument` when `j` is outside
 * \f$[0, n)\f$, where \f$n = \f$ `f.input.size()`.
 *
 * \param f Formula node specification.
 * \param j Zero-based parameter index.
 * \return Input declaration for parameter `j`.
 * \see formula_node_spec, node_input_declaration, \ref engine
 */
inline node_input_declaration declare_formula_input(const formula_node_spec& f, int j) {
  const int n = static_cast<int>(f.input.size());
  if (j < 0 || j >= n)
    throw std::invalid_argument("declare_formula_input: input index " + std::to_string(j) + " outside [0, " +
                                std::to_string(n) + ")");
  node_input_declaration d;
  bool has_d2 = false;
  for (const auto& out : f.program[2].outputs) {
    if (out.order != 2) continue;
    int pair[5] = {};
    detail_formula_node::unrank_sorted_tuple(out.position, 2, n, pair);
    if (pair[0] == j || pair[1] == j) {
      has_d2 = true;
      break;
    }
  }
  if (!has_d2) d.linearity = node_linearity::linear;
  return d;
}

}  // namespace laplace::engine
