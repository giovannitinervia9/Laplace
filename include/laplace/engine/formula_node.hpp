#pragma once

// Compiled formula nodes for the engine's row kernels (laplace::engine): host specification,
// input linearity declaration, device-resident program buffers, and per-thread slot acquisition.

#include <laplace/engine/detail/runtime_chain_rule.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/formula/evaluate.hpp>
#include <laplace/formula/program.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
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
  std::array<formula::formula_program, 6> program;   ///< program[K]: orders 0 to K; program[5] may be empty
  std::function<formula::formula_program(int)> compile;  ///< compiles the program of orders 0 to K, called with K = 5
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

struct program_data {
  const formula::formula_instruction* instructions = nullptr;
  const double* constants = nullptr;
  const formula::formula_output* outputs = nullptr;  // direct formulas only: position is flat offset over E
  const int* slot_of = nullptr;  // by flat offset over n inputs, orders 0..K; -1: zero; null: not compiled
  int n_instructions = 0;
  int n_constants = 0;
  int n_outputs = 0;
};

struct formula_data {
  int n_inputs = 0;
  int n_columns = 0;
  int directions = 0;  // E = R + (smooth_node >= 0)
  bool direct = false;  // every input is a distinct direction of the node layer
  int input[formula_node_input_capacity] = {};
  const int* columns = nullptr;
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

struct formula_storage {
  std::vector<formula_node_spec> specs;  // the host specifications, for the program of order 5
  int R = 0, smooth_node = -1;
  bool has_order5 = false;
  Kokkos::View<formula::formula_instruction*, mem> instructions;
  Kokkos::View<double*, mem> constants;
  Kokkos::View<formula::formula_output*, mem> outputs;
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

inline const formula_set* build_formula_set(const std::vector<formula_node_spec>& formulas, int R, int smooth_node,
                                            formula_storage& st, std::size_t free_bytes = 0) {
  if (formulas.empty()) {
    st = formula_storage{};
    return nullptr;
  }
  const int E = R + (smooth_node >= 0 ? 1 : 0);
  auto direction_of = [&](int v) -> int {
    if (v >= 0 && v < R) return v;
    if (smooth_node >= 0 && v == R + smooth_node) return E - 1;
    return -1;
  };

  std::vector<formula::formula_instruction> all_ins;
  std::vector<double> all_con;
  std::vector<formula::formula_output> all_out;
  std::vector<int> all_ints;

  struct prog_offsets {
    std::size_t ins_off = 0, con_off = 0, out_off = 0, so_off = 0;
    int n_ins = 0, n_con = 0, n_out = 0;
  };
  struct form_offsets {
    std::size_t col_off = 0;
    int n_inputs = 0, n_columns = 0;
    bool direct = false;
    int input[formula_node_input_capacity] = {};
    prog_offsets prog[6];
  };
  std::vector<form_offsets> foffs(formulas.size());

  int max_slots = 0;
  for (std::size_t fi = 0; fi < formulas.size(); ++fi) {
    const auto& f = formulas[fi];
    auto& fo = foffs[fi];
    const int n = static_cast<int>(f.input.size());
    const int nc = static_cast<int>(f.data_column.size());
    fo.n_inputs = n;
    fo.n_columns = nc;

    int dir[formula_node_input_capacity] = {};
    bool direct = true;
    for (int j = 0; j < n; ++j) {
      fo.input[j] = f.input[static_cast<std::size_t>(j)];
      dir[j] = direction_of(fo.input[j]);
      if (dir[j] < 0) direct = false;
      for (int l = 0; l < j && direct; ++l)
        if (dir[l] == dir[j]) direct = false;
    }
    fo.direct = direct;

    fo.col_off = all_ints.size();
    for (int col : f.data_column) all_ints.push_back(col);

    for (int K = 0; K <= 5; ++K) {
      const auto& pg = f.program[static_cast<std::size_t>(K)];
      auto& po = fo.prog[K];
      if (pg.n_slots > max_slots) max_slots = pg.n_slots;

      po.ins_off = all_ins.size();
      po.n_ins = static_cast<int>(pg.instructions.size());
      all_ins.insert(all_ins.end(), pg.instructions.begin(), pg.instructions.end());

      po.con_off = all_con.size();
      po.n_con = static_cast<int>(pg.constants.size());
      all_con.insert(all_con.end(), pg.constants.begin(), pg.constants.end());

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
  st.ints = copy_to_mem("laplace::engine::formula_ints", all_ints);

  st.formulas = Kokkos::View<formula_data*, mem>("laplace::engine::formula_data", formulas.size());
  auto hf = Kokkos::create_mirror_view(st.formulas);
  for (std::size_t fi = 0; fi < formulas.size(); ++fi) {
    const auto& fo = foffs[fi];
    formula_data fd{};
    fd.n_inputs = fo.n_inputs;
    fd.n_columns = fo.n_columns;
    fd.directions = E;
    fd.direct = fo.direct;
    for (int j = 0; j < fo.n_inputs; ++j) fd.input[j] = fo.input[j];
    fd.columns = fo.n_columns > 0 ? st.ints.data() + fo.col_off : nullptr;
    for (int K = 0; K <= 5; ++K) {
      const auto& po = fo.prog[K];
      auto& pd = fd.program[K];
      pd.instructions = po.n_ins > 0 ? st.instructions.data() + po.ins_off : nullptr;
      pd.constants = po.n_con > 0 ? st.constants.data() + po.con_off : nullptr;
      pd.outputs = po.n_out > 0 ? st.outputs.data() + po.out_off : nullptr;
      pd.slot_of = formulas[fi].program[K].max_order == K ? st.ints.data() + po.so_off : nullptr;
      pd.n_instructions = po.n_ins;
      pd.n_constants = po.n_con;
      pd.n_outputs = po.n_out;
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

  st.R = R, st.smooth_node = smooth_node;
  st.has_order5 = true;
  for (const auto& f : formulas) st.has_order5 = st.has_order5 && f.program[5].max_order == 5;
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

LAPLACE_HD int acquire_slots(const formula_set& s, int i) {
  if constexpr (host_exec) {
    (void)s, (void)i;
    return static_cast<int>(exec::impl_hardware_thread_id());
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

// Compiles the programs of order 5 of m's formulas on their first use (called by the outer pass of order 5, and
// by the one of order 4 with a recursion). The
// formula_set that the view points at stays where it is and is overwritten, so every copy of the view and of the model
// sees the new programs.
template <class Model>
void build_formula_order5(const Model& m, std::size_t free_bytes = 0) {
  if (!m.formula_storage || m.formula_storage->has_order5) return;
  formula_storage& st = *m.formula_storage;
  for (auto& f : st.specs)
    if (f.program[5].max_order != 5) f.program[5] = f.compile(5);
  formula_storage next;
  build_formula_set(st.specs, st.R, st.smooth_node, next, free_bytes);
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
