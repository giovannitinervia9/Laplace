#pragma once

// A model as data for the row kernels (laplace::engine; plan, sections 7.8
// and 7.9): the response, the weights, the stored design rows of the linear
// nodes (row_design.hpp), the nonlinear pointwise nodes (pointwise_node.hpp)
// and which value feeds each parameter of the distrib.
//
// Values of a unit are numbered: the R linear predictors 0, ..., R - 1, then
// the output of node k as value R + k. The nodes are listed in an order in
// which every input is an earlier value, so one walk evaluates them.
//
// Coordinates: x = (the n_global global ones, then for each grouping k its
// n_groups_k blocks of width_k), the first grouping given by group, n_groups
// and group_width and the further ones, crossed with it, by crossed. A unit
// reads the global coordinates and, in each grouping, those of its own group
// only. With one grouping the Hessian is an arrowhead: a dense global block,
// one square block per group and the cross blocks between a group and the
// globals. With several, the groups of two groupings that share a unit are
// coupled too: one block of width_l x width_k for each such pair of groups.
//
// The information is stored in that layout (information_position): the
// global block by rows of its lower triangle; for each grouping, group after
// group, the square block by rows of its lower triangle and the cross block
// with the globals by rows; then for each pair of groupings (l < k) the
// blocks of the pairs of groups met, by rows (the coordinate of l first).
// With one grouping this is the arrowhead layout of earlier versions.
//
// build_row_model sorts the units by their tuple of groups (keeping the order
// within a tuple), cuts them into blocks of at most rows_per_block units of
// one tuple, rewrites every coefficient as a local slot of the block (the
// global coordinate itself, then the slots of each grouping in order) and
// copies everything to the device. The support of a value (the predictors it
// depends on) is set by the chain rule (predictor_tensor.hpp). A block
// accumulates in its local slots and adds its sums once.
//
// Where a block's sums live: on the thread's stack, in arrays of the fixed
// sizes row_stack_local_capacity (and, in the outer passes,
// row_outer_stack_local_capacity and row_outer_stack_direction_capacity),
// when the model's local slots and outer directions fit them; otherwise in a
// buffer of run-time size per thread, in a device buffer held by the model
// (row_model_view::scratch_buffer, row_accumulator_route). The route is chosen on the host from the model's
// sizes. A model whose buffers would not fit the device's memory is refused
// with the bytes it needs (row_model_spec::scratch_memory_limit).

#include <laplace/core/config.hpp>
#include <laplace/core/device_stack.hpp>
#include <laplace/engine/detail/runtime_layer_sizes.hpp>
#include <laplace/engine/formula_node.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/recursion_model.hpp>
#include <laplace/engine/detail/latent_class_model.hpp>
#include <laplace/engine/detail/smooth_set.hpp>
#include <laplace/engine/row_design.hpp>
#include <laplace/formula/compile_formula.hpp>

#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_model_spec
 * \brief Largest number of linear predictors of a unit with one response. The node layer has compile-time forms for
 *        \f$R = 1, \dots, 4\f$; a model with more runs its run-time form on the scratch route, bounded in practice
 *        by the scratch its unit tensors need (row_block_scratch_bytes()).
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_predictor_capacity = 32;
/**
 * \ingroup engine_model_spec
 * \brief Largest number of linear predictors of a unit whose response is a vector. Its natural parameters and its nodes
 *        have no limit of their own: beyond row_param_capacity, row_node_capacity or row_predictor_capacity the model
 *        keeps them in memory of its own (row_model_view::has_wide_layer).
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_vector_predictor_capacity = 250;  // a direction of a unit value is an unsigned char
/**
 * \ingroup engine_model_spec
 * \brief Largest number of pointwise nodes of a model with one response.
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_node_capacity = 8;
static_assert(row_node_capacity <= detail_smooths::smooth_set_capacity, "a smooth_set holds one smooth per node");
/**
 * \ingroup engine_model_spec
 * \brief Largest number of values of a unit (`row_predictor_capacity + row_node_capacity`).
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_value_capacity = row_predictor_capacity + row_node_capacity;
/**
 * \ingroup engine_model_spec
 * \brief Largest number of natural parameters of a law of one response.
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_param_capacity = 32;
static_assert(row_value_capacity <= 127, "row_model_view::param_value holds value indices as signed char");
/**
 * \ingroup engine_model_spec
 * \brief Largest number of data fields of a distribution supported by the row kernels
 *        (distrib::distrib_n_data()).
 * \see row_model_spec, \ref engine
 */
inline constexpr int row_data_capacity = 4;
/**
 * \ingroup engine_model_spec
 * \brief Largest number of groupings of a model (the first and those crossed with it).
 * \see row_model_spec, row_grouping, \ref engine
 */
inline constexpr int row_grouping_capacity = 4;
/**
 * \ingroup engine_model_spec
 * \brief Largest number of local coordinate slots of a block (`n_global` plus the width of every grouping) whose
 *        sums the row kernels keep on the thread's stack; a block with more takes the scratch route.
 * \see row_accumulator_route, row_block_scratch_bytes(), build_row_model(), \ref engine
 */
inline constexpr int row_stack_local_capacity = 32;

/**
 * \ingroup engine_model_spec
 * \brief Where a kernel keeps the sums of a block: on the thread's stack, in arrays of fixed capacity, or in a
 *        buffer of the block's own size per thread in Kokkos team scratch memory of level 1.
 * \see row_stack_local_capacity, row_block_scratch_bytes(), row_scratch_team_size(), \ref engine
 */
enum class row_accumulator_route : int { stack = 0, scratch = 1 };

/**
 * \ingroup engine_model_spec
 * \brief Selects what quantity a row kernel evaluates.
 *
 * Each value computes the requested quantity and no higher-order node derivatives:
 * `value` (\f$f\f$, order 0), `gradient` (also \f$\nabla f\f$, order 1),
 * `observed_information` (also the observed Hessian \f$\nabla^2 f\f$, order 2), and
 * `expected_information` (also \f$\sum_i w_i J_i^\top I(\theta_i) J_i\f$, order 1), and
 * `complete_data_information` (also the complete-data information of a latent class per group,
 * \f$\sum_g \sum_k p_{gk} (-\nabla^2 A_{gk})\f$, see \ref engine_latent_class; refused on other models).
 *
 * \see assemble_rows(), assemble_row_model(), \ref engine
 */
enum class row_quantity : int {
  value = 0,
  gradient = 1,
  observed_information = 2,
  expected_information = 3,
  complete_data_information = 4
};

/**
 * \ingroup engine_model_spec
 * \brief A grouping crossed with the first one of a row_model_spec: the group of each unit, the number of groups and their width.
 * \see row_model_spec, design_crossed_effect(), \ref engine
 */
struct row_grouping {
  std::vector<int> group;  ///< group of each unit in \f$[0, G)\f$
  int n_groups = 0;        ///< \f$G\f$
  int width = 0;           ///< coordinates of one group
  int block = -1;          ///< \f$-1\f$: the grouping owns its coordinates; \f$k \ge 0\f$: it reads those of grouping \f$k\f$ (0 the first, an earlier one that owns its coordinates, with the same `n_groups` and `width`) through its own map
};

/**
 * \ingroup engine_model_spec
 * \brief The distrib a model holds: the bytes of one instance and its type.
 *
 * Made by make_row_distrib_instance(). The row kernels build each unit's law from it
 * (distrib::distrib_at_unit()), so it carries what a law holds beyond its parameters and per-unit data:
 * a map, truncation bounds, atom points, held values. Empty means `D{}`, which is allowed only for a distrib built
 * as the aggregate of its parameters and data fields; one that declares `at_unit()` is refused without it.
 * \see make_row_distrib_instance(), row_model_spec, \ref engine
 */
struct row_distrib_instance {
  std::vector<unsigned char> bytes;  ///< the instance's object representation, empty for `D{}` (aggregate distribs only)
  std::size_t type_hash = 0;         ///< `typeid(D).hash_code()`, checked against the distrib the model names
  /// The law's own check of the units' records, or `nullptr`: law, units, doubles of a record, records, number of each
  /// record's unit. It throws what the law refuses; build_row_model() calls it.
  void (*check_records)(const void*, int, int, const double*, const int*) = nullptr;
};

/**
 * \ingroup engine_model_spec
 * \brief The distrib instance a model holds, from a law built on the host.
 *
 * A law that is not trivially copyable is refused at compile time: the instance is copied by value into
 * the kernels.
 * \tparam D Distribution type.
 * \param law The instance (for example `distrib::truncated(gaussian1_distrib{0, 1}, 0, inf)`); its
 *            parameters are ignored, every unit's are the model's.
 * \return The instance's bytes and type.
 * \see row_distrib_instance, \ref engine
 */
template <class D>
row_distrib_instance make_row_distrib_instance(const D& law) {
  static_assert(std::is_trivially_copyable_v<D>,
                "a distrib held by a row model is copied by value into the kernels and must be trivially copyable");
  row_distrib_instance r;
  r.bytes.resize(sizeof(D));
  std::memcpy(r.bytes.data(), static_cast<const void*>(&law), sizeof(D));
  r.type_hash = typeid(D).hash_code();
  if constexpr (requires { law.check_records(0, 0, nullptr, nullptr); })
    r.check_records = [](const void* l, int n, int size, const double* record, const int* unit) {
      static_cast<const D*>(l)->check_records(n, size, record, unit);
    };
  return r;
}

/**
 * \ingroup engine_model_spec
 * \brief The kind of a coordinate chart: the bijector whose inverse map gives the model coordinates.
 */
enum class row_chart_kind : int { pacf_ar = 0 };

/**
 * \ingroup engine_model_spec
 * \brief A coordinate chart: q local slots whose model coordinates x are the inverse map h(y) of free coordinates y.
 *
 * `slots` are local slots of a block (row_model_view::n_local()), in the chart's order: x_1 .. x_q. All of them are
 * global slots (below `n_global`: one instance) or all slots of one grouping that owns its coordinates (one instance
 * per group of that grouping).
 */
struct row_coordinate_chart {
  row_chart_kind kind = row_chart_kind::pacf_ar;  ///< the bijector
  std::vector<int> slots;                          ///< local slots, in the chart's order
};

/**
 * \ingroup engine_model_spec
 * \brief One instance of a coordinate chart in a built model: its kind and its q model coordinates.
 */
struct row_chart_instance {
  row_chart_kind kind = row_chart_kind::pacf_ar;
  int chart = 0;                  ///< index in row_model_spec::charts
  std::vector<int> coordinates;   ///< the q model coordinates, in the chart's order
};

/**
 * \ingroup engine_model_spec
 * \brief Host specification of a model for build_row_model().
 *
 * Collects the response `y`, optional observation weights and offsets, global and group coordinate
 * layout, fixed-width design blocks, data columns, topologically ordered `pointwise_node` entries,
 * parameter value indices `param_value`, and the distribution index `distrib` into a `distrib_list`.
 *
 * \see build_row_model(), row_model, design_group_effect(), \ref engine
 */
struct row_model_spec {
  int n_predictors = 1;                         ///< \f$R\f$
  std::vector<double> y;                        ///< response, \f$n d\f$ values, `response_dimension` per unit
  std::vector<double> weight;                   ///< \f$n\f$, or empty for 1
  std::vector<std::vector<double>> offset;      ///< per predictor, \f$n\f$ each, or empty for 0
  int n_global = 0;                             ///< global coordinates
  std::vector<int> group;                       ///< group of each unit in \f$[0, G)\f$, or empty
  int n_groups = 0, group_width = 0;            ///< \f$G\f$ and the coordinates of one group; the width may be 0 with a latent class per group
  std::vector<row_grouping> crossed;            ///< further groupings; those with `block == -1` own coordinates after the first grouping's
  std::vector<design_entries> design;
  std::vector<std::vector<double>> data_column; ///< columns read by the nodes, \f$n\f$ each
  std::vector<pointwise_node> nodes;
  std::vector<smooth_of_value_block> smooths;   ///< the blocks of the `smooth_of_value` nodes, one per node and in the order of the nodes
  std::vector<formula_node_spec> formulas;      ///< specifications of the model's `formula` nodes, indexed by pointwise_node::formula
  std::vector<int> param_value;                 ///< the value that feeds each parameter of the distrib
  int response_value = -1;                      ///< the value that feeds the distrib's response (a node's output), or -1 for the data y
  int contribution_value = -1;                  ///< a value added to every unit's log-density (the log Jacobian of a transformed response), or -1 for none; needs response_value
  std::vector<int> distrib_data;                ///< the data column that feeds each data field of the distrib
  int distrib = 0;                              ///< index of the distrib in the dispatch list (row_kernels.hpp)
  row_distrib_instance distrib_instance;        ///< the distrib held by the model (make_row_distrib_instance()), or empty for D{} (aggregate distribs only)
  std::size_t scratch_memory_limit = 0;         ///< a number of bytes: what the buffers of the scratch route (row_accumulator_route) may take on the device; 0, the default, means the device's free memory less \f$8N^2\f$ bytes, 170 MB and 10 per cent on a CUDA device, and no bound on the host or on another device, whose free memory is not read
  double device_stack_memory_share = 0.25;     ///< on a CUDA device, the share of the device's memory (free memory plus the stack already reserved) that an outer pass's stack frames may take over the resident threads; a pass whose frame needs more runs on the scratch route. 0 sends every outer pass on a device to the scratch route; the host ignores it
  row_reduction reduction;                      ///< how the units combine: a sum (default) or a recursion along series
  int latent_classes = 0;                       ///< \f$K\f$, with `reduction.kind` row_reduction_kind::log_sum_exp: a latent class per group of `group`
  bool force_position_table = false;            ///< lay out the information through the position table even when no grouping reads another's block (for tests)
  std::vector<row_coordinate_chart> charts;    ///< coordinate charts (coordinate_chart.hpp): empty for none
  int response_dimension = 1;                   ///< \f$d\f$, the numbers in one unit's response: unit \f$i\f$ reads `y[i * d .. i * d + d - 1]`; above 1 with a multivariate distrib, where a NaN in `y` is a missing component (an infinite value is not)
};

/**
 * \ingroup engine_model_spec
 * \brief Builds a width-1 design block for a group-level coordinate.
 *
 * Unit \f$i\f$ contributes `v[i]` to linear predictor `predictor` at coordinate
 * `m.n_global + m.group[i] * m.group_width + j`. Requires `m.group` to be populated. Runs on the host.
 *
 * \param m Model specification carrying `n_global`, `group`, and `group_width`.
 * \param predictor Index of the linear predictor \f$r\f$ fed by this group effect.
 * \param v Design values of length \f$n\f$.
 * \param j Within-group coordinate index, \f$0 \le j < d_{\mathrm{grp}}\f$ (`group_width`).
 * \return A width-1 design_entries block referencing each unit's own group coordinate.
 *
 * \see design_entries, row_model_spec, \ref engine
 */
inline design_entries design_group_effect(const row_model_spec& m, int predictor, const std::vector<double>& v,
                                          int j) {
  design_entries d;
  d.predictor = predictor;
  d.value = v;
  d.coefficient.resize(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) d.coefficient[i] = m.n_global + m.group[i] * m.group_width + j;
  return d;
}

/**
 * \ingroup engine_model_spec
 * \brief Compiles a formula expression and appends a `formula` node to `s`, returning its value index.
 *
 * `s.n_predictors` must be set before calling this function. Each entry of `params` pairs a parameter
 * name in `formula` with a model value index (a linear predictor or the output of an earlier node);
 * each entry of `data` pairs a data name in `formula` with a column index in `s.data_column`. The
 * formula is evaluated as written. `formula::compile_formula` compiles its programs for the derivative
 * orders 0 through 4 here, and the one for order 5 when an outer pass of order 5, or of order 4
 * with a recursion, first runs on the model.
 * Any program calling this function must link `Laplace::formula`.
 *
 * Throws `std::invalid_argument` if `params.size()` exceeds `formula_node_input_capacity` (8) or if
 * `formula::compile_formula` rejects the formula.
 *
 * \param s Model specification to append the formula node to.
 * \param formula Formula expression text.
 * \param params Pairs `(name, value_index)` for the formula's parameters.
 * \param data Optional pairs `(name, data_column_index)` for the formula's data columns.
 * \return Value index of the appended node (`s.n_predictors + s.nodes.size() - 1`).
 * \see formula_node_spec, formula_node_input_capacity, pointwise_node_kind::formula, \ref engine
 */
inline int add_formula_node(row_model_spec& s, const std::string& formula,
                            const std::vector<std::pair<std::string, int>>& params,
                            const std::vector<std::pair<std::string, int>>& data = {}) {
  if (static_cast<int>(params.size()) > formula_node_input_capacity)
    throw std::invalid_argument("add_formula_node: the formula has " + std::to_string(params.size()) +
                                " parameters; a node reads at most " + std::to_string(formula_node_input_capacity) +
                                " values");
  formula_node_spec spec;
  spec.text = formula;
  std::vector<std::string> names, data_names;
  names.reserve(params.size());
  spec.input.reserve(params.size());
  for (const auto& [name, val] : params) {
    names.push_back(name);
    spec.input.push_back(val);
  }
  data_names.reserve(data.size());
  spec.data_column.reserve(data.size());
  for (const auto& [name, col] : data) {
    data_names.push_back(name);
    spec.data_column.push_back(col);
  }
  spec.param_names = names;
  spec.data_names = data_names;
  spec.compile = [formula, names, data_names](int K) { return formula::compile_formula(formula, names, data_names, K); };
  spec.substitute = [](const std::vector<formula::graph_value>& graph, int root, int n_channels, int max_order,
                       int min_order) {
    return formula::compile_substituted(graph, root, n_channels, max_order, min_order);
  };
  for (int K = 0; K <= 4; ++K) spec.program[static_cast<std::size_t>(K)] = spec.compile(K);
  const int idx = static_cast<int>(s.formulas.size());
  s.formulas.push_back(std::move(spec));
  pointwise_node nd;
  nd.kind = pointwise_node_kind::formula;
  nd.formula = idx;
  s.nodes.push_back(nd);
  return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
}

/**
 * \ingroup engine_model_spec
 * \brief The first coordinate of the groups of grouping `k` (0 the first grouping, \f$k \ge 1\f$ `m.crossed[k - 1]`).
 * \param m Model specification.
 * \param k Grouping.
 * \return `n_global` plus the coordinates of the earlier groupings that own their coordinates, or the block owner's first coordinate when `k` has `block >= 0`.
 * \see design_crossed_effect(), \ref engine
 */
inline int grouping_first_coordinate(const row_model_spec& m, int k) {
  if (k > 0 && m.crossed[k - 1].block >= 0) return grouping_first_coordinate(m, m.crossed[k - 1].block);
  int c = m.n_global + (k > 0 ? m.n_groups * m.group_width : 0);
  for (int l = 1; l < k; ++l)
    if (m.crossed[l - 1].block < 0) c += m.crossed[l - 1].n_groups * m.crossed[l - 1].width;
  return c;
}

/**
 * \ingroup engine_model_spec
 * \brief Builds a width-1 design block for a coordinate of a crossed grouping.
 *
 * Unit \f$i\f$ contributes `v[i]` to linear predictor `predictor` at coordinate `j` of its group in
 * grouping `k` (\f$k \ge 1\f$, `m.crossed[k - 1]`), in grouping `k`'s own block when `block == -1` or
 * in the block of `m.crossed[k - 1].block` when `block >= 0`. Runs on the host.
 *
 * \param m Model specification.
 * \param k Grouping, \f$1 \le k \le\f$ `m.crossed.size()`.
 * \param predictor Index of the linear predictor fed.
 * \param v Design values of length \f$n\f$.
 * \param j Within-group coordinate index.
 * \return A width-1 design_entries block.
 * \see design_group_effect(), row_grouping, \ref engine
 */
inline design_entries design_crossed_effect(const row_model_spec& m, int k, int predictor, const std::vector<double>& v,
                                            int j) {
  const auto& gr = m.crossed.at(k - 1);
  const int first = grouping_first_coordinate(m, k);
  design_entries d;
  d.predictor = predictor;
  d.value = v;
  d.coefficient.resize(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) d.coefficient[i] = first + gr.group[i] * gr.width + j;
  return d;
}

/**
 * \ingroup engine_model_spec
 * \brief Device-space representation of a built model, copied by value into row kernels.
 *
 * Holds Kokkos Views in `Kokkos::DefaultExecutionSpace::memory_space` for the sorted units, block
 * boundaries and groups, local-slot design indices, and copied `pointwise_node` and `param_value`
 * arrays, with the layout of the information (information_position()).
 *
 * \see row_model, build_row_model(), assemble_rows(), \ref engine
 */
struct row_model_view {
  using exec = Kokkos::DefaultExecutionSpace;
  using mem = exec::memory_space;
  using dview = Kokkos::View<double*, mem>;
  using iview = Kokkos::View<int*, mem>;
  using d2view = Kokkos::View<double**, Kokkos::LayoutRight, mem>;
  using i2view = Kokkos::View<int**, Kokkos::LayoutRight, mem>;
  /// The pairs \f$(l, k)\f$, \f$l < k\f$, of groupings.
  static constexpr int pair_capacity = row_grouping_capacity * (row_grouping_capacity - 1) / 2;

  int n = 0, R = 1, P = 0, n_nodes = 0, width = 0;
  int n_global = 0, n_groups = 0, group_width = 0, n_blocks = 0;  ///< n_groups, group_width: the first grouping's
  int n_groupings = 0;                                           ///< 0 without groups
  int grouping_groups[row_grouping_capacity] = {};               ///< groups each grouping owns (0 for one that reads another's block)
  int grouping_width[row_grouping_capacity] = {};                ///< coordinates of one group
  int grouping_coordinate[row_grouping_capacity] = {};           ///< its first coordinate
  int grouping_slot[row_grouping_capacity] = {};                 ///< its first local slot
  int grouping_information[row_grouping_capacity] = {};          ///< its first position in the information
  int pair_information[pair_capacity] = {};                      ///< first position of each pair of groupings
  int information_size = 0;                                       ///< total number of entries in the information layout
  bool has_position_table = false;  ///< the information's positions come from position_table, not from the arithmetic layout
  i2view position_table;            ///< blocks \f$\times L(L+1)/2\f$: the position of the local pair \f$(r, c)\f$, \f$r \ge c\f$, at \f$r(r+1)/2 + c\f$; \f$-1\f$ when a slot is unused
  bool has_weight = false, has_offset = false;
  bool has_response = false;      ///< the distrib's response is the value param_value[P], not the data y
  bool has_contribution = false;  ///< the value param_value[P + 1] is added to every unit's log-density, by the node layer
  bool has_wide_layer = false;  ///< the parameters' values and the nodes are in row_model::wide_layer, not in `param_value` and `nodes`: a vector response beyond the capacities of one response
  bool has_missing = false;  ///< whether `unit_record` held a NaN, a missing component of a vector response, when the model was built; the response of a built model is not replaced, so a new response needs a new model
  int unit_record_size = 1;  ///< doubles of a unit's record: the response, then the distrib's data fields
  d2view unit_record;        ///< \f$n \times\f$ unit_record_size, LayoutRight: unit \f$i\f$'s record is contiguous
  dview weight;
  d2view offset;        ///< \f$n \times R\f$
  d2view design_value;  ///< \f$n \times W\f$
  i2view design_slot;   ///< \f$n \times W\f$: local slot, \f$-1\f$ for none
  iview entry_predictor;///< \f$W\f$
  d2view data;          ///< \f$n \times C\f$
  iview block_begin, block_end;
  i2view block_groups;  ///< blocks \f$\times\f$ groupings: the group of the block's units in each grouping
  i2view block_pairs;   ///< blocks \f$\times\f$ pairs: the index of its pair of groups in each pair of groupings
  pointwise_node nodes[row_node_capacity];
  smooth_of_value_block smooth{};  ///< the block of the first `smooth_of_value` node on the device, with B-spline knots pointing at `row_model::smooth_knots`
  int smooth_node = -1;  ///< index of the first `smooth_of_value` node in `nodes`, or `-1` when the model has none
  int n_smooths = 0;     ///< the `smooth_of_value` nodes of the model
  const detail_smooths::smooth_set* smooths = nullptr;       ///< the smooths on the device: of a model with several, and in the outer passes of one that run over the list of its entries; else null
  const detail_smooths::smooth_set* host_smooths = nullptr;  ///< their sizes and blocks on the host (the knots stay on the device), or null
  const detail_formula_node::formula_set* formulas = nullptr;  ///< device formula programs and slot buffer, or null when the model has no formula node
  int unit_formula = -1;  ///< index in formulas of the unit's log-density programs, or -1 for none
  // signed char: a value index is below row_value_capacity (40); with int the 32 entries made every kernel's copy of
  // the view 104 bytes larger than with 6, and the gradient route of benchmarks/engine_scale one 7 per cent slower
  // With has_wide_layer the same 32 bytes hold the addresses of the layer that the model owns, so the view does not grow.
  struct wide_layer_view {
    const int* param_value;
    const pointwise_node* nodes;
    const int* host_param_value;
    const pointwise_node* host_nodes;
  };
  union {
    signed char param_value[row_param_capacity] = {};
    wide_layer_view wide;
  };
  /// The scratch route's buffers (row_accumulator_route::scratch): one slot of a block's sums per thread that
  /// holds one, grown on the host by the launch that needs more and never shrunk; freed with this view, so a
  /// model's device memory goes when the model goes. Empty until the first launch on the scratch route.
  mutable dview scratch_buffer;
  double device_stack_memory_share = 0.25;  ///< row_model_spec::device_stack_memory_share
  std::size_t scratch_memory_limit = 0;     ///< row_model_spec::scratch_memory_limit
  /// The route the last outer pass took (assemble_outer_rows decides it at the launch, from the kernel's frame on a
  /// device); stack until a pass runs.
  mutable row_accumulator_route outer_route_taken = row_accumulator_route::stack;
  /// The coordinates whose entries of T[v_a] and T[v_a, v_b] the running outer pass may leave at zero (not 0: may be
  /// left out), length N; empty: none. Set by assemble_outer_row_model() for the length of its call.
  mutable Kokkos::View<const int*, mem> outer_left_out;

  /**
   * \ingroup engine_model_spec
   * \brief The value read by a parameter of the law, wherever the model keeps it.
   * \param j Parameter.
   * \return Index of the value: a linear predictor below `R`, then the nodes.
   */
  LAPLACE_HD int parameter_value(int j) const {
    if (!has_wide_layer) return param_value[j];
    KOKKOS_IF_ON_HOST((return wide.host_param_value[j];))
    KOKKOS_IF_ON_DEVICE((return wide.param_value[j];))
  }
  /**
   * \ingroup engine_model_spec
   * \brief A node, wherever the model keeps it.
   * \param k Node.
   * \return The node.
   */
  LAPLACE_HD const pointwise_node& node(int k) const {
    if (!has_wide_layer) return nodes[k];
    KOKKOS_IF_ON_HOST((return wide.host_nodes[k];))
    KOKKOS_IF_ON_DEVICE((return wide.nodes[k];))
  }

  /**
   * \ingroup engine_model_spec
   * \brief Number of the distrib's inputs in the node layer: \f$P\f$, or \f$P + 1\f$ with a response through a
   *        node (the response). The contribution value is not an input: the layer adds its derivatives to the
   *        unit's tensors after the distrib's chain rule.
   * \return The inputs that the chain rule composes.
   */
  LAPLACE_HD int n_inputs() const { return P + (has_response ? 1 : 0); }

  /**
   * \ingroup engine_model_spec
   * \brief The index of the pair of groupings \f$(l, k)\f$, \f$l < k\f$.
   * \param l First grouping.
   * \param k Second grouping.
   * \return Index in \f$[0,\f$ pair_capacity\f$)\f$.
   */
  LAPLACE_HD static int pair_index(int l, int k) { return k * (k - 1) / 2 + l; }
  /**
   * \ingroup engine_model_spec
   * \brief Number of local coordinate slots per block (`n_global` plus every grouping's width).
   * \return Local slot count \f$L\f$.
   */
  LAPLACE_HD int n_local() const {
    int L = n_global;
    for (int k = 0; k < n_groupings; ++k) L += grouping_width[k];
    return L;
  }
  /**
   * \ingroup engine_model_spec
   * \brief The grouping of a local slot.
   * \param s Local slot, at least `n_global`.
   * \return The grouping \f$k\f$ whose slots hold `s`.
   */
  LAPLACE_HD int slot_grouping(int s) const {
    int k = 0;
    while (k + 1 < n_groupings && s >= grouping_slot[k + 1]) ++k;
    return k;
  }
  /**
   * \ingroup engine_model_spec
   * \brief Maps local slot \f$s\f$ of block \f$b\f$ to its global coordinate index.
   * \param s Local slot index in \f$[0, L)\f$, where \f$L = \f$ `n_local()`.
   * \param b Block.
   * \return Global coordinate index in \f$[0, N)\f$, where \f$N = \f$ `n_coordinates()`.
   */
  LAPLACE_HD int global_index(int s, int b) const {
    if (s < n_global) return s;
    const int k = slot_grouping(s);
    return grouping_coordinate[k] + block_groups(b, k) * grouping_width[k] + (s - grouping_slot[k]);
  }
  /**
   * \ingroup engine_model_spec
   * \brief The position in the information of the entry \f$(r, c)\f$, \f$r \ge c\f$, of the local slots of block \f$b\f$.
   * \param b Block.
   * \param r Local slot of the row.
   * \param c Local slot of the column, \f$c \le r\f$.
   * \return Position in \f$[0,\f$ `information_size`\f$)\f$, or \f$-1\f$ when `r` or `c` is a slot left unused (position table only).
   */
  LAPLACE_HD int information_position(int b, int r, int c) const {
    if (has_position_table) return position_table(b, r * (r + 1) / 2 + c);
    if (r < n_global) return r * (r + 1) / 2 + c;
    const int k = slot_grouping(r), j = r - grouping_slot[k], w = grouping_width[k];
    const int start = grouping_information[k] + block_groups(b, k) * (w * (w + 1) / 2 + w * n_global);
    if (c < n_global) return start + w * (w + 1) / 2 + j * n_global + c;
    const int l = slot_grouping(c), jl = c - grouping_slot[l];
    if (l == k) return start + j * (j + 1) / 2 + jl;
    const int p = pair_index(l, k);
    return pair_information[p] + block_pairs(b, p) * grouping_width[l] * w + jl * w + j;
  }
  /**
   * \ingroup engine_model_spec
   * \brief Total number of model coordinates.
   * \return Coordinate count \f$N\f$.
   */
  LAPLACE_HD int n_coordinates() const {
    int N = n_global;
    for (int k = 0; k < n_groupings; ++k) N += grouping_groups[k] * grouping_width[k];
    return N;
  }
};

/**
 * \ingroup engine_model_spec
 * \brief Whether model `M` has a compiled unit log-density program for derivative order `order`.
 * \param M Built device model view.
 * \param order Derivative order (`3`, `4`, or `5`).
 * \return True when `M.unit_formula >= 0` and its program of `order` is compiled.
 */
LAPLACE_HD bool unit_program_order(const row_model_view& M, int order) {
  return M.unit_formula >= 0 && M.formulas != nullptr && order >= 0 && order <= 5 &&
         M.formulas->formula[M.unit_formula].program[order].slot_of != nullptr;
}

class law_operations;  // law_operations.hpp

/**
 * \ingroup engine_model_spec
 * \brief Built model combining the device view, unit permutation, and distribution index.
 *
 * Returned by build_row_model() and consumed by assemble_row_model() and row_model_objective.
 *
 * \see row_model_view, build_row_model(), \ref engine
 */
struct row_model {
  row_model_view view;
  std::vector<int> order;  ///< unit of the original data at each sorted position; from n_data_units() on, an added unit
  /// The units of the data that the units added before the series copy (row_recursion_start::stationary_law): added unit
  /// \f$k\f$ is unit `n_data_units() + k` of `order`. Empty without them.
  std::vector<int> copied_unit;
  int distrib = 0;
  row_distrib_instance distrib_instance;  ///< the distrib held by the model, or empty for D{} (aggregate distribs only)
  std::vector<int> information_row;     ///< the coordinate of the row of each position of the information
  std::vector<int> information_column;  ///< and of its column (row \f$\ge\f$ column)
  std::size_t scratch_memory_limit = 0;  ///< row_model_spec::scratch_memory_limit
  detail_recursion::recursion_view rec;  ///< the recursion's device data (n_series 0 without one)
  std::vector<row_step_start_value> step_start_value;  ///< row_recursion::step_start_value
  detail_latent::latent_view latent;     ///< a latent class per group (n_classes 0 without one)
  Kokkos::View<double*, row_model_view::mem> smooth_knots;  ///< device copy of the B-spline knots of the `smooth_of_value` nodes, one after the other (empty without them)
  std::shared_ptr<detail_smooths::smooth_storage> smooth_storage;  ///< the smooths of the model and their lists of entries, null without a smooth or with a vector response
  std::shared_ptr<detail_formula_node::formula_storage> formula_storage;  ///< memory of the formula nodes' programs and slots, null without them
  /// The values of the parameters and the nodes of a model with row_model_view::has_wide_layer, on the device and on the host.
  struct wide_layer_storage {
    Kokkos::View<int*, row_model_view::mem> param_value;
    Kokkos::View<pointwise_node*, row_model_view::mem> nodes;
    Kokkos::View<int*, row_model_view::mem>::host_mirror_type host_param_value;
    Kokkos::View<pointwise_node*, row_model_view::mem>::host_mirror_type host_nodes;
  };
  std::shared_ptr<wide_layer_storage> wide_layer;  ///< null in the other models
  std::vector<row_chart_instance> chart_instances;  ///< the instances of the model's charts (empty for none)
  /// The operations of the model's law, read by the functions on law_table and set by attach_law(); null without one. The
  /// model does not own the object, which has static storage, so a copy of the model keeps a valid pointer. Host only.
  const law_operations* law = nullptr;
  /**
   * \ingroup engine_model_spec
   * \brief Number of units of the data: `view.n` without the units that the engine adds before the series.
   * \return Unit count \f$n\f$.
   * \see row_recursion_start::stationary_law
   */
  int n_data_units() const { return view.n - static_cast<int>(copied_unit.size()); }
  /**
   * \ingroup engine_model_spec
   * \brief Total number of model coordinates (`view.n_coordinates()`).
   * \return Coordinate count \f$N\f$.
   */
  int n_coordinates() const { return view.n_coordinates(); }
};

/**
 * \ingroup engine_law_table
 * \brief Sets the law whose operations the functions on law_table call for model `m`.
 *
 * `m.distrib` keeps indexing the list the operations were built on. The model stores the address of `law`, which must
 * outlive it and every copy of it (law_operations_on() returns an object with static storage); a temporary is refused at
 * compile time.
 * \param m Built model from build_row_model().
 * \param law Operations of the law.
 * \see law_operations, law_table, \ref engine_law_table
 */
inline void attach_law(row_model& m, const law_operations& law) { m.law = &law; }
void attach_law(row_model& m, const law_operations&& law) = delete;

namespace detail_scratch {

// Tests set this to run the node layer's run-time form (detail_runtime) on a model that its compile-time forms
// cover, to compare the two.
inline bool force_runtime_layer = false;

// Tests set this to build a model with one smooth_of_value node in the form of a model with several
// (detail/smooth_set.hpp), to compare the two.
inline bool force_smooth_list = false;

// Tests set this to keep the values of the parameters and the nodes of a vector response in the model's own memory
// (row_model_view::has_wide_layer) where they fit in the view, to compare the two.
inline bool force_wide_layer = false;

}  // namespace detail_scratch

/**
 * \ingroup engine_row_kernels
 * \brief Whether the kernels of model `M` run the node layer's run-time form: a model whose unit tensors have
 *        more than 4 directions (its linear predictors, plus one in a model with a smooth_of_value node), that has
 *        several smooth_of_value nodes, or whose
 *        distrib has more than 8 inputs, its parameters plus 1 with a response through a node (or when the tests force it): above 8 parameters the compile-time chain
 *        rules unpack P^3 and P^4 doubles on the stack (435 KB at P = 15). That form always takes the scratch route.
 * \param M Built device model view.
 * \return True when the run-time form runs.
 * \see row_block_scratch_bytes(), \ref engine
 */
inline bool row_runtime_layer(const row_model_view& M) {
  return M.R + (M.smooth_node >= 0 ? 1 : 0) > 4 || M.n_inputs() > 8 || M.smooths || detail_scratch::force_runtime_layer;
}

/**
 * \ingroup engine_row_kernels
 * \brief Bytes of team scratch memory one thread needs to assemble one block of a row kernel on the scratch route.
 *
 * The block's local coordinates \f$x_l\f$ (\f$L\f$ numbers), and for `gradient` and the two informations the local
 * gradient (\f$L\f$), and for the two informations the lower triangle of the local Hessian
 * (\f$L(L+1)/2\f$): \f$8L\f$, \f$16L\f$ or \f$8\,(2L + L(L+1)/2)\f$ bytes, \f$L\f$ = `M.n_local()`.
 *
 * \param M Built device model view.
 * \param q The quantity of the kernel.
 * \return Bytes per thread.
 * \see row_accumulator_route, row_scratch_team_size(), \ref engine
 */
inline std::size_t row_block_scratch_bytes(const row_model_view& M, row_quantity q) {
  const std::size_t L = static_cast<std::size_t>(M.n_local());
  const bool g = q != row_quantity::value;
  const bool h = q == row_quantity::observed_information || q == row_quantity::expected_information ||
                 q == row_quantity::complete_data_information;
  std::size_t d = L + (g ? L : 0) + (h ? L * (L + 1) / 2 : 0);
  if (g && M.smooths) {  // several smooths: the run-time layer's walk, then the list of entries (detail_smooths)
    const int K = q == row_quantity::observed_information ? 2 : 1;
    d += static_cast<std::size_t>(detail_runtime::rt_row_ws_doubles(M.R + M.n_smooths, M.n_nodes, K, M.n_inputs()) +
                                  detail_smooths::list_rows_ws_doubles(*M.host_smooths, M.R, M.width, K));
  } else if (g && row_runtime_layer(M))  // the run-time node layer's workspace of one unit (detail_runtime)
    d += static_cast<std::size_t>(
        detail_runtime::rt_row_ws_doubles(M.R + (M.smooth_node >= 0 ? 1 : 0), M.n_nodes,
                                          q == row_quantity::observed_information ? 2 : 1, M.n_inputs(), M.smooth_node >= 0));
  return sizeof(double) * d;
}

namespace detail_scratch {

using exec = Kokkos::DefaultExecutionSpace;
using team_policy = Kokkos::TeamPolicy<exec>;

// Tests set this to take the scratch route on a model that fits the stack.
inline bool force_scratch_route = false;

// The part of the device's reserve that does not depend on the buffers (measured 161 to 182 MB).
inline constexpr std::size_t fixed_reserve = std::size_t(170) << 20;

inline std::size_t team_scratch_max() { return static_cast<std::size_t>(team_policy::scratch_size_max(1)); }

// The free memory of the device, read with cudaMemGetInfo: 0 on the host and on a device that is not CUDA.
inline std::size_t device_free_bytes() {
#if defined(KOKKOS_ENABLE_CUDA)
  std::size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
  return fr;
#else
  return 0;
#endif
}

// Whether a stack frame of `frame` bytes over the device's resident threads fits `share` of its memory (the free
// memory plus the stack already reserved, read with cudaMemGetInfo and cudaDeviceGetLimit); true at once when the
// reserved stack already holds the frame. False on a device whose memory is not read (not CUDA).
inline bool device_stack_fits(std::size_t frame, double share) {
#if defined(KOKKOS_ENABLE_CUDA)
  if (!(share > 0.0)) return false;
  std::size_t lim = 0;
  if (cudaDeviceGetLimit(&lim, cudaLimitStackSize) != cudaSuccess) return false;
  if (frame <= lim) return true;
  const double threads = static_cast<double>(exec().concurrency());
  return threads * static_cast<double>(frame) <=
         share * (static_cast<double>(device_free_bytes()) + threads * static_cast<double>(lim));
#else
  (void)frame, (void)share;
  return false;
#endif
}

// The smallest power of two not below n (n >= 1).
inline std::size_t power_of_two_above(std::size_t n) {
  std::size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

#if defined(KOKKOS_ENABLE_CUDA)
// The local memory per thread (cudaFuncAttributes::localSizeBytes) of the kernel Kokkos launches for functor F over
// a RangePolicy on Kokkos::Cuda; 0 when it cannot be read. It is the kernel's own frame: the stack of the functions it
// calls is not in it. Written against Kokkos 5.2.2 through its internal API
// Kokkos::Impl::CudaParallelLaunch<Kokkos::Impl::ParallelFor<F, RangePolicy<Cuda>, Cuda>, LaunchBounds<>>::
// get_cuda_func_attributes(CudaInternal*), which may change in another release; a test (test_stack_frame_read.cpp)
// checks it on a kernel of known frame.
template <class F>
std::size_t cuda_range_kernel_local_bytes() {
  try {
    using launch = Kokkos::Impl::CudaParallelLaunch<
        Kokkos::Impl::ParallelFor<F, Kokkos::RangePolicy<Kokkos::Cuda>, Kokkos::Cuda>, Kokkos::LaunchBounds<>>;
    return static_cast<std::size_t>(
        launch::get_cuda_func_attributes(Kokkos::Cuda().impl_internal_space_instance()).localSizeBytes);
  } catch (...) {
    return 0;
  }
}
#endif

// The bytes the scratch route may reserve: the model's limit when set; otherwise the free device memory less
// 8 N^2 bytes, the fixed reserve and 10 per cent; no bound where the free memory is not read (the host, a device
// that is not CUDA).
inline std::size_t memory_figure(std::size_t limit, int N) {
  if (limit > 0) return limit;
  const std::size_t fr = device_free_bytes();
  if (fr == 0) return std::numeric_limits<std::size_t>::max();
  const std::size_t dense = sizeof(double) * static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const std::size_t taken = dense + fixed_reserve;
  return fr > taken ? (fr - taken) / 10 * 9 : 0;
}

}  // namespace detail_scratch

/**
 * \ingroup engine_row_kernels
 * \brief Team size of the scratch route for buffers of `bytes` per thread: on a device 16, halved while a team
 *        would hold more than Kokkos's level-1 scratch limit; one on the host.
 * \param bytes Bytes of scratch per thread (row_block_scratch_bytes()).
 * \return Threads per team, or 0 when one thread alone exceeds the limit.
 * \see row_accumulator_route, \ref engine
 */
inline int row_scratch_team_size(std::size_t bytes) {
  const std::size_t cap = detail_scratch::team_scratch_max();
  int t = std::is_same_v<detail_scratch::exec, Kokkos::DefaultHostExecutionSpace> ? 1 : 16;
  while (t > 0 && static_cast<std::size_t>(t) * bytes > cap) t /= 2;
  return t;
}

namespace detail_scratch {

// Threads that hold a buffer at once: Kokkos reserves level-1 scratch for the teams launched, at most as many as
// the device keeps resident.
inline std::size_t holding_threads(int n_blocks, int team) {
  const std::size_t T = static_cast<std::size_t>(team);
  const std::size_t league = (static_cast<std::size_t>(n_blocks) + T - 1) / T;
  const std::size_t resident = std::max<std::size_t>(1, static_cast<std::size_t>(exec().concurrency()) / T);
  return std::min(league, resident) * T;
}

// b / 1e6 to three significant digits, never in exponent form ("0.00100 MB", "1.38 MB", "4096 MB")
inline std::string megabytes(std::size_t b) {
  const double v = static_cast<double>(b) / 1e6;
  const int decimals = v >= 100.0 || v == 0.0 ? 0 : 2 - static_cast<int>(std::floor(std::log10(v)));
  char s[64];
  std::snprintf(s, sizeof s, "%.*f MB", decimals, v);
  return s;
}

// Refuses a kernel on the scratch route whose buffers do not fit: one thread above Kokkos's per-team limit, or all
// the threads that hold a buffer above the memory figure.
inline void check_scratch(const std::string& who, const std::string& what, std::size_t bytes, int n_blocks, int N,
                          std::size_t limit) {
  const int T = row_scratch_team_size(bytes);
  if (T == 0)
    throw std::invalid_argument(who + ": one thread of the " + what + " needs " + megabytes(bytes) +
                                " of scratch, above the " + megabytes(team_scratch_max()) + " a team may hold");
  const std::size_t threads = holding_threads(n_blocks, T);
  const std::size_t need = threads * bytes;
  std::size_t have = memory_figure(limit, N);
  // short of memory: give back a raised stack reservation (release_device_stack_reservation) and look again
  if (need > have && limit == 0 && release_device_stack_reservation()) have = memory_figure(limit, N);
  if (need > have)
    throw std::invalid_argument(who + ": the " + what + " needs " + std::to_string(bytes) + " bytes of scratch per thread; " +
                                std::to_string(threads / T) + " teams of " + std::to_string(T) + " threads need " +
                                megabytes(need) + " and " + (limit > 0 ? "the scratch_memory_limit is " : "the device has ") +
                                megabytes(have) + (limit > 0 ? "" : " for them (free memory less 8 N^2 bytes, 170 MB and 10 per cent)"));
}

// One token per thread that holds a slot of the scratch buffer when the blocks outnumber the slots.
using scratch_token = Kokkos::Experimental::UniqueToken<exec, Kokkos::Experimental::UniqueTokenScope::Global>;

// Doubles of one slot for a buffer of `bytes` (the outer pass's buffer ends with ints, so bytes is rounded up).
inline std::size_t slot_doubles(std::size_t bytes) { return (bytes + sizeof(double) - 1) / sizeof(double); }

// The slots of a launch over n_blocks blocks: one per block while they are at most the token's size, else one per
// token.
inline int scratch_slots(int n_blocks, const scratch_token& token) {
  return std::min(n_blocks, static_cast<int>(token.size()));
}

// Grows M's scratch buffer to slots x slot_doubles(bytes) doubles; the old buffer is released before the new one
// is allocated, so the two are never held together.
inline void reserve_scratch(const row_model_view& M, std::size_t bytes, int slots) {
  const std::size_t need = static_cast<std::size_t>(slots) * slot_doubles(bytes);
  if (M.scratch_buffer.extent(0) >= need) return;
  M.scratch_buffer = row_model_view::dview();
  M.scratch_buffer = row_model_view::dview(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "laplace::engine::scratch_buffer"), need);
}

}  // namespace detail_scratch

namespace detail_scratch {

// The route the row kernels of model m take: the scratch route when a block has more than row_stack_local_capacity
// local slots (or the tests force it). Reported in row_kernel_counts::accumulator_route_used.
inline row_accumulator_route rows_route(const row_model& m) {
  return m.view.n_local() > row_stack_local_capacity || force_scratch_route || row_runtime_layer(m.view)
             ? row_accumulator_route::scratch
             : row_accumulator_route::stack;
}

}  // namespace detail_scratch

namespace detail_row_model {

[[noreturn]] inline void refuse(const std::string& what) { throw std::invalid_argument("build_row_model: " + what); }

}  // namespace detail_row_model

namespace detail_recursion {

// The checks of a recursion's coefficient terms that need the groupings and the charts of the built model
inline void check_coefficient_slots(const row_model_spec& s, const row_model& m) {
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

inline void build_chart_instances(const row_model_spec& s, row_model& m) {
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
inline row_model build_units(const row_model_spec& s, int P, int rows_per_block, const std::vector<int>& copied) {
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
  auto to_dev = [](const std::vector<int>& a, const char* name) {
    Kokkos::View<int*, Kokkos::HostSpace> h(name, a.size());
    for (std::size_t k = 0; k < a.size(); ++k) h(k) = a[k];
    return Kokkos::create_mirror_view_and_copy(V::mem(), h);
  };
  v.block_begin = to_dev(bb, "block_begin");
  v.block_end = to_dev(be, "block_end");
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

/**
 * \ingroup engine_model_spec
 * \brief Validates a model specification, sorts and blocks units by group, and copies data to the device.
 *
 * Checks predictor, node and parameter capacities, topological node ordering, array lengths, and group
 * coordinate bounds, throwing `std::invalid_argument` if any check fails; a model whose blocks have more than
 * row_stack_local_capacity local slots is also refused when the buffers of its information kernel on the
 * scratch route do not fit the device (row_model_spec::scratch_memory_limit), with the bytes in the message. Units are stably
 * sorted by their tuple of groups (one per grouping), partitioned into contiguous blocks of one tuple
 * of at most `rows_per_block` units, mapped to local coordinate slots, and mirrored to
 * `Kokkos::DefaultExecutionSpace::memory_space`. The layout of the information and the coordinates of
 * each of its positions (`row_model::information_row`, `information_column`) are set here. Runs on the host.
 *
 * \param s Host model specification.
 * \param P Number of parameters of the distribution (`D::n_params`, \f$1 \le P \le 6\f$).
 * \param rows_per_block Maximum number of units per block (must be positive; default 16).
 * \return Built row_model ready for assemble_row_model() and row_model_objective.
 *
 * \see row_model_spec, row_model, row_model_view, \ref engine
 */
inline row_model build_row_model(const row_model_spec& s, int P, int rows_per_block = 16) {
  std::vector<int> copied;
  if (s.reduction.kind != row_reduction_kind::recursion || s.reduction.recursion.start != row_recursion_start::stationary_law)
    return detail_row_model::build_units(s, P, rows_per_block, copied);
  const row_model_spec extended = detail_recursion::with_start_units(s, copied);
  return detail_row_model::build_units(extended, P, rows_per_block, copied);
}

}  // namespace laplace::engine
