// Host compiler for graphs of composed formulas, library functions, and a smooth (laplace::formula).
//
// Includes no Kokkos header and no SymEngine header so callers stay isolated from both.
#pragma once

#include <laplace/formula/program.hpp>

#include <string>
#include <vector>

namespace laplace::formula {

/**
 * \ingroup formula
 * \brief Kind of node in a model value graph.
 *
 * \see graph_value, compile_substituted()
 */
enum class graph_value_kind { direction, formula, library, smooth };

/**
 * \ingroup formula
 * \brief One value in a directed acyclic graph of model expressions.
 *
 * Earlier nodes are referenced by zero-based index in `input`. A `direction` has no inputs; a
 * `smooth` has exactly one input; a `library` value has at least one input; a `formula` parses
 * `text` with `params` bound to `input` and `data` bound to `data_column`.
 *
 * \see graph_value_kind, compile_substituted()
 */
struct graph_value {
  graph_value_kind kind = graph_value_kind::direction;  ///< node kind
  std::vector<int> input;            ///< indices of earlier graph values; empty for a direction; one for a smooth
  std::string text;                  ///< formula only: expression text
  std::vector<std::string> params;   ///< formula only: name of each input
  std::vector<std::string> data;     ///< formula only: names of its data columns
  std::vector<int> data_column;      ///< formula only: column index of each data name
};

/**
 * \ingroup formula
 * \brief One derivative entry of a library value or smooth read as data by a substituted program.
 *
 * `(value, order, position)` identifies the partial derivative of order `order` of graph value
 * `value` with respect to its inputs, at the sorted multi-index number `position` in lexicographic
 * order (matching `formula_output::position`). `order == 0` is the value itself. For a smooth,
 * `order` is the derivative order in its single input and `position` is 0.
 *
 * \see substituted_program, compile_substituted()
 */
struct library_leaf {
  int value;     ///< index of the library or smooth value in the graph
  int order;     ///< derivative order, 0 for the value itself
  int position;  ///< lexicographic index of the sorted multi-index over the node's inputs
};

/**
 * \ingroup formula
 * \brief Compiled straight-line program for a graph root with intermediate formulas substituted.
 *
 * The program's parameters correspond to `direction`, and its data slots hold `data_column`
 * followed by `leaves`, so `program.n_data == data_column.size() + leaves.size()`.
 *
 * \see formula_program, library_leaf, compile_substituted()
 */
struct substituted_program {
  formula_program program;           ///< parameters: `direction`; data: `data_column`, then `leaves`
  std::vector<int> direction;        ///< ascending; direction of each parameter; channel k is n_directions + k
  std::vector<int> data_column;      ///< distinct data columns actually read, in order of first use
  std::vector<library_leaf> leaves;  ///< library/smooth derivatives read, sorted by (value, order, position)
};

/**
 * \ingroup formula
 * \brief Compiles the derivatives of one graph value over its directions and smooth channels.
 *
 * Substitutes every intermediate formula into `root`, differentiates with respect to the
 * directions on which `root` depends (and, if `root` depends on the smooth, the `n_channels`
 * smooth channels) up to `max_order`, and replaces the derivatives of library functions and the
 * smooth with data leaves filled by the caller.
 *
 * The \f$d\f$-th value of kind `direction` in `graph` is direction \f$d\f$, and `n_directions` is
 * their total count. When `root` depends on the smooth, channel \f$k \in \{0, \dots, C - 1\}\f$,
 * with \f$C\f$ = `n_channels`, has direction index `n_directions + k`, representing
 * \f$S(u) + \sum_{k=0}^{C-1} t_k H_k(u)\f$ evaluated at \f$t_k = 0\f$ after differentiation, with
 * \f$H_k^{(m)}(u) = 1\f$ for \f$m = k\f$ and 0 otherwise.
 *
 * \param graph Directed acyclic graph of model values in topological order.
 * \param root Index of the target value in `graph`.
 * \param n_channels Number of smooth channels \f$C \ge 0\f$.
 * \param max_order Maximum derivative order, in \f$\{0, \dots, 6\}\f$.
 * \param min_order Lowest order among the outputs, in \f$\{0, \dots,\f$ `max_order`\f$\}\f$; the lower ones are left out.
 * \return Compiled substituted_program containing only the data columns and leaves read by the
 *         final program.
 * \throws std::invalid_argument Naming the offending graph value when `max_order` or `min_order` is outside
 *         its range, `n_channels < 0`, `root` is outside `graph`, an input is not
 *         earlier, a direction has inputs, a smooth does not have exactly one input, a second
 *         smooth appears, a library value has no inputs, `params.size() != input.size()`,
 *         `data.size() != data_column.size()`, or a formula fails to parse.
 *
 * \see graph_value, substituted_program, formula_max_order
 */
substituted_program compile_substituted(const std::vector<graph_value>& graph, int root, int n_channels,
                                        int max_order, int min_order = 0);

}  // namespace laplace::formula
