// Kernel-callable formula program view and row interpreter (laplace::formula).
//
// Copies a compiled formula_program to Kokkos Views in the default memory space
// and evaluates one row at a time on a contiguous array of double slots.
#pragma once

#include <Kokkos_Core.hpp>
#include <laplace/core/config.hpp>
#include <laplace/formula/primitives.hpp>
#include <laplace/formula/program.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/normal.hpp>

#include <cstddef>
#include <vector>

namespace laplace::formula {

namespace detail_formula {

// x^n by binary powering, for every integer n.
LAPLACE_HD double integer_power_general(double x, int n) {
  long long k = n;
  if (k < 0) {
    x = 1.0 / x;
    k = -k;
  }
  double acc = 1.0;
  while (k > 0) {
    if (k & 1LL) acc *= x;
    k >>= 1;
    if (k > 0) x *= x;
  }
  return acc;
}

// Copies a host vector to a View of the default memory space.
template <typename T>
Kokkos::View<T*> copy_to_view(const char* label, const std::vector<T>& host) {
  Kokkos::View<T*> view(label, host.size());
  auto mirror = Kokkos::create_mirror_view(view);
  for (std::size_t i = 0; i < host.size(); ++i) mirror(i) = host[i];
  Kokkos::deep_copy(view, mirror);
  return view;
}

}  // namespace detail_formula

/**
 * \ingroup formula
 * \brief Device-accessible views of a compiled formula program.
 *
 * The slot array layout is `[ constants | data columns | parameters | temporaries ]`.
 *
 * \see make_formula_program_view(), load_formula_constants(), evaluate_formula_row()
 */
struct formula_program_view {
  Kokkos::View<const formula_instruction*> instructions;  ///< instructions, in the order of evaluation
  Kokkos::View<const formula_output*> outputs;            ///< outputs that are not identically zero
  Kokkos::View<const double*> constants;                  ///< values of the leading slots
  int n_params = 0;                                       ///< number of parameters
  int n_data = 0;                                         ///< number of data columns
  int max_order = 0;                                      ///< highest order of the derivatives
  int n_slots = 0;                                        ///< length of the slot array

  /**
   * \brief Returns the slot index of data column `q`.
   * \param q Zero-based data column index.
   * \return Slot index in the contiguous slot array.
   */
  LAPLACE_HD int data_slot(int q) const { return static_cast<int>(constants.extent(0)) + q; }

  /**
   * \brief Returns the slot index of parameter `j`.
   * \param j Zero-based parameter index.
   * \return Slot index in the contiguous slot array.
   */
  LAPLACE_HD int param_slot(int j) const { return static_cast<int>(constants.extent(0)) + n_data + j; }
};

/**
 * \ingroup formula
 * \brief Copies a host formula_program into Kokkos Views in the default memory space.
 *
 * An empty vector produces a View of extent 0.
 *
 * \param program Compiled program on the host.
 * \return A formula_program_view ready to be captured by Kokkos kernels.
 *
 * \see formula_program_view, load_formula_constants(), evaluate_formula_row()
 */
inline formula_program_view make_formula_program_view(const formula_program& program) {
  formula_program_view view;
  view.n_params = program.n_params;
  view.n_data = program.n_data;
  view.max_order = program.max_order;
  view.n_slots = program.n_slots;

  view.instructions = detail_formula::copy_to_view("laplace_formula_instructions", program.instructions);
  view.outputs = detail_formula::copy_to_view("laplace_formula_outputs", program.outputs);
  view.constants = detail_formula::copy_to_view("laplace_formula_constants", program.constants);
  return view;
}

/**
 * \ingroup formula
 * \brief Loads the program's constants into the leading slots of a slot array.
 *
 * Call once per slot array; constants are never overwritten by evaluate_formula_row().
 *
 * \param program Device-accessible formula program view.
 * \param slots Contiguous array of at least `program.n_slots` doubles.
 *
 * \see evaluate_formula_row()
 */
LAPLACE_HD void load_formula_constants(const formula_program_view& program, double* slots) {
  const int n = static_cast<int>(program.constants.extent(0));
  for (int i = 0; i < n; ++i) {
    slots[i] = program.constants(i);
  }
}

/**
 * \ingroup formula
 * \brief Executes a sequence of formula instructions on a slot buffer.
 *
 * Reads `instructions[0..n-1]` and reads/writes `slots[...]`. `Slots` is `double*` or any copyable
 * object whose `operator[](int) const` returns `double&`.
 *
 * \tparam Slots Pointer or accessor type supporting `slots[int]`.
 * \param instructions Contiguous array of `n` instructions.
 * \param n Number of instructions to execute.
 * \param slots Slot buffer initialized with constants, data, and parameters.
 *
 * \see evaluate_formula_row(), load_formula_constants()
 */
template <class Slots>
LAPLACE_HD void evaluate_formula_instructions(const formula_instruction* instructions, int n, Slots slots) {
  for (int i = 0; i < n; ++i) {
    const formula_instruction ins = instructions[i];
    const double x = slots[ins.a];
    // About 9 instructions of 10 are products and sums: tested before the switch they spare its indirect jump, and a
    // program of more than 500 instructions takes three quarters of the time (docs/numerics.md).
    if (ins.op == formula_op::mul) {
      slots[ins.target] = x * slots[ins.b];
      continue;
    }
    if (ins.op == formula_op::add) {
      slots[ins.target] = x + slots[ins.b];
      continue;
    }
    switch (ins.op) {
      case formula_op::integer_power:
        switch (ins.code) {
          case 2:
            slots[ins.target] = x * x;
            break;
          case 3:
            slots[ins.target] = x * x * x;
            break;
          case -1:
            slots[ins.target] = 1.0 / x;
            break;
          case -2:
            slots[ins.target] = 1.0 / (x * x);
            break;
          default:
            slots[ins.target] = detail_formula::integer_power_general(x, ins.code);
            break;
        }
        break;
      case formula_op::exp:
        slots[ins.target] = math::exp(x);
        break;
      case formula_op::log:
        slots[ins.target] = math::log(x);
        break;
      case formula_op::log1p:
        slots[ins.target] = Kokkos::log1p(x);
        break;
      case formula_op::expm1:
        slots[ins.target] = Kokkos::expm1(x);
        break;
      case formula_op::sqrt:
        slots[ins.target] = Kokkos::sqrt(x);
        break;
      case formula_op::sin:
        slots[ins.target] = Kokkos::sin(x);
        break;
      case formula_op::cos:
        slots[ins.target] = Kokkos::cos(x);
        break;
      case formula_op::erfc:
        slots[ins.target] = math::erfc(x);
        break;
      case formula_op::primitive:
        slots[ins.target] = evaluate_primitive(ins.code, x);
        break;
      case formula_op::power:
        slots[ins.target] = power_derivative(ins.code / 8, ins.code % 8, x, slots[ins.b]);
        break;
      default:
        slots[ins.target] = math::detail::quiet_nan();
        break;
    }
  }
}

/**
 * \ingroup formula
 * \brief Executes all instructions of a compiled formula program for one row.
 *
 * The caller fills the data and parameter slots (and initializes constants once via
 * load_formula_constants()) before calling this function, then reads each output from
 * `slots[program.outputs(q).slot]`.
 *
 * \param program Device-accessible formula program view.
 * \param slots Contiguous array of at least `program.n_slots` doubles.
 *
 * \see evaluate_formula_instructions(), load_formula_constants(), formula_program_view
 */
LAPLACE_HD void evaluate_formula_row(const formula_program_view& program, double* slots) {
  evaluate_formula_instructions(program.instructions.data(), static_cast<int>(program.instructions.extent(0)), slots);
}

}  // namespace laplace::formula
