// Compiled formula program representation (laplace::formula).
//
// Plain host data describing a straight-line program that evaluates a formula
// and its partial derivatives up to max_order on a flat array of double slots:
//   [ constants | data columns | parameters | temporaries ].
#pragma once

#include <vector>

namespace laplace::formula {

/**
 * \ingroup formula
 * \brief Operation code for a single instruction in a compiled formula program.
 *
 * \see formula_instruction, formula_program
 */
enum class formula_op : int {
  add,            ///< a + b
  mul,            ///< a * b
  integer_power,  ///< a raised to the integer `code`
  exp,            ///< exponential of a
  log,            ///< natural logarithm of a
  log1p,          ///< log(1 + a)
  expm1,          ///< exp(a) - 1
  sqrt,           ///< square root of a
  sin,            ///< sine of a
  cos,            ///< cosine of a
  erfc,           ///< complementary error function of a
  primitive,      ///< a formula_primitive or one of its derivatives at a
  power           ///< a raised to b, or one of its mixed derivatives in a and b
};

/**
 * \ingroup formula
 * \brief Primitive scalar function evaluated directly by the formula interpreter.
 *
 * \see primitive_code(), formula_instruction
 */
enum class formula_primitive : int {
  plogis,           ///< \f$1 / (1 + e^{-u})\f$
  pnorm,            ///< standard normal distribution function \f$\Phi(u)\f$
  pgumbel,          ///< \f$\exp(-e^{-u})\f$
  pcloglog,         ///< \f$1 - \exp(-e^{u})\f$
  tanh,             ///< hyperbolic tangent
  softplus,         ///< \f$\log(1 + e^u)\f$
  lgamma,           ///< \f$\log \Gamma(u)\f$ for \f$u > 0\f$
  exprel,           ///< \f$(e^u - 1) / u\f$, with value 1 at 0
  reciprocal_gamma  ///< \f$1 / \Gamma(u)\f$
};

/**
 * \ingroup formula
 * \brief One straight-line instruction operating on the slot array.
 *
 * \see formula_op, formula_program
 */
struct formula_instruction {
  formula_op op;  ///< operation
  int target;     ///< slot written
  int a;          ///< slot of the first argument
  int b;          ///< slot of the second argument (add, mul, power); 0 otherwise
  /// integer_power: the exponent; primitive: primitive_code(p, order); power: power_code(j, k); 0 otherwise
  int code;
};

/**
 * \ingroup formula
 * \brief Location of one nonzero derivative output in the slot array.
 *
 * \see formula_program
 */
struct formula_output {
  int order;     ///< order of the derivative, 0 = the value
  int position;  ///< position of the sorted multi-index among the sorted multi-indices of that order, lexicographic
  int slot;      ///< slot that holds it after the evaluation
};

/**
 * \ingroup formula
 * \brief Compiled straight-line program for a formula and its parameter derivatives.
 *
 * \see formula_instruction, formula_output, compile_formula()
 */
struct formula_program {
  int n_params = 0;                               ///< number of parameters
  int n_data = 0;                                 ///< number of data columns
  int max_order = 0;                              ///< highest order of the derivatives
  int n_slots = 0;                                ///< constants + data + parameters + temporaries
  std::vector<double> constants;                  ///< values of the leading slots
  std::vector<formula_instruction> instructions;  ///< instructions, in the order of evaluation
  std::vector<formula_output> outputs;            ///< sorted by (order, position); an absent one is identically zero
};

/**
 * \ingroup formula
 * \brief Maximum derivative order supported by the formula compiler and primitives.
 */
constexpr int formula_max_order = 6;

/**
 * \ingroup formula
 * \brief Encodes a primitive kind and derivative order into an instruction code.
 *
 * \param p Primitive function kind.
 * \param order Derivative order in \f$\{0, \dots, 6\}\f$.
 * \return Encoded integer `8 * static_cast<int>(p) + order`.
 *
 * \see formula_primitive, formula_instruction
 */
constexpr int primitive_code(formula_primitive p, int order) { return 8 * static_cast<int>(p) + order; }

/**
 * \ingroup formula
 * \brief Encodes the base and exponent derivative orders of a general power instruction.
 *
 * \param j Derivative order in the base.
 * \param k Derivative order in the exponent.
 * \return Encoded integer `8 * j + k`.
 *
 * \see formula_instruction
 */
constexpr int power_code(int j, int k) { return 8 * j + k; }

}  // namespace laplace::formula
