// Host compiler from a textual formula to a straight-line formula_program (laplace::formula).
//
// Includes no Kokkos header and no SymEngine header so callers stay isolated from both.
#pragma once

#include <laplace/formula/program.hpp>

#include <string>
#include <vector>

namespace laplace::formula {

/**
 * \ingroup formula
 * \brief Compiles a textual formula and its parameter derivatives into a formula_program.
 *
 * Parses `formula`, differentiates it with respect to `params` for all orders from 0 to
 * `max_order`, eliminates common subexpressions, and packs the resulting instructions into
 * a flat slot layout.
 *
 * The operators are `+ - * / ^` and `**`, which is the same as `^`. The power binds tightest
 * and associates to the right, then the unary sign, then `* /`, then `+ -`, so `-x^2` is
 * \f$-(x^2)\f$. The functions are `exp`, `log`, `log1p`, `expm1`, `sqrt`, `sin`, `cos`, `erfc` and
 * the names of formula_primitive. A name starts with a letter, `_`, a byte from 0x80 on, or a `.`
 * followed by a letter or `_`, and continues with these characters and digits. `pi` is the
 * constant unless it is declared.
 *
 * A sub-expression without parameters and data that has no finite real value, such as `log(-2)`
 * or `1/0`, becomes the constant NaN and is not refused; `log1p`, `expm1`, `erfc` and the primitives
 * are evaluated with the row even at a constant.
 *
 * \param formula Formula expression text.
 * \param params Names of the parameters (differentiation variables).
 * \param data Names of the data columns (undifferentiated inputs).
 * \param max_order Maximum derivative order, in \f$\{0, \dots, 6\}\f$.
 * \return Compiled formula_program for orders 0 through `max_order`.
 * \throws std::invalid_argument On a syntax error (an expression nested more than 256 levels deep
 *         included), an unknown name or function, a duplicate declared name, or `max_order` outside
 *         \f$\{0, \dots, 6\}\f$.
 *
 * \see formula_program, formula_max_order
 */
formula_program compile_formula(const std::string& formula, const std::vector<std::string>& params,
                                const std::vector<std::string>& data, int max_order);

/**
 * \ingroup formula
 * \brief The functions that a formula can use, by name.
 * \return The names, in the order of the compiler.
 */
std::vector<std::string> formula_function_names();

}  // namespace laplace::formula
