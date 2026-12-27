// The laws whose fit with break-points is compiled in the program.
//
// Host code on the standard library only: each law is entered by a unit of its own (register_break_point.hpp), and the
// non-template interface finds its solver here by the name of the law.
#pragma once

#include <string>
#include <vector>

#include <laplace/model/model_error.hpp>

namespace laplace::model {

/// \ingroup model_compiled_forms
/// \brief What a unit needs to fit a model with break-points; defined in register_break_point.hpp.
struct break_point_problem;

/// \ingroup model_compiled_forms
/// \brief What a unit returns from fitting a model with break-points; defined in register_break_point.hpp.
struct break_point_solution;

/// \ingroup model_compiled_forms
/// \brief Function of a compiled unit that fits a model with break-points for one law.
using break_point_solver = break_point_solution (*)(const break_point_problem&);

/// \ingroup model_compiled_forms
/// \brief Enters the break-point solver of a law in the table of the program.
/// \param law The name of the law.
/// \param solver The function that fits it.
/// \return `true`, so that a constant with static storage can call it.
/// \throw laplace::model::model_error With `model_error_code::duplicate_name` if the law already has another solver;
/// entering the same solver again changes nothing.
bool enter_break_point_solver(const std::string& law, break_point_solver solver);

/// \ingroup model_compiled_forms
/// \brief The break-point solver compiled for a law, or a null pointer when the program has none.
/// \param law The name of the law.
break_point_solver find_break_point_solver(const std::string& law);

/// \ingroup model_compiled_forms
/// \brief The names of the laws whose fit with break-points is compiled in the program, in alphabetical order.
std::vector<std::string> break_point_laws();

}  // namespace laplace::model
