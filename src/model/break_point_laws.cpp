// The table of laws whose fit with break-points is compiled in the program: see include/laplace/model/break_point_laws.hpp.
#include <laplace/model/break_point_laws.hpp>

#include "name_list.hpp"

#include <map>
#include <string>
#include <vector>

namespace laplace::model {
namespace {

using detail_names::quoted;

std::map<std::string, break_point_solver>& solvers() {
  static std::map<std::string, break_point_solver> table;
  return table;
}

}  // namespace

bool enter_break_point_solver(const std::string& law, break_point_solver solver) {
  auto& table = solvers();
  const auto [at, inserted] = table.try_emplace(law, solver);
  if (!inserted && at->second != solver)
    throw model_error(model_error_code::duplicate_name, {},
                      "two units fit break-points for the law " + quoted(law));
  return true;
}

break_point_solver find_break_point_solver(const std::string& law) {
  const auto& table = solvers();
  const auto at = table.find(law);
  return at == table.end() ? nullptr : at->second;
}

std::vector<std::string> break_point_laws() {
  std::vector<std::string> names;
  for (const auto& [law, solver] : solvers()) names.push_back(law);
  return names;
}

}  // namespace laplace::model
