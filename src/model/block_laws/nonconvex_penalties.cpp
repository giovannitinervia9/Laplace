// SCAD and MCP, the penalties that are not the logarithm of a density.
#include "mapped_penalty.hpp"

#include <laplace/penalty/nonconvex_penalty.hpp>

namespace laplace::model::detail_block {

penalty_pointer nonconvex_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "scad") return mapped_penalty(n, [](int rows) { return penalty::scad_penalty{rows}; });
  if (law == "mcp") return mapped_penalty(n, [](int rows) { return penalty::mcp_penalty{rows}; });
  return nullptr;
}

}  // namespace laplace::model::detail_block
