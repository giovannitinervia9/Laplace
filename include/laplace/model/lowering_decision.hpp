// What the lowering of a described model chose.
#pragma once

#include <string>
#include <vector>

namespace laplace::model {

/// \ingroup model_lowering
/// \brief Something that was chosen or done and that the description does not say.
struct lowering_decision {
  std::string equation;     ///< the equation, or empty
  std::string term;         ///< the term, or empty
  std::string text;         ///< a sentence
  std::vector<int> held{};  ///< the coordinates that it keeps fixed
  bool operator==(const lowering_decision&) const = default;
};

}  // namespace laplace::model
