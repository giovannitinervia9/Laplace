#pragma once

// What the kernels compiled for a law can do (laplace::engine). Data and texts only: this header includes the standard
// library alone, so a catalogue of laws can store the sets without the engine. law_operations::capabilities() answers for
// a law of the table and required_capabilities() for a model, both in law_operations.hpp. Host only.

#include <algorithm>
#include <stdexcept>
#include <string>

namespace laplace::engine {

/**
 * \ingroup engine_law_table
 * \brief The parts of a model whose kernels are compiled for a law, or the parts that a model needs.
 *
 * The two numbers are exact: a finite mixture of \f$K\f$ components serves chains of \f$K\f$ states and \f$K\f$ latent
 * classes, and no other number.
 * \see law_operations::capabilities(), required_capabilities(), \ref engine_law_table
 */
struct law_capabilities {
  bool rows = false;                   ///< the passes of a model without any of the parts below
  bool smooth_of_value = false;        ///< `smooth_of_value` nodes
  bool response_through_node = false;  ///< a response that comes through a node (row_model_spec::response_value)
  bool score_recursion = false;        ///< the score-driven recursions `gas`, `gas_pq` and `gas_joint`
  int hidden_states = 0;               ///< states of a hidden Markov chain (`regime2`, `regime`), 0 for none
  int latent_classes = 0;              ///< latent classes per group, 0 for none
  bool vector_response = false;        ///< the response of a unit is a vector
  bool third_cumulant = false;         ///< the passes against a third cumulant, which the cubic correction of a kinked penalty reads
  /// \brief Whether two sets are the same.
  bool operator==(const law_capabilities&) const = default;
};

/**
 * \ingroup engine_law_table
 * \brief Whether `compiled` holds everything that `needed` asks for.
 * \param compiled What is compiled for a law.
 * \param needed What is asked.
 * \return `true` when nothing is missing.
 */
constexpr bool law_capabilities_cover(const law_capabilities& compiled, const law_capabilities& needed) {
  const auto flag = [](bool have, bool need) { return have || !need; };
  const auto number = [](int have, int need) { return need == 0 || have == need; };
  return flag(compiled.rows, needed.rows) && flag(compiled.smooth_of_value, needed.smooth_of_value) &&
         flag(compiled.response_through_node, needed.response_through_node) &&
         flag(compiled.score_recursion, needed.score_recursion) && number(compiled.hidden_states, needed.hidden_states) &&
         number(compiled.latent_classes, needed.latent_classes) && flag(compiled.vector_response, needed.vector_response) &&
         flag(compiled.third_cumulant, needed.third_cumulant);
}

/**
 * \ingroup engine_law_table
 * \brief What one law can do when its kernels are compiled for `a` and for `b`.
 * \param a First set.
 * \param b Second set, of the same law: a number is 0 or the one of `a`.
 * \return The parts of either.
 */
constexpr law_capabilities operator|(const law_capabilities& a, const law_capabilities& b) {
  return {.rows = a.rows || b.rows,
          .smooth_of_value = a.smooth_of_value || b.smooth_of_value,
          .response_through_node = a.response_through_node || b.response_through_node,
          .score_recursion = a.score_recursion || b.score_recursion,
          .hidden_states = std::max(a.hidden_states, b.hidden_states),
          .latent_classes = std::max(a.latent_classes, b.latent_classes),
          .vector_response = a.vector_response || b.vector_response,
          .third_cumulant = a.third_cumulant || b.third_cumulant};
}

/**
 * \ingroup engine_law_table
 * \brief The parts of `c` in words, separated by commas; "nothing" for an empty set.
 * \param c A set.
 * \return For example "plain rows, a smooth of a value, a third cumulant".
 */
inline std::string law_capabilities_text(const law_capabilities& c) {
  std::string s;
  const auto add = [&](bool on, const std::string& what) {
    if (on) s += (s.empty() ? "" : ", ") + what;
  };
  add(c.rows, "plain rows");
  add(c.smooth_of_value, "a smooth of a value");
  add(c.response_through_node, "a response through a node");
  add(c.score_recursion, "a score-driven recursion");
  add(c.hidden_states > 0, "a hidden chain of " + std::to_string(c.hidden_states) + " states");
  add(c.latent_classes > 0, std::to_string(c.latent_classes) + " latent classes per group");
  add(c.vector_response, "a vector response");
  add(c.third_cumulant, "a third cumulant");
  return s.empty() ? "nothing" : s;
}

/**
 * \ingroup engine_law_table
 * \brief A model needs kernels that are not compiled for the law attached to it.
 *
 * `what()` says what is needed, what is compiled and which list compiles the rest. It does not name the law, which the
 * engine knows by its index alone; needed() and compiled() let a caller who knows the name write its own text.
 * \see required_capabilities(), law_operations::capabilities(), \ref engine_law_table
 */
class law_capability_error : public std::invalid_argument {
 public:
  /**
   * \brief Builds the error and its text.
   * \param who The function that refuses, which opens the text.
   * \param law Index of the law in its table.
   * \param needed What the model needs.
   * \param compiled What is compiled for the law, which does not cover `needed`.
   */
  law_capability_error(const std::string& who, int law, const law_capabilities& needed, const law_capabilities& compiled)
      : std::invalid_argument(text(who, law, needed, compiled)), needed_(needed), compiled_(compiled) {}
  /// \brief What the model needs.
  const law_capabilities& needed() const { return needed_; }
  /// \brief What is compiled for the law.
  const law_capabilities& compiled() const { return compiled_; }

 private:
  static std::string text(const std::string& who, int law, const law_capabilities& needed, const law_capabilities& have) {
    law_capabilities part;  // what is missing, a number whole
    part.rows = needed.rows && !have.rows;
    part.smooth_of_value = needed.smooth_of_value && !have.smooth_of_value;
    part.response_through_node = needed.response_through_node && !have.response_through_node;
    part.score_recursion = needed.score_recursion && !have.score_recursion;
    part.hidden_states = needed.hidden_states == have.hidden_states ? 0 : needed.hidden_states;
    part.latent_classes = needed.latent_classes == have.latent_classes ? 0 : needed.latent_classes;
    part.vector_response = needed.vector_response && !have.vector_response;
    part.third_cumulant = needed.third_cumulant && !have.third_cumulant;
    const auto mixture = [](int K) { return "a finite_mixture_distrib of " + std::to_string(K) + " components"; };
    std::string how = "a distrib_list";
    if (part.smooth_of_value) how = "a smooth_distrib_list";
    if (part.response_through_node)
      how = "a response_distrib_list of a continuous law without data fields on the response's scale";
    if (part.score_recursion) how = "a recursive_distrib_list of a univariate law";
    if (part.hidden_states > 0) how = "a hidden_chain_distrib_list or a recursive_distrib_list of " + mixture(part.hidden_states);
    if (part.latent_classes > 0) how = "a latent_class_distrib_list of " + mixture(part.latent_classes);
    return who + ": the model needs " + law_capabilities_text(part) + ", which is not compiled for its law (law " +
           std::to_string(law) + " of the table, compiled for: " + law_capabilities_text(have) +
           "); attach law_operations_on() with " + how + ", alone or joined with other lists";
  }

  law_capabilities needed_, compiled_;
};

}  // namespace laplace::engine
