// The law of a block of coefficients as data: which penalty of the engine it is, and its hyperparameters with their
// names, domains, links and settings. A penalty is minus the log of a prior, so ridge, lasso and the others are names of
// laws here, never cases of their own.
//
// Host code on the standard library only: the compiled penalties are made by block_penalties.hpp.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/distrib_description.hpp>

namespace laplace::model {

// ---------------------------------------------------------------- structures of a block

/// \ingroup model_block_laws
/// \brief The same variance for every coordinate, and no covariance.
inline structure_description scaled_identity_structure() { return {.name = "scaled_identity"}; }
/// \ingroup model_block_laws
/// \brief A matrix without restrictions, whose free coordinates are the entries of its logarithm.
inline structure_description matrix_log_structure() { return {.name = "matrix_log"}; }
/// \ingroup model_block_laws
/// \brief A correlation without restrictions, whose free coordinates are the entries of its logarithm.
inline structure_description matrix_log_correlation() { return {.name = "matrix_log_correlation"}; }
/// \ingroup model_block_laws
/// \brief One standard deviation common to all coordinates, with the given correlation.
inline structure_description common_scale_structure(structure_description correlation) {
  structure_description s{.name = "common_scale"};
  s.correlation.push_back(std::move(correlation));
  return s;
}
/// \ingroup model_block_laws
/// \brief The matrix whose inverse has ones on its diagonal and is proportional, row by row and column by column, to the
/// inverse of the given correlation.
///
/// With \f$C\f$ the correlation and \f$D\f$ the diagonal matrix of the square roots of the diagonal of \f$C^{-1}\f$, the
/// matrix is \f$D C D\f$. It has the parameters of \f$C\f$ and no scale. In the laws whose matrix is a precision it can be
/// given to scaled_structure() and common_scale_structure(), whose scales are then the standard deviations of the
/// coordinates.
inline structure_description correlation_inverse_structure(structure_description correlation) {
  structure_description s{.name = "correlation_inverse"};
  s.correlation.push_back(std::move(correlation));
  return s;
}

namespace detail_block {
// Whether the scales of a structure are over a matrix whose inverse has unit diagonal.
inline bool scales_an_inverse(const structure_description& s) {
  return (s.name == "scaled" || s.name == "common_scale") && s.correlation.size() == 1 &&
         s.correlation.front().name == "correlation_inverse";
}
}  // namespace detail_block

// ---------------------------------------------------------------- the description and its table

/// \ingroup model_block_laws
/// \brief A block of coefficients and its law.
struct block_description {
  /// One law for the whole block, or one univariate law per coordinate, which are then independent.
  std::vector<distrib_description> laws;
  std::vector<std::string> coordinates;  ///< the names of the coordinates of the block
  /// 0: the law is that of the coefficients. 1 to 3: it is that of their differences of this order, for a law of
  /// independent coordinates.
  int difference_order = 0;
  /// One positive number per coordinate, or none: the law is that of the coefficients times these numbers.
  std::vector<double> weights{};
  int matrices = 1;  ///< law `quadratic`: how many matrices its precision sums, each with a weight of its own
};

/// \ingroup model_block_laws
/// \brief From what a hyperparameter starts when it is estimated.
enum class block_start_rule {
  standard_deviation,  ///< from a standard deviation of the coefficients
  trace_ratio          ///< from the ratio between the trace of the information and that of the matrix of the penalty
};

/// \ingroup model_block_laws
/// \brief One hyperparameter of the law of a block.
///
/// Its free coordinate is always `default_link` of its natural value. The engine keeps a third number, from which
/// `outer_map` leads to the free coordinate: the natural value itself for a parameter of a law, the free coordinate for
/// a parameter of a matrix.
struct block_hyperparameter : described_parameter {
  hyper_setting setting;      ///< estimated, held at a value or chosen among candidates
  map_description outer_map;  ///< from the number that the engine keeps to the free coordinate
  block_start_rule start = block_start_rule::standard_deviation;  ///< from what it starts
  int law = 0;  ///< the law it belongs to, counted from zero; not zero only with one law per coordinate
  bool operator==(const block_hyperparameter&) const = default;
};

/// \ingroup model_block_laws
/// \brief Which penalties of the engine a law belongs to.
enum class block_law_form {
  elliptical,   ///< a multivariate Gaussian or power exponential over a matrix structure
  independent,  ///< the same univariate law for every coordinate, or for every difference
  nonconvex,    ///< SCAD or MCP on every coordinate, or on every difference
  quadratic     ///< a Gaussian whose precision is a weighted sum of given matrices
};

/// \ingroup model_block_laws
/// \brief One law of a block, reduced to a penalty type of the engine.
struct block_law_entry {
  block_law_form form = block_law_form::elliptical;  ///< the group of penalty types
  std::string law;                                   ///< the name of the law in `laplace/distrib/` or `laplace/penalty/`
  structure_description structure;                   ///< elliptical laws: the structure of the matrix
  std::vector<double> location;                      ///< the value the law is centred at, one per coordinate; empty: 0
  std::vector<double> constants;                     ///< parameters fixed by the name of the law, after the others
  bool operator==(const block_law_entry&) const = default;
};

/// \ingroup model_block_laws
/// \brief The law of a block after its description is read: made by describe_block_law().
struct block_law_table {
  std::vector<std::string> coordinates;               ///< the names of the coordinates
  std::vector<block_law_entry> laws;                  ///< one, or one per coordinate
  std::vector<block_hyperparameter> hyperparameters;  ///< in the order of the laws, and in each in that of the engine
  int difference_order = 0;                           ///< the order of the differences the law is given to
  std::vector<double> weights;                        ///< the numbers that multiply the coefficients; may be empty
  int matrices = 0;                                   ///< how many matrices of the data the law reads
};

/// \ingroup model_block_laws
/// \brief The names that a law of a block can have, in alphabetical order.
std::vector<std::string> block_law_names();

/// \ingroup model_block_laws
/// \brief Reads the law of a block: which penalty it is, its hyperparameters and their settings.
///
/// The univariate laws are looked up in the \ref model_catalogue "catalogue", so the program must link
/// `Laplace::catalogue`.
/// \param block The block.
/// \return The table.
/// \throw laplace::model::model_error If the law, a structure or a setting is not one that a block can have, if a number
/// is outside the domain of its parameter, or if a hyperparameter that cannot be estimated has no value.
block_law_table describe_block_law(const block_description& block);

/// \ingroup model_block_laws
/// \brief Checks that two hyperparameters can be one: the engine shares a free coordinate between them.
/// \throw laplace::model::model_error If their domains, links or stored numbers differ.
void check_shared_hyperparameters(const block_hyperparameter& a, const block_hyperparameter& b);

}  // namespace laplace::model
