// The catalogue of laws as data: what can be asked of a law by its name (its parameters with their domains and default
// links, its data fields, what it declares), and the parameters of a described law once its properties are applied.
//
// Host code on the standard library only: the entries are made elsewhere (make_catalogue_entry.hpp), from the types.
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_description.hpp>
#include <laplace/model/model_error.hpp>

namespace laplace::model {

/// \ingroup model_catalogue
/// \brief Whether the values of a law have a density or a mass.
enum class distrib_value_kind {
  continuous,  ///< a density on the real line
  discrete     ///< a mass on integers
};

/// \ingroup model_catalogue
/// \brief How many numbers a parameter of the catalogue stands for.
enum class parameter_extent {
  one,             ///< one number
  per_coordinate,  ///< a vector law: one number per coordinate, named `<coordinate>.<name>`
  per_label        ///< a vector law of shares: one share per coordinate but the last, named `<name>[<coordinate>]`
};

/// \ingroup model_catalogue
/// \brief One parameter of a law.
struct distrib_parameter {
  std::string name;              ///< its name
  double lower = 0.0;            ///< the lower end of its open domain; may be minus infinity
  double upper = 0.0;            ///< the upper end of its open domain; may be infinity
  bool circular = false;         ///< the parameter is an angle, and its domain has no ends
  map_description default_link;  ///< the link of an equation that gives none; see default_link_map()
  std::string meaning;           ///< what the parameter is, in one phrase
  /// The derivatives of the log-density in the parameter that are continuous wherever the value of the law is; not
  /// set: all of them.
  std::optional<int> continuous_order{};
  std::vector<double> kinks{};     ///< the values of the parameter at which the log-density is not smooth in it
  int kinks_continuous_order = 0;  ///< the derivatives that are continuous at `kinks`
  bool location = false;           ///< the parameter says where the values are: a mean, a median, a probability
  parameter_extent extent = parameter_extent::one;  ///< how many numbers it stands for
  bool operator==(const distrib_parameter&) const = default;
};

/// \ingroup model_catalogue
/// \brief One number per row that a law needs and that is not a parameter.
struct distrib_data_field {
  std::string name;     ///< its name
  std::string meaning;  ///< what it holds
  bool operator==(const distrib_data_field&) const = default;
};

/// \ingroup model_catalogue
/// \brief What the catalogue knows of one law.
struct distrib_catalogue_entry {
  std::string name;                                          ///< the name of the law, as named_distrib() takes it
  distrib_value_kind kind = distrib_value_kind::continuous;  ///< continuous or discrete
  /// Its parameters, in the order of the law. Those of a matrix and of margins depend on the description:
  /// see described_parameters().
  std::vector<distrib_parameter> parameters;
  std::vector<distrib_data_field> data_fields;               ///< the numbers per row that it needs
  double support_lower = 0.0;                                ///< the smallest value, or the limit of the values
  double support_upper = 0.0;                                ///< the largest value, or the limit of the values
  std::string support_upper_field;     ///< the data field that is the largest value; empty: `support_upper` is
  /// The law computes starting values of its parameters from a sample; a copula, when the laws of its margins do.
  bool has_start_value = false;
  bool has_expected_info = false;      ///< the law has its own expected information
  /// Continuous laws: the derivatives of the log-density in the value that are continuous; not set: all of them.
  std::optional<int> value_continuous_order;
  bool vector = false;           ///< the value is a vector; the ends of the values are those of each coordinate
  bool takes_structure = false;  ///< vector laws: the law has a matrix, whose structure the description gives
  bool takes_margins = false;    ///< vector laws: the coordinates have laws of their own, joined by a copula
  bool matrix_is_precision = false;  ///< vector laws: the matrix is the inverse of the covariance or scale matrix
  /// vector laws: with unstructured_structure(), a row may miss some of its components
  bool takes_missing_components = false;
  /// Its compiled forms, those with the same `form` from the one that does least; add_form() enters them.
  std::vector<distrib_compiled_form> forms;
  bool operator==(const distrib_catalogue_entry&) const = default;
};

/// \ingroup model_catalogue
/// \brief The link that follows from the domain of a parameter.
///
/// The real line and an angle take identity_map(), \f$(0, \infty)\f$ log_map(), \f$(0, 1)\f$ logit_map(),
/// \f$(a, \infty)\f$ lower_bounded_map(), \f$(-\infty, b)\f$ upper_bounded_map() and any other \f$(a, b)\f$
/// bounded_map().
/// \throw laplace::model::model_error Unless `lower < upper`.
map_description default_link_map(double lower, double upper, bool circular = false);

/// \ingroup model_catalogue
/// \brief The laws by name.
/// \see distrib_catalogue()
class distrib_registry {
 public:
  /// \brief Adds a law.
  /// \throw laplace::model::model_error If the name is empty or taken.
  void add(distrib_catalogue_entry entry);
  /// \brief Adds a compiled form to the law with this name, which may be added before or after it.
  /// \throw laplace::model::model_error If the law has already this form with the same capabilities, or the form wraps a
  /// law with other parameters.
  void add_form(const std::string& name, distrib_compiled_form form);
  /// \brief Adds the laws of another registry and its compiled forms, whose laws may be in either.
  /// \return The forms added, one sentence each.
  /// \throw laplace::model::model_error As add() and add_form(), or if a form is of a law that neither has. What was added
  /// before the refusal stays.
  std::vector<std::string> add_all(const distrib_registry& other);
  /// \brief Whether there is a law with this name.
  bool contains(std::string_view name) const { return entries_.contains(name); }
  /// \brief The law with this name.
  /// \throw laplace::model::model_error If there is none; the message lists the names, the closest first.
  const distrib_catalogue_entry& entry(std::string_view name) const;
  /// \brief The names in alphabetical order, whatever the order in which the laws were added.
  std::vector<std::string> names() const;

 private:
  std::map<std::string, distrib_catalogue_entry, std::less<>> entries_;
  std::map<std::string, std::vector<distrib_compiled_form>> waiting_;  // forms whose law was not added yet
};

/// \ingroup model_catalogue
/// \brief The catalogue of the program.
///
/// A program that links `Laplace::catalogue` finds in it the laws of the library when `main()` begins. Adding a law
/// while another thread reads the catalogue is not safe.
distrib_registry& distrib_catalogue();

namespace detail_catalogue {
// distrib_catalogue() gives this registry from now on: a library of compiled laws reads the catalogue of its program
void use(distrib_registry& catalogue);
}  // namespace detail_catalogue

/// \ingroup model_catalogue
/// \brief What a parameter of a described law belongs to.
enum class described_parameter_role {
  law,               ///< the law itself: a parameter of the catalogue
  atom_mass,         ///< a point of mass: its probability
  component_weight,  ///< the components: the probability of one of them
  transition,        ///< a chain: the probability of a move between two states
  initial_state      ///< a chain with free_initial(): the probability of a state at the first row
};

/// \ingroup model_catalogue
/// \brief One parameter of a described law.
///
/// The parameters of the law and the masses of its points are addressed by `name`, and by `component` when the law has
/// components. The other roles are addressed by numbers: `component_weight(component)` and
/// `transition(component, to)`. No equation addresses the initial state. The parameters of a vector law that repeat over
/// its coordinates have a `bare_name` as well, which addresses all the copies together.
struct described_parameter : distrib_parameter {
  described_parameter_role role = described_parameter_role::law;  ///< what it belongs to
  int component = 0;  ///< the component or state it belongs to, counted from one; 0: the law has no components
  int to = 0;         ///< transition: the state moved to, counted from one; 0 for the other roles
  std::string bare_name{};  ///< the name that addresses all the copies together; empty: `name` is the only one
  /// it is one of the numbers of the matrix of a vector law, or of the correlation of a copula
  bool of_matrix = false;
  bool on_link_scale = false;  ///< the law reads it before the inverse of its default link, so no equation gives it another link
  bool operator==(const described_parameter&) const = default;
};

/// \ingroup model_catalogue
/// \brief The parameters of a law after the properties stated on it.
///
/// The properties are applied in one order, whatever the order in which they were stated. The points of mass add the
/// parameters `mass_at_<point>`, in the order of the points. A parameter that is held leaves the table, in every
/// component. Components repeat what is left, component 1 first, and add the weights of all components but the last;
/// a chain adds instead the probability of each move to another state, row by row, and, with free_initial(), the
/// probabilities of all states but the last at the first row. A transformation and a truncation change no parameter.
///
/// The link of the probabilities that share a sum is `alr`, the additive log-ratio: the logarithm of the probability
/// over that of the reference, which is the last component, the last state, staying in the same state, or the law
/// itself for several points of mass. One point of mass takes logit_map(), which is the same number.
///
/// A vector law has first the parameters of its coordinates, then those of its matrix, then the others. Without a
/// structure the matrix is `scaled_structure(unstructured_correlation())`. A setting on a bare name holds for every
/// copy that has none of its own.
/// \param law The law. The structure, the margins and the coupling are read only for a vector law.
/// \param coordinates Vector laws: the names of the coordinates, which are the columns of a response. For the law of one
/// number they may be left out.
/// \return The parameters.
/// \throw laplace::model::model_error If the catalogue has no such law, a setting names a parameter that the law does
/// not have, or a point of mass is given twice or is not finite; if the coordinates are missing, repeated or not as
/// many as the law needs; if a structure, a margin or a property does not suit a vector law.
std::vector<described_parameter> described_parameters(const distrib_description& law,
                                                      const std::vector<std::string>& coordinates = {});

}  // namespace laplace::model
