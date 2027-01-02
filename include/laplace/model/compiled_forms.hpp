// The compiled forms of a law: which wrappings of the law have their kernels in the program, what each can do, and the
// choice of the one that serves a described law.
//
// Host code on the standard library only: the kernels are named by the units that enter the forms (register_law.hpp).
#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <laplace/engine/law_capabilities.hpp>
#include <laplace/model/distrib_description.hpp>

namespace laplace::engine {
class law_operations;
class unit_law_operations;
struct row_distrib_instance;
struct row_model_spec;
}  // namespace laplace::engine

namespace laplace::model {

class checkable_law;  // check_law.hpp

/// \ingroup model_compiled_forms
/// \brief What wraps a law in one compiled type.
///
/// The members are in the order in which the properties are applied. A form without any of them is the law itself.
/// \see form_text()
struct distrib_form {
  /// Vector laws with a matrix: the name of its structure, as structure_text() gives it. A copula: its name, with the
  /// structure of its correlation, for example `student(unstructured_correlation)`.
  std::string structure{};
  /// A copula: the laws of its margins, each once. Those of a compiled form are all the laws that it can take, in the
  /// order of its type.
  std::vector<std::string> margins{};
  bool transformed = false;         ///< the variable is transformed by a map
  bool truncated = false;           ///< constant bounds, kept in the law
  std::vector<atom_kind> atoms{};   ///< the points of mass, in their order
  int components = 1;               ///< the number of components
  /// An interval and a window per row, in the data fields `entry`, `exit` and `upper`. A copula: an interval for each
  /// response of a row, whose upper ends are the data of the law.
  bool windowed = false;
  bool operator==(const distrib_form&) const = default;
};

/// \ingroup model_compiled_forms
/// \brief The name of a structure in a form, for example `scaled(unstructured_correlation)`.
std::string structure_text(const structure_description& structure);

/// \ingroup model_compiled_forms
/// \brief The name of a form: `plain`, or its properties joined by a comma, for example `truncated, inflated`.
std::string form_text(const distrib_form& form);

/// \ingroup model_compiled_forms
/// \brief Whether a compiled form serves the form of a description: the two are equal, but a compiled copula may take
/// laws of margins that the description does not have.
bool form_serves(const distrib_form& compiled, const distrib_form& described);

/// \ingroup model_compiled_forms
/// \brief The form of a law with the properties stated on it.
/// \param law The law. A held parameter does not change the form.
/// \param windowed Whether the response is censored or has a window per row. The constant bounds of a law without points
/// of mass and components are then written in the window, and `truncated` is not set.
distrib_form described_form(const distrib_description& law, bool windowed = false);

/// \ingroup model_compiled_forms
/// \brief Where the kernels of a form run.
enum class compute_device {
  cpu,  ///< the processor
  gpu   ///< the graphics card
};

/// \ingroup model_compiled_forms
/// \brief One form of a law whose kernels are in the program.
///
/// A law may have several with the same `form` and different capabilities, each compiled in a unit of its own.
struct distrib_compiled_form {
  distrib_form form;                                    ///< what wraps the law
  engine::law_capabilities capabilities;                ///< what its kernels do
  const engine::law_operations* operations = nullptr;  ///< the operations, with the law at index 0; never null in the catalogue
  std::vector<compute_device> devices;                  ///< where the kernels run
  std::vector<std::string> law_parameters;              ///< the parameters of the wrapped law; empty for a vector law
  /// Writes in `spec` the instance of the law that a description gives, with its constant bounds and points of mass, for
  /// a response of the given dimension, and returns the number of parameters of the instance.
  std::function<int(const distrib_description&, int, engine::row_model_spec&)> write_instance;
  /// A form with components: the starting values of one component, from the responses of some rows and their data fields,
  /// row by row. They are the parameters of the law without components, in its order and on the scale that it reads. Empty
  /// for a form without components and for a law that computes no start.
  std::function<std::vector<double>(const distrib_description&, const std::vector<double>&, const std::vector<double>&)>
      component_start{};
  /// The law of a row after the fit: its probabilities, quantiles, moments and draws, for the form without its window.
  /// Null when the unit that entered the form gave none.
  const engine::unit_law_operations* unit_operations = nullptr;
  /// The instance that `unit_operations` reads, from a description and the dimension of the response. The constant bounds
  /// that go in the window of a windowed form are not in it. Empty when `unit_operations` is null.
  std::function<engine::row_distrib_instance(const distrib_description&, int)> unit_instance{};
  /// A copula: `unit_operations` of each law of `form.margins`, in their order, for a response that has that law. Empty
  /// for another law.
  std::vector<const engine::unit_law_operations*> margin_operations{};
  /// A copula: the law of one of its margins with its points of mass, for the functions of `margin_operations`.
  std::function<engine::row_distrib_instance(const distrib_description&)> margin_instance{};
  /// The law inside the wrappers, for check_law(); null unless the unit was compiled with `LAPLACE_CHECK_LAWS`.
  std::shared_ptr<const checkable_law> check{};
  /// \brief Whether two are the same, the functions left out.
  bool operator==(const distrib_compiled_form& o) const {
    return form == o.form && capabilities == o.capabilities && operations == o.operations && devices == o.devices &&
           law_parameters == o.law_parameters && unit_operations == o.unit_operations &&
           margin_operations == o.margin_operations;
  }
};

/// \ingroup model_compiled_forms
/// \brief A margin of a copula in distrib_form::margins: the name of its law and, in brackets, its form, for example
/// `gamma1` or `gamma1 (adjusted)`.
/// \param margin The law of the margin.
std::string margin_text(const distrib_description& margin);

/// \ingroup model_compiled_forms
/// \brief The name of the unit of the CMake option `LAPLACE_LAW_UNITS` that compiles a form, for example
/// `poisson-latent2`; empty when the option has none.
/// \param law The name of the law.
/// \param form The form.
/// \param capabilities What its kernels must do.
std::string law_unit_name(const std::string& law, const distrib_form& form, const engine::law_capabilities& capabilities);

/// \ingroup model_compiled_forms
/// \brief The values that a law can take under constant bounds: greater than `after`, up to `up_to` included.
struct constant_window {
  double after = -std::numeric_limits<double>::infinity();  ///< excluded; the value of the data field `entry`
  double up_to = std::numeric_limits<double>::infinity();   ///< included; the value of the data field `exit`
  bool operator==(const constant_window&) const = default;
};

/// \ingroup model_compiled_forms
/// \brief The window of the bounds of a truncation.
///
/// A bound that is included below, or excluded above, is moved to the nearest double below it, so the same rule holds
/// for continuous and for discrete laws.
constant_window truncation_window(const truncation_bounds& bounds);

/// \ingroup model_compiled_forms
/// \brief What a model asks of the form of its law, beyond what the law says.
struct compiled_form_request {
  /// What the kernels must do. The latent classes and the hidden states of the law are added to it.
  engine::law_capabilities capabilities{.rows = true};
  bool windowed = false;  ///< the response is censored or has a window per row
};

/// \ingroup model_compiled_forms
/// \brief The compiled form that serves a described law, and what the model has to write for it.
struct compiled_form_choice {
  distrib_compiled_form form;                ///< the form
  /// Parameters to feed by a predictor that has only an offset; one held in margin k of a copula is `margin k: <name>`.
  std::vector<std::string> held_by_offset;
  std::optional<constant_window> window;     ///< set when the bounds of the law go in the window: to intersect with those of the rows
  std::string cost;                          ///< what the choice costs against the form described; empty: nothing
};

/// \ingroup model_compiled_forms
/// \brief The compiled form that serves a described law.
///
/// The form described is taken when it is compiled. Otherwise a law without other properties than constant bounds may be
/// served by its windowed form, and a copula by the one for censored responses. A parameter that is held is fed by an offset.
/// \param law The law.
/// \param request What the model asks.
/// \return The choice.
/// \throw laplace::model::model_error If the catalogue has no such law, or no compiled form serves it. The message names
/// what is compiled for the law and the laws that are compiled for what was asked, the closest name first. A
/// replacement that no test has compared with the law is refused as not verified in this version.
compiled_form_choice find_compiled_form(const distrib_description& law, const compiled_form_request& request = {});

}  // namespace laplace::model
