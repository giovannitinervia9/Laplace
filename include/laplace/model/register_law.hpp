// Entering the kernels of a law in the catalogue of laplace::model: the unit that names LAPLACE_REGISTER_LAW or
// LAPLACE_REGISTER_LAW_FORM compiles them, and the program that contains the unit finds them in the catalogue.
//
// The unit may belong to the library or to any program or shared library that links it.
#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/unit_truncated.hpp>
#include <laplace/engine/law_operations_union.hpp>
#include <laplace/engine/unit_law_operations.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/make_catalogue_entry.hpp>
#ifdef LAPLACE_CHECK_LAWS
#include <laplace/model/check_law.hpp>
#endif
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace laplace::model {

namespace detail_lowering {
bijector::scalar_bijector engine_map(const map_description& m);  // src/model/link_value.cpp
}

namespace detail_register {

// the structures of a vector law that have a name in a description
template <class S>
struct structure_of;
template <>
struct structure_of<pdmat::unstructured_pdmat<bijector::log_cholesky_bijector>> {
  static structure_description description() { return unstructured_structure(); }
};
template <>
struct structure_of<pdmat::unstructured_corr_pdmat> {
  static structure_description description() { return unstructured_correlation(); }
};
template <class R>
struct structure_of<pdmat::unit_diagonal_scaled_pdmat<R>> {
  static structure_description description() { return scaled_structure(structure_of<R>::description()); }
};

template <class S>
struct structure_at {
  static S make(const structure_description&, int dimension) { return S(dimension); }
};
template <class R>
struct structure_at<pdmat::unit_diagonal_scaled_pdmat<R>> {
  static pdmat::unit_diagonal_scaled_pdmat<R> make(const structure_description& s, int dimension) {
    return pdmat::unit_diagonal_scaled_pdmat<R>(structure_at<R>::make(s.correlation.at(0), dimension),
                                                s.name == "common_scale");
  }
};

template <class T>
inline constexpr bool is_atom_mixture = false;
template <class D, distrib::atom_mode... M>
inline constexpr bool is_atom_mixture<distrib::atom_mixture_distrib<D, M...>> = true;

// How a type is read as a form of a law: the wrapped law, what wraps it, and its instance from a description.
// The order of the wrappers is that of distrib_form, checked by `rank`.
template <class D>
struct form_of {
  static_assert(!distrib::distrib_is_censored<D>() && !distrib::detail_truncated::is_unit_truncated<D>::value,
                "this wrapper is not a form of a law: a window is censored_distrib over unit_truncated_distrib");
  static constexpr int rank = 0;
  using law = D;
  static distrib_form form() { return {}; }
  static D instance(const distrib_description&, int dimension) {
    if constexpr (!distrib::multivariate_distrib<D>) return inner_law<D>();
    else if constexpr (std::is_constructible_v<D, int, double>) return D(dimension, 0.0);  // a size, read per unit
    else return D(dimension);
  }
};

// nvcc also reads atom_mixture_distrib<D, M...> as E<D>, with no point: asked first, the class is not built
template <class S, template <class> class E>
  requires(!is_atom_mixture<E<S>> && distrib::multivariate_distrib<E<S>>)
struct form_of<E<S>> {
  static constexpr int rank = 0;
  using law = E<S>;
  static distrib_form form() { return {.structure = structure_text(structure_of<S>::description())}; }
  static law instance(const distrib_description& d, int dimension) {
    const structure_description s = d.structure.value_or(scaled_structure(unstructured_correlation()));
    return law(structure_at<S>::make(s, dimension));
  }
};

// The map is a value of the instance, so one type serves every map.
template <class D>
struct form_of<distrib::transformed_distrib<D>> {
  static constexpr int rank = 0;
  using law = typename form_of<D>::law;
  static_assert(std::is_same_v<law, D> && !distrib::multivariate_distrib<D>,
                "transformed_distrib goes on the law of one number itself, inside every other wrapper");
  static distrib_form form() { return {.transformed = true}; }
  static distrib::transformed_distrib<D> instance(const distrib_description& d, int dimension) {
    return distrib::transformed(form_of<D>::instance(d, dimension), detail_lowering::engine_map(d.transformation.value()));
  }
};

template <class D>
struct form_of<distrib::truncated_distrib<D>> {
  static constexpr int rank = 1;
  static_assert(form_of<D>::rank < rank, "the wrappers of a form are, from the law: bounds, points of mass, components, window");
  using law = typename form_of<D>::law;
  static distrib_form form() {
    distrib_form f = form_of<D>::form();
    f.truncated = true;
    return f;
  }
  static distrib::truncated_distrib<D> instance(const distrib_description& d, int dimension) {
    const constant_window w = truncation_window(d.truncation.value_or(truncation_bounds{}));
    return distrib::truncated(form_of<D>::instance(d, dimension), w.after, w.up_to, true);
  }
};

template <class D, distrib::atom_mode... M>
struct form_of<distrib::atom_mixture_distrib<D, M...>> {
  static constexpr int rank = 2;
  static_assert(form_of<D>::rank < rank, "the wrappers of a form are, from the law: bounds, points of mass, components, window");
  using law = typename form_of<D>::law;
  static distrib_form form() {
    distrib_form f = form_of<D>::form();
    f.atoms = {(M == distrib::atom_mode::inflated ? atom_kind::inflated : atom_kind::adjusted)...};
    return f;
  }
  static distrib::atom_mixture_distrib<D, M...> instance(const distrib_description& d, int dimension) {
    distrib::atom_mixture_distrib<D, M...> a{.parent = form_of<D>::instance(d, dimension), .atom_alr = {}, .point = {}};
    for (std::size_t j = 0; j < sizeof...(M); ++j) a.point[j] = d.atoms.at(j).point;
    return a;
  }
};

template <class D, int K>
struct form_of<distrib::finite_mixture_distrib<D, K>> {
  static constexpr int rank = 3;
  static_assert(form_of<D>::rank < rank, "the wrappers of a form are, from the law: bounds, points of mass, components, window");
  using law = typename form_of<D>::law;
  static distrib_form form() {
    distrib_form f = form_of<D>::form();
    f.components = K;
    return f;
  }
  static distrib::finite_mixture_distrib<D, K> instance(const distrib_description& d, int dimension) {
    distrib::finite_mixture_distrib<D, K> m{};
    for (D& component : m.component) component = form_of<D>::instance(d, dimension);
    return m;
  }
};

template <class D>
struct form_of<distrib::censored_distrib<distrib::unit_truncated_distrib<D>>> {
  static constexpr int rank = 4;
  static_assert(form_of<D>::rank < rank, "the wrappers of a form are, from the law: bounds, points of mass, components, window");
  using law = typename form_of<D>::law;
  static distrib_form form() {
    distrib_form f = form_of<D>::form();
    f.windowed = true;
    return f;
  }
  static auto instance(const distrib_description& d, int dimension) {
    return distrib::censored(distrib::unit_truncated(form_of<D>::instance(d, dimension)));
  }
};

// The law of one component of a form, with the window that the form has around the components; void without components.
template <class T>
struct one_component {
  using type = void;
};
template <class D, int K>
struct one_component<distrib::finite_mixture_distrib<D, K>> {
  using type = D;
};
template <class D>
  requires(!std::is_void_v<typename one_component<D>::type>)
struct one_component<distrib::censored_distrib<distrib::unit_truncated_distrib<D>>> {
  using type = distrib::censored_distrib<distrib::unit_truncated_distrib<typename one_component<D>::type>>;
};

// A form without its window, the law that unit_law_operations reads: the window of a row is given beside it.
template <class T>
struct without_window {
  using type = T;
};
template <class D>
struct without_window<distrib::censored_distrib<distrib::unit_truncated_distrib<D>>> {
  using type = D;
};

// the parameters by which add_form() compares a law with its entry
template <class D>
std::vector<std::string> parameter_names() {
  std::vector<std::string> names;
  if constexpr (!distrib::multivariate_distrib<D>)
    for (int j = 0; j < D::n_params; ++j) names.push_back(D::params[j].name);
  return names;
}

// writes `law` in the spec of a model whose table holds it at index 0
template <class T>
int write_law(const T& law, engine::row_model_spec& spec) {
  spec.distrib = 0;
  spec.distrib_instance = engine::make_row_distrib_instance(law);
  if constexpr (distrib::multivariate_distrib<T>) {
    int n = law.theta_size();  // the numbers after the vector of locations, or of shares without the last
    n += requires { law.categories; } ? spec.response_dimension - 1 : spec.response_dimension;
    return n;
  } else {
    return T::n_params;
  }
}

template <class T, template <class...> class... Lists>
distrib_compiled_form compiled_form(distrib_form form) {
  static_assert(sizeof...(Lists) > 0, "name at least one kind of list, for example laplace::engine::distrib_list");
  const engine::law_operations& operations = engine::law_operations_on<Lists<T>...>();
  constexpr bool host =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
  return {.form = std::move(form),
          .capabilities = operations.capabilities(0),
          .operations = &operations,
          .devices = {host ? compute_device::cpu : compute_device::gpu},
          .law_parameters = {},
          .write_instance = {}};
}

}  // namespace detail_register

/// \ingroup model_compiled_forms
/// \brief Compiles a type for one law of the catalogue and enters it as a form of that law.
///
/// The form is read from the type: `transformed_distrib`, `truncated_distrib`, `atom_mixture_distrib`, `finite_mixture_distrib` and
/// `censored_distrib` over `unit_truncated_distrib` are properties, what is inside them is the law, and a vector law is
/// read with its structure.
/// \tparam T The type.
/// \tparam Lists The kinds of list to compile it for, the cheapest first: `distrib_list`, `smooth_distrib_list`,
/// `response_distrib_list`, `recursive_distrib_list`, `hidden_chain_distrib_list`, `latent_class_distrib_list` of
/// `laplace::engine`.
/// \param name The name of the law, whose entry may be added before or after.
/// \return `true`, so that a constant with static storage can call it.
/// \throw laplace::model::model_error As distrib_registry::add_form().
/// \see LAPLACE_REGISTER_LAW_FORM
template <class T, template <class...> class... Lists>
bool enter_law_form(const std::string& name) {
  using read = detail_register::form_of<T>;
  distrib_compiled_form f = detail_register::compiled_form<T, Lists...>(read::form());
  f.law_parameters = detail_register::parameter_names<typename read::law>();
  f.write_instance = [](const distrib_description& law, int dimension, engine::row_model_spec& spec) {
    spec.response_dimension = dimension;
    return detail_register::write_law(read::instance(law, dimension), spec);
  };
  using unit_law = typename detail_register::without_window<T>::type;
  f.unit_operations = &engine::unit_law_operations_on<unit_law>();
  f.unit_instance = [](const distrib_description& law, int dimension) {
    return engine::make_row_distrib_instance(detail_register::form_of<unit_law>::instance(law, dimension));
  };
#ifdef LAPLACE_CHECK_LAWS
  using inner = typename read::law;
  f.check = std::make_shared<checkable_law_of<inner>>(detail_register::form_of<inner>::instance({}, 2));
#endif
  using component = typename detail_register::one_component<T>::type;
  if constexpr (!std::is_void_v<component>) {
    if constexpr (engine::detail_inner_start::distrib_declares_start<typename read::law>)
      f.component_start = [](const distrib_description& law, const std::vector<double>& y, const std::vector<double>& data) {
        const auto theta = distrib::distrib_param_values(
            distrib::distrib_start_value(detail_register::form_of<component>::instance(law, 1), y, data));
        return std::vector<double>(theta.begin(), theta.end());
      };
  }
  distrib_catalogue().add_form(name, std::move(f));
  return true;
}

/// \ingroup model_compiled_forms
/// \brief Compiles a type that is a law by itself, whatever it is made of, and enters it as the plain form of that law.
/// \tparam T The type, univariate.
/// \tparam Lists As for enter_law_form().
/// \param name The name of the law, whose entry may be added before or after.
/// \param law The instance that the models hold, with the constants of the law (bounds, points, a map). Its parameters
/// are not read. #LAPLACE_REGISTER_LAW takes the default of the type, so a law with bounds or a map calls this function.
/// \return `true`.
/// \throw laplace::model::model_error As distrib_registry::add_form().
/// \see LAPLACE_REGISTER_LAW
template <class T, template <class...> class... Lists>
bool enter_law(const std::string& name, const T& law = detail_register::inner_law<T>()) {
  static_assert(!distrib::multivariate_distrib<T>, "enter_law takes the law of one number; see enter_law_form");
  distrib_compiled_form f = detail_register::compiled_form<T, Lists...>({});
  f.law_parameters = detail_register::parameter_names<T>();
  f.write_instance = [law](const distrib_description&, int, engine::row_model_spec& spec) {
    return detail_register::write_law(law, spec);
  };
  if constexpr (!distrib::distrib_is_censored<T>() && !distrib::detail_truncated::is_unit_truncated<T>::value) {
    f.unit_operations = &engine::unit_law_operations_on<T>();
    f.unit_instance = [law](const distrib_description&, int) { return engine::make_row_distrib_instance(law); };
#ifdef LAPLACE_CHECK_LAWS
    f.check = std::make_shared<checkable_law_of<T>>(law);
#endif
  }
  distrib_catalogue().add_form(name, std::move(f));
  return true;
}

}  // namespace laplace::model

#define LAPLACE_REGISTER_JOIN_(a, b) a##b
#define LAPLACE_REGISTER_JOIN(a, b) LAPLACE_REGISTER_JOIN_(a, b)

// The line by which read_law_library() finds a form in the file of a library; `text` is a string literal.
#if defined(_MSC_VER)
// cl has no [[gnu::used]] and drops an object that nobody reads, so the address is written to a volatile pointer at the load
namespace laplace::model::detail_register {
inline const char* volatile last_form_record = nullptr;
}
#define LAPLACE_LAW_FORM_RECORD(text)                                                                \
  namespace {                                                                                        \
  [[maybe_unused]] const bool LAPLACE_REGISTER_JOIN(laplace_law_form_, __COUNTER__) =                \
      (::laplace::model::detail_register::last_form_record = "laplace-law-form/1 " text "\n", true); \
  }
#else
#define LAPLACE_LAW_FORM_RECORD(text)                                                                \
  namespace {                                                                                        \
  [[gnu::used]] constexpr char LAPLACE_REGISTER_JOIN(laplace_law_form_, __COUNTER__)[] =             \
      "laplace-law-form/1 " text "\n";                                                               \
  }
#endif

// `enter` is enter_law or enter_law_form. The units of cmake/law_units.cmake use it with their own name as `text`.
#define LAPLACE_REGISTER_LAW_AS(text, enter, name, ...)                                              \
  LAPLACE_LAW_FORM_RECORD(text)                                                                      \
  namespace {                                                                                        \
  [[maybe_unused]] const bool LAPLACE_REGISTER_JOIN(laplace_law_entered_, __COUNTER__) =             \
      ::laplace::model::enter<__VA_ARGS__>(name);                                                    \
  }

/// \ingroup model_compiled_forms
/// \brief Enters a law when the program or the shared library that contains the unit is loaded.
///
/// `LAPLACE_REGISTER_LAW(name, type, kinds...)`, outside every namespace: the name of the law (a string literal), its
/// type, and the kinds of list to compile it for. The type may contain commas.
/// \see laplace::model::enter_law()
#define LAPLACE_REGISTER_LAW(name, ...)                                                              \
  LAPLACE_REGISTER_LAW_AS(name ": " #__VA_ARGS__, enter_law, name, __VA_ARGS__)

/// \ingroup model_compiled_forms
/// \brief Enters a form of a law of the catalogue; the arguments are those of #LAPLACE_REGISTER_LAW.
/// \see laplace::model::enter_law_form()
#define LAPLACE_REGISTER_LAW_FORM(name, ...)                                                         \
  LAPLACE_REGISTER_LAW_AS(name ": " #__VA_ARGS__, enter_law_form, name, __VA_ARGS__)
