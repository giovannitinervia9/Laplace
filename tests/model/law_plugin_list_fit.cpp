// The engine on the list of the exponential law: what a law of a library is compared with (law_plugin_fit_common.hpp).
#include "law_plugin_fit_common.hpp"

#include <laplace/distrib/exponential.hpp>

namespace law_plugin_test {
namespace {
using list = le::distrib_list<ld::exponential_distrib>;
law_case exponential_case() { return list_case(ld::exponential_distrib{}, exponential_model()); }
const auto unchanged = [](auto&) {};
}  // namespace

outcome list_criterion() { return criterion<list>(exponential_case(), unchanged); }
outcome list_fit() { return marginal_fit<list>(exponential_case(), unchanged); }

}  // namespace law_plugin_test
