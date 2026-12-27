// The probabilities of the categories of a discrete vector response: see category_probabilities.hpp.
#include "category_probabilities.hpp"

#include "engine_map.hpp"
#include "name_list.hpp"
#include "ordinal_response.hpp"

#include <laplace/distrib/ordinal.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace laplace::model::detail_fit {

std::vector<std::vector<double>> category_probabilities(const lowered_model& fitted,
                                                        const std::vector<std::vector<double>>& read) {
  if (detail_ordinal::is_ordinal(fitted.law)) {
    const std::size_t P = read.size();
    const std::size_t K = P + 1;
    const std::size_t n = P == 0 ? 0 : read.front().size();
    const ordinal_options o = detail_ordinal::options_of(fitted.law);
    const distrib::ordinal_distrib law(static_cast<int>(K), o.type, detail_lowering::engine_map(o.link).map, o.reverse,
                                       0.0);
    const auto core = law.core();
    std::vector<std::vector<double>> out(K, std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
    std::vector<double> eta(P);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t p = 0; p < P; ++p) eta[p] = read[p][i];
      if (!core.in_domain(eta.data())) continue;
      for (std::size_t j = 0; j < K; ++j) out[j][i] = std::exp(core.log_probability(eta.data(), static_cast<int>(j)));
    }
    return out;
  }

  if (fitted.law.name == "multinomial") {
    const std::vector<std::string>& coords = fitted.response_coordinates;
    const std::size_t K = coords.size();
    const std::size_t n = read.empty() ? 0 : read.front().size();
    const std::string& reference = fitted.law.reference.empty() ? coords.back() : fitted.law.reference;
    std::size_t ref_index = K - 1;
    for (std::size_t k = 0; k < K; ++k)
      if (coords[k] == reference) {
        ref_index = k;
        break;
      }
    std::vector<std::vector<double>> out(K, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
      double largest = 0.0;
      for (std::size_t p = 0; p < read.size(); ++p)
        if (read[p][i] > largest) largest = read[p][i];
      double sum = std::exp(-largest);
      out[ref_index][i] = sum;
      std::size_t p = 0;
      for (std::size_t k = 0; k < K; ++k) {
        if (k == ref_index) continue;
        const double e = std::exp(read[p++][i] - largest);
        out[k][i] = e;
        sum += e;
      }
      for (std::size_t k = 0; k < K; ++k) out[k][i] /= sum;
    }
    return out;
  }

  throw model_error(model_error_code::not_applicable, {},
                    detail_names::quoted(fitted.law.name) + " has no categories, so it has no probabilities of them",
                    "Ask for the parameters");
}

}  // namespace laplace::model::detail_fit
