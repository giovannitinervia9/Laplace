// The marginal criterion of a model with one smooth at given weights, a heavy one of a straight line included, against
// tools/reference/model_flat_smooth.py: with the penalty of the library and with the penalty type on the coefficients as
// they are, whose rounding the weight multiplies.
#include "fit_common.hpp"

#include <laplace/model/block_penalties.hpp>

#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

using namespace fit_test;

namespace {

struct smooth_basis_numbers {
  std::vector<numbers> column;  // the K - 1 functions, a value for each row
  numbers penalty;              // S by rows
};
struct smooth_reference {
  int K = 0;
  std::string name;
  numbers y, u, criterion;
};

void read_references(std::map<int, smooth_basis_numbers>& bases, std::vector<smooth_reference>& data) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_flat_smooth.csv");
  REQUIRE(in.good());
  std::string line, field;
  while (std::getline(in, line)) {
    std::stringstream s(line);
    const auto next = [&] { REQUIRE(std::getline(s, field, ',')); return field; };
    const auto number = [&] { return std::strtod(next().c_str(), nullptr); };
    const bool basis = next() == "basis";
    const int K = std::stoi(next());
    if (basis) {
      const std::size_t n = std::stoul(next()), k = static_cast<std::size_t>(K) - 1;
      smooth_basis_numbers& b = bases[K];
      b.column.assign(k, numbers(n));
      for (std::size_t i = 0; i < n; ++i)
        for (numbers& c : b.column) c[i] = number();
      for (std::size_t q = 0; q < k * k; ++q) b.penalty.push_back(number());
      continue;
    }
    smooth_reference r{K, next(), {}, {}, {}};
    const int weights = std::stoi(next());
    for (int i = 0; i < 80; ++i) r.y.push_back(number());
    for (int j = 0; j < weights; ++j) r.u.push_back(number()), r.criterion.push_back(number());
    data.push_back(r);
  }
}

// sigma: the coordinate of the logarithm of sigma, held at log(0.1)
le::law_criterion criterion_with(const le::row_model& model, int sigma, le::penalty_term penalty) {
  numbers x(static_cast<std::size_t>(sigma) + 1, 0.0);
  x.back() = std::log(0.1);
  return le::law_criterion(model, {std::move(penalty)}, {le::penalty_hyperparameter{}}, std::vector<int>{}, {sigma}, x);
}

}  // namespace

TEST_CASE("fit: the criterion of a smooth that is a straight line keeps its digits when the weight has no limit") {
  std::map<int, smooth_basis_numbers> bases;
  std::vector<smooth_reference> data;
  read_references(bases, data);
  REQUIRE(data.size() == 4);
  for (const smooth_reference& r : data) {
    CAPTURE(r.K);
    CAPTURE(r.name);
    const smooth_basis_numbers& b = bases.at(r.K);
    const numbers one(r.y.size(), 1.0);
    const int k = r.K - 1;
    le::row_model_spec s;
    s.y = r.y;
    s.n_predictors = 2;
    s.n_global = k + 2;  // the constant, the smooth, the logarithm of sigma
    s.design = {le::design_column(0, one, 0), le::design_column(1, one, k + 1)};
    for (int j = 0; j < k; ++j) s.design.push_back(le::design_column(0, b.column[static_cast<std::size_t>(j)], j + 1));
    s.nodes = {et::link_node(1)};
    s.param_value = {0, 2};
    const le::row_model model = with_compiled_law(s, lm::named_distrib("gaussian1"));

    std::vector<int> smooth(static_cast<std::size_t>(k));
    std::iota(smooth.begin(), smooth.end(), 1);
    std::vector<std::string> labels_of(smooth.size());
    for (std::size_t j = 0; j < smooth.size(); ++j) labels_of[j] = std::to_string(j + 1);
    const auto law = lm::describe_block_law({{lm::quadratic_law("S")}, labels_of});
    auto ours = criterion_with(model, k + 1, lm::make_block_penalty_terms(law, {smooth}, {0}, {1.0}, {{k, b.penalty}}).at(0));
    auto type = criterion_with(model, k + 1, et::smooth_prior(1, k, b.penalty, 0, 0.0));
    for (std::size_t j = 0; j < r.u.size(); ++j) {
      const double u = r.u[j], exact = r.criterion[j];
      const double with = ours.value(vector_of({u})), without = type.value(vector_of({u}));
      if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
        std::printf("criterion of a %s smooth, K %d, u %5.1f: error %.2e, with the type %.2e, relative change %.2e\n",
                    r.name.c_str(), r.K, u, with - exact, without - exact, std::fabs(with - without) / std::fabs(exact));
      CAPTURE(u);
      // the rounding that the weight multiplies; without the repair it is thousands of times larger
      CHECK(std::fabs(with - exact) <= 1e-10 + 200.0 * std::numeric_limits<double>::epsilon() * std::exp(u));
      if (r.name == "curved") CHECK(std::fabs(with - without) <= 1e-12 * std::fabs(exact));
      if (r.name == "flat" && r.K == 8 && u == 21.5) CHECK(100.0 * std::fabs(with - exact) < std::fabs(without - exact));
    }
  }
}
