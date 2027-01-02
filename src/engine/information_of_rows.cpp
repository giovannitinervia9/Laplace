// The sum of the information of a few rows (include/laplace/engine/detail/information_of_rows.hpp).

#include <laplace/engine/detail/information_of_rows.hpp>

namespace laplace::engine::detail_rows {

namespace {

// The end of the run of slots from `t`, below `end`, that enter the same predictor.
inline int end_of_run(const int* predictor, int t, int end) {
  const int b = predictor[t];
  do ++t;
  while (t < end && predictor[t] == b);
  return t;
}

// For each predictor a: the values times the weights of a with the predictor of each slot, then the rows s of H with
// r(s) = a. Both go by runs of slots with one predictor, so that the inner loops read contiguous numbers.
template <int Rows>
void add_rows(int slots, int predictors, const int* predictor, const double* x, const double* information, double* weighted,
              double* H) {
  const int pairs = predictors * (predictors + 1) / 2;
  for (int a = 0; a < predictors; ++a) {
    int end = slots;  // after the last slot of a
    while (end > 0 && predictor[end - 1] != a) --end;
    for (int t = 0, next; t < end; t = next) {
      next = end_of_run(predictor, t, end);
      const int lo = a < predictor[t] ? a : predictor[t], hi = a < predictor[t] ? predictor[t] : a;
      const int pair = lo * predictors - lo * (lo - 1) / 2 + hi - lo;
      for (int k = 0; k < Rows; ++k) {
        const double weight = information[k * pairs + pair];
        const double* const from = x + k * slots;
        double* const __restrict to = weighted + k * slots;
        for (int q = t; q < next; ++q) to[q] = weight * from[q];
      }
    }
    for (int first = 0, next; first < end; first = next) {
      next = end_of_run(predictor, first, end);
      if (predictor[first] != a) continue;
      for (int s = first; s < next; ++s) {
        double* const __restrict row = H + s * (s + 1) / 2;
        const double* const w = weighted;
        if constexpr (Rows == 4) {
          const double x0 = x[s], x1 = x[slots + s], x2 = x[2 * slots + s], x3 = x[3 * slots + s];
          for (int t = 0; t <= s; ++t)
            row[t] += (x0 * w[t] + x1 * w[slots + t]) + (x2 * w[2 * slots + t] + x3 * w[3 * slots + t]);
        } else {
          for (int k = 0; k < Rows; ++k) {
            const double xk = x[k * slots + s];
            for (int t = 0; t <= s; ++t) row[t] += xk * w[k * slots + t];
          }
        }
      }
    }
  }
}

}  // namespace

void add_information_of_rows(int rows, int slots, int predictors, const int* predictor, const double* x,
                             const double* information, double* weighted, double* H) {
  static_assert(rows_summed_together == 4);
  switch (rows) {
    case 1: return add_rows<1>(slots, predictors, predictor, x, information, weighted, H);
    case 2: return add_rows<2>(slots, predictors, predictor, x, information, weighted, H);
    case 3: return add_rows<3>(slots, predictors, predictor, x, information, weighted, H);
    default: return add_rows<4>(slots, predictors, predictor, x, information, weighted, H);
  }
}

}  // namespace laplace::engine::detail_rows
