// The three comparisons of an ordinal law (ordinal.hpp).
#pragma once

namespace laplace::distrib {

/**
 * \ingroup distrib_ordinal
 * \brief Comparison type of an ordinal distribution over \f$\{1, \dots, K\}\f$.
 *
 * Selects how the \f$K - 1\f$ linear predictors \f$\eta_1, \dots, \eta_{K-1}\f$
 * determine the category probabilities through the link inverse \f$G\f$ and its
 * complement \f$H = 1 - G\f$:
 * - `cumulative`: \f$G(\eta_k) = P(Y \le k)\f$ (cumulative link / proportional odds);
 * - `adjacent`: \f$G(\eta_k) = P(Y = k \mid Y \in \{k, k + 1\})\f$ (adjacent categories);
 * - `sequential`: \f$G(\eta_k) = P(Y = k \mid Y \ge k)\f$ (continuation ratio / sequential).
 *
 * \see ordinal_distrib, distrib_ordinal
 */
enum class ordinal_comparison : int { cumulative, adjacent, sequential };

}  // namespace laplace::distrib
