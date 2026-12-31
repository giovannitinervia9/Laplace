#' Transformed distrib
#'
#' Builds a distrib for one response by applying a monotone transformation to a variable that follows a continuous inner
#' distrib.
#' The resulting distrib keeps the parameters, parameter domains, and links of the inner distrib.
#'
#' Let \eqn{V} follow `distrib` with density \eqn{f_V}, and let \eqn{T} be the strictly monotone map from `transformer`
#' with inverse \eqn{h = T^{-1}}. The response is \eqn{Y = T(V)}, and its log-density on the image of the support is
#' \deqn{\ell(y; \theta) = \log f_V\bigl(h(y); \theta\bigr) + \log\bigl|h'(y)\bigr|.}
#' Because \eqn{\log|h'(y)|} does not depend on \eqn{\theta}, the derivatives of \eqn{\ell} with respect to \eqn{\theta}
#' equal those of \eqn{\log f_V} evaluated at \eqn{h(y)}. Fixed transformations include the Box-Cox family
#' (Box and Cox, 1964) and the Yeo-Johnson family (Yeo and Johnson, 2000), built by \code{\link{box_cox_transform}} and
#' \code{\link{yeo_johnson_transform}}.
#'
#' When \eqn{V} can take values outside the domain \eqn{D} of \eqn{T}, those values have no image, and the density of
#' \eqn{Y} integrates to \eqn{P(V \in D)} instead of 1. To obtain a density that integrates to 1, wrap `distrib` in
#' \code{\link{truncated_distrib}} on \eqn{D} before calling
#' `transformed_distrib()`.
#'
#' When several constructors wrap one univariate distrib, the order from the inside to the outside is
#' `transformed_distrib()`, \code{\link{truncated_distrib}}, \code{\link{inflated_distrib}} or
#' \code{\link{adjusted_distrib}}, and \code{\link{mixture_distrib}} or \code{\link{hidden_markov_distrib}}.
#' Use \code{\link{fixed_distrib}} to hold a parameter at a known value.
#'
#' @param distrib Continuous univariate distrib for one numeric response, such as \code{\link{gaussian1_distrib}} or
#'   \code{\link{gamma1_distrib}}, for the law before the transformation. It has no default. Discrete distribs, distribs
#'   for several responses or for categories, and distribs built by `transformed_distrib()`,
#'   \code{\link{truncated_distrib}}, \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}} are refused.
#' @param transformer Transformer built by a function such as \code{\link{log_transform}} or
#'   \code{\link{box_cox_transform}}. It defines the fixed map from the inner variable to the response; any parameters
#'   inside the transformer (location, scale, exponent, sharpness, or bounds) are held fixed and are not estimated. It
#'   has no default.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Box, G. E. P. and Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 26(2), 211--243. \doi{10.1111/j.2517-6161.1964.tb00553.x}
#'
#' Yeo, I.-K. and Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry.
#' *Biometrika*, 87(4), 954--959. \doi{10.1093/biomet/87.4.954}
#' @seealso \code{\link{log_transform}}, \code{\link{box_cox_transform}}, \code{\link{truncated_distrib}},
#'   \code{\link{box_cox_response}}, \code{\link{laplace_model}}
#' @examples
#' transformed_distrib(distrib = gamma1_distrib(), transformer = log_transform())
#' transformed_distrib(distrib = gaussian1_distrib(), transformer = exp_transform())
#' @export
transformed_distrib <- function(distrib, transformer) {
  exact_arguments("transformed_distrib")
  where <- "`transformed_distrib()`"
  check_required(missing(distrib), "distrib", where)
  check_required(missing(transformer), "transformer", where)
  check_inner_distrib(distrib, "transformed", where)
  check_object(transformer, transformer_class, "transformer", where, "log_transform()")
  built_distrib("transformed", list(distrib = distrib, transformer = transformer))
}

#' Truncated distrib
#'
#' Builds a distrib by restricting a distrib of one numeric response to an interval with one or two finite ends.
#' The resulting distrib keeps the parameters, parameter domains, and links of the inner distrib.
#'
#' Truncation restricts the response to the interval \eqn{[a, b]}, where \eqn{a} is `lower` (or \eqn{-\infty} when
#' `NULL`) and \eqn{b} is `upper` (or \eqn{\infty} when `NULL`), with both finite ends included. For
#' \eqn{y \in [a, b]}, the log-density or log-mass is
#' \deqn{\ell(y; \theta) = \log f(y; \theta) - \log\bigl(F(b; \theta) - F(a^-; \theta)\bigr),}
#' and \eqn{-\infty} outside, where \eqn{f} and \eqn{F} are the density (or probability mass function) and cumulative
#' distribution function of `distrib`, and \eqn{F(a^-) = F(a) - P(V = a)} is the left limit at \eqn{a} for a
#' variable \eqn{V} following `distrib` (Hald, 1949; Cohen, 1950). For a discrete distrib on the integers, the
#' interval consists of the integers from \eqn{\lceil a \rceil} to \eqn{\lfloor b \rfloor}, so requiring a value greater
#' than 0 is written as `lower = 1`.
#'
#' When several constructors wrap one univariate distrib, `truncated_distrib()` may wrap a base distrib or
#' \code{\link{transformed_distrib}}, and may sit inside \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#' \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}}.
#'
#' @param distrib Univariate distrib for one numeric response, optionally wrapped in \code{\link{transformed_distrib}},
#'   for the law that is truncated. It has no default. Distribs for several responses or for categories, distribs built by
#'   `truncated_distrib()`, \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}}, and distribs without values in the interval
#'   are refused.
#' @param lower Finite lower end of the interval, or `NULL` for no lower bound. The default is `NULL`. At least one of
#'   `lower` and `upper` must be finite, and `lower` must be less than `upper`.
#' @param upper Finite upper end of the interval, or `NULL` for no upper bound. The default is `NULL`. At least one of
#'   `lower` and `upper` must be finite, and `lower` must be less than `upper`.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Hald, A. (1949). Maximum likelihood estimation of the parameters of a normal distribution which is truncated at a
#' known point. *Scandinavian Actuarial Journal*, 1949(1), 119--134. \doi{10.1080/03461238.1949.10419767}
#'
#' Cohen, A. C., Jr. (1950). Estimating the mean and variance of normal populations from singly truncated and doubly
#' truncated samples. *The Annals of Mathematical Statistics*, 21(4), 557--569. \doi{10.1214/aoms/1177729751}
#' @seealso \code{\link{transformed_distrib}}, \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' truncated_distrib(distrib = poisson_distrib(), lower = 1)
#' truncated_distrib(distrib = gaussian1_distrib(), lower = 0, upper = 10)
#' @export
truncated_distrib <- function(distrib, lower = NULL, upper = NULL) {
  exact_arguments("truncated_distrib")
  where <- "`truncated_distrib()`"
  check_required(missing(distrib), "distrib", where)
  check_inner_distrib(distrib, "truncated", where)
  ends <- check_ends(lower, upper, where)
  if (distrib@name %in% names(univariate_laws) && !any_value_left(distrib@name, ends)) {
    stop_laplace("invalid_value", paste0("`", distrib@name, "` has no value between `lower` and `upper`."), where = where)
  }
  built_distrib("truncated", c(list(distrib = distrib), ends))
}

#' Inflated distrib
#'
#' Builds a distrib by adding extra probability mass at one to six points of a discrete distrib of one response.
#' The resulting distrib has the parameters of the inner distrib and one `mass` parameter for each inflated point.
#'
#' Inflation adds probability to points that `distrib` already has in its support, such as zero inflation at 0
#' (Lambert, 1992), at zero and one (Zhang, Tian and Ng, 2016), or at up to six values (Arora, Chaganty and Sellers,
#' 2021). To set a point apart from a continuous or discrete law instead, use \code{\link{adjusted_distrib}}.
#'
#' Let \eqn{Y} be the response, \eqn{c_1, \dots, c_m} be the \eqn{m} points in `at`, \eqn{\theta} be the parameters
#' of `distrib`, and \eqn{p(y; \theta)} be the probability mass function of `distrib` at value \eqn{y}. Let
#' \eqn{\pi_1, \dots, \pi_m > 0} be the added probabilities, and let \eqn{\pi_0 = 1 - \sum_{j=1}^m \pi_j > 0} be the
#' weight of the inner distrib. The probability mass function of \eqn{Y} is
#' \deqn{P(Y = y) = \begin{cases}
#'   \pi_j + \pi_0 p(c_j; \theta), & y = c_j \ (j = 1, \dots, m), \\
#'   \pi_0 p(y; \theta), & y \notin \{c_1, \dots, c_m\}.
#' \end{cases}}
#' For each point in `at`, the result adds a parameter named `mass[<point>]`, where `<point>` is the name of the
#' element if `at` is named, or the numeric value if `at` is unnamed.
#' With one point (\eqn{m = 1}), the equation of `mass[<point>]` gives `link_mass` of its probability, with the
#' default link \eqn{\log\{\pi_1 / (1 - \pi_1)\}}. With two to six points, it gives
#' \eqn{u_j = \log(\pi_j / \pi_0)}, the logarithm of the ratio of the probability of the point to the probability left to
#' `distrib`, so \eqn{\pi_j = \exp(u_j) / \bigl(1 + \sum_{r=1}^m \exp(u_r)\bigr)}.
#' A second point therefore changes the meaning of the coefficients of the first one. With several points,
#' \code{\link{fixed_distrib}} holds \eqn{u_j} and not \eqn{\pi_j}, so \eqn{\pi_j} still changes with the other points.
#' The probabilities \eqn{\pi_j} are given by \code{\link{parameter_values}}, and by \code{\link{summary.laplace_fit}}
#' when no `mass` has explanatory variables.
#'
#' `inflated_distrib()` may wrap a discrete univariate distrib or \code{\link{truncated_distrib}},
#' and may sit inside \code{\link{mixture_distrib}} or \code{\link{hidden_markov_distrib}}.
#'
#' @param distrib Discrete univariate distrib for one response, optionally wrapped in \code{\link{truncated_distrib}},
#'   to which extra point mass is added. It has no default. Continuous distribs, distribs for several responses or for
#'   categories, and distribs built by \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}} are refused.
#' @param at Numeric vector of 1 to 6 distinct finite numbers for the points where probability is added. Its elements
#'   must be either all unnamed or all named with unique non-empty names. The default is `0`. The points must be whole
#'   numbers in the support of `distrib` (between `lower` and `upper` when truncated).
#' @param link_mass Link that maps the added probability `mass` in \eqn{(0, 1)} to the real line when `at` has one
#'   point: \code{\link{logit_link}} (the default), \code{\link{probit_link}}, \code{\link{cauchit_link}},
#'   \code{\link{cloglog_link}} or \code{\link{loglog_link}}. The argument is refused when `at` has more than one point.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Lambert, D. (1992). Zero-inflated Poisson regression, with an application to defects in manufacturing.
#' *Technometrics*, 34(1), 1--14. \doi{10.2307/1269547}
#'
#' Zhang, C., Tian, G.-L. and Ng, K.-W. (2016). Properties of the zero-and-one inflated Poisson distribution and
#' likelihood-based inference methods. *Statistics and Its Interface*, 9(1), 11--32. \doi{10.4310/sii.2016.v9.n1.a2}
#'
#' Arora, M., Chaganty, N. R. and Sellers, K. F. (2021). A flexible regression model for zero- and k-inflated count
#' data. *Journal of Statistical Computation and Simulation*, 91(9), 1815--1845. \doi{10.1080/00949655.2021.1872077}
#' @seealso \code{\link{adjusted_distrib}}, \code{\link{truncated_distrib}}, \code{\link{logit_link}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' inflated_distrib(distrib = negbin2_distrib(), at = 0)
#' inflated_distrib(distrib = poisson_distrib(), at = c(zero = 0, one = 1))
#' @export
inflated_distrib <- function(distrib, at = 0, link_mass = logit_link()) {
  exact_arguments("inflated_distrib")
  where <- "`inflated_distrib()`"
  check_required(missing(distrib), "distrib", where)
  values <- check_points(distrib, "inflated", at, link_mass, missing(link_mass), where)
  check_inflated_points(distrib, values$at, where)
  built_distrib("inflated", values)
}

#' Adjusted distrib
#'
#' Builds a distrib by setting one to six points apart, each with a probability of its own, from a distrib of one
#' numeric response.
#' The resulting distrib has the parameters of the inner distrib and one `mass` parameter for each point.
#'
#' Adjustment replaces the probability mass of `distrib` at the \eqn{m} points \eqn{c_1, \dots, c_m} in `at` with
#' separate probabilities \eqn{\pi_1, \dots, \pi_m > 0}, leaving weight \eqn{\pi_0 = 1 - \sum_{j=1}^m \pi_j > 0} for
#' values outside `at`, as in hurdle models (Cragg, 1971; Mullahy, 1986) and zero-or-one adjusted beta models (Ospina
#' and Ferrari, 2012). To add extra probability to a point that a discrete law already produces, use
#' \code{\link{inflated_distrib}}.
#'
#' Let \eqn{Y} be the response, \eqn{\theta} be the parameters of `distrib`, \eqn{\pi = (\pi_1, \dots, \pi_m)}, and
#' \eqn{f(y; \theta)} be the density or probability mass function of `distrib` at value \eqn{y}. Let
#' \eqn{R(\theta) = 1 - \sum_{j=1}^m p(c_j; \theta)}, where \eqn{p(c_j; \theta)} is the point mass of `distrib` at
#' \eqn{c_j} (equal to 0 when `distrib` is continuous, so \eqn{R(\theta) = 1}). Then \eqn{P(Y = c_j) = \pi_j} for
#' \eqn{j = 1, \dots, m}, and for \eqn{y \notin \{c_1, \dots, c_m\}} the density or probability mass function of
#' \eqn{Y} is
#' \deqn{f_{\text{adj}}(y; \theta, \pi) = \frac{\pi_0\, f(y; \theta)}{R(\theta)}.}
#' For each point in `at`, the result adds a parameter named `mass[<point>]`, where `<point>` is the name of the
#' element if `at` is named, or the numeric value if `at` is unnamed.
#' With one point (\eqn{m = 1}), the equation of `mass[<point>]` gives `link_mass` of its probability, with the
#' default link \eqn{\log\{\pi_1 / (1 - \pi_1)\}}. With two to six points, it gives
#' \eqn{u_j = \log(\pi_j / \pi_0)}, the logarithm of the ratio of the probability of the point to the probability left to
#' `distrib`, so \eqn{\pi_j = \exp(u_j) / \bigl(1 + \sum_{r=1}^m \exp(u_r)\bigr)}.
#' A second point therefore changes the meaning of the coefficients of the first one. With several points,
#' \code{\link{fixed_distrib}} holds \eqn{u_j} and not \eqn{\pi_j}, so \eqn{\pi_j} still changes with the other
#' points. The probabilities \eqn{\pi_j} are given by \code{\link{parameter_values}}, and by
#' \code{\link{summary.laplace_fit}} when no `mass` has explanatory variables.
#'
#' `adjusted_distrib()` may wrap a univariate distrib, \code{\link{transformed_distrib}}, or
#' \code{\link{truncated_distrib}}, and may sit inside \code{\link{mixture_distrib}} or
#' \code{\link{hidden_markov_distrib}}.
#'
#' @param distrib Univariate distrib for one numeric response, optionally wrapped in \code{\link{transformed_distrib}} or
#'   \code{\link{truncated_distrib}}, that applies outside the points in `at`. It has no default. Distribs for several
#'   responses or for categories, and distribs built by \code{\link{inflated_distrib}}, `adjusted_distrib()`,
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}} are refused.
#' @param at Numeric vector of 1 to 6 distinct finite numbers for the points set apart from `distrib`. Its elements must
#'   be either all unnamed or all named with unique non-empty names. The default is `0`.
#' @param link_mass Link that maps the point probability `mass` in \eqn{(0, 1)} to the real line when `at` has one
#'   point: \code{\link{logit_link}} (the default), \code{\link{probit_link}}, \code{\link{cauchit_link}},
#'   \code{\link{cloglog_link}} or \code{\link{loglog_link}}. The argument is refused when `at` has more than one point.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Cragg, J. G. (1971). Some statistical models for limited dependent variables with application to the demand for
#' durable goods. *Econometrica*, 39(5), 829--844. \doi{10.2307/1909582}
#'
#' Mullahy, J. (1986). Specification and testing of some modified count data models. *Journal of Econometrics*, 33(3),
#' 341--365. \doi{10.1016/0304-4076(86)90002-3}
#'
#' Ospina, R. and Ferrari, S. L. P. (2012). A general class of zero-or-one inflated beta regression models.
#' *Computational Statistics & Data Analysis*, 56(6), 1609--1623. \doi{10.1016/j.csda.2011.10.005}
#' @seealso \code{\link{inflated_distrib}}, \code{\link{truncated_distrib}}, \code{\link{logit_link}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' adjusted_distrib(distrib = gamma1_distrib(), at = c(zero = 0))
#' adjusted_distrib(distrib = beta_distrib(), at = c(0, 1))
#' @export
adjusted_distrib <- function(distrib, at = 0, link_mass = logit_link()) {
  exact_arguments("adjusted_distrib")
  where <- "`adjusted_distrib()`"
  check_required(missing(distrib), "distrib", where)
  built_distrib("adjusted", check_points(distrib, "adjusted", at, link_mass, missing(link_mass), where))
}

#' Mixture distrib
#'
#' Builds a finite mixture distrib in which each observation comes from one of `components` component distribs that all
#' share the form of `distrib`.
#' The resulting distrib repeats every parameter of `distrib` for each component and adds `weight` parameters for the
#' component probabilities.
#'
#' Let \eqn{K = \text{components}}, \eqn{f_D(y; \theta_k)} be the density or probability mass function of component
#' \eqn{k}, and \eqn{\pi_k = \exp(u_k) / \bigl(1 + \sum_{j=1}^{K-1} \exp(u_j)\bigr)} for \eqn{k < K} with
#' \eqn{\pi_K = 1 / \bigl(1 + \sum_{j=1}^{K-1} \exp(u_j)\bigr)}, where \eqn{u_k \in (-\infty, \infty)} is
#' `weight[k]` (with no link of its own; the last component has no `weight` parameter). When `by` is `NULL`, the
#' component is drawn independently for each row of the data, and each row has density or probability mass
#' (Redner and Walker, 1984; McLachlan, Lee and Rathnayake, 2019)
#' \deqn{f(y_i) = \sum_{k=1}^K \pi_{ik}\, f_D(y_i; \theta_{ik}).}
#' When `by` is a column, all rows in group \eqn{g} share one latent class and contribute (Goodman, 1974;
#' Bandeen-Roche et al., 1997)
#' \deqn{\log L_g = \log \sum_{k=1}^K \pi_{gk} \exp\biggl(\sum_{i \in g} w_i \log f_D(y_i; \theta_{ik})\biggr),}
#' where \eqn{w_i} is the weight of row \eqn{i} (1 if unweighted), and the equation of `weight[k]` must be constant
#' within each level of `by`.
#'
#' Every parameter `p` of `distrib` becomes `p[1]`, `p[2]`, ..., `p[components]`, keeping its domain and link.
#' In `formula` of \code{\link{laplace_model}}, an equation without brackets such as `mu ~ 1 + x` applies to every
#' component with separate coefficients, and `mu[2] ~ 1` replaces it for the second component.
#'
#' @param distrib Univariate distrib for one numeric response, optionally wrapped in \code{\link{transformed_distrib}},
#'   \code{\link{truncated_distrib}}, \code{\link{inflated_distrib}}, or \code{\link{adjusted_distrib}}, for the law
#'   of each component. It has no default. Distribs for several responses or for categories, and distribs built by
#'   `mixture_distrib()` or \code{\link{hidden_markov_distrib}}, are refused.
#' @param components Integer between 2 and 6 for the number of components in the mixture. It has no default.
#' @param by Unquoted name of a column in the data that groups rows into latent classes, or `NULL`. The default is
#'   `NULL`, which draws a component for each row independently.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Redner, R. A. and Walker, H. F. (1984). Mixture densities, maximum likelihood and the EM algorithm. *SIAM Review*,
#' 26(2), 195--239. \doi{10.1137/1026034}
#'
#' McLachlan, G. J., Lee, S. X. and Rathnayake, S. I. (2019). Finite mixture models. *Annual Review of Statistics and
#' Its Application*, 6(1), 355--378. \doi{10.1146/annurev-statistics-031017-100325}
#'
#' Goodman, L. A. (1974). Exploratory latent structure analysis using both identifiable and unidentifiable models.
#' *Biometrika*, 61(2), 215--231. \doi{10.1093/biomet/61.2.215}
#'
#' Bandeen-Roche, K., Miglioretti, D. L., Zeger, S. L. and Rathouz, P. J. (1997). Latent variable regression for
#' multiple discrete outcomes. *Journal of the American Statistical Association*, 92(440), 1375--1386.
#' \doi{10.1080/01621459.1997.10473658}
#' @seealso \code{\link{hidden_markov_distrib}}, \code{\link{component_probabilities}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' mixture_distrib(distrib = poisson_distrib(), components = 2)
#' mixture_distrib(distrib = poisson_distrib(), components = 2, by = id)
#' @export
mixture_distrib <- function(distrib, components, by = NULL) {
  exact_arguments("mixture_distrib")
  where <- "`mixture_distrib()`"
  check_required(missing(distrib), "distrib", where)
  check_required(missing(components), "components", where)
  check_inner_distrib(distrib, "mixture", where)
  components <- check_number(components, "components", where, lower = 2, whole = TRUE)
  by <- capture_column(substitute(by), parent.frame(), "by", where)
  built_distrib("mixture", list(distrib = distrib, components = components, by = by))
}

#' Hidden Markov distrib
#'
#' Builds a hidden Markov distrib where each observation follows `distrib` given a latent state that evolves along a
#' Markov chain across `states` states.
#' The resulting distrib repeats every parameter of `distrib` for each state and adds `transition` parameters for the
#' transition probabilities.
#'
#' In a hidden Markov model, the state at each step depends on the previous state in the series (Baum et al., 1970;
#' Rabiner, 1989; Zucchini, MacDonald and Langrock, 2016). Let \eqn{K = \text{states}},
#' \eqn{\Gamma_{jk} = P(S_{t+1} = k \mid S_t = j)} be the transition matrix, and \eqn{u_{jk} \in (-\infty, \infty)}
#' be `transition[j, k]` for \eqn{j \ne k} (with no link of its own). Then
#' \eqn{\Gamma_{jk} = \exp(u_{jk}) / \bigl(1 + \sum_{m \ne j} \exp(u_{jm})\bigr)} for \eqn{k \ne j} and
#' \eqn{\Gamma_{jj} = 1 / \bigl(1 + \sum_{m \ne j} \exp(u_{jm})\bigr)}. With predictive state probabilities
#' \eqn{\pi_{t \mid t-1}(k) = P(S_t = k \mid y_1, \dots, y_{t-1})}, the log-likelihood of a series is
#' \deqn{\sum_{t=1}^T \log \sum_{k=1}^K \pi_{t \mid t-1}(k)\, f_D(y_t; \theta_{tk}),}
#' where \eqn{f_D} is the density or probability mass function of `distrib`, updated by filtering
#' \eqn{p_t(j) \propto \pi_{t \mid t-1}(j)\, f_D(y_t; \theta_{tj})} (summing to 1) and predicting
#' \eqn{\pi_{t+1 \mid t}(k) = \sum_{j=1}^K p_t(j)\, \Gamma_{jk}}. When \eqn{K} is 3 or 4, `transition` equations must
#' be constants. Row weights are refused.
#'
#' Every parameter `p` of `distrib` becomes `p[1]`, `p[2]`, ..., `p[states]`, keeping its domain and link.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` applies to every state with separate coefficients, and
#' `mu[2] ~ 1` replaces it for the second state. An empty index stands for all indices in that position, as in
#' `transition[1, ]`.
#'
#' @param distrib Univariate distrib for one numeric response, optionally wrapped in \code{\link{transformed_distrib}},
#'   \code{\link{truncated_distrib}}, \code{\link{inflated_distrib}}, or \code{\link{adjusted_distrib}}, for the
#'   observation law within each state. It has no default. Distribs for several responses or for categories, and distribs
#'   built by \code{\link{mixture_distrib}} or `hidden_markov_distrib()`, are refused.
#' @param states Integer between 2 and 4 for the number of hidden states. It has no default.
#' @param by Unquoted name of a column in the data whose levels identify separate series, or `NULL`. The default is
#'   `NULL`, which treats all rows as one series.
#' @param time Unquoted name of a numeric column in the data that orders the rows within each series, or `NULL`. The
#'   default is `NULL`, which uses the row order of the data. Duplicate values of `time` within the same series are
#'   refused.
#' @param init Initial state distribution built by \code{\link{uniform_init}} (the default, setting
#'   \eqn{P(S_1 = k) = 1 / \text{states}} for every \eqn{k}) or \code{\link{estimated_init}} (requiring at least two
#'   series). \code{\link{stationary_init}}, \code{\link{given_init}}, and explanatory variables in `estimated_init()`
#'   are refused.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis
#' of probabilistic functions of Markov chains. *The Annals of Mathematical Statistics*, 41(1), 164--171.
#' \doi{10.1214/aoms/1177697196}
#'
#' Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition.
#' *Proceedings of the IEEE*, 77(2), 257--286. \doi{10.1109/5.18626}
#'
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using
#' R, 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{mixture_distrib}}, \code{\link{state_probabilities}}, \code{\link{transition_probabilities}},
#'   \code{\link{uniform_init}}, \code{\link{estimated_init}}
#' @examples
#' hidden_markov_distrib(distrib = gaussian1_distrib(), states = 2, time = day)
#' hidden_markov_distrib(distrib = poisson_distrib(), states = 3, by = id, init = estimated_init())
#' @export
hidden_markov_distrib <- function(distrib, states, by = NULL, time = NULL, init = uniform_init()) {
  exact_arguments("hidden_markov_distrib")
  where <- "`hidden_markov_distrib()`"
  check_required(missing(distrib), "distrib", where)
  check_required(missing(states), "states", where)
  check_inner_distrib(distrib, "hidden_markov", where)
  states <- check_number(states, "states", where, lower = 2, whole = TRUE)
  by <- capture_column(substitute(by), parent.frame(), "by", where)
  time <- capture_column(substitute(time), parent.frame(), "time", where)
  check_first_state(init, where)
  built_distrib("hidden_markov", list(distrib = distrib, states = states, by = by, time = time, init = init))
}

built_distrib <- function(name, values) {
  distrib_class(name = name, links = list(), held = numeric(0), size = NULL, matrix = list(), values = values)
}

built_order <- c(transformed = 1, truncated = 2, inflated = 3, adjusted = 3, mixture = 4, hidden_markov = 4)

check_inner_distrib <- function(distrib, outer, where) {
  refuse <- function(sentence, remedy = NULL) {
    stop_laplace("invalid_value", sentence, remedy, where = where, argument = "distrib")
  }
  if (S7::S7_inherits(distrib, copula_class)) {
    refuse(paste0("`distrib` must have one response, and `", distrib@name, "()` joins several."))
  }
  check_object(distrib, distrib_class, "distrib", where, "gaussian1_distrib()")
  if (has_several_responses(distrib)) {
    refuse(paste0("`distrib` must have one response, and `", distrib@name, "` has several."))
  }
  if (distrib@name == "ordinal") {
    refuse("`distrib` must be for one numeric response, and `ordinal` is for categories.")
  }
  if (distrib@name %in% names(built_order) && built_order[[distrib@name]] >= built_order[[outer]]) {
    refuse(
      paste0("`", outer, "_distrib()` cannot be around `", distrib@name, "_distrib()`."),
      paste(
        "From the inside to the outside the order is `transformed_distrib()`, `truncated_distrib()`,",
        "`inflated_distrib()` or `adjusted_distrib()`, `mixture_distrib()` or `hidden_markov_distrib()`."
      )
    )
  }
}

any_value_left <- function(law, ends) {
  support <- univariate_laws[[law]]$support
  low <- if (is.null(ends$lower)) -Inf else ends$lower
  high <- if (is.null(ends$upper)) Inf else ends$upper
  if (univariate_laws[[law]]$discrete) {
    floor(min(high, support[2L])) >= max(low, support[1L])
  } else {
    low < support[2L] && high > support[1L]
  }
}

check_points <- function(distrib, name, at, link_mass, default_link, where) {
  check_inner_distrib(distrib, name, where)
  refuse <- function(code, sentence, argument = "at") stop_laplace(code, sentence, where = where, argument = argument)
  if (!is.numeric(at) || !(length(at) %in% 1:6) || !all(is.finite(at))) {
    refuse("invalid_value", "`at` must be 1 to 6 numbers.")
  }
  nms <- names(at)
  if (!is.null(nms) && (anyNA(nms) || any(!nzchar(nms)))) {
    refuse("invalid_value", "give a name to every point of `at`, or to none.")
  }
  twice <- c(format(at[duplicated(at)]), nms[duplicated(nms)])
  if (length(twice) > 0L) {
    refuse("conflict", paste0("`", twice[1L], "` is given twice in `at`."))
  }
  check_object(link_mass, link_class, "link_mass", where, "logit_link()")
  if (length(at) > 1L) {
    if (!default_link) {
      refuse(
        "invalid_value",
        "`link_mass` is for one point only; with several points each `mass` is the logarithm of the ratio of two probabilities.",
        "link_mass"
      )
    }
    link_mass <- NULL
  } else if (!(link_mass@name %in% c("logit", "probit", "cauchit", "cloglog", "loglog"))) {
    refuse(
      "invalid_value", "`link_mass` must be `logit_link()`, `probit_link()`, `cauchit_link()`, `cloglog_link()` or `loglog_link()`.", "link_mass"
    )
  }
  list(distrib = distrib, at = at, link_mass = link_mass)
}

check_inflated_points <- function(distrib, at, where) {
  base <- base_law(distrib)
  info <- univariate_laws[[base@name]]
  if (!info$discrete) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", base@name, "` is continuous: no value has a probability above 0 that could be inflated."),
      remedy = "Write `adjusted_distrib(distrib = ..., at = ...)`, which gives the point a probability of its own.",
      where = where,
      argument = "distrib"
    )
  }
  if (distrib@name == "transformed" || (distrib@name == "truncated" && distrib@values$distrib@name == "transformed")) {
    return(invisible(NULL))
  }
  low <- max(info$support[1L], distrib@values$lower)
  high <- min(info$support[2L], distrib@values$upper)
  bad <- at[at != round(at) | at < low | at > high]
  if (length(bad) > 0L) {
    after <- if (distrib@name == "truncated") " between `lower` and `upper`" else ""
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`at`: ", format(bad[[1L]]), " is not a value of `", base@name, "`", after, "."),
      where = where,
      argument = "at"
    )
  }
}

check_first_state <- function(init, where) {
  check_object(init, init_class, "init", where, "uniform_init()")
  if (init@name == "stationary_init") {
    stop_laplace(
      code = "not_available",
      sentence = "`stationary_init()` is not in this version for `hidden_markov_distrib()`.",
      remedy = "Use `uniform_init()` or `estimated_init()`.",
      where = where,
      argument = "init"
    )
  }
  if (init@name == "given_init") {
    stop_laplace("invalid_value", "`given_init()` is for `gas()`.", where = where, argument = "init")
  }
  if (init@name == "estimated_init" && !identical(linear_columns(init@values$formula, where), "(Intercept)")) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`estimated_init()` takes no equation here: the probabilities of the first state are constants.",
      where = where,
      argument = "init"
    )
  }
}
