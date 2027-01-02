#' Smooth term of one variable
#'
#' Written inside a formula of \code{\link{laplace_model}}, `s()` adds a smooth function of one explanatory variable, or
#' of another parameter of the distrib, to an equation.
#' The `smoother` argument chooses the basis and the penalty matrix \eqn{S} of the smooth.
#'
#' With basis expansion \eqn{f(x) = \sum_{j = 1}^K \beta_j b_j(x)}, where \eqn{b_1, \dots, b_K} are the basis functions
#' and \eqn{\beta = (\beta_1, \dots, \beta_K)^\top} are the coefficients, `s()` places an intrinsic Gaussian prior with
#' precision \eqn{\lambda S} on \eqn{\beta} (Wood, 2011).
#' Here \eqn{\lambda > 0} is the smoothing parameter and \eqn{S} has rank \eqn{r}, so the term adds
#' \deqn{\frac{\lambda}{2} \beta^\top S \beta + \frac{r}{2} \log(2 \pi / \lambda) - \frac{1}{2} \log |S|_+}
#' to the negative log-likelihood, where \eqn{|S|_+} is the product of the \eqn{r} nonzero eigenvalues of \eqn{S}.
#' For derivative penalties of order \eqn{m}, \eqn{\beta^\top S \beta = \int \bigl(f^{(m)}(x)\bigr)^2 \, dx} (Wand and
#' Ormerod, 2008).
#' For \code{\link{pspline_smooth}} with difference order \eqn{m}, \eqn{S = D^\top D}, where \eqn{D} takes differences
#' of order \eqn{m} of \eqn{\beta} (Eilers and Marx, 1996; Eilers, Marx and Durbán, 2015).
#' When the equation contains an intercept, or an earlier smooth that already contains the constant, a B-spline drops
#' its last basis function,
#' a B-spline with a factor `by` replaces each \eqn{b_k(x)} for \eqn{k < K} by \eqn{b_k(x) - m_k}, where \eqn{m_k} is
#' the mean of \eqn{b_k} over all rows of the fit, and other bases are transformed by an orthonormal matrix \eqn{T} so
#' that the smooth sums to zero over all rows of the fit.
#'
#' When `by` is a factor, text, or logical column, `s()` fits one curve per level of `by` with the same basis functions,
#' and each curve is constrained to have mean zero over all rows of the fit, including rows of the other levels (Hastie
#' and Tibshirani, 1993).
#' Include the factor itself in the equation (such as `sex + s(age, by = sex)`) so that levels can differ in their
#' means; with treatment coding, the coefficient of a level is the difference between its mean and the reference level's
#' mean evaluated over all values of `x` in the fit.
#' When `by` is a numeric column \eqn{z}, `s()` multiplies the curve by \eqn{z}, adding \eqn{z_i f(x_i)} to row \eqn{i}
#' (Hastie and Tibshirani, 1993).
#' When `x` is a column name, no unpenalized linear term in the same equation may lie in the null space of the smooth's
#' penalty, which consists of polynomials of degree below `order` for derivative penalties, or below `diff` for
#' \code{\link{pspline_smooth}}, excluding constants.
#' Thus `x` is refused with the default `order = 2`, but is accepted with `order = 1`, `diff = 1`,
#' \code{\link{cyclic_smooth}}, or \code{\link{fourier_smooth}}.
#' When `x` is `predictor_of()` or `value_of()` of another parameter, `smoother` must be \code{\link{bspline_smooth}} or
#' \code{\link{legendre_smooth}} with both `lower` and `upper` given; when the equation has an intercept, or an
#' earlier smooth that already contains the constant, the last coefficient of a B-spline or the first coefficient of a
#' Legendre basis is fixed at `0`.
#' At values outside the range of the fit (or outside `[lower, upper]`), B-splines and Legendre polynomials continue as
#' straight lines, and periodic bases repeat.
#'
#' @section Usage:
#' ```r
#' s(x, smoother = bspline_smooth(), by = NULL, shared_hyper = FALSE, hyper = NULL, label = NULL)
#' ```
#'
#' @param x An unquoted column name of the data, or a `predictor_of()` or `value_of()` call that names another parameter
#'   of the distrib. It has no default. Other compound expressions are refused.
#' @param smoother A smoother built by \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}},
#'   \code{\link{legendre_smooth}}, \code{\link{cyclic_smooth}}, or \code{\link{fourier_smooth}}. The default is
#'   `bspline_smooth()`. Only `bspline_smooth()` and `legendre_smooth()` are accepted when `x` is another parameter.
#' @param by An unquoted name of a factor, text, logical, or numeric column, or `NULL`. A factor, text, or logical
#'   column fits one zero-mean curve per level; a numeric column multiplies the curve by that column. The default is
#'   `NULL`, which fits one curve. When `x` is another parameter, `by` can only be a numeric column.
#' @param shared_hyper If `TRUE`, all levels of a factor, text, or logical `by` column share one smoothing parameter
#'   \eqn{\lambda}. If `FALSE` (the default), each level has its own smoothing parameter \eqn{\lambda_l}. `TRUE` is
#'   refused when `by` is `NULL`, and is ignored when `by` is numeric because there is only one curve.
#' @param hyper A named numeric vector, or named list of single finite numbers, fixing smoothing parameters at positive
#'   values, or `NULL`. The name is `"lambda"`, or `"lambda[<level>]"` when `by` is a factor, text, or logical column
#'   and `shared_hyper` is `FALSE`. The default is `NULL`, which estimates all smoothing parameters. Unknown names are
#'   refused, and in \code{\link{laplace}} and \code{\link{check_model}} all levels of `by` must either be estimated or
#'   be fixed at the same value.
#' @param label A single non-empty string for the term name, or `NULL`. The default is `NULL`, which labels the term
#'   `"s(<x>)"` or `"s(<x>, by = <by>)"`. A label that is already the name of another term, column, block, or parameter of
#'   the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2),
#' 89--121. \doi{10.1214/ss/1038425655}
#'
#' Eilers, P. H. C., Marx, B. D. and Durbán, M. (2015). Twenty years of P-splines. *SORT: Statistics and Operations
#' Research Transactions*, 39(2), 149--186. \doi{10.2436/20.8080.02.25}
#'
#' Hastie, T. and Tibshirani, R. (1993). Varying-coefficient models. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 55(4), 757--796. \doi{10.1111/j.2517-6161.1993.tb01939.x}
#'
#' Wand, M. P. and Ormerod, J. T. (2008). On semiparametric regression with O'Sullivan penalized splines. *Australian &
#' New Zealand Journal of Statistics*, 50(2), 179--198. \doi{10.1111/j.1467-842x.2008.00507.x}
#'
#' Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric
#' generalized linear models. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 73(1), 3--36.
#' \doi{10.1111/j.1467-9868.2010.00749.x}
#' @seealso \code{\link{te}}, \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}}, \code{\link{laplace_model}},
#'   \code{\link{coefficient_names}}
#' @examples
#' laplace_model(
#'   response = cost,
#'   distrib = gamma1_distrib(),
#'   formula = list(
#'     mu ~ 1 + sex + s(age, smoother = bspline_smooth(k = 20), by = sex)
#'   )
#' )
#' @name s
NULL

#' Tensor-product smooth term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `te()` adds a tensor-product smooth of \eqn{D \ge 2}
#' explanatory variables to an equation.
#' The `smooths` argument chooses the marginal basis and penalty matrix for each variable.
#'
#' For variables \eqn{x = (x_1, \dots, x_D)} with marginal bases \eqn{b_j(x_j)} of dimension \eqn{K_j} for
#' \eqn{j = 1, \dots, D}, the tensor-product basis is \eqn{b_1(x_1) \otimes \dots \otimes b_D(x_D)} with
#' \eqn{K = \prod_{j = 1}^D K_j} functions (Wood, 2006).
#' The penalty matrix for margin \eqn{j} is \eqn{S_j^* = G_1 \otimes \dots \otimes S_j \otimes \dots \otimes G_D}, where
#' \eqn{S_j} is the marginal penalty matrix and \eqn{G_m = \int b_m(x_m) b_m(x_m)^\top \, dx_m} is the marginal Gram
#' matrix (Wood, 2006); when margin \eqn{m} uses \code{\link{pspline_smooth}}, \eqn{G_m} is replaced by the identity
#' matrix \eqn{I_{K_m}} (Eilers and Marx, 2003; Currie, Durban and Eilers, 2006).
#' With `anisotropic = TRUE`, the intrinsic Gaussian prior on the coefficients \eqn{\beta \in \mathbb{R}^K} has
#' precision \eqn{Q = \sum_{j = 1}^D \lambda_j S_j^*} with one smoothing parameter \eqn{\lambda_j > 0} per variable.
#' With `anisotropic = FALSE`, one smoothing parameter \eqn{\lambda > 0} scales the sum, yielding precision
#' \eqn{Q = \lambda \sum_{j = 1}^D S_j^*}.
#' If \eqn{Q} has rank \eqn{r}, the term adds \eqn{\frac{1}{2} \beta^\top Q \beta + \frac{r}{2} \log(2 \pi) -
#' \frac{1}{2} \log |Q|_+} to the negative log-likelihood, where \eqn{|Q|_+} is the product of the \eqn{r} nonzero
#' eigenvalues of \eqn{Q}.
#' When the equation contains an intercept, or an earlier smooth that already contains the constant, the basis is
#' transformed by an orthonormal
#' matrix \eqn{T} so that the smooth sums to zero over all rows of the fit.
#'
#' When `by` is a factor, text, or logical column, `te()` fits one smooth function per level of `by` with the same
#' tensor-product basis, and each function is constrained to have mean zero over all rows of the fit, including rows of
#' the other levels.
#' Include the factor itself in the equation so that levels can differ in their means.
#' When `by` is a numeric column \eqn{z}, `te()` multiplies the smooth function by \eqn{z}.
#' No unpenalized linear term in the same equation may lie in the null space of the tensor-product penalty, which
#' consists of products of marginal polynomials of degree below `order` or `diff`, excluding constants; for the default
#' `order = 2` in two variables, `x1`, `x2`, and `x1:x2` are refused.
#'
#' @section Usage:
#' ```r
#' te(
#'   x1, x2, ..., smooths = bspline_smooth(k = 5), by = NULL,
#'   shared_hyper = FALSE, anisotropic = TRUE, hyper = NULL, label = NULL
#' )
#' ```
#'
#' @param x1 An unquoted column name of the data for the first explanatory variable of the smooth. It has no default.
#'   Compound expressions are refused.
#' @param x2 An unquoted column name of the data for the second explanatory variable of the smooth. It has no default.
#'   Compound expressions are refused.
#' @param ... Optional unquoted column names for additional explanatory variables of the smooth. Compound expressions
#'   and duplicate variable names are refused.
#' @param smooths A smoother, or a list with one smoother per variable, built by \code{\link{bspline_smooth}},
#'   \code{\link{pspline_smooth}}, \code{\link{legendre_smooth}}, \code{\link{cyclic_smooth}}, or
#'   \code{\link{fourier_smooth}}. A single smoother is reused for every variable; the default is `bspline_smooth(k = 5)`.
#' @param by An unquoted name of a factor, text, logical, or numeric column, or `NULL`. A factor, text, or logical
#'   column fits one zero-mean smooth function per level; a numeric column multiplies the smooth function by that column.
#'   The default is `NULL`, which fits one smooth function.
#' @param shared_hyper If `TRUE`, all levels of a factor, text, or logical `by` column share the smoothing parameters. If
#'   `FALSE` (the default), each level has its own smoothing parameters. `TRUE` is refused when `by` is `NULL`, and is
#'   ignored when `by` is numeric because there is only one smooth function.
#' @param anisotropic If `TRUE` (the default), each variable has its own smoothing parameter \eqn{\lambda_j} in
#'   \eqn{\sum_{j = 1}^D \lambda_j S_j^*}. If `FALSE`, one smoothing parameter \eqn{\lambda} multiplies
#'   \eqn{\sum_{j = 1}^D S_j^*}.
#' @param hyper A named numeric vector, or named list of single finite numbers, fixing smoothing parameters at positive
#'   values, or `NULL`. The names are `"lambda"` when `anisotropic` is `FALSE`, `"lambda[<variable>]"` when
#'   `anisotropic` is `TRUE`, and `"lambda[<level>]"` or `"lambda[<variable>, <level>]"` when `by` is a factor, text, or
#'   logical column and `shared_hyper` is `FALSE`. The default is `NULL`, which estimates all smoothing parameters.
#'   Unknown names are refused, and in \code{\link{laplace}} and \code{\link{check_model}} all levels of `by` for a given
#'   smoothing parameter must either be estimated or be fixed at the same value.
#' @param label A single non-empty string for the term name, or `NULL`. The default is `NULL`, which labels the term
#'   `"te(<variables>)"` or `"te(<variables>, by = <by>)"`. A label that is already the name of another term, column,
#'   block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Currie, I. D., Durban, M. and Eilers, P. H. C. (2006). Generalized linear array models with applications to
#' multidimensional smoothing. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 68(2),
#' 259--280. \doi{10.1111/j.1467-9868.2006.00543.x}
#'
#' Eilers, P. H. C. and Marx, B. D. (2003). Multivariate calibration with temperature interaction using two-dimensional
#' penalized signal regression. *Chemometrics and Intelligent Laboratory Systems*, 66(2), 159--174.
#' \doi{10.1016/s0169-7439(03)00029-7}
#'
#' Wood, S. N. (2006). Low-rank scale-invariant tensor product smooths for generalized additive mixed models. *Biometrics*,
#' 62(4), 1025--1036. \doi{10.1111/j.1541-0420.2006.00574.x}
#' @seealso \code{\link{s}}, \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}}, \code{\link{laplace_model}},
#'   \code{\link{coefficient_names}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 1 + te(lon, lat, smooths = bspline_smooth(k = 8), anisotropic = TRUE)
#'   )
#' )
#' @name te
NULL

#' Random-effects term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `random()` adds random effects grouped by a variable to an
#' equation.
#'
#' Let the grouping have \eqn{G} levels, and let \eqn{u_1, \dots, u_G \in \mathbb{R}^q} be independent draws from
#' `distrib` for the \eqn{q} columns before `|` (Laird and Ware, 1982; Breslow and Clayton, 1993).
#' If observation \eqn{i} belongs to level \eqn{g(i)} and has vector \eqn{z_i \in \mathbb{R}^q} from those columns,
#' `random()` adds \eqn{z_i^\top u_{g(i)}} to the linear predictor.
#' Each random-effect vector \eqn{u_g} (\eqn{g = 1, \dots, G}) has density \eqn{f(\cdot; \theta)} from `distrib` with
#' parameters \eqn{\theta}, contributing penalty \eqn{-\log f(u_g; \theta)} to the negative log-likelihood (Lee and
#' Nelder, 1996).
#' Inside `effects`:
#' - `1 | plate` puts a random effect on the intercept;
#' - `1 + time | patient` puts random effects on the intercept and the slope of `time`;
#' - `time | patient` includes the intercept;
#' - `0 + time | patient` omits the intercept.
#'
#' The grouping variable is a factor, text, or whole numbers, where each distinct value is a level.
#' Combinations of two columns are written `a:b`, so classes within schools are written
#' `random(1 | school) + random(1 | school:class)`.
#' A factor before `|` creates one random effect per contrast column in `1 + sex | id`, and one per level in
#' `0 + sex | id`.
#' The distrib is that of the effect itself, on the scale of the linear predictor, whatever the link of the equation.
#' For a distrib on \eqn{(-\infty, \infty)}, the location is fixed at `0` unless held with \code{\link{fixed_distrib}}.
#' With `sigma ~ 1 + teaching` in `subformulas`, the standard deviation of the effects of hospitals is not the same in
#' teaching hospitals and in the others; \code{\link{summary.laplace_fit}} shows the coefficients of these equations, and
#' \code{\link{hyperparameter_values}} gives the standard deviations and correlations that follow from them.
#'
#' The distrib of an effect can be one on \eqn{(0, \infty)}: \code{\link{gamma1_distrib}},
#' \code{\link{exponential_distrib}}, \code{\link{lognormal1_distrib}}, or \code{\link{weibull_distrib}}.
#' Every effect \eqn{u_g} is then positive, and the linear predictor is \eqn{\eta = c + x u_g + \ldots}, where \eqn{c} is
#' the constant.
#' All the parameters of the distrib are estimated, the mean included, unless \code{\link{fixed_distrib}} gives their values.
#' When the equation has a constant too, the data determine well the sum of \eqn{c} and of the mean of \eqn{u_g}, and much
#' less each of the two, so their standard errors can be large.
#' If the data do not distinguish the distrib from a Gaussian one, the mean has no finite estimate, and
#' \code{\link{convergence}} says so.
#' With few rows for each level, the estimated mean is too large, most of all with \code{\link{reml}}. Use \code{\link{ml}}
#' with \code{\link{adaptive_quadrature}}, or give the value of the mean.
#' At most 7 such effects can be in one equation, and they cannot be used with \code{\link{gas}}, break-points, hidden Markov
#' chains, or mixtures by group.
#'
#' With `transformed_distrib(distrib = gamma1_distrib(), transformer = log_transform())`, the effect \eqn{u_g} is the
#' logarithm of a gamma variable, so \eqn{\exp(u_g)} has the distrib \code{\link{gamma1_distrib}}. The other three distribs
#' above can take its place.
#' In an equation with a \code{\link{log_link}}, \eqn{\exp(u_g)} multiplies the parameter.
#' With another link, \eqn{\exp(u_g)} has the same distrib but does not multiply the parameter.
#' The logarithm of the mean of \eqn{\exp(u_g)} is added to the constant of the equation, so the two cannot be estimated
#' together: leave out the constant, or give the mean with `fixed_distrib(distrib = gamma1_distrib(), values = c(mu = 1))`.
#' With mean `1` the variance of \eqn{\exp(u_g)} is `phi`, and the mean of \eqn{u_g} is below `0`, so the constant of the
#' equation is not the mean of the linear predictor.
#' With few events for each level, as in Poisson counts with a small mean, the estimate of `phi` is too small, because
#' the marginal likelihood is approximated.
#' With Poisson counts and many levels, a true `phi` of 1 is estimated as 0.83 when a level has 2 expected events, 0.95
#' with 5, and 0.99 with 25.
#'
#' @section Usage:
#' ```r
#' random(effects, distrib = NULL, correlated = NULL, block = NULL, hyper = NULL, subformulas = NULL, label = NULL)
#' ```
#'
#' @param effects An expression of the form `columns | grouping` naming the columns that receive random effects and the
#'   grouping variable. It has no default. The operators `||` and `/` are refused, and so is a left side without columns.
#' @param distrib A continuous univariate distrib (such as \code{\link{gaussian1_distrib}} or
#'   \code{\link{student_t1_distrib}}), one of the four distribs on \eqn{(0, \infty)} above, by itself or
#'   inside \code{\link{transformed_distrib}} with \code{\link{log_transform}}, a list of univariate distribs (one per column), \code{\link{mvgaussian1_distrib}},
#'   \code{\link{mvstudent_t1_distrib}}, or `NULL`. A single univariate distrib with multiple columns assigns independent
#'   copies with separate parameters per column. In a `block`, a vector distrib goes in \code{\link{joint_random}}.
#'   The default is `NULL`, which uses zero-mean \code{\link{mvgaussian1_distrib}} with unstructured correlation when there
#'   are multiple columns and neither `block` nor `correlated = FALSE` is given, and zero-mean
#'   \code{\link{gaussian1_distrib}} otherwise. The following values are refused:
#'   - discrete distribs, copulas, \code{\link{chisq_distrib}}, \code{\link{beta_distrib}}, and
#'     \code{\link{vonmises_distrib}};
#'   - vector distribs other than \code{\link{mvgaussian1_distrib}} and \code{\link{mvstudent_t1_distrib}};
#'   - \code{\link{factor_matrix}} and lists of links;
#'   - \code{\link{gamma2_distrib}}, \code{\link{lognormal2_distrib}}, and \code{\link{invgauss_distrib}};
#'   - every other transformed distrib.
#' @param correlated If `TRUE`, effects of multiple columns follow zero-mean \code{\link{mvgaussian1_distrib}} with
#'   unstructured correlation. If `FALSE`, they are independent zero-mean \code{\link{gaussian1_distrib}} effects with one
#'   standard deviation `sigma[<column>]` per column. The default is `NULL`, which correlates the effects when `distrib`
#'   and `block` are `NULL` and there are multiple columns, and leaves them independent otherwise. `correlated` is
#'   refused together with `distrib`, with `block`, and when only an intercept is present.
#' @param block A single non-empty string naming a block of `random()` terms that share the same grouping, or `NULL`.
#'   The default is `NULL`, which gives the term its own distrib. When `block` is given without a matching
#'   \code{\link{joint_random}} entry in `blocks` of \code{\link{laplace_model}}, the terms are joined by
#'   \code{\link{gaussian_copula}}. The name `"copula"` is refused, and so are `block` together with `correlated`, a
#'   block with one column, and a block whose terms have different groupings.
#' @param hyper A named numeric vector, or named list of single finite numbers, fixing parameters of `distrib` on their
#'   natural scale, or `NULL`. With `distrib = NULL`, the parameter is `"sigma"` for one column and `"sd[<column>]"`
#'   plus `"correlation"` for two correlated columns; with multiple columns, bracket the column name (such as
#'   `"sd[time]"`). The default is `NULL`, which estimates all parameters of `distrib`. Unknown names, the location, a
#'   single number of a matrix whose numbers are estimated together, such as `"cor[a, b]"`, values outside the domain,
#'   and `hyper` in a block whose \code{\link{joint_random}} sets a vector distrib are refused.
#' @param subformulas A list of two-sided formulas for parameters of `distrib` on their link scales in variables that are
#'   constant within each level, or `NULL`. A parameter name without brackets applies to every column, each with its own
#'   coefficients. The default is `NULL`, which gives each parameter an intercept only. A formula outside a list, a
#'   formula for the location or for a parameter in `hyper`, package terms inside a subformula, and `subformulas` in a
#'   block whose \code{\link{joint_random}} sets a vector distrib are refused.
#' @param label A single non-empty string for the term name, or `NULL`. The default is `NULL`, which labels the term
#'   `"random(<effects>)"`. A label that is already the name of another term, column, block, or parameter of the model is
#'   refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Breslow, N. E. and Clayton, D. G. (1993). Approximate inference in generalized linear mixed models. *Journal of the
#' American Statistical Association*, 88(421), 9--25. \doi{10.1080/01621459.1993.10594284}
#'
#' Laird, N. M. and Ware, J. H. (1982). Random-effects models for longitudinal data. *Biometrics*, 38(4), 963--974.
#' \doi{10.2307/2529876}
#'
#' Lee, Y. and Nelder, J. A. (1996). Hierarchical generalized linear models. *Journal of the Royal Statistical Society
#' Series B: Statistical Methodology*, 58(4), 619--656. \doi{10.1111/j.2517-6161.1996.tb02105.x}
#' @seealso \code{\link{joint_random}}, \code{\link{gaussian_copula}}, \code{\link{gaussian1_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = score,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 1 + random(1 | hospital, subformulas = list(sigma ~ 1 + teaching))
#'   )
#' )
#' @name random
NULL

#' Penalized coefficients with a chosen distrib
#'
#' Written inside a formula of \code{\link{laplace_model}}, `penalized()` adds regression coefficients whose prior
#' distrib penalizes them.
#' It can group coefficients, penalize differences between neighbouring coefficients, or join terms across equations
#' with `block`.
#'
#' For coefficients \eqn{\beta = (\beta_1, \dots, \beta_p)^\top} with univariate `distrib` density \eqn{f(\cdot; \theta)}
#' and positive weights \eqn{w_j} (default `1`), the penalty added to the negative log-likelihood is
#' \eqn{-\sum_{j = 1}^p \bigl(\log f(w_j \beta_j; \theta) + \log w_j\bigr)} (Tibshirani, 1996; Zou, 2006).
#' For a proper vector `distrib` without `groups`, the penalty is \eqn{-\log f(\beta; \theta)} with the location fixed
#' at `0`.
#' With `groups` and a vector `distrib`, each group \eqn{g} of \eqn{m} coefficients \eqn{\beta_g} is an independent
#' replicate contributing \eqn{-\log f(\beta_g; \theta)} with shared hyperparameters \eqn{\theta} and location fixed at
#' `0`.
#' With \code{\link{mvgaussian2_distrib}} and \code{\link{random_walk_matrix}} of order \eqn{k}, the precision is
#' \eqn{Q = \tau D_k^\top D_k}, where \eqn{D_k} is the order-\eqn{k} difference matrix and \eqn{\tau > 0} is `precision`
#' (Eilers and Marx, 1996); with \code{\link{known_matrix}} matrix \eqn{K}, the precision is \eqn{Q = \tau K}, matching
#' rows and columns of \eqn{K} by name to coefficients, or factor levels, when named.
#' For these precision matrices of rank \eqn{r}, the intrinsic Gaussian penalty is
#' \eqn{\frac{1}{2} \beta^\top Q \beta + \frac{r}{2} \log(2 \pi) - \frac{1}{2} \log |Q|_+}, where \eqn{|Q|_+} is the
#' product of the \eqn{r} nonzero eigenvalues of \eqn{Q}.
#' With `diff = k` and a univariate `distrib`, the penalty is
#' \eqn{-\frac{1}{2} \log \det(D_k D_k^\top) - \sum_{i = 1}^{p - k} \log f\bigl((D_k \beta)_i; \theta\bigr)} (Eilers and
#' Marx, 1996).
#'
#' Writing `0 + year` for a factor gives one coefficient for each level; with a law that reads their order or with
#' \code{\link{known_matrix}}, levels without rows stay.
#' A standalone matrix in `x` can be a sparse matrix from the `Matrix` package.
#' For a distrib on \eqn{(-\infty, \infty)}, the location is fixed at `0` unless held with \code{\link{fixed_distrib}}.
#' With \code{\link{gamma1_distrib}}, \code{\link{exponential_distrib}}, \code{\link{lognormal1_distrib}}, or
#' \code{\link{weibull_distrib}}, every coefficient is positive, and there can be at most 7 of them in one equation. Inside \code{\link{transformed_distrib}} with
#' \code{\link{log_transform}}, they are the distrib of the exponential of the coefficient. Their mean is estimated, as
#' described in \code{\link{random}}, unless \code{\link{fixed_distrib}} gives it.
#' When `distrib` is a univariate distrib with a kink (a point where the first derivative of the penalty jumps), all free
#' hyperparameters must be held in `hyper`.
#' These distribs are \code{\link{laplace1_distrib}}, \code{\link{laplace2_distrib}}, \code{\link{enet_distrib}},
#' \code{\link{scad_distrib}}, and \code{\link{mcp_distrib}}.
#' To search a path of penalty values instead, use \code{\link{lasso}}, \code{\link{enet}}, \code{\link{scad}}, or
#' \code{\link{mcp}}.
#'
#' @section Usage:
#' ```r
#' penalized(x, distrib = NULL, groups = NULL, block = NULL, penalty_weights = NULL, diff = 0, hyper = NULL, label = NULL)
#' ```
#'
#' @param x An unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It
#'   has no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param distrib A continuous univariate distrib (such as \code{\link{gaussian1_distrib}}),
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}} (with \code{\link{random_walk_matrix}} or
#'   \code{\link{known_matrix}}), or \code{\link{mvstudent_t1_distrib}}, or `NULL` when `block` is given. It must be given
#'   unless `block` is given. Discrete distribs, copulas, \code{\link{beta_distrib}}, \code{\link{chisq_distrib}},
#'   \code{\link{vonmises_distrib}}, \code{\link{mvstudent_t2_distrib}}, \code{\link{mvpowerexp1_distrib}}, and
#'   \code{\link{mvpowerexp2_distrib}} are refused. The structures \code{\link{factor_matrix}} and
#'   \code{\link{graph_matrix}}, a precision that is an \code{\link{unstructured_matrix}} or a
#'   \code{\link{diagonal_matrix}}, lists of links, and `distrib` together with `block` are refused too.
#' @param groups An atomic vector without missing values, of length equal to the number of columns in `x`, that assigns
#'   each column to a group, or `NULL`. Every group must contain the same number of columns, and the groups are modeled
#'   as independent replicates of the vector `distrib` with shared hyperparameters. The default is `NULL`, which treats
#'   all columns as one group. `groups` is refused with a univariate `distrib`, with `diff` above `0`, and with `block`.
#' @param block A single non-empty string naming a block of `penalized()` terms across \eqn{m \ge 2} equations whose
#'   joint vector law is set by \code{\link{joint_penalized}} in `blocks` of \code{\link{laplace_model}}, or `NULL` (the
#'   default). Each column across the equations forms an independent replicate of that vector distrib. The name `"copula"`
#'   is refused, and so are `distrib`, `groups`, `penalty_weights`, `hyper`, and `diff` above `0` together with `block`.
#'   The terms of a block must have the same columns and appear in different equations.
#' @param penalty_weights A numeric vector of finite positive numbers, one per column, or `NULL`. Each weight \eqn{w_j}
#'   multiplies its coefficient so that the prior law applies to \eqn{w_j \beta_j} (contributing \eqn{-\log w_j} to the
#'   negative log-density); thus a Gaussian penalty scales by \eqn{w_j^2} and a Laplace penalty scales by \eqn{w_j}. The
#'   default is `NULL`, which sets every \eqn{w_j = 1}. `penalty_weights` is refused with `diff` above `0`, with `block`,
#'   and, in \code{\link{laplace}} and \code{\link{check_model}}, with a vector `distrib`.
#' @param diff A whole number \eqn{k} from `0` to `3`. For \eqn{k \ge 1}, the prior law applies to
#'   \eqn{(D_k \beta)_i = \sum_{j = 0}^k (-1)^{k - j} \binom{k}{j} \beta_{i + j}} for \eqn{i = 1, \dots, p - k}, leaving
#'   polynomials of degree below \eqn{k} in the coefficient index unpenalized. The default is `0`, which penalizes the
#'   coefficients themselves. A value above `0` is refused together with `penalty_weights`, `groups`, `block`, a vector
#'   `distrib`, or when the rest of the model already spans those unpenalized polynomials.
#' @param hyper A named numeric vector, or named list of single finite numbers, fixing parameters of `distrib` on their
#'   natural scale (such as `"sd[Xa]"` for \code{\link{mvgaussian1_distrib}}, `"sd[1]"` for a position within a group when
#'   `groups` is given, or `"precision"` for \code{\link{mvgaussian2_distrib}}), or `NULL`. The default is `NULL`, which
#'   estimates free parameters when `distrib` has no kink; for a univariate distrib with a kink, all free hyperparameters
#'   must be fixed in `hyper`. Unknown names, the location, a single number of a matrix whose numbers are estimated together, such as `"cor[a, b]"`,
#'   values outside the domain, and `hyper` together with `block` are refused.
#' @param label A single non-empty string for the term name, or `NULL`. The default is `NULL`, which labels the term
#'   `"penalized(<x>)"`. A label that is already the name of another term, column, block, or parameter of the model is
#'   refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2),
#' 89--121. \doi{10.1214/ss/1038425655}
#'
#' Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society
#' Series B: Statistical Methodology*, 58(1), 267--288. \doi{10.1111/j.2517-6161.1996.tb02080.x}
#'
#' Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*,
#' 101(476), 1418--1429. \doi{10.1198/016214506000000735}
#' @seealso \code{\link{joint_penalized}}, \code{\link{ridge}}, \code{\link{lasso}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + penalized(x1 + x2, distrib = gaussian1_distrib()))
#' )
#' @name penalized
NULL

#' Ridge penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `ridge()` adds \eqn{p} coefficients
#' \eqn{\beta_1, \dots, \beta_p} with a zero-mean Gaussian penalty (Hoerl and Kennard, 1970).
#' It shrinks coefficients toward zero or penalizes differences between consecutive coefficients when `diff` is above `0`
#' (Whittaker, 1923).
#'
#' The penalty added to the negative log-likelihood is
#' \deqn{\frac{p}{2} \log(2 \pi \sigma^2) + \frac{1}{2 \sigma^2} \sum_{j=1}^{p} (\tilde{w}_j \beta_j)^2,}
#' where \eqn{\sigma > 0} is the prior standard deviation and \eqn{\tilde{w}_j} is the effective weight (`penalty_weights`
#' multiplied by `sd()` when `standardize = TRUE`; Friedman, Hastie and Tibshirani, 2010).
#' When `diff` is \eqn{d \ge 1}, \eqn{\tilde{w}_j \beta_j} is replaced by \eqn{\Delta^d \beta_j} and \eqn{p} by
#' \eqn{p - d}.
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#'
#' @section Usage:
#' ```r
#' ridge(x, sigma = NULL, standardize = TRUE, penalty_weights = NULL, diff = 0, label = NULL)
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param sigma Positive finite prior standard deviation \eqn{\sigma > 0} of the Gaussian penalty, or `NULL` (the
#'   default) to estimate `sigma` in \code{\link{laplace}}.
#' @param standardize If `TRUE` (the default when `diff = 0`), each coefficient \eqn{\beta_j} is multiplied inside the
#'   penalty by the sample standard deviation \eqn{s_j} of column \eqn{j} (computed by `stats::sd()`, and multiplied by
#'   \eqn{w_j} when `penalty_weights` is given), while estimates are returned in the original units of the data; columns
#'   with \eqn{s_j = 0} are refused. If `FALSE`, the penalty uses \eqn{w_j \beta_j} directly. When `diff` is above `0`,
#'   `standardize` is always `FALSE`.
#'   When the fit would depend on the origin of the columns, as with \code{\link{reml}}, the mean of each column is also
#'   subtracted inside the fit, if the equation has an intercept. The intercept is still that of the data as given, and
#'   \code{\link{confint.laplace_fit}} gives it only a Wald interval.
#' @param penalty_weights Positive finite weights \eqn{w_j}, one per column of `x`, that multiply each coefficient before
#'   the penalty is applied (so the squared term is multiplied by \eqn{w_j^2}), or `NULL` (the default, where every
#'   \eqn{w_j = 1}). Weights that are not positive or are given with `diff` above `0` are refused.
#' @param diff Integer order \eqn{d \in \{0, 1, 2, 3\}} of differences between consecutive coefficients in `x`. With
#'   \eqn{d = 0} (the default), the penalty acts on \eqn{\beta_j}. With \eqn{d \ge 1}, it acts on \eqn{\Delta^d \beta_j}
#'   for \eqn{j = 1, \dots, p - d} (\eqn{\beta_{j+1} - \beta_j} for \eqn{d = 1}, \eqn{\beta_{j+2} - 2 \beta_{j+1} +
#'   \beta_j} for \eqn{d = 2}, and \eqn{\beta_{j+3} - 3 \beta_{j+2} + 3 \beta_{j+1} - \beta_j} for \eqn{d = 3}),
#'   leaving polynomials of degree below \eqn{d} in \eqn{j} unpenalized; the model is refused if other terms already span
#'   them, or if `penalty_weights` is also given.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"ridge(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#'
#' Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems.
#' *Technometrics*, 12(1), 55--67. \doi{10.1080/00401706.1970.10488634}
#'
#' Whittaker, E. T. (1923). On a new method of graduation. *Proceedings of the Edinburgh Mathematical Society*, 41, 63--75.
#' \doi{10.1017/s0013091500077853}
#' @seealso \code{\link{penalized}}, \code{\link{lasso}}, \code{\link{enet}}, \code{\link{gaussian1_distrib}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + ridge(X))
#' )
#' @name ridge
NULL

#' Lasso penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `lasso()` adds \eqn{p} coefficients
#' \eqn{\beta_1, \dots, \beta_p} with a zero-mean Laplace penalty (Tibshirani, 1996).
#' When `lambda` is `NULL`, \code{\link{laplace}} chooses the penalty rate along a logarithmically spaced path using
#' \code{\link{bic}}, \code{\link{aic}}, or \code{\link{cv}}.
#'
#' The penalty added to the negative log-likelihood is
#' \deqn{-p \log(\lambda / 2) + \lambda \sum_{j=1}^{p} \tilde{w}_j |\beta_j|,}
#' where \eqn{\lambda > 0} is the penalty rate and \eqn{\tilde{w}_j} is the effective weight (`penalty_weights`
#' multiplied by `sd()` when `standardize = TRUE`; Zou, 2006; Friedman, Hastie and Tibshirani, 2010).
#' When `diff` is \eqn{d \ge 1}, \eqn{\tilde{w}_j \beta_j} is replaced by \eqn{\Delta^d \beta_j} and \eqn{p} by
#' \eqn{p - d}.
#' When `lambda` is `NULL`, \code{\link{bic}} selects \eqn{\lambda} along the path of `n_lambda` values (Wang, Li and
#' Tsai, 2007), or \code{\link{aic}} or \code{\link{cv}} does.
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#'
#' @section Usage:
#' ```r
#' lasso(
#'   x, lambda = NULL, standardize = TRUE, penalty_weights = NULL,
#'   diff = 0, n_lambda = 25, min_ratio = 1e-4, label = NULL
#' )
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param lambda Fixed penalty rate \eqn{\lambda > 0}, or `NULL` (the default) to choose \eqn{\lambda} along a path of
#'   `n_lambda` values. `NULL` is refused when `diff` is above `0`, so `lambda` must be supplied with a difference penalty.
#' @param standardize If `TRUE` (the default when `diff = 0`), each coefficient \eqn{\beta_j} is multiplied inside the
#'   penalty by the sample standard deviation \eqn{s_j} of column \eqn{j} (computed by `stats::sd()`, and multiplied by
#'   \eqn{w_j} when `penalty_weights` is given), while estimates are returned in the original units of the data; columns
#'   with \eqn{s_j = 0} are refused. If `FALSE`, the penalty uses \eqn{w_j \beta_j} directly. When `diff` is above `0`,
#'   `standardize` is always `FALSE`.
#'   When the fit would depend on the origin of the columns, as with \code{\link{reml}}, the mean of each column is also
#'   subtracted inside the fit, if the equation has an intercept. The intercept is still that of the data as given, and
#'   \code{\link{confint.laplace_fit}} gives it only a Wald interval.
#' @param penalty_weights Positive finite weights \eqn{w_j}, one per column of `x`, that multiply each coefficient before
#'   the penalty is applied (so the penalty acts on \eqn{w_j |\beta_j|}), or `NULL` (the default, where every
#'   \eqn{w_j = 1}). Weights that are not positive or are given with `diff` above `0` are refused.
#' @param diff Integer order \eqn{d \in \{0, 1, 2, 3\}} of differences between consecutive coefficients in `x`. With
#'   \eqn{d = 0} (the default), the penalty acts on \eqn{\beta_j}. With \eqn{d \ge 1}, it acts on \eqn{\Delta^d \beta_j}
#'   for \eqn{j = 1, \dots, p - d} (\eqn{\beta_{j+1} - \beta_j} for \eqn{d = 1}, \eqn{\beta_{j+2} - 2 \beta_{j+1} +
#'   \beta_j} for \eqn{d = 2}, and \eqn{\beta_{j+3} - 3 \beta_{j+2} + 3 \beta_{j+1} - \beta_j} for \eqn{d = 3}),
#'   leaving polynomials of degree below \eqn{d} in \eqn{j} unpenalized; the model is refused if other terms already span
#'   them, or if `penalty_weights` is also given.
#' @param n_lambda Number of values on the logarithmically spaced path of `lambda` (a whole number of at least `2`,
#'   default `25`).
#' @param min_ratio Ratio \eqn{r \in (0, 1)} (default `1e-4`) of the smallest to the largest value on the logarithmically
#'   spaced path of `lambda`, from \eqn{\lambda_{\max}} down to \eqn{r \lambda_{\max}} over `n_lambda` values. At the fit
#'   with this term held at zero, let \eqn{g_j} be the derivative of the log-likelihood in \eqn{\beta_j} and
#'   \eqn{m = \max_j |g_j| / \tilde{w}_j} with effective weight \eqn{\tilde{w}_j} (including `sd()` when
#'   `standardize = TRUE`); then \eqn{\lambda_{\max} = m}.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"lasso(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#'
#' Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society
#' Series B: Statistical Methodology*, 58(1), 267--288. \doi{10.1111/j.2517-6161.1996.tb02080.x}
#'
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#'
#' Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*,
#' 101(476), 1418--1429. \doi{10.1198/016214506000000735}
#' @seealso \code{\link{ridge}}, \code{\link{enet}}, \code{\link{penalized}}, \code{\link{penalty_path}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + lasso(X, n_lambda = 25, min_ratio = 1e-4))
#' )
#' @name lasso
NULL

#' Elastic-net penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `enet()` adds \eqn{p} coefficients \eqn{\beta_1, \dots, \beta_p}
#' with an elastic-net penalty combining absolute-value and quadratic terms (Zou and Hastie, 2005).
#' When `lambda` or `alpha` is `NULL`, \code{\link{laplace}} chooses that parameter along a grid using \code{\link{bic}},
#' \code{\link{aic}}, or \code{\link{cv}}.
#'
#' The penalty added to the negative log-likelihood is
#' \deqn{
#'   p \log Z + \lambda \alpha \sum_{j=1}^{p} \tilde{w}_j |\beta_j|
#'   + \frac{\lambda (1 - \alpha)}{2} \sum_{j=1}^{p} (\tilde{w}_j \beta_j)^2,
#' }
#' where \eqn{\lambda > 0}, \eqn{\alpha \in (0, 1)}, \eqn{\tilde{w}_j} is the effective weight (`penalty_weights`
#' multiplied by `sd()` when `standardize = TRUE`; Zou, 2006; Friedman, Hastie and Tibshirani, 2010),
#' \eqn{Z = 2 M(a / \sqrt{c}) / \sqrt{c}} with \eqn{a = \lambda \alpha} and \eqn{c = \lambda (1 - \alpha)}, and
#' \eqn{M(x) = \Phi(-x) / \phi(x)} is the Mills ratio (with \eqn{\phi} and \eqn{\Phi} the standard normal density and
#' cumulative distribution function).
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#'
#' @section Usage:
#' ```r
#' enet(
#'   x, lambda = NULL, alpha = NULL, standardize = TRUE, penalty_weights = NULL,
#'   n_lambda = 25, n_alpha = 5, min_ratio = 1e-4, label = NULL
#' )
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param lambda Fixed penalty rate \eqn{\lambda > 0}, or `NULL` (the default) to search along a path of `n_lambda` values.
#' @param alpha Mixing share \eqn{\alpha \in (0, 1)} of the Laplace term relative to the quadratic term, or `NULL` (the
#'   default) to search along `n_alpha` values.
#' @param standardize If `TRUE` (the default), each coefficient \eqn{\beta_j} is multiplied inside the penalty by the
#'   sample standard deviation \eqn{s_j} of column \eqn{j} (computed by `stats::sd()`, and multiplied by \eqn{w_j} when
#'   `penalty_weights` is given), while estimates are returned in the original units of the data; columns with
#'   \eqn{s_j = 0} are refused. If `FALSE`, the penalty uses \eqn{w_j \beta_j} directly.
#'   When the fit would depend on the origin of the columns, as with \code{\link{reml}}, the mean of each column is also
#'   subtracted inside the fit, if the equation has an intercept. The intercept is still that of the data as given, and
#'   \code{\link{confint.laplace_fit}} gives it only a Wald interval.
#' @param penalty_weights Positive finite weights \eqn{w_j}, one per column of `x`, that multiply each coefficient before
#'   the penalty is applied (multiplying \eqn{|\beta_j|} by \eqn{w_j} and \eqn{\beta_j^2} by \eqn{w_j^2}), or `NULL` (the
#'   default, where every \eqn{w_j = 1}). Non-positive weights are refused.
#' @param n_lambda Number of values on the logarithmically spaced path of `lambda` (a whole number of at least `2`,
#'   default `25`).
#' @param n_alpha Number of candidate values of `alpha` (a whole number of at least `1`, default `5`), placed at the
#'   midpoints \eqn{(k - 0.5) / n_\alpha} for \eqn{k = 1, \dots, n_\alpha}.
#' @param min_ratio Ratio \eqn{r \in (0, 1)} (default `1e-4`) between the smallest and largest values on the
#'   logarithmically spaced path of `lambda`, from \eqn{\lambda_{\max} = m / \alpha} down to \eqn{r \lambda_{\max}} over
#'   `n_lambda` values, where \eqn{m = \max_j |g_j| / \tilde{w}_j} with \eqn{g_j} the log-likelihood derivative in
#'   \eqn{\beta_j} at the fit with this term held at zero and \eqn{\tilde{w}_j} the effective weight; it does not apply to
#'   `alpha`.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"enet(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#'
#' Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal
#' Statistical Society Series B: Statistical Methodology*, 67(2), 301--320. \doi{10.1111/j.1467-9868.2005.00503.x}
#'
#' Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*,
#' 101(476), 1418--1429. \doi{10.1198/016214506000000735}
#' @seealso \code{\link{lasso}}, \code{\link{ridge}}, \code{\link{penalized}}, \code{\link{penalty_path}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + enet(X, n_lambda = 25, n_alpha = 5))
#' )
#' @name enet
NULL

#' SCAD penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `scad()` adds \eqn{p} coefficients \eqn{\beta_1, \dots, \beta_p}
#' with the smoothly clipped absolute deviation (SCAD) penalty (Fan and Li, 2001).
#' When `lambda` or `a` is `NULL`, \code{\link{laplace}} chooses that parameter among several values using
#' \code{\link{bic}}, \code{\link{aic}}, or \code{\link{cv}}.
#'
#' The penalty is \deqn{\sum_{j=1}^{p} q(\tilde{w}_j |\beta_j|; \lambda, a),}
#' where \eqn{\tilde{w}_j} is the effective weight (`penalty_weights` multiplied by `sd()` when `standardize = TRUE`;
#' Zou, 2006), \eqn{\lambda > 0}, \eqn{a > 2}, and \eqn{q(u; \lambda, a)} equals \eqn{\lambda u} for \eqn{u \le \lambda},
#' \eqn{\lambda u - (u - \lambda)^2 / \bigl(2(a - 1)\bigr)} for \eqn{\lambda < u \le a \lambda}, and
#' \eqn{(a + 1) \lambda^2 / 2} for \eqn{u > a \lambda}.
#' Unlike \code{\link{scad_distrib}}, this penalty is not turned into a probability density, so it has no normalizing
#' constant.
#' Because it is nonconvex, a path search starts from the largest `lambda` with warm starts and reports the local minimum
#' reached at each value, selected by \code{\link{bic}} (Wang, Li and Tsai, 2007), \code{\link{aic}}, or \code{\link{cv}}.
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#'
#' @section Usage:
#' ```r
#' scad(
#'   x, lambda = NULL, a = 3.7, standardize = TRUE, penalty_weights = NULL,
#'   n_lambda = 25, n_a = 5, min_ratio = 1e-4, label = NULL
#' )
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param lambda Fixed penalty rate \eqn{\lambda > 0}, or `NULL` (the default) to search along a path of `n_lambda` values.
#' @param a Shape parameter \eqn{a > 2} of the SCAD penalty. A number (default `3.7`) holds it fixed. With `NULL`, or when
#'   `n_a` is given and `a` is not, it is chosen among `n_a` values, together with `lambda`.
#' @param standardize If `TRUE` (the default), each coefficient \eqn{\beta_j} is multiplied inside the penalty by the
#'   sample standard deviation \eqn{s_j} of column \eqn{j} (computed by `stats::sd()`, and multiplied by \eqn{w_j} when
#'   `penalty_weights` is given), while estimates are returned in the original units of the data; columns with
#'   \eqn{s_j = 0} are refused. If `FALSE`, the penalty uses \eqn{w_j \beta_j} directly.
#'   When the fit would depend on the origin of the columns, as with \code{\link{reml}}, the mean of each column is also
#'   subtracted inside the fit, if the equation has an intercept. The intercept is still that of the data as given, and
#'   \code{\link{confint.laplace_fit}} gives it only a Wald interval.
#' @param penalty_weights Positive finite weights \eqn{w_j}, one per column of `x`, that multiply each coefficient before
#'   the penalty is applied (so the penalty evaluates \eqn{q(w_j |\beta_j|; \lambda, a)}), or `NULL` (the default, where
#'   every \eqn{w_j = 1}). Non-positive weights are refused.
#' @param n_lambda Number of values on the logarithmically spaced path of `lambda` (a whole number of at least `2`,
#'   default `25`).
#' @param n_a Number of values tried for `a` (a whole number of at least `1`, default `5`). The values of \eqn{a - 2} go from a
#'   quarter to four times that of `3.7`, at equal ratios: with 5 values, `a` is 2.425, 2.85, 3.7, 5.4 and 8.8.
#' @param min_ratio Ratio \eqn{r \in (0, 1)} (default `1e-4`) of the smallest to the largest value on the logarithmically
#'   spaced path of `lambda`, from \eqn{\lambda_{\max}} down to \eqn{r \lambda_{\max}} over `n_lambda` values. At the fit
#'   with this term held at zero, let \eqn{g_j} be the derivative of the log-likelihood in \eqn{\beta_j} and
#'   \eqn{m = \max_j |g_j| / \tilde{w}_j} with effective weight \eqn{\tilde{w}_j} (including `sd()` when
#'   `standardize = TRUE`); then \eqn{\lambda_{\max} = m}.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"scad(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Fan, J. and Li, R. (2001). Variable selection via nonconcave penalized likelihood and its oracle properties. *Journal
#' of the American Statistical Association*, 96(456), 1348--1360. \doi{10.1198/016214501753382273}
#'
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#'
#' Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*,
#' 101(476), 1418--1429. \doi{10.1198/016214506000000735}
#' @seealso \code{\link{mcp}}, \code{\link{lasso}}, \code{\link{penalized}}, \code{\link{penalty_path}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + scad(X, a = NULL, n_a = 5))
#' )
#' @name scad
NULL

#' MCP penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `mcp()` adds \eqn{p} coefficients \eqn{\beta_1, \dots, \beta_p}
#' with the minimax concave penalty (MCP; Zhang, 2010).
#' When `lambda` or `gamma` is `NULL`, \code{\link{laplace}} chooses that parameter among several values using
#' \code{\link{bic}}, \code{\link{aic}}, or \code{\link{cv}}.
#'
#' The penalty is \deqn{\sum_{j=1}^{p} q(\tilde{w}_j |\beta_j|; \lambda, \gamma),}
#' where \eqn{\tilde{w}_j} is the effective weight (`penalty_weights` multiplied by `sd()` when `standardize = TRUE`;
#' Zou, 2006), \eqn{\lambda > 0}, \eqn{\gamma > 1}, and \eqn{q(u; \lambda, \gamma)} equals
#' \eqn{\lambda u - u^2 / (2 \gamma)} for \eqn{u \le \gamma \lambda} and \eqn{\gamma \lambda^2 / 2} for
#' \eqn{u > \gamma \lambda}.
#' Unlike \code{\link{mcp_distrib}}, this penalty is not turned into a probability density, so it has no normalizing
#' constant.
#' Because it is nonconvex, a path search starts from the largest `lambda` with warm starts and reports the local minimum
#' reached at each value, selected by \code{\link{bic}} (Wang, Li and Tsai, 2007), \code{\link{aic}}, or \code{\link{cv}}.
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#'
#' @section Usage:
#' ```r
#' mcp(
#'   x, lambda = NULL, gamma = 3, standardize = TRUE, penalty_weights = NULL,
#'   n_lambda = 25, n_gamma = 5, min_ratio = 1e-4, label = NULL
#' )
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param lambda Fixed penalty rate \eqn{\lambda > 0}, or `NULL` (the default) to search along a path of `n_lambda` values.
#' @param gamma Concavity parameter \eqn{\gamma > 1} of the MCP penalty. A number (default `3`) holds it fixed. With `NULL`,
#'   or when `n_gamma` is given and `gamma` is not, it is chosen among `n_gamma` values, together with `lambda`.
#' @param standardize If `TRUE` (the default), each coefficient \eqn{\beta_j} is multiplied inside the penalty by the
#'   sample standard deviation \eqn{s_j} of column \eqn{j} (computed by `stats::sd()`, and multiplied by \eqn{w_j} when
#'   `penalty_weights` is given), while estimates are returned in the original units of the data; columns with
#'   \eqn{s_j = 0} are refused. If `FALSE`, the penalty uses \eqn{w_j \beta_j} directly.
#'   When the fit would depend on the origin of the columns, as with \code{\link{reml}}, the mean of each column is also
#'   subtracted inside the fit, if the equation has an intercept. The intercept is still that of the data as given, and
#'   \code{\link{confint.laplace_fit}} gives it only a Wald interval.
#' @param penalty_weights Positive finite weights \eqn{w_j}, one per column of `x`, that multiply each coefficient before
#'   the penalty is applied (so the penalty evaluates \eqn{q(w_j |\beta_j|; \lambda, \gamma)}), or `NULL` (the default,
#'   where every \eqn{w_j = 1}). Non-positive weights are refused.
#' @param n_lambda Number of values on the logarithmically spaced path of `lambda` (a whole number of at least `2`,
#'   default `25`).
#' @param n_gamma Number of values tried for `gamma` (a whole number of at least `1`, default `5`). The values of
#'   \eqn{\gamma - 1} go from a quarter to four times that of `3`, at equal ratios: with 5 values, `gamma` is 1.5, 2, 3, 5
#'   and 9.
#' @param min_ratio Ratio \eqn{r \in (0, 1)} (default `1e-4`) of the smallest to the largest value on the logarithmically
#'   spaced path of `lambda`, from \eqn{\lambda_{\max}} down to \eqn{r \lambda_{\max}} over `n_lambda` values. At the fit
#'   with this term held at zero, let \eqn{g_j} be the derivative of the log-likelihood in \eqn{\beta_j} and
#'   \eqn{m = \max_j |g_j| / \tilde{w}_j} with effective weight \eqn{\tilde{w}_j} (including `sd()` when
#'   `standardize = TRUE`); then \eqn{\lambda_{\max} = m}.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"mcp(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#'
#' Zhang, C.-H. (2010). Nearly unbiased variable selection under minimax concave penalty. *The Annals of Statistics*,
#' 38(2), 894--942. \doi{10.1214/09-aos729}
#'
#' Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*,
#' 101(476), 1418--1429. \doi{10.1198/016214506000000735}
#' @seealso \code{\link{scad}}, \code{\link{lasso}}, \code{\link{penalized}}, \code{\link{penalty_path}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + mcp(X, gamma = NULL, n_gamma = 5))
#' )
#' @name mcp
NULL

#' Group lasso penalty term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `group_lasso()` adds coefficients partitioned into groups with
#' a group lasso penalty (Yuan and Lin, 2006).
#' When `sigma` is `NULL`, \code{\link{laplace}} chooses `sigma` along a logarithmically spaced path using \code{\link{cv}}
#' (Friedman, Hastie and Tibshirani, 2010).
#' This path needs groups of the same size; with groups of different sizes, `sigma` is the vector of the values to try.
#'
#' The penalty added to the negative log-likelihood is
#' \deqn{\sum_{g} \frac{\lVert \beta_g \rVert_2}{2 \sigma},}
#' the kernel of a multivariate power-exponential prior with scale matrix \eqn{\sigma^2 I} and shape \eqn{1/2} (Gómez,
#' Gómez-Villegas and Marín, 1998), where \eqn{\beta_g} is the vector of coefficients in group \eqn{g},
#' \eqn{\lVert \cdot \rVert_2} is the Euclidean norm, and \eqn{\sigma > 0} is the penalty scale.
#' No \eqn{\sqrt{p_g}} factor is applied for group size \eqn{p_g}.
#' Writing `0 + year` for a factor gives one coefficient for each level, and a standalone matrix in `x` can be a sparse
#' matrix from the `Matrix` package.
#' When `block` joins `group_lasso()` terms across different equations, each term must have the same columns, `groups`,
#' `sigma`, `n_sigma`, and `min_ratio`, and the block does not take \code{\link{joint_penalized}} in `blocks`.
#'
#' @section Usage:
#' ```r
#' group_lasso(x, groups = NULL, block = NULL, sigma = NULL, n_sigma = 25, min_ratio = 1e-4, label = NULL)
#' ```
#'
#' @param x Unquoted expression of explanatory columns, such as `X` or `x1 + x2 + log(x3)`, without an intercept. It has
#'   no default. An expression that gives no column besides the intercept is refused, and so are package terms such as
#'   `s()` or `random()`.
#' @param groups Atomic vector without missing values, of length equal to the number of columns in `x`, assigning each
#'   column to a group, or `NULL`. The default is `NULL`, which is allowed only when `block` is given (forming one group
#'   per column across equations); `groups` must be given when `block` is `NULL`.
#' @param block Single non-empty string naming a block of `group_lasso()` terms across equations, or `NULL` (the default,
#'   allowed only when `groups` is given). The name `"copula"` is refused. Terms of a block must appear in different
#'   equations with the same columns and penalty settings.
#' @param sigma Penalty scale \eqn{\sigma > 0} (smaller values give a stronger penalty). One number is held fixed; with a
#'   vector of values, or with `NULL` (the default) for `n_sigma` logarithmically spaced values, \code{\link{laplace}}
#'   chooses \eqn{\sigma} by \code{\link{cv}}.
#' @param n_sigma Number of values on the logarithmically spaced path of `sigma` (a whole number of at least `2`, default
#'   `25`).
#' @param min_ratio Ratio \eqn{r \in (0, 1)} (default `1e-4`) such that the path of `sigma` increases logarithmically from
#'   \eqn{\sigma_{\min} = 1 / (2 \max_g \lVert g_g \rVert_2)} to \eqn{\sigma_{\min} / r}, where \eqn{g_g} is the
#'   log-likelihood gradient in group \eqn{g} at the fit with this term held at zero.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"group_lasso(<x>)"`). A label
#'   that matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#'
#' Gómez, E., Gómez-Villegas, M. A. and Marín, J. M. (1998). A multivariate generalization of the power exponential family
#' of distributions. *Communications in Statistics - Theory and Methods*, 27(3), 589--600.
#' \doi{10.1080/03610929808832115}
#'
#' Yuan, M. and Lin, Y. (2006). Model selection and estimation in regression with grouped variables. *Journal of the Royal
#' Statistical Society Series B: Statistical Methodology*, 68(1), 49--67. \doi{10.1111/j.1467-9868.2005.00532.x}
#' @seealso \code{\link{penalized}}, \code{\link{lasso}}, \code{\link{penalty_path}}, \code{\link{cv}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = lrate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + group_lasso(x1 + x2 + x3, groups = c(1, 1, 2)))
#' )
#' @name group_lasso
NULL

#' Nonlinear term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `nl()` adds a nonlinear function of explanatory variables,
#' distrib parameters, or both to an equation.
#' The function is given either as a one-sided formula in `fn` or as a call to a ready curve such as
#' \code{\link{logistic3}}.
#'
#' A formula `fn` can use finite numbers, the constant `pi`, column names, parameter names, `+`, `-`, `*`, `/`, `^`,
#' parentheses, \code{\link{predictor_of}}, \code{\link{value_of}}, and the one-argument functions `exp`, `log`,
#' `log1p`, `expm1`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `erfc`, `plogis`, `pnorm`, `pgumbel`
#' (\eqn{\exp(-e^{-u})}), `pcloglog` (\eqn{1 - \exp(-e^{u})}), `softplus` (\eqn{\log(1 + e^{u})}), `lgamma`
#' (\eqn{\log \Gamma(u)} for \eqn{u > 0}), `exprel` (\eqn{(e^{u} - 1) / u}, equal to `1` at `0`), and
#' `reciprocal_gamma` (\eqn{1 / \Gamma(u)} for \eqn{u \ge 0}, equal to `0` at `0`).
#' With a formula `fn`, any name listed in `params` or on the left side of `subformulas` is a parameter of the curve,
#' and the remaining names are read as columns of the data.
#' Each subformula in `subformulas` is an equation on the link scale of that parameter and can include package terms
#' such as \code{\link{random}} or \code{\link{s}}, except \code{\link{gas}}.
#' The ready curves are \code{\link{logistic3}}, \code{\link{logistic4}}, \code{\link{richards5}},
#' \code{\link{gompertz}}, \code{\link{weibull_growth}}, \code{\link{michaelis_menten}}, \code{\link{hill}},
#' \code{\link{asymptotic_exponential}}, \code{\link{von_bertalanffy}}, \code{\link{biexponential}},
#' \code{\link{compartment1}}, and \code{\link{gamma_pulse}}.
#'
#' @section Usage:
#' ```r
#' nl(fn, params = NULL, subformulas = NULL, links = NULL, start = NULL, label = NULL)
#' ```
#'
#' @param fn One-sided formula of the nonlinear function (given directly or via a variable that holds a formula) or a
#'   call to one of the ready curves. It has no default, and every other argument must be named. Two-sided formulas and
#'   functions outside the list above are refused.
#' @param params Character vector naming which symbols in a formula `fn` are parameters of the curve, or `NULL` (the
#'   default, which reads parameter names from `subformulas` for a formula `fn` and stays `NULL` for a ready curve).
#'   Parameters that already have an equation in `subformulas` do not need to be repeated here. With a formula `fn`,
#'   `params` or `subformulas` must be given; names not in `fn` and `params` with a ready curve are refused.
#' @param subformulas List of two-sided formulas for parameters of the curve on their link scales, or `NULL` (the
#'   default, which gives every parameter an intercept-only equation `~ 1`). A formula outside a list, names that are not
#'   parameters of the curve, and \code{\link{gas}} inside a subformula are refused.
#' @param links Named list of link objects (such as \code{\link{identity_link}} or \code{\link{log_link}}) for
#'   parameters of the curve, or `NULL` (the default, which uses \code{\link{identity_link}} for all parameters of a
#'   formula `fn` and \code{\link{log_link}} for positive parameters of a ready curve). Names that are not parameters of
#'   the curve are refused.
#' @param start Named numeric vector, or named list of single finite numbers, of starting values on the natural scale for
#'   parameters whose equation has an intercept, or `NULL` (the default, which uses automatic starting values). Names
#'   that are not parameters of the curve, parameters without an intercept, and values outside the domain of the link are
#'   refused.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"nl()"` for a formula `fn` or
#'   `"nl(<curve>)"` for a ready curve). A label that matches another term, column, block, or parameter of the model is
#'   refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @seealso \code{\link{logistic3}}, \code{\link{predictor_of}}, \code{\link{value_of}}, \code{\link{log_link}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = circumference,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 0 + nl(
#'       fn = ~ Asym / (1 + exp((xmid - age) / scal)),
#'       subformulas = list(Asym ~ 1 + random(1 | Tree), xmid ~ 1, scal ~ 1),
#'       links = list(scal = log_link())
#'     )
#'   )
#' )
#' @name nl
NULL

#' Three-parameter logistic curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `logistic3()` selects a
#' three-parameter logistic curve that reads the column `t` from the data (Verhulst, 1838; Pearl and Reed, 1920).
#'
#' The value of the curve is
#' \deqn{f(t) = \frac{A}{1 + \exp(-(t - x_m) / s)}.}
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `xm`: the `t` of half the plateau, with default \code{\link{identity_link}}.
#' - `s`: scale (the rise from 5 to 95 per cent takes `5.9 s`), with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' logistic3(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Pearl, R. and Reed, L. J. (1920). On the rate of growth of the population of the United States since 1790 and its
#' mathematical representation. *Proceedings of the National Academy of Sciences*, 6(6), 275--288.
#' \doi{10.1073/pnas.6.6.275}
#'
#' Verhulst, P.-F. (1838). Notice sur la loi que la population suit dans son accroissement. *Correspondance Mathématique et
#' Physique*, 10, 113--121.
#' @seealso \code{\link{nl}}, \code{\link{logistic4}}, \code{\link{richards5}}, \code{\link{gompertz}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = circumference,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = logistic3(t = age)))
#' )
#' @name logistic3
NULL

#' Four-parameter logistic curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `logistic4()` selects a four-parameter
#' logistic curve that reads the column `t` from the data (De Lean, Munson and Rodbard, 1978).
#'
#' The value of the curve is
#' \deqn{f(t) = L + \frac{A - L}{1 + \exp(-(t - x_m) / s)}.}
#' The curve has four parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `L`: level before the rise, with default \code{\link{identity_link}}.
#' - `A`: level after the rise, with default \code{\link{identity_link}}.
#' - `xm`: the `t` halfway between `L` and `A`, with default \code{\link{identity_link}}.
#' - `s`: scale, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' logistic4(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' De Lean, A., Munson, P. J. and Rodbard, D. (1978). Simultaneous analysis of families of sigmoidal curves: application to
#' bioassay, radioligand assay, and physiological dose-response curves. *American Journal of Physiology-Endocrinology and
#' Metabolism*, 235(2), E97--E102. \doi{10.1152/ajpendo.1978.235.2.e97}
#' @seealso \code{\link{nl}}, \code{\link{logistic3}}, \code{\link{richards5}}, \code{\link{hill}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = logistic4(t = time)))
#' )
#' @name logistic4
NULL

#' Five-parameter Richards curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `richards5()` selects a five-parameter
#' Richards curve that reads the column `t` from the data (Richards, 1959; Tjørve and Tjørve, 2010).
#'
#' The value of the curve is
#' \deqn{f(t) = L + (A - L) \bigl(1 + \nu \exp(-(t - x_m) / s)\bigr)^{-1 / \nu}.}
#' The curve has five parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `L`: level before the rise, with default \code{\link{identity_link}}.
#' - `A`: level after the rise, with default \code{\link{identity_link}}.
#' - `xm`: inflection point, with default \code{\link{identity_link}}.
#' - `s`: scale, with default \code{\link{log_link}}.
#' - `nu`: asymmetry (`1` gives \code{\link{logistic4}}, and the limit `0` gives the Gompertz curve between `L` and `A`),
#'   with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' richards5(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Richards, F. J. (1959). A flexible growth function for empirical use. *Journal of Experimental Botany*, 10(2), 290--301.
#' \doi{10.1093/jxb/10.2.290}
#'
#' Tjørve, E. and Tjørve, K. M. C. (2010). A unified approach to the Richards-model family for use in growth analyses: Why
#' we need only two model forms. *Journal of Theoretical Biology*, 267(3), 417--425. \doi{10.1016/j.jtbi.2010.09.008}
#' @seealso \code{\link{nl}}, \code{\link{logistic4}}, \code{\link{gompertz}}, \code{\link{weibull_growth}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = richards5(t = time)))
#' )
#' @name richards5
NULL

#' Gompertz curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `gompertz()` selects a Gompertz curve
#' that reads the column `t` from the data (Gompertz, 1825; Winsor, 1932).
#'
#' The value of the curve is
#' \deqn{f(t) = A \exp\bigl(-\exp(-(t - x_m) / s)\bigr).}
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `xm`: inflection, where the curve is `A / e`, with default \code{\link{identity_link}}.
#' - `s`: scale, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' gompertz(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Gompertz, B. (1825). On the nature of the function expressive of the law of human mortality, and on a new mode of
#' determining the value of life contingencies. In a letter to Francis Baily, Esq. F. R. S. &c. *Philosophical
#' Transactions of the Royal Society of London*(115), 513--583. \doi{10.1098/rstl.1825.0026}
#'
#' Winsor, C. P. (1932). The Gompertz curve as a growth curve. *Proceedings of the National Academy of Sciences*, 18(1),
#' 1--8. \doi{10.1073/pnas.18.1.1}
#' @seealso \code{\link{nl}}, \code{\link{logistic3}}, \code{\link{richards5}}, \code{\link{weibull_growth}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = gompertz(t = time)))
#' )
#' @name gompertz
NULL

#' Weibull growth curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `weibull_growth()` selects a Weibull
#' growth curve that reads the column `t` from the data (Yang, Kozak and Smith, 1978).
#'
#' The value of the curve is
#' \deqn{f(t) = L + (A - L) \bigl(1 - \exp\bigl(-(t / b)^h\bigr)\bigr).}
#' The curve has four parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `L`: value at `t = 0`, with default \code{\link{identity_link}}.
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `b`: the `t` at which the fraction \eqn{1 - e^{-1}} (about 63 per cent) of the change is done, with default
#'   \code{\link{log_link}}.
#' - `h`: shape, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' weibull_growth(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}. Values of `t` must be non-negative (negative values are refused, and
#'   `0` is handled by its right-hand limit).
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Yang, R. C., Kozak, A. and Smith, J. H. G. (1978). The potential of Weibull-type functions as flexible growth curves.
#' *Canadian Journal of Forest Research*, 8(4), 424--431. \doi{10.1139/x78-062}
#' @seealso \code{\link{nl}}, \code{\link{gompertz}}, \code{\link{richards5}}, \code{\link{asymptotic_exponential}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = weibull_growth(t = time)))
#' )
#' @name weibull_growth
NULL

#' Michaelis-Menten curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `michaelis_menten()` selects a
#' Michaelis-Menten curve that reads the column `x` from the data (Michaelis and Menten, 1913; Johnson and Goody, 2011).
#'
#' The value of the curve is
#' \deqn{f(x) = \frac{A x}{K + x}.}
#' The curve has two parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `K`: the `x` of half the plateau, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' michaelis_menten(x)
#' ```
#'
#' @param x Unquoted column name of the data for the variable \eqn{x} of the curve, such as a dose or a concentration. It
#'   has no default and must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Johnson, K. A. and Goody, R. S. (2011). The original Michaelis constant: translation of the 1913 Michaelis--Menten
#' paper. *Biochemistry*, 50(39), 8264--8269. \doi{10.1021/bi201284u}
#'
#' Michaelis, L. and Menten, M. L. (1913). Die Kinetik der Invertinwirkung. *Biochemische Zeitschrift*, 49, 333--369.
#' @seealso \code{\link{nl}}, \code{\link{hill}}, \code{\link{asymptotic_exponential}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = rate,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = michaelis_menten(x = conc)))
#' )
#' @name michaelis_menten
NULL

#' Hill curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `hill()` selects a Hill curve that reads
#' the column `x` from the data (Hill, 1910; Goutelle et al., 2008).
#'
#' The value of the curve is
#' \deqn{f(x) = L + (A - L) \frac{x^h}{K^h + x^h}.}
#' The curve has four parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `L`: value at `x = 0`, with default \code{\link{identity_link}}.
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `K`: the `x` halfway between `L` and `A`, with default \code{\link{log_link}}.
#' - `h`: slope, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' hill(x)
#' ```
#'
#' @param x Unquoted column name of the data for the variable \eqn{x} of the curve, such as a dose or a concentration. It
#'   has no default and must be passed by name inside \code{\link{nl}}. Values of `x` must be non-negative (negative
#'   values are refused, and `0` is handled by its right-hand limit).
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Goutelle, S., Maurin, M., Rougier, F., Barbaut, X., Bourguignon, L., Ducher, M. and Maire, P. (2008). The Hill
#' equation: a review of its capabilities in pharmacological modelling. *Fundamental & Clinical Pharmacology*, 22(6),
#' 633--648. \doi{10.1111/j.1472-8206.2008.00633.x}
#'
#' Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves.
#' *The Journal of Physiology*, 40, iv--vii.
#' @seealso \code{\link{nl}}, \code{\link{michaelis_menten}}, \code{\link{logistic4}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = response,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = hill(x = conc)))
#' )
#' @name hill
NULL

#' Asymptotic exponential curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `asymptotic_exponential()` selects an
#' asymptotic exponential curve that reads the column `t` from the data (Stevens, 1951).
#'
#' The value of the curve is
#' \deqn{f(t) = L + (A - L) \bigl(1 - \exp(-r t)\bigr).}
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `L`: value at `t = 0`, with default \code{\link{identity_link}}.
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `r`: rate, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' asymptotic_exponential(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Stevens, W. L. (1951). Asymptotic regression. *Biometrics*, 7(3), 247--267. \doi{10.2307/3001809}
#' @seealso \code{\link{nl}}, \code{\link{von_bertalanffy}}, \code{\link{biexponential}}, \code{\link{weibull_growth}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = asymptotic_exponential(t = time)))
#' )
#' @name asymptotic_exponential
NULL

#' Von Bertalanffy curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `von_bertalanffy()` selects a von
#' Bertalanffy curve that reads the column `t` from the data (von Bertalanffy, 1938).
#'
#' The value of the curve is
#' \deqn{f(t) = A \bigl(1 - \exp(-r (t - t_0))\bigr).}
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A`: plateau, with default \code{\link{identity_link}}.
#' - `r`: rate, with default \code{\link{log_link}}.
#' - `t0`: the `t` at which the curve is `0`, with default \code{\link{identity_link}}.
#'
#' @section Usage:
#' ```r
#' von_bertalanffy(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' von Bertalanffy, L. (1938). A quantitative theory of organic growth (inquiries on growth laws. II). *Human Biology*,
#' 10(2), 181--213.
#' @seealso \code{\link{nl}}, \code{\link{asymptotic_exponential}}, \code{\link{gompertz}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = length,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = von_bertalanffy(t = age)))
#' )
#' @name von_bertalanffy
NULL

#' Biexponential curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `biexponential()` selects a
#' biexponential curve that reads the column `t` from the data (Perl, 1960).
#'
#' The value of the curve is
#' \deqn{f(t) = A_1 \exp(-r_1 t) + A_2 \exp(-r_2 t).}
#' Exchanging `(A1, r1)` with `(A2, r2)` yields the same curve, and nothing constrains their order.
#' The curve has four parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A1`: first amplitude, with default \code{\link{identity_link}}.
#' - `r1`: first rate, with default \code{\link{log_link}}.
#' - `A2`: second amplitude, with default \code{\link{identity_link}}.
#' - `r2`: second rate, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' biexponential(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Perl, W. (1960). A method for curve-fitting by exponential functions. *The International Journal of Applied Radiation
#' and Isotopes*, 8(4), 211--222. \doi{10.1016/0020-708x(60)90141-1}
#' @seealso \code{\link{nl}}, \code{\link{asymptotic_exponential}}, \code{\link{compartment1}},
#'   \code{\link{gamma_pulse}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = biexponential(t = time)))
#' )
#' @name biexponential
NULL

#' One-compartment curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `compartment1()` selects a
#' one-compartment curve that reads the columns `D` and `t` from the data (Bateman, 1910).
#'
#' The value of the curve after one oral dose \eqn{D} is
#' \deqn{f(D, t) = \frac{D k_a}{V k_a - Cl} \bigl(\exp(-Cl \, t / V) - \exp(-k_a t)\bigr),}
#' with the limit \eqn{(D k_a t / V) \exp(-k_a t)} when \eqn{V k_a = Cl}.
#' Writing \eqn{k_e = Cl / V}, exchanging \eqn{k_a} and \eqn{k_e} while replacing \eqn{V} with \eqn{V k_e / k_a} yields
#' the same curve, and nothing constrains their order.
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `ka`: absorption rate, with default \code{\link{log_link}}.
#' - `Cl`: clearance, with default \code{\link{log_link}}.
#' - `V`: volume of distribution, with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' compartment1(D, t)
#' ```
#'
#' @param D Unquoted column name of the data for the dose \eqn{D}. It has no default and must be passed by name inside
#'   \code{\link{nl}}.
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}.
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Bateman, H. (1910). The solution of a system of differential equations occurring in the theory of radio-active
#' transformations. *Proceedings of the Cambridge Philosophical Society*, 15, 423--427.
#' @seealso \code{\link{nl}}, \code{\link{biexponential}}, \code{\link{gamma_pulse}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = conc,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = compartment1(D = dose, t = time)))
#' )
#' @name compartment1
NULL

#' Gamma pulse curve
#'
#' Written inside \code{\link{nl}} in a formula of \code{\link{laplace_model}}, `gamma_pulse()` selects a gamma pulse
#' curve that reads the column `t` from the data (Thompson et al., 1964; Madsen, 1992).
#'
#' The value of the curve is
#' \deqn{f(t) = A \biggl(\frac{t}{t_m}\biggr)^h \exp\biggl(h \biggl(1 - \frac{t}{t_m}\biggr)\biggr).}
#' The curve has three parameters whose equations and links are set in `subformulas` and `links` of \code{\link{nl}}:
#' - `A`: height of the peak, with default \code{\link{identity_link}}.
#' - `tm`: time of the peak, with default \code{\link{log_link}}.
#' - `h`: shape (larger is narrower), with default \code{\link{log_link}}.
#'
#' @section Usage:
#' ```r
#' gamma_pulse(t)
#' ```
#'
#' @param t Unquoted column name of the data for the variable \eqn{t} of the curve, such as a time. It has no default and
#'   must be passed by name inside \code{\link{nl}}. Values of `t` must be non-negative (negative values are refused, and
#'   `0` is handled by its right-hand limit).
#'
#' @return No return value, because \code{\link{nl}} reads the call inside a formula of \code{\link{laplace_model}}.
#' @references
#' Madsen, M. T. (1992). A simplified formulation of the gamma variate function. *Physics in Medicine and Biology*, 37(7),
#' 1597--1600. \doi{10.1088/0031-9155/37/7/010}
#'
#' Thompson, H. K., Starmer, C. F., Whalen, R. E. and McIntosh, H. D. (1964). Indicator transit time considered as a gamma
#' variate. *Circulation Research*, 14(6), 502--515. \doi{10.1161/01.res.14.6.502}
#' @seealso \code{\link{nl}}, \code{\link{biexponential}}, \code{\link{compartment1}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = signal,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 0 + nl(fn = gamma_pulse(t = time)))
#' )
#' @name gamma_pulse
NULL

#' Continuous segmented term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `seg()` adds a continuous piecewise linear function of one
#' explanatory variable to an equation (Hudson, 1966; Muggeo, 2003).
#' Each break-point has a position parameter `psi[k]` and a change-of-slope parameter `gamma[k]`.
#'
#' `seg()` adds \eqn{\beta_0 x + \sum_{k=1}^{K} \gamma_k (x - \psi_k)_+} to the equation, where \eqn{K} is `npsi`,
#' \eqn{(u)_+ = \max(u, 0)}, \eqn{\psi_1 < \dots < \psi_K} are the break-point positions (`psi[k]`), and \eqn{\gamma_k}
#' is the slope change (`gamma[k]`) at \eqn{\psi_k}.
#' When `linear = FALSE`, the initial slope term \eqn{\beta_0 x} is omitted.
#' In `subformulas`, writing `psi` or `gamma` without brackets sets the equation for every break-point, and writing
#' `psi[k]` or `gamma[k]` replaces it for break-point `k`.
#' Parameters omitted from `subformulas` receive an intercept-only equation (`~ 1`).
#' When any `psi[k]` has a \code{\link{random}} term in its subformula, the model must use `outer_criterion = ml()`
#' (\code{\link{ml}}): the random effects are integrated out numerically, not by Laplace's approximation, and all
#' other parameters maximize the resulting marginal likelihood (Muggeo et al., 2014). For this reason its value cannot
#' be compared with the marginal likelihood of a model without break-points.
#' Under the null hypothesis that a slope change \eqn{\gamma_k = 0}, the position \eqn{\psi_k} is not identified, so
#' standard chi-squared asymptotics do not apply when comparing models with different numbers of break-points (Davies,
#' 1987).
#'
#' @section Usage:
#' ```r
#' seg(x, npsi = 1, psi = NULL, linear = TRUE, subformulas = NULL, label = NULL)
#' ```
#'
#' @param x Unquoted column name of the data for the explanatory variable. It has no default. `x` cannot appear in the
#'   linear part of the same equation when `linear` is `TRUE`.
#' @param npsi Number of break-points \eqn{K \ge 1} (a whole number, default `1`).
#' @param psi Strictly increasing numeric vector of `npsi` finite starting positions for the break-points (used as
#'   starting values for the intercepts of `psi[1]` through `psi[npsi]`), or `NULL`. The default is `NULL`, which searches
#'   from a grid of 5 evenly spaced places across the range of `x` (or `npsi + 1` places when `npsi >= 5`), unless `start`
#'   is given in \code{\link{laplace}}. Supplying both `psi` and a starting value for the same intercept in `start` of
#'   \code{\link{laplace}} is refused.
#' @param linear If `TRUE` (the default), the initial slope term \eqn{\beta_0 x} before the first break-point is
#'   included. If `FALSE`, \eqn{\beta_0 x} is omitted. `TRUE` is refused when `x` already enters the linear part of the
#'   same equation.
#' @param subformulas List of two-sided formulas for `psi[k]` (position) or `gamma[k]` (change of slope), or `psi` or
#'   `gamma` without brackets for all break-points, or `NULL` (the default, which gives each parameter an intercept-only
#'   equation). A formula outside a list is refused, and so are \code{\link{predictor_of}}, \code{\link{value_of}}, and
#'   \code{\link{gas}} inside a subformula.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"seg(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*,
#' 74(1), 33--43. \doi{10.1093/biomet/74.1.33}
#'
#' Hudson, D. J. (1966). Fitting segmented curves whose join points have to be estimated. *Journal of the American
#' Statistical Association*, 61(316), 1097--1129. \doi{10.1080/01621459.1966.10482198}
#'
#' Muggeo, V. M. R. (2003). Estimating regression models with unknown break-points. *Statistics in Medicine*, 22(19),
#' 3055--3071. \doi{10.1002/sim.1545}
#'
#' Muggeo, V. M. R., Atkins, D. C., Gallop, R. J. and Dimidjian, S. (2014). Segmented mixed models with random
#' changepoints: a maximum likelihood approach with application to treatment for depression study. *Statistical Modelling*,
#' 14(4), 293--313. \doi{10.1177/1471082x13504721}
#' @seealso \code{\link{jseg}}, \code{\link{jump}}, \code{\link{break_point_test}},
#'   \code{\link{term_curve}}, \code{\link{random}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 1 + seg(
#'       x = t,
#'       npsi = 1,
#'       linear = TRUE,
#'       subformulas = list(psi[1] ~ 1, gamma[1] ~ 1)
#'     )
#'   )
#' )
#' @name seg
NULL

#' Piecewise constant jump term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `jump()` adds a piecewise constant function whose level jumps
#' at break-points in one explanatory variable (Quandt, 1958; Hinkley, 1970; Bai and Perron, 1998).
#' Each break-point has a position parameter `psi[k]` and a change-of-level parameter `delta[k]`.
#'
#' `jump()` adds \eqn{\sum_{k=1}^{K} \delta_k \mathbf{1}(x > \psi_k)} to the equation, where \eqn{K} is `npsi`,
#' \eqn{\psi_1 < \dots < \psi_K} are the break-point positions (`psi[k]`), \eqn{\mathbf{1}(x > \psi_k)} equals `1` if
#' \eqn{x > \psi_k} and `0` otherwise, and \eqn{\delta_k} is the jump (`delta[k]`) at \eqn{\psi_k}.
#' In `subformulas`, writing `psi` or `delta` without brackets sets the equation for every break-point, and writing
#' `psi[k]` or `delta[k]` replaces it for break-point `k`.
#' Parameters omitted from `subformulas` receive an intercept-only equation (`~ 1`).
#' When any `psi[k]` has a \code{\link{random}} term in its subformula, the model must use `outer_criterion = ml()`
#' (\code{\link{ml}}): the random effects are integrated out numerically, not by Laplace's approximation, and all
#' other parameters maximize the resulting marginal likelihood (Muggeo et al., 2014). For this reason its value cannot
#' be compared with the marginal likelihood of a model without break-points.
#'
#' @section Usage:
#' ```r
#' jump(x, npsi = 1, psi = NULL, subformulas = NULL, label = NULL)
#' ```
#'
#' @param x Unquoted column name of the data for the explanatory variable. It has no default. Compound expressions are
#'   refused.
#' @param npsi Number of break-points \eqn{K \ge 1} (a whole number, default `1`).
#' @param psi Strictly increasing numeric vector of `npsi` finite starting positions for the break-points (used as
#'   starting values for the intercepts of `psi[1]` through `psi[npsi]`), or `NULL`. The default is `NULL`, which searches
#'   from a grid of 5 evenly spaced places across the range of `x` (or `npsi + 1` places when `npsi >= 5`), unless `start`
#'   is given in \code{\link{laplace}}. Supplying both `psi` and a starting value for the same intercept in `start` of
#'   \code{\link{laplace}} is refused.
#' @param subformulas List of two-sided formulas for `psi[k]` (position) or `delta[k]` (change of level), or `psi` or
#'   `delta` without brackets for all break-points, or `NULL` (the default, which gives each parameter an intercept-only
#'   equation). A formula outside a list is refused, and so are \code{\link{predictor_of}}, \code{\link{value_of}}, and
#'   \code{\link{gas}} inside a subformula.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"jump(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Bai, J. and Perron, P. (1998). Estimating and testing linear models with multiple structural changes. *Econometrica*,
#' 66(1), 47--78. \doi{10.2307/2998540}
#'
#' Hinkley, D. V. (1970). Inference about the change-point in a sequence of random variables. *Biometrika*, 57(1), 1--17.
#' \doi{10.1093/biomet/57.1.1}
#'
#' Muggeo, V. M. R., Atkins, D. C., Gallop, R. J. and Dimidjian, S. (2014). Segmented mixed models with random
#' changepoints: a maximum likelihood approach with application to treatment for depression study. *Statistical Modelling*,
#' 14(4), 293--313. \doi{10.1177/1471082x13504721}
#'
#' Quandt, R. E. (1958). The estimation of the parameters of a linear regression system obeying two separate regimes.
#' *Journal of the American Statistical Association*, 53(284), 873--880. \doi{10.1080/01621459.1958.10501484}
#' @seealso \code{\link{jseg}}, \code{\link{seg}}, \code{\link{break_point_test}},
#'   \code{\link{term_curve}}, \code{\link{random}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + jump(x = t, npsi = 1))
#' )
#' @name jump
NULL

#' Piecewise linear term with jumps
#'
#' Written inside a formula of \code{\link{laplace_model}}, `jseg()` adds a piecewise linear function that can change
#' both level and slope at break-points in one explanatory variable (Quandt, 1958; Bai and Perron, 1998).
#' Each break-point has a position parameter `psi[k]`, a change-of-slope parameter `gamma[k]`, and a change-of-level
#' parameter `delta[k]`.
#'
#' `jseg()` adds
#' \eqn{\beta_0 x + \sum_{k=1}^{K} \bigl(\gamma_k (x - \psi_k)_+ + \delta_k \mathbf{1}(x > \psi_k)\bigr)} to the
#' equation, where \eqn{K} is `npsi`, \eqn{(u)_+ = \max(u, 0)}, \eqn{\mathbf{1}(x > \psi_k)} equals `1` if
#' \eqn{x > \psi_k} and `0` otherwise, \eqn{\psi_1 < \dots < \psi_K} are the break-point positions (`psi[k]`),
#' \eqn{\gamma_k} is the slope change (`gamma[k]`), and \eqn{\delta_k} is the jump (`delta[k]`).
#' When `linear = FALSE`, the initial slope term \eqn{\beta_0 x} is omitted.
#' In `subformulas`, writing `psi`, `gamma`, or `delta` without brackets sets the equation for every break-point, and
#' writing an indexed name such as `psi[1]` replaces it for that break-point.
#' Parameters omitted from `subformulas` receive an intercept-only equation (`~ 1`).
#' When any `psi[k]` has a \code{\link{random}} term in its subformula, the model must use `outer_criterion = ml()`
#' (\code{\link{ml}}): the random effects are integrated out numerically, not by Laplace's approximation, and all
#' other parameters maximize the resulting marginal likelihood (Muggeo et al., 2014). For this reason its value cannot
#' be compared with the marginal likelihood of a model without break-points.
#' Under the null hypothesis that \eqn{\gamma_k = 0} and \eqn{\delta_k = 0}, the position \eqn{\psi_k} is not identified,
#' so standard chi-squared asymptotics do not apply when comparing models with different numbers of break-points (Davies,
#' 1987).
#'
#' @section Usage:
#' ```r
#' jseg(x, npsi = 1, psi = NULL, linear = TRUE, subformulas = NULL, label = NULL)
#' ```
#'
#' @param x Unquoted column name of the data for the explanatory variable. It has no default. `x` cannot appear in the
#'   linear part of the same equation when `linear` is `TRUE`.
#' @param npsi Number of break-points \eqn{K \ge 1} (a whole number, default `1`).
#' @param psi Strictly increasing numeric vector of `npsi` finite starting positions for the break-points (used as
#'   starting values for the intercepts of `psi[1]` through `psi[npsi]`), or `NULL`. The default is `NULL`, which searches
#'   from a grid of 5 evenly spaced places across the range of `x` (or `npsi + 1` places when `npsi >= 5`), unless `start`
#'   is given in \code{\link{laplace}}. Supplying both `psi` and a starting value for the same intercept in `start` of
#'   \code{\link{laplace}} is refused.
#' @param linear If `TRUE` (the default), the initial slope term \eqn{\beta_0 x} before the first break-point is
#'   included. If `FALSE`, \eqn{\beta_0 x} is omitted. `TRUE` is refused when `x` already enters the linear part of the
#'   same equation.
#' @param subformulas List of two-sided formulas for `psi[k]` (position), `gamma[k]` (change of slope), or `delta[k]`
#'   (change of level), or `psi`, `gamma`, or `delta` without brackets for all break-points, or `NULL` (the default,
#'   which gives each parameter an intercept-only equation). A formula outside a list is refused, and so are
#'   \code{\link{predictor_of}}, \code{\link{value_of}}, and \code{\link{gas}} inside a subformula.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"jseg(<x>)"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Bai, J. and Perron, P. (1998). Estimating and testing linear models with multiple structural changes. *Econometrica*,
#' 66(1), 47--78. \doi{10.2307/2998540}
#'
#' Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*,
#' 74(1), 33--43. \doi{10.1093/biomet/74.1.33}
#'
#' Muggeo, V. M. R., Atkins, D. C., Gallop, R. J. and Dimidjian, S. (2014). Segmented mixed models with random
#' changepoints: a maximum likelihood approach with application to treatment for depression study. *Statistical Modelling*,
#' 14(4), 293--313. \doi{10.1177/1471082x13504721}
#'
#' Quandt, R. E. (1958). The estimation of the parameters of a linear regression system obeying two separate regimes.
#' *Journal of the American Statistical Association*, 53(284), 873--880. \doi{10.1080/01621459.1958.10501484}
#' @seealso \code{\link{seg}}, \code{\link{jump}}, \code{\link{break_point_test}},
#'   \code{\link{term_curve}}, \code{\link{random}},
#'   \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + jseg(x = t, npsi = 1, linear = TRUE))
#' )
#' @name jseg
NULL

#' Score-driven time-series recursion
#'
#' Written inside a formula of \code{\link{laplace_model}}, `gas()` adds a generalized autoregressive score (GAS)
#' recursion to the equation of a distrib parameter (Creal, Koopman and Lucas, 2013).
#' It updates a dynamic level over time from past levels and past scaled scores of the same parameter and, when
#' requested, of other parameters of the distrib (Creal, Koopman and Lucas, 2011).
#'
#' At time \eqn{t} within each series, the dynamic level \eqn{h_t} is added directly to the linear predictor
#' (\eqn{\eta_t = \eta_t^{\mathrm{lin}} + h_t}).
#' An update based on the score reduces, at each step, the Kullback-Leibler divergence between the true conditional
#' density and that of the model (Blasques, Koopman and Lucas, 2015).
#' Terms with time index \eqn{t + 1 - j < 1} are `0`.
#' Under \code{\link{stationary_init}}, \eqn{h_1 = 0}; under \code{\link{estimated_init}} or \code{\link{given_init}},
#' \eqn{h_1} takes that starting value and, if the parameter's equation has an intercept, that intercept becomes part
#' of \eqn{\omega_t} and is no longer added to the linear predictor.
#' When a coefficient has a subformula, lag \eqn{j} uses the coefficient evaluated at time \eqn{t + 1 - j}.
#' A model with `gas()` can have at most four equations, counting those of the parameters of the distrib and those of the
#' coefficients `kappa[...]` and `xi[...]` with a subformula. When one own `xi[j]` of a term with `q > 1` has a
#' subformula, every own `xi[j]` of that term counts.
#' If the own `xi[j]` of a term with `q > 1` change from row to row, the level can grow without bound.
#' With `q > 1` the likelihood can also have several maxima: compare the log-likelihood of fits from different `start`
#' values.
#' The dynamic level \eqn{h_{t+1}} at step \eqn{t + 1} follows
#' \deqn{
#'   h_{t+1} = \omega_t + \sum_{j=1}^{q} \xi_j h_{t+1-j} + \sum_{j=1}^{p} \kappa_j s_{t+1-j}
#'   + \sum_{m \in Q} \sum_{j=1}^{q_m} \xi_{m, j} h^{(m)}_{t+1-j}
#'   + \sum_{m \in P} \sum_{j=1}^{p_m} \kappa_{m, j} s^{(m)}_{t+1-j},
#' }
#' where \eqn{\omega_t} is the step term given by the `omega` equation in `subformulas` (or `0` when `omega` has no
#' equation), \eqn{\xi_j} (`xi[j]`) and \eqn{\kappa_j} (`kappa[j]`) are the autoregressive and score coefficients at lag
#' \eqn{j}, and \eqn{s_t} is the scaled score in the linear predictor \eqn{\eta_G} of this parameter.
#' For a single score, \eqn{s_t = \mathcal{K}_t^{-d} (\partial \ell_t / \partial \eta_G)}, where \eqn{d} is `scaling`
#' and \eqn{\mathcal{K}_t = \sum_{j, k} \mathcal{I}_{jk}(\theta_t) (\partial \theta_{t, j} / \partial \eta_G)
#' (\partial \theta_{t, k} / \partial \eta_G)} is the expected Fisher information of \eqn{\eta_G}.
#' When multiple scores are present (from more than one `gas()` term or `p_cross`) and \eqn{d \ne 0}, the vector of
#' predictor scores \eqn{g_t} is scaled jointly as \eqn{\mathcal{I}_t^{-d} g_t}, where
#' \eqn{(\mathcal{I}_t)_{ab} = \sum_{j, k} \mathcal{I}_{jk}(\theta_t) (\partial \theta_{t, j} / \partial \eta_{U_a})
#' (\partial \theta_{t, k} / \partial \eta_{U_b})} and \eqn{\mathcal{I}_t^{-d} = V \Lambda^{-d} V^\top} from its
#' eigendecomposition (with eigenvector matrix \eqn{V} and diagonal eigenvalue matrix \eqn{\Lambda}; Creal, Koopman and
#' Lucas, 2011).
#' In the cross-lag sums, \eqn{Q} and \eqn{P} are the parameters named in `q_cross` and `p_cross` with lag orders
#' \eqn{q_m} and \eqn{p_m}, \eqn{\xi_{m, j}} (`xi[m, j]`) and \eqn{\kappa_{m, j}} (`kappa[m, j]`) are their cross
#' coefficients, and \eqn{h^{(m)}_t} and \eqn{s^{(m)}_t} are the level and scaled score of parameter \eqn{m}.
#' Every argument of `gas()` must be named.
#' An equation can contain only one `gas()` term, and `gas()` cannot be used inside a subformula, with `weights`, or
#' with \code{\link{mixture_distrib}} or \code{\link{hidden_markov_distrib}}.
#' When more than one distrib parameter has a `gas()` term, all of them must share the same `by`, `time`, `scaling`,
#' and `init`, and none can set `links`.
#'
#' @section Usage:
#' ```r
#' gas(
#'   p = 1, q = 1, by = NULL, time = NULL, scaling = 0, p_cross = NULL,
#'   q_cross = NULL, init = stationary_init(), subformulas = NULL, links = NULL, label = NULL
#' )
#' ```
#'
#' @param p Number of own score lags (a whole number from `1` to `4`, default `1`).
#' @param q Number of own autoregressive lags on the level (a whole number from `1` to `4`, default `1`).
#' @param by Unquoted column name identifying independent series in a panel, or `NULL` (the default, which treats all
#'   rows as a single series). All `gas()` terms in a model must share the same `by`.
#' @param time Unquoted column name for the time ordering of rows within each series, or `NULL` (the default, which uses
#'   the row order of the data). All `gas()` terms in a model must share the same `time`.
#' @param scaling Finite exponent \eqn{d} of the inverse expected Fisher information that scales the score (default `0`,
#'   which leaves the score unscaled). All `gas()` terms in a model must share the same `scaling`.
#' @param p_cross Named numeric vector (or named list of single finite numbers) of whole numbers from `1` to `4`, keyed
#'   by other distrib parameter names, for cross-lag orders on their scores, or `NULL` (the default, which adds no score
#'   cross-lags). The parameter of the equation itself and held parameters are refused.
#' @param q_cross Named numeric vector (or named list of single finite numbers) of whole numbers from `1` to `4`, keyed
#'   by other distrib parameter names that also have `gas()`, for cross-lag orders on their levels, or `NULL` (the
#'   default, which adds no level cross-lags). The parameter of the equation itself, held parameters, and parameters
#'   without `gas()` are refused.
#' @param init Initial state for the recursion, built by \code{\link{stationary_init}}, \code{\link{estimated_init}}, or
#'   \code{\link{given_init}} (default `stationary_init()`). \code{\link{uniform_init}} is refused. All `gas()` terms in
#'   a model must share the same `init`.
#' @param subformulas List of two-sided formulas for `kappa[...]`, `xi[...]`, or `omega`, or `NULL` (the default, which
#'   gives each `kappa[...]` and `xi[...]` an intercept-only equation and sets `omega` to `0`). Writing `kappa` or `xi`
#'   without brackets applies to all own lags, cross-lag coefficients are named such as `kappa[sigma, 1] ~ 1 + x`, and
#'   `omega` takes only explanatory variables, at least one, and no intercept (such as `omega ~ 0 + x`). A formula outside
#'   a list, an `omega` equation with an intercept or with other terms, and \code{\link{gas}} inside a subformula are
#'   refused.
#' @param links Named list of link objects (such as \code{\link{identity_link}} or \code{\link{log_link}}) for
#'   `kappa[1]` and `xi[1]`, or `NULL`. The default is `NULL`, which uses \code{\link{identity_link}} for `kappa[...]`
#'   and a stationarity-enforcing scale for the own lags `xi[j]` (the `atanh` link when `q = 1`, the `atanh` of the partial
#'   autocorrelations when `q > 1`); `xi[...]` is unconstrained for the cross-lags and when the levels form a cycle.
#'   \code{\link{summary.laplace_fit}} prints a constant `xi[j]` on its natural scale, unless `q > 1` and
#'   another own `xi[j]` has explanatory variables or terms. `links` is refused when
#'   `p` or `q` is not `1`, when `p_cross`, `q_cross`, or `omega` is given, or when more than one parameter of the model
#'   has a `gas()` term.
#' @param label Non-empty string naming the term, or `NULL` (the default, which labels it `"gas()"`). A label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @references
#' Blasques, F., Koopman, S. J. and Lucas, A. (2015). Information-theoretic optimality of observation-driven time series
#' models for continuous responses. *Biometrika*, 102(2), 325--343. \doi{10.1093/biomet/asu076}
#'
#' Creal, D., Koopman, S. J. and Lucas, A. (2011). A dynamic multivariate heavy-tailed model for time-varying volatilities
#' and correlations. *Journal of Business & Economic Statistics*, 29(4), 552--563. \doi{10.1198/jbes.2011.10070}
#'
#' Creal, D., Koopman, S. J. and Lucas, A. (2013). Generalized autoregressive score models with applications. *Journal of
#' Applied Econometrics*, 28(5), 777--795. \doi{10.1002/jae.1279}
#' @seealso \code{\link{stationary_init}}, \code{\link{estimated_init}}, \code{\link{given_init}},
#'   \code{\link{identity_link}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = r,
#'   distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5)),
#'   formula = list(
#'     mu ~ 1,
#'     sigma ~ 1 + gas(p = 1, q = 1, time = day)
#'   )
#' )
#' @name gas
NULL

#' Offset term
#'
#' Written inside a formula of \code{\link{laplace_model}}, `offset()` adds a column of the data directly to the
#' linear predictor of an equation with its coefficient fixed at `1`.
#'
#' @section Usage:
#' ```r
#' offset(x)
#' ```
#'
#' @param x Unquoted column name of the data for the offset values. It has no default. Compound expressions are refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @seealso \code{\link{laplace_model}}, \code{\link{predictor_of}}, \code{\link{s}}, \code{\link{nl}}
#' @examples
#' laplace_model(
#'   response = counts,
#'   distrib = poisson_distrib(),
#'   formula = list(mu ~ 1 + x + offset(x = log_exposure))
#' )
#' @name offset
NULL

#' Linear predictor of another parameter
#'
#' Written inside a formula of \code{\link{laplace_model}}, as the variable of \code{\link{s}}, or inside `fn` of
#' \code{\link{nl}}, `predictor_of()` reads the linear predictor of another parameter of the distrib on the scale of
#' its link.
#'
#' When written directly in an equation, the linear predictor is added with its coefficient fixed at `1` (no slope is
#' estimated).
#' A parameter that exists several times (for each response, component, or state) is named with its index, such as
#' `predictor_of(mu[2])`.
#' When the brackets are omitted, the reference points to the copy that has the same index as the parameter of the
#' current equation (so in the equation of `sigma[2]`, `mu` means `mu[2]`).
#' References that form a cycle across equations, held parameters, and reading `mu` in the equation of `mu` for
#' \code{\link{ordinal_distrib}} are refused in \code{\link{laplace_model}}, and `predictor_of()` is refused inside
#' `subformulas` of \code{\link{seg}}, \code{\link{jump}}, and \code{\link{jseg}}.
#'
#' @section Usage:
#' ```r
#' predictor_of(parameter, label = NULL)
#' ```
#'
#' @param parameter Unquoted name (optionally indexed, such as `mu[2]`) of another parameter of the distrib. It has no
#'   default. Names that are not parameters of the distrib, held parameters, and references that form a cycle are refused.
#' @param label Non-empty string naming the term when used directly in an equation, or `NULL` (the default, which labels
#'   it `"predictor_of(<parameter>)"`). `label` is refused inside \code{\link{s}} and \code{\link{nl}}, and a label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @seealso \code{\link{value_of}}, \code{\link{s}}, \code{\link{nl}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 1 + x,
#'     sigma ~ 1 + predictor_of(parameter = mu)
#'   )
#' )
#' @name predictor_of
NULL

#' Natural-scale value of another parameter
#'
#' Written inside a formula of \code{\link{laplace_model}}, as the variable of \code{\link{s}}, or inside `fn` of
#' \code{\link{nl}}, `value_of()` reads another parameter of the distrib after applying its inverse link.
#'
#' When written directly in an equation, the value is added with its coefficient fixed at `1` (no slope is estimated).
#' Parameters without a link of their own (such as mixture weights, transitions, category shares, multiple point masses,
#' or free matrix coordinates) are refused; use \code{\link{predictor_of}} for them.
#' A parameter that exists several times (for each response, component, or state) is named with its index, such as
#' `value_of(mu[2])`.
#' When the brackets are omitted, the reference points to the copy that has the same index as the parameter of the
#' current equation (so in the equation of `sigma[2]`, `mu` means `mu[2]`).
#' References that form a cycle across equations, held parameters, and reading `mu` in the equation of `mu` for
#' \code{\link{ordinal_distrib}} are refused in \code{\link{laplace_model}}, and `value_of()` is refused inside
#' `subformulas` of \code{\link{seg}}, \code{\link{jump}}, and \code{\link{jseg}}.
#'
#' @section Usage:
#' ```r
#' value_of(parameter, label = NULL)
#' ```
#'
#' @param parameter Unquoted name (optionally indexed, such as `mu[2]`) of another parameter of the distrib. It has no
#'   default. Names that are not parameters of the distrib, held parameters, parameters without a link of their own, and
#'   references that form a cycle are refused.
#' @param label Non-empty string naming the term when used directly in an equation, or `NULL` (the default, which labels
#'   it `"value_of(<parameter>)"`). `label` is refused inside \code{\link{s}} and \code{\link{nl}}, and a label that
#'   matches another term, column, block, or parameter of the model is refused.
#'
#' @return No return value, because \code{\link{laplace_model}} reads the call inside a formula.
#' @seealso \code{\link{predictor_of}}, \code{\link{s}}, \code{\link{nl}}, \code{\link{laplace_model}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(
#'     mu ~ 1 + x,
#'     sigma ~ 1 + value_of(parameter = mu)
#'   )
#' )
#' @name value_of
NULL
