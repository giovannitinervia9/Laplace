# The optimizers of laplace_control(). Their defaults are those of the library.

#' Search with Newton's method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}. It is the default,
#' except in models with sparse penalties and with break-points that have random effects.
#'
#' Let \eqn{g} be the gradient of the minimized function and \eqn{H} the matrix of its second derivatives. Each step moves
#' the estimates by \eqn{-H^{-1} g}. A step that does not decrease the function enough is halved. Where \eqn{H} is not
#' positive definite, its eigenvalues are replaced by positive ones.
#'
#' Near the minimum this method needs few iterations. Each iteration computes the second derivatives.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param max_step A positive number for the largest change of one parameter in a step, or `Inf`.
#' @param eigen_floor A number between `0` and `1`. Where \eqn{H} is not positive definite, its eigenvalues are at least
#'   this share of the largest one.
#' @param max_modified_step A positive number for the largest change of one parameter in the first step where \eqn{H} is
#'   not positive definite.
#' @param modified_step_growth A number of at least `1`. After a step of the largest length is accepted where \eqn{H} is
#'   not positive definite, the largest length is multiplied by this number.
#' @param sufficient_decrease A number between `0` and `1`. A step is accepted when the function decreases by at least
#'   this share of the decrease that its slope promises.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*. 2nd edition. Springer. \doi{10.1007/978-0-387-40065-5}
#' @seealso \code{\link{laplace_control}}, \code{\link{trust_region_optimizer}}, \code{\link{bfgs_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = newton_optimizer(max_iterations = 500))
#' @export
newton_optimizer <- function(tolerance = NULL, max_iterations = NULL, max_step = Inf, eigen_floor = 1e-8,
                             max_modified_step = 1, modified_step_growth = 4, sufficient_decrease = 1e-4) {
  exact_arguments("newton_optimizer")
  optimizer_object(
    "newton_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      max_step = max_step,
      eigen_floor = eigen_floor,
      max_modified_step = max_modified_step,
      modified_step_growth = modified_step_growth,
      sufficient_decrease = sufficient_decrease
    ),
    c(
      max_step = "positive_or_infinite",
      eigen_floor = "share",
      max_modified_step = "positive",
      modified_step_growth = "from_one",
      sufficient_decrease = "share"
    )
  )
}

#' Search with the trust-region method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' Let \eqn{g} be the gradient of the minimized function and \eqn{H} the matrix of its second derivatives. Each step
#' minimizes the quadratic approximation made from \eqn{g} and \eqn{H} inside a ball around the current point. The radius
#' of the ball grows when the approximation is good and shrinks when it is not.
#'
#' This method suits functions that are not convex far from the minimum. Each iteration computes the second derivatives.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param initial_radius A positive number for the radius of the first ball.
#' @param max_radius A positive number for the largest radius, or `Inf`.
#' @param acceptance A number from `0` to `1`. A step is accepted when the actual decrease is more than this share of the
#'   decrease of the approximation.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*. 2nd edition. Springer. \doi{10.1007/978-0-387-40065-5}
#' @seealso \code{\link{laplace_control}}, \code{\link{newton_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = trust_region_optimizer(max_iterations = 500))
#' @export
trust_region_optimizer <- function(tolerance = NULL, max_iterations = NULL, initial_radius = 1, max_radius = Inf,
                                   acceptance = 1e-4) {
  exact_arguments("trust_region_optimizer")
  optimizer_object(
    "trust_region_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      initial_radius = initial_radius,
      max_radius = max_radius,
      acceptance = acceptance
    ),
    c(initial_radius = "positive", max_radius = "positive_or_infinite", acceptance = "share_or_zero")
  )
}

#' Search with the BFGS method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}. It is the default of
#' `outer_optimizer` in a model whose break-points have random effects.
#'
#' The method of Broyden, Fletcher, Goldfarb and Shanno builds an approximation of the inverse of the matrix of second
#' derivatives from the gradients of the previous iterations. It computes no second derivatives, so an iteration costs
#' less than one of \code{\link{newton_optimizer}}, and more iterations are needed.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param sufficient_decrease A number between `0` and `1`. A step is accepted when the function decreases by at least
#'   this share of the decrease that its slope promises.
#' @param curvature A number between `0` and `1`, above `sufficient_decrease`. A step is accepted when the slope along it
#'   has fallen to this share of the slope at its start. Smaller values make each step more exact and more expensive.
#' @param max_skipped_updates An integer of at least `1`. After this number of consecutive iterations that could not
#'   update the approximation, the approximation starts again.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*. 2nd edition. Springer. \doi{10.1007/978-0-387-40065-5}
#' @seealso \code{\link{laplace_control}}, \code{\link{lbfgs_optimizer}}, \code{\link{newton_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = bfgs_optimizer(max_iterations = 500))
#' @export
bfgs_optimizer <- function(tolerance = NULL, max_iterations = NULL, sufficient_decrease = 1e-4, curvature = 0.9,
                           max_skipped_updates = 5) {
  exact_arguments("bfgs_optimizer")
  optimizer_object(
    "bfgs_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      sufficient_decrease = sufficient_decrease,
      curvature = curvature,
      max_skipped_updates = max_skipped_updates
    ),
    c(sufficient_decrease = "share", curvature = "share", max_skipped_updates = "whole")
  )
}

#' Search with the limited-memory BFGS method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' The method is that of \code{\link{bfgs_optimizer}}, except that it keeps only the changes of the estimates and of the
#' gradient in the last `memory` iterations. It suits a model with very many coefficients, where a full matrix would take
#' too much memory.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param memory An integer of at least `1` for the number of iterations that are kept.
#' @param sufficient_decrease A number between `0` and `1`. A step is accepted when the function decreases by at least
#'   this share of the decrease that its slope promises.
#' @param curvature A number between `0` and `1`, above `sufficient_decrease`. A step is accepted when the slope along it
#'   has fallen to this share of the slope at its start. Smaller values make each step more exact and more expensive.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Liu, D. C. and Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical
#' Programming*, 45, 503--528. \doi{10.1007/BF01589116}
#' @seealso \code{\link{laplace_control}}, \code{\link{bfgs_optimizer}}, \code{\link{conjugate_gradient_optimizer}}
#' @examples
#' laplace_control(inner_optimizer = lbfgs_optimizer(max_iterations = 500))
#' @export
lbfgs_optimizer <- function(tolerance = NULL, max_iterations = NULL, memory = 10, sufficient_decrease = 1e-4, curvature =
                            0.9) {
  exact_arguments("lbfgs_optimizer")
  optimizer_object(
    "lbfgs_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      memory = memory,
      sufficient_decrease = sufficient_decrease,
      curvature = curvature
    ),
    c(memory = "whole", sufficient_decrease = "share", curvature = "share")
  )
}

#' Search with the conjugate gradient method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' Each step moves along a combination of the gradient and of the previous direction, with the weights of Hager and Zhang
#' (2005). The method keeps no matrix.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param restart_interval An integer of at least `1`, or `NULL`. After this number of iterations the previous direction
#'   is forgotten. If `NULL`, it is the number of parameters that are searched.
#' @param powell_restart A positive number, or `Inf`. The previous direction is also forgotten when two consecutive
#'   gradients \eqn{g_{k-1}} and \eqn{g_k} have \eqn{|g_k^\top g_{k-1}| \ge c\, g_k^\top g_k}, where \eqn{c} is this
#'   number.
#' @param sufficient_decrease A number between `0` and `1`. A step is accepted when the function decreases by at least
#'   this share of the decrease that its slope promises.
#' @param curvature A number between `0` and `1`, above `sufficient_decrease`. A step is accepted when the slope along it
#'   has fallen to this share of the slope at its start. Smaller values make each step more exact and more expensive.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Hager, W. W. and Zhang, H. (2005). A new conjugate gradient method with guaranteed descent and an efficient line
#' search. *SIAM Journal on Optimization*, 16(1), 170--192. \doi{10.1137/030601880}
#' @seealso \code{\link{laplace_control}}, \code{\link{lbfgs_optimizer}}, \code{\link{barzilai_borwein_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = conjugate_gradient_optimizer(max_iterations = 500))
#' @export
conjugate_gradient_optimizer <- function(tolerance = NULL, max_iterations = NULL, restart_interval = NULL, powell_restart
                                         = 0.2, sufficient_decrease = 1e-4, curvature = 0.1) {
  exact_arguments("conjugate_gradient_optimizer")
  optimizer_object(
    "conjugate_gradient_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      restart_interval = restart_interval,
      powell_restart = powell_restart,
      sufficient_decrease = sufficient_decrease,
      curvature = curvature
    ),
    c(
      restart_interval = "whole",
      powell_restart = "positive_or_infinite",
      sufficient_decrease = "share",
      curvature = "share"
    )
  )
}

#' Search with the Barzilai-Borwein method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' Each step moves along the gradient. Its length is computed from the last change \eqn{s} of the estimates and the last
#' change \eqn{d} of the gradient, and is \eqn{s^\top s / s^\top d} and \eqn{s^\top d / d^\top d} in turn. The method
#' keeps no matrix.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param min_step A positive number for the smallest multiple of the gradient in a step.
#' @param max_step A positive number for the largest multiple of the gradient in a step.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Barzilai, J. and Borwein, J. M. (1988). Two-point step size gradient methods. *IMA Journal of Numerical Analysis*,
#' 8(1), 141--148. \doi{10.1093/imanum/8.1.141}
#' @seealso \code{\link{laplace_control}}, \code{\link{conjugate_gradient_optimizer}},
#' \code{\link{gradient_descent_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = barzilai_borwein_optimizer(max_iterations = 500))
#' @export
barzilai_borwein_optimizer <- function(tolerance = NULL, max_iterations = NULL, min_step = 1e-10, max_step = 1e10) {
  exact_arguments("barzilai_borwein_optimizer")
  optimizer_object(
    "barzilai_borwein_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      min_step = min_step,
      max_step = max_step
    ),
    c(min_step = "positive", max_step = "positive")
  )
}

#' Search with gradient descent
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' Each step moves against the gradient, and is halved until the function decreases enough. The method often needs very
#' many iterations. It is useful for comparison with the others.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param sufficient_decrease A number between `0` and `1`. A step is accepted when the function decreases by at least
#'   this share of the decrease that its slope promises.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*. 2nd edition. Springer. \doi{10.1007/978-0-387-40065-5}
#' @seealso \code{\link{laplace_control}}, \code{\link{barzilai_borwein_optimizer}}, \code{\link{adam_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = gradient_descent_optimizer(max_iterations = 500))
#' @export
gradient_descent_optimizer <- function(tolerance = NULL, max_iterations = NULL, sufficient_decrease = 1e-4) {
  exact_arguments("gradient_descent_optimizer")
  optimizer_object(
    "gradient_descent_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      sufficient_decrease = sufficient_decrease
    ),
    c(sufficient_decrease = "share")
  )
}

#' Search with the Adam method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' Each step divides a running mean of the gradient by the square root of a running mean of its squares, one parameter at
#' a time. The gradient is that of all the rows, so the method uses no random numbers. It often needs very many
#' iterations.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param learning_rate A positive number that multiplies every step.
#' @param beta1 A number from `0` to `1`, `1` excluded, for the weight of the past in the mean of the gradient.
#' @param beta2 A number from `0` to `1`, `1` excluded, for the weight of the past in the mean of the squares.
#' @param epsilon A positive number added to the square root, so that no step is divided by `0`.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on Learning
#' Representations*.
#' @seealso \code{\link{laplace_control}}, \code{\link{gradient_descent_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = adam_optimizer(max_iterations = 500))
#' @export
adam_optimizer <- function(tolerance = NULL, max_iterations = NULL, learning_rate = 1e-3, beta1 = 0.9, beta2 = 0.999,
                           epsilon = 1e-8) {
  exact_arguments("adam_optimizer")
  optimizer_object(
    "adam_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      learning_rate = learning_rate,
      beta1 = beta1,
      beta2 = beta2,
      epsilon = epsilon
    ),
    c(learning_rate = "positive", beta1 = "share_or_zero", beta2 = "share_or_zero", epsilon = "positive")
  )
}

#' Search with the bundle method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' The method keeps the values and the gradients at several points. They give a lower approximation of the function, made
#' of planes, and each step minimizes the sum of this approximation and of the squared distance from the best point.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param initial_step A positive number for the length of the first step.
#' @param max_bundle_size An integer of at least `1` for the largest number of points that are kept, or `NULL`. If `NULL`,
#'   it is the number of parameters that are searched plus `2`.
#' @param serious_fraction A number between `0` and `1`. The best point moves when the function decreases by at least this
#'   share of the decrease of the approximation.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Kiwiel, K. C. (1990). Proximity control in bundle methods for convex nondifferentiable minimization. *Mathematical
#' Programming*, 46, 105--122. \doi{10.1007/BF01585731}
#' @seealso \code{\link{laplace_control}}, \code{\link{bfgs_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = bundle_optimizer(max_iterations = 500))
#' @export
bundle_optimizer <- function(tolerance = NULL, max_iterations = NULL, initial_step = 1, max_bundle_size = NULL,
                             serious_fraction = 0.1) {
  exact_arguments("bundle_optimizer")
  optimizer_object(
    "bundle_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      initial_step = initial_step,
      max_bundle_size = max_bundle_size,
      serious_fraction = serious_fraction
    ),
    c(initial_step = "positive", max_bundle_size = "whole", serious_fraction = "share")
  )
}

#' Search with the Nelder-Mead method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' The method uses only values of the function. It moves a simplex, which has one point more than the parameters that are
#' searched, and replaces its worst point at each iteration. It suits a search over few parameters.
#'
#' @param tolerance A positive number, or `NULL` for `0.001`. The search stops when the region that it still explores is
#'   smaller than this length, on the scale on which the parameters are searched.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param initial_step A positive number that multiplies the sides of the first simplex.
#' @param adaptive_coefficients If `TRUE`, the movements of the simplex depend on the number of parameters (Gao and Han,
#'   2012). If `FALSE`, they are those of Nelder and Mead (1965).
#' @param max_restarts An integer of at least `0` for the number of times that a simplex that has become flat is built
#'   again.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Nelder, J. A. and Mead, R. (1965). A simplex method for function minimization. *The Computer Journal*, 7(4), 308--313.
#' \doi{10.1093/comjnl/7.4.308}
#'
#' Gao, F. and Han, L. (2012). Implementing the Nelder-Mead simplex algorithm with adaptive parameters. *Computational
#' Optimization and Applications*, 51, 259--277. \doi{10.1007/s10589-010-9329-3}
#' @seealso \code{\link{laplace_control}}, \code{\link{compass_optimizer}}, \code{\link{brent_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = nelder_mead_optimizer(max_iterations = 500))
#' @export
nelder_mead_optimizer <- function(tolerance = NULL, max_iterations = NULL, initial_step = 0.1, adaptive_coefficients =
                                  TRUE, max_restarts = 3) {
  exact_arguments("nelder_mead_optimizer")
  optimizer_object(
    "nelder_mead_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      initial_step = initial_step,
      adaptive_coefficients = adaptive_coefficients,
      max_restarts = max_restarts
    ),
    c(initial_step = "positive", adaptive_coefficients = "flag", max_restarts = "whole0")
  )
}

#' Search with compass search
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' The method uses only values of the function. At each iteration it tries a step forwards and a step backwards for each
#' parameter. The step becomes longer after a success and shorter after a failure. It suits a search over few parameters.
#'
#' @param tolerance A positive number, or `NULL` for `0.001`. The search stops when the region that it still explores is
#'   smaller than this length, on the scale on which the parameters are searched.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param initial_step A positive number that multiplies the first step.
#' @param expansion A number of at least `1` that multiplies the step after a success.
#' @param contraction A number between `0` and `1` that multiplies the step after a failure.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Kolda, T. G., Lewis, R. M. and Torczon, V. (2003). Optimization by direct search: New perspectives on some classical
#' and modern methods. *SIAM Review*, 45(3), 385--482. \doi{10.1137/S003614450242889}
#' @seealso \code{\link{laplace_control}}, \code{\link{nelder_mead_optimizer}}, \code{\link{brent_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = compass_optimizer(max_iterations = 500))
#' @export
compass_optimizer <- function(tolerance = NULL, max_iterations = NULL, initial_step = 0.1, expansion = 2, contraction =
                              0.5) {
  exact_arguments("compass_optimizer")
  optimizer_object(
    "compass_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      initial_step = initial_step,
      expansion = expansion,
      contraction = contraction
    ),
    c(initial_step = "positive", expansion = "from_one", contraction = "share")
  )
}

#' Search with Brent's method
#'
#' Builds an optimizer for `inner_optimizer` or `outer_optimizer` of \code{\link{laplace_control}}.
#'
#' The method searches over one parameter and uses only values of the function. It first finds an interval that contains a
#' minimum and then reduces it with parabolas and golden sections. A model with more than one parameter to search is
#' refused.
#'
#' @param tolerance A positive number, or `NULL` for `0.001`. The search stops when the region that it still explores is
#'   smaller than this length, on the scale on which the parameters are searched.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param initial_step A positive number for the length of the first step.
#' @param max_expansions An integer of at least `1` for the largest number of steps taken to find the interval.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall.
#' @seealso \code{\link{laplace_control}}, \code{\link{nelder_mead_optimizer}}, \code{\link{compass_optimizer}}
#' @examples
#' laplace_control(outer_optimizer = brent_optimizer(max_iterations = 500))
#' @export
brent_optimizer <- function(tolerance = NULL, max_iterations = NULL, initial_step = 1, max_expansions = 50) {
  exact_arguments("brent_optimizer")
  optimizer_object(
    "brent_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      initial_step = initial_step,
      max_expansions = max_expansions
    ),
    c(initial_step = "positive", max_expansions = "whole")
  )
}

#' Search with the proximal Newton method
#'
#' Builds an optimizer for `inner_optimizer` of \code{\link{laplace_control}}. It is the default of `inner_optimizer` in a
#' model with sparse penalties such as \code{\link{lasso}}.
#'
#' Each step minimizes the sum of the quadratic approximation of minus the log-likelihood and of the penalty itself, one
#' coefficient at a time, so coefficients can be exactly `0`. It is only for `inner_optimizer` in a model with sparse
#' penalties.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param max_inner_sweeps An integer of at least `1` for the largest number of passes over the coefficients in a step.
#' @param inner_fraction A number between `0` and `1` for the precision of a step. The passes end when the distance from
#'   the minimum of the step is this share of the gain expected from the step.
#' @param max_backtracks An integer of at least `1` for the largest number of times that a step is halved.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Lee, J. D., Sun, Y. and Saunders, M. A. (2014). Proximal Newton-type methods for minimizing composite functions. *SIAM
#' Journal on Optimization*, 24(3), 1420--1443. \doi{10.1137/130921428}
#' @seealso \code{\link{laplace_control}}, \code{\link{proximal_gradient_optimizer}}
#' @examples
#' laplace_control(inner_optimizer = proximal_newton_optimizer(max_iterations = 500))
#' @export
proximal_newton_optimizer <- function(tolerance = NULL, max_iterations = NULL, max_inner_sweeps = 1000, inner_fraction =
                                      0.01, max_backtracks = 60) {
  exact_arguments("proximal_newton_optimizer")
  optimizer_object(
    "proximal_newton_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      max_inner_sweeps = max_inner_sweeps,
      inner_fraction = inner_fraction,
      max_backtracks = max_backtracks
    ),
    c(max_inner_sweeps = "whole", inner_fraction = "share", max_backtracks = "whole")
  )
}

#' Search with the proximal gradient method
#'
#' Builds an optimizer for `inner_optimizer` of \code{\link{laplace_control}}.
#'
#' Each step moves the coefficients against the gradient of minus the log-likelihood and then applies the penalty to each
#' of them, so coefficients can be exactly `0`. The steps are accelerated (Beck and Teboulle, 2009). The method computes
#' no second derivatives. It is only for `inner_optimizer` in a model with sparse penalties such as \code{\link{lasso}}.
#'
#' @param tolerance A positive number, or `NULL`. The search stops when the gain expected from another step falls below
#'   it. If `NULL`, `inner_tolerance` or `outer_tolerance` of \code{\link{laplace_control}} is used.
#' @param max_iterations An integer of at least `1` for the largest number of iterations, or `NULL`. If `NULL`,
#'   `max_iterations` of \code{\link{laplace_control}} is used.
#' @param shrink A number between `0` and `1` that multiplies a step that does not decrease the function enough.
#' @param max_backtracks An integer of at least `1` for the largest number of times that a step is made shorter.
#'
#' @return A `laplace_optimizer` object.
#' @references
#' Beck, A. and Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM
#' Journal on Imaging Sciences*, 2(1), 183--202. \doi{10.1137/080716542}
#' @seealso \code{\link{laplace_control}}, \code{\link{proximal_newton_optimizer}}
#' @examples
#' laplace_control(inner_optimizer = proximal_gradient_optimizer(max_iterations = 500))
#' @export
proximal_gradient_optimizer <- function(tolerance = NULL, max_iterations = NULL, shrink = 0.5, max_backtracks = 100) {
  exact_arguments("proximal_gradient_optimizer")
  optimizer_object(
    "proximal_gradient_optimizer",
    list(
      tolerance = tolerance,
      max_iterations = max_iterations,
      shrink = shrink,
      max_backtracks = max_backtracks
    ),
    c(shrink = "share", max_backtracks = "whole")
  )
}

# What a setting can be: `range` has a word for each one after the first two.
optimizer_object <- function(name, values, range) {
  where <- paste0("`", name, "()`")
  range <- c(tolerance = "positive", max_iterations = "whole", range)
  for (nm in names(values)) {
    v <- values[[nm]]
    kind <- range[[nm]]
    if (is.null(v) && !(nm %in% c("tolerance", "max_iterations", "restart_interval", "max_bundle_size"))) {
      stop_laplace("invalid_value", paste0("`", nm, "` cannot be `NULL`."), where = where, argument = nm)
    }
    if (is.null(v) || (kind == "positive_or_infinite" && identical(v, Inf))) next
    switch(
      kind,
      flag = check_flag(v, nm, where),
      whole = check_number(v, nm, where, lower = 1, whole = TRUE),
      whole0 = check_number(v, nm, where, lower = 0, whole = TRUE),
      from_one = check_number(v, nm, where, lower = 1),
      share = check_number(v, nm, where, lower = 0, upper = 1, closed = FALSE),
      share_or_zero = check_number(v, nm, where, lower = 0, upper = 1),
      check_number(v, nm, where, lower = 0, closed = FALSE)
    )
  }
  optimizer_class(name = name, values = values)
}

# For the library: what has no value is at its default there, and no limit is its default too.
describe_optimizer <- function(optimizer) {
  if (is.null(optimizer)) return(NULL)
  c(list(kind = sub("_optimizer$", "", optimizer@name)), Filter(function(v) !is.null(v) && !identical(v, Inf), optimizer@values))
}
