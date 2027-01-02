# The sentences of the library in the words of R. The library speaks of laws, linear predictors and candidate values, which
# a user of the package has never met. A sentence with facts of its own is written again from its code and its data; in the
# others the words are replaced one after another. test_library_messages.R runs over the sentences of the library and
# refuses the words that must not reach a user.

in_words_of_r <- function(e) {
  if (e$code == "not_compiled") return(not_available(e))
  if (e$code == "internal_error") return(fault_of_the_package(e))
  if (grepl("a Box-Cox transform takes numbers above 0", e$sentence, fixed = TRUE)) {
    e$sentence <- sub("a Box-Cox transform takes numbers above 0", "the Box-Cox transform exists only for numbers above 0", e$sentence)
    e$remedy <- "Use `yeo_johnson_response()`, which takes values of any sign, or add a constant to the column in the data, so that all its values are above 0"
  }
  e <- fewer_parameters(fewer_equations(other_threads(unknown_in_library(e))))
  for (part in intersect(c("sentence", "remedy"), names(e))) e[[part]] <- plain_words(e[[part]])
  e
}

# ---------------------------------------------------------------- a distrib that the library does not have

# What a form is for, by the kind of its unit: `gamma1-response` has the kind `response`. `%s` is a number.
uses_of_forms <- c(
  plain = "", smooth = "with `s(predictor_of(...))`", response = "with `box_cox_response()` or `yeo_johnson_response()`", recursion = "with `gas()`",
  windowed = "with a censored response, or with `entry` or `exit`", truncated = "in `truncated_distrib()`",
  transformed = "in `transformed_distrib()`", inflated = "in `inflated_distrib()`", adjusted = "in `adjusted_distrib()`",
  mixture = "in `mixture_distrib(components = %s)`", latent = "in `mixture_distrib(components = %s, by = ...)`",
  regime = "in `hidden_markov_distrib(states = %s)`", breakpoint = "with break-points that change from group to group",
  scaled = "with `unstructured_matrix()` for the correlation", unstructured = "with `covariance = unstructured_matrix()`",
  scaledidentity = "with `scaled_identity_matrix()`", diagonal = "with `diagonal_matrix()`", factor = "with `factor_matrix()`",
  scaledar1 = "with `ar1_matrix()`", scaledcompound = "with `compound_symmetry_matrix()`",
  scaledtoeplitz = "with `toeplitz_matrix()`", scaledgraph = "with `graph_matrix()`",
  scaledinversegraph = "with `graph_matrix(zeros_in_inverse = TRUE)`"
)

not_available <- function(e) {
  e[c("parameter", "term")] <- NULL
  version <- " in this version of the package"
  unit <- if (is.null(e$unit)) "" else e$unit
  listed <- "`available_distribs()` lists what each distrib can be used for"
  listed <- if (unit == "" || endsWith(unit, "-breakpoint") || !has_law_kit()) {
    paste0(listed, ", and `load_distribs()` adds the distribs of a file")
  } else if (file.exists(file.path(distrib_folder(), paste0(unit, .Platform$dynlib.ext)))) {
    # a file that fits the library is loaded at its start
    paste0("It was compiled on this computer for another version of the package: `compile_distrib()` compiles it again, from the same `model`. ", listed)
  } else {
    paste0("`compile_distrib()` can make what is missing on this computer, from the same `model`. ", listed)
  }
  unit <- sub("^censored_", "", unit)
  if (startsWith(unit, "gaussian_copula-") || startsWith(unit, "student_copula-")) {
    parts <- strsplit(unit, "-", fixed = TRUE)[[1L]]
    matrix <- c(graph = " with `graph_matrix()`", inversegraph = " with `graph_matrix(zeros_in_inverse = TRUE)`")
    e$sentence <- paste0(
      "a copula of ", sub(", ([^,]*)$", " and \\1", paste0("`", parts[-(1:2)], "_distrib()`", collapse = ", ")),
      if (parts[2L] %in% names(matrix)) matrix[[parts[2L]]], " cannot be fitted", version
    )
    e$remedy <- listed
    return(e)
  }
  kind <- sub("^.*-", "", unit)
  count <- sub("^[a-z]*", "", kind)
  base <- if (kind %in% names(uses_of_forms)) kind else sub("[0-9]+$", "", kind)
  if (!base %in% names(uses_of_forms)) {
    # no unit makes it, so what is missing is told from the facts of the error
    asked <- uses_together[intersect(names(uses_together), unlist(error_facts(e)$missing_parts))]
    law <- regmatches(e$sentence, regexec("^response: `([^`]+)`", e$sentence))[[1L]][2L]
    e$sentence <- if (length(asked) > 0L && !is.na(law)) {
      paste0(
        function_of_law(law), " cannot be used ", paste(asked, collapse = " and "), if (length(asked) > 1L) " at the same time", version
      )
    } else {
      paste0("the distrib of this model, with all that the model asks of it, cannot be fitted", version)
    }
    e$remedy <- listed
    return(e)
  }
  law <- substring(unit, 1L, nchar(unit) - nchar(kind) - 1L)
  of_user <- function(law) function_of_law(if (kind == "scaledinversegraph") sub("2$", "", law) else law)
  use <- sub("%s", count, uses_of_forms[[base]], fixed = TRUE)
  if (grepl("^mv.*2$", law)) use <- sub("covariance = ", "precision = ", use, fixed = TRUE)
  if (base %in% c("inflated", "adjusted") && nzchar(count)) use <- paste(use, "with", count, "points")
  forms <- tryCatch(library_catalogue()$forms, laplace_error = function(error) NULL)
  forms <- forms[forms$cpu == 1 & nzchar(forms$unit), ]
  others <- setdiff(forms$law[forms$unit == paste0(forms$law, "-", kind)], law)
  e$sentence <- paste0(of_user(law), " cannot be ", if (nzchar(use)) paste("used", use) else "fitted", version)
  never <- never_fitted(unit)
  # what cannot be is not worth a compilation
  if (never) listed <- "`available_distribs()` lists what each distrib can be used for"
  e$remedy <- paste0(
    if (never) {
      "The transform of a response can be negative, and this distrib has no negative values. "
    },
    if (nzchar(use) && length(others) > 0L) {
      paste0("Here you can use ", paste(of_user(sort(others, method = "radix")), collapse = ", "), ". ")
    },
    listed
  )
  e
}

# The parts that a form of the library lacks, by their codes: `missing_parts` of the facts of an error.
uses_together <- c(
  transformed = "in `transformed_distrib()`", truncated = "in `truncated_distrib()`", inflated = "in `inflated_distrib()`",
  adjusted = "in `adjusted_distrib()`", windowed = "with a censored response, or with `entry` or `exit`", components = "in `mixture_distrib()`",
  latent_classes = "in `mixture_distrib(by = ...)`", hidden_states = "in `hidden_markov_distrib()`", score_recursion = "with `gas()`",
  smooth_of_value = "with `s(predictor_of(...))`", response_through_node = "with `box_cox_response()` or `yeo_johnson_response()`",
  break_points = "with break-points that change from group to group"
)

# The facts of an error, which the library gives as JSON.
error_facts <- function(e) if (is.null(e$data)) list() else jsonlite::fromJSON(e$data)

function_of_law <- function(law) {
  in_r <- ifelse(law %in% names(library_law_names), library_law_names[law], law)
  paste0("`", in_r, "_distrib()`")
}

# ---------------------------------------------------------------- the other sentences that are written again

fault_of_the_package <- function(e) {
  said <- sub("^the engine refused the model, which the checks should have done: ", "", e$sentence)
  e$sentence <- paste0("the package failed on this model. This is a fault of the package, and not of the model: please report it with this text: ", said)
  e
}

other_threads <- function(e) {
  if (e$code == "other_start") {
    e$sentence <- "the number of threads cannot change here: this process is a copy that R made of another one, as in `parallel::mclapply()`"
    e$remedy <- "Give `threads` at the first fit, before the copies are made"
  }
  e
}

# A part of the description that an older library does not know.
unknown_in_library <- function(e) {
  written <- c(
    common_to_levels = "`shared_hyper = TRUE` in `s()` and `te()`", difference = "the penalty of `pspline_smooth()`",
    ordinal = "`ordinal_distrib()`", common_to_margins = "`anisotropic = FALSE` in `te()`"
  )
  unknown <- written[vapply(names(written), function(w) grepl(paste0("unknown [a-z]+ `", w, "`"), e$sentence), TRUE)]
  if (e$code == "invalid_text" && length(unknown) > 0L) {
    e$sentence <- paste0(unknown[[1L]], " is not in this version of the library")
    e$remedy <- NULL
  }
  e
}

# More equations than the library takes: "the model needs 5 linear predictors and latent classes hold 4: 2 for `mu`, ...".
fewer_equations <- function(e) {
  found <- regmatches(e$sentence, regexec("^the model needs ([0-9]+) linear predictors and (.*) holds? ([0-9]+): (.*)$", e$sentence))[[1L]]
  if (length(found) != 5L) return(e)
  model <- if (grepl("latent classes", found[3L])) {
    "`mixture_distrib(by = ...)`"
  } else if (grepl("chain of", found[3L])) {
    "`hidden_markov_distrib()`"
  } else if (grepl("recursion", found[3L])) {
    "`gas()`"
  } else {
    "break-points"
  }
  e$sentence <- paste0("the model has ", found[2L], " equations, and a model with ", model, " can have at most ", found[4L], ": ", found[5L])
  if (grepl("for the transitions", found[5L], fixed = TRUE)) {
    # one equation for both is enough only when the model is over the limit by one
    shared <- grepl("2 for the transitions", found[5L], fixed = TRUE) && as.numeric(found[2L]) - as.numeric(found[4L]) == 1
    e$remedy <- if (shared) {
      paste0(
        "Give the transitions the same equation, `shared = list(c(\"transition[1, 2]\", \"transition[2, 1]\"))` in ",
        "`laplace_model()`, or leave them constant"
      )
    } else {
      "Use `transition ~ 1`"
    }
  } else if (grepl("between the components", toString(e$remedy))) {
    parameter <- regmatches(found[5L], gregexpr("(?<=for `)[a-z]+", found[5L], perl = TRUE))[[1L]]
    parameter <- parameter[length(parameter)]
    e$remedy <- paste0(
      "Give two components the same equation, for example `shared = list(c(\"", parameter, "[1]\", \"", parameter, "[2]\"))` in `laplace_model()`"
    )
  }
  e
}

# "the law of the response has 11 parameters, the weights of the components included, and a chain of 4 states holds 8".
fewer_parameters <- function(e) {
  facts <- error_facts(e)
  if (!identical(facts$counted, "law_parameters") || is.null(facts$needed) || is.null(facts$limit)) return(e)
  states <- grepl("a chain of", e$sentence, fixed = TRUE)
  mixture <- grepl("weights of the components", e$sentence, fixed = TRUE)
  e$sentence <- paste0(
    "the distrib of the response has ", facts$needed, " parameters",
    if (states) ", the probabilities of the states included" else if (mixture) ", the probabilities of the components included",
    ", and at most ", facts$limit, " are possible", if (states) " with `hidden_markov_distrib()`"
  )
  e
}

# ---------------------------------------------------------------- the words

# Whole sentences and their parts. A name is a regular expression, and the first ones come first.
library_sentences <- c(
  "The search ended at the last place that it may reach\\.?" = "the estimated break-point is at the end of the values that it can take",
  "the margin of (`[^`]*`), `([^`]*)`, is discrete, and a Student t copula joins continuous laws only" =
    "the response \\1 has the discrete distrib `\\2_distrib()`, and `student_t_copula()` joins only continuous distribs",
  "a Student t copula joins only values observed exactly in this version" = "`student_t_copula()` takes no censored response in this version",
  "Take the Gaussian copula" = "Use `gaussian_copula()`",
  "(have a value|are discrete or censored)(.*), and `copula` takes at most 3 in a row" = "\\1\\2, and `gaussian_copula()` takes at most 3 in a row",
  "`copula` is a law of several numbers, and has no predictive quantiles in this version" =
    "a model with a copula has no predictive quantiles in this version",
  # what a search reached
  "The (criterion|restricted likelihood|likelihood) no longer changes along: " = "Boundary estimates: ",
  "The criterion has a minimum at the estimate" = "The marginal likelihood has its maximum at the estimates",
  "The penalized likelihood has a maximum at the estimate" = "The likelihood has its maximum at the estimates",
  "The (restricted likelihood|likelihood) has a maximum at the estimate" = "The \\1 has its maximum at the estimates",
  "The search over (.*) ended with the status `iteration_budget` after ([0-9]+ steps?)" =
    "The search for \\1 stopped after \\2, the limit `max_iterations` of `laplace_control()`",
  "The search over (.*) ended with the status (.*) after" = "The search for \\1 stopped (\\2) after",
  "or give the coefficients the role `integrated`, and starts by hand" = "or use `outer_criterion = reml()`",
  " \\(row_model_start_value: .* which has no intercept to start from; give x0\\)" = ", because the equation of a coefficient of `gas()` has no constant",
  " \\(row_model_start_value: .*; give x0\\)" = "",
  "Give a start for the constant of each parameter, in the option `starts`" = "Give starting values in `start`, with the names that `coefficient_names()` gives",
  "without the option `method`" = "with `ml()`", "in the option `starts`" = "in `start`", "option `selection`: " = "",
  ", or give the starts a law, with a random effect" = "",
  "is not a constant, a linear term or a random effect, the kinds that a start takes" = "cannot be in the equation of a start",
  "the restricted likelihood by weighted points" = "`reml()`",
  "[Aa]sk for the covariance of kind `conditional`" = "Use `conditional_covariance()`",
  "Choose by cross-validation or by an information criterion" = "Use `cv()`, `bic()` or `aic()`", "Choose by cross-validation" = "Use `cv()`",
  "a penalty on differences of coefficients has one at its kink" = "some differences of coefficients are 0",
  "a value of a model was chosen among candidates" = "a value of a model was chosen on a path, as with `lasso()`",
  "it is chosen among candidate values" = "its value is chosen on a path",
  "the second smooth of a value of the model" = "the second `s(predictor_of(...))`", "a smooth of a value of the model" = "`s(predictor_of(...))`",
  "one smooth of a value" = "one `s(predictor_of(...))`", "a smooth of a value" = "`s(predictor_of(...))`",
  "smooths of a value" = "`s(predictor_of(...))`", "a Box-Cox response" = "`box_cox_response()`", "a Yeo-Johnson response" = "`yeo_johnson_response()`",
  "integers from 0 and up to 1" = "0 and 1",
  "the law (`[^`]*`) has a kink, and the effects of the subjects have a smooth law with a break-point term in this version" =
    "\\1 cannot be the distrib of the effects in a model with break-points",
  "Use a smooth law, such as `mvgaussian`" = "Use `gaussian1_distrib()`",
  "with a decrement of" = "where another step would still gain",
  "The value chosen for (.*) is the strongest candidate, and a value beyond it may be better" =
    "The value chosen for \\1 is the strongest penalty of its path, and a stronger one may be better",
  "`sigma` is the shared hyperparameter `[^`]*`, and a grid from the data is made for one block of coefficients" =
    "the groups have different sizes, and the values of `sigma` to try must be given, as in `sigma = c(0.01, 0.1, 1)`",
  "The value chosen for (`[^`]*group_lasso[^`]*`) is the weakest candidate, and a value beyond it may be better" =
    "The value chosen for \\1 is the weakest penalty of its path, and a weaker one may be better: give larger values of `sigma`",
  "The value chosen for (.*) is the weakest candidate, and a value beyond it may be better" =
    "The value chosen for \\1 is the weakest penalty of its path, and a weaker one may be better: give a smaller `min_ratio`",
  "The response says nothing of some coefficients at the start, and a hyperparameter of their law started from 1" =
    "At the starting values the response gave no information on some penalized coefficients, and their hyperparameter started from 1",
  "The curvature in the coefficients is not positive definite at the estimate" =
    "The likelihood does not have a maximum in the coefficients at the point where the search stopped",
  "The second derivative of the criterion is not positive definite at the estimate" =
    "The marginal likelihood does not have a maximum at the point where the search stopped",
  "The second derivative of the criterion was not computed at the estimate" =
    "It could not be checked that the marginal likelihood has its maximum at the estimates",
  "A penalty has kinks at which the curvature does not exist, so there are no standard errors" =
    "A penalty that can set coefficients to 0 gives no standard errors",
  "the fits are by restricted likelihood, which compares only.*" =
    "fits with `reml()` can be compared only when the equation of the mean has the same terms without a penalty. Fit both with `ml()`",
  "Fit again with the role `on_criterion` for (its constant|it)" = "Use `confint()` for its interval",
  "the kernels compiled for (.*) do not give the moments, the quantiles and the probabilities of the response" =
    "the mean, the variance, the quantiles and the probabilities of the response are not available for \\1",
  "(a sum of coefficients|a coefficient) is at the kink of its penalty" = "\\1 is set to 0 by its penalty",
  "the curvature in the coefficients is not positive definite at the estimate" =
    "the likelihood does not have its maximum at the estimates",
  "The criterion had no value at the first start, and the search began from a second one" =
    "The likelihood could not be computed at the first starting values, and the search began from others",
  "A decrement could not be computed at the estimate" = "It could not be checked how far the estimates are from the maximum",
  "The (.*) is empty: (.*) units are expected in it" = "The \\1 is empty: \\2 rows are expected in it",
  "The criterion has no cubic correction for the penalty with kinks: .*" =
    "For this model the marginal likelihood is computed without the correction of `cubic_correction`",
  "The marginal criterion of a law with components has no minimum: it falls without end as a component empties, and the fit looks for a minimum with every component in use" =
    "The marginal likelihood of a mixture grows without end as a component empties: the fit looks for a maximum with rows in every component",
  "The criterion is maximized over (.*) numbers, which takes many evaluations" =
    "The marginal likelihood is maximized over \\1 hyperparameters, which can take long",
  "The choice among (.*) candidates takes (.*) fits" = "To choose among the \\1 values of the path, \\2 models are fitted",
  "(.*) is a free coordinate of the matrix and not one of its entries: the coefficients of its equation have no reading of their own" =
    "\\1 is not an entry of the matrix: the coefficients of its equation cannot be read one by one",
  "The law (.*) is fitted in the form (.*): the form .* has no expected information and is slower" =
    "This model has no fast route for \\1 yet, and the fit is slower",
  "The log-density of .* is not smooth at a row whose response equals the location in every coordinate: .*" =
    "With `beta` below 1 the likelihood is not smooth where a response equals its mean, and the fit can stop there",
  "it has no curve" = "there is no curve to estimate",
  "(the)? ?engine refused the model, which the checks should have done: " = "",
  # `names_of_model()` has already written the block as in R
  "The levels of (the )?(`[^`]+`) have a median of ([0-9.e+]+) rows[.] With fewer than ([0-9]+) .*" =
    "The levels of the block \\2 have a median of \\3 rows. With fewer than \\4, `nu` of `student_t_copula()` can be estimated much too large, and `AIC()` can choose `gaussian_copula()` when the effects follow `student_t_copula()`. More levels do not change this.",
  "the two models have different declared values, blocks of coefficients or recursions" =
    "the two models have different blocks of random effects, `gas()` terms or shared curves",
  "Write the effects as terms of the equations, as with random_term" = "Compare them with `AIC()`",
  "the recursions of (.*) in the two models differ in (.*), so the larger model does not contain the smaller one" =
    "the `gas()` terms of \\1 in the two models differ in \\2, so the larger model does not contain the smaller one",
  "(`gas\\(\\)` terms of .* differ in .*)the columns of the order and of the series" = "\\1`time` or `by`",
  "(`gas\\(\\)` terms of .* differ in .*)the scaling of the score" = "\\1`scaling`",
  "(`gas\\(\\)` terms of .* differ in .*)the start" = "\\1`init`",
  "Give the two recursions the same options" = "Give both `gas()` the same arguments, or compare the models with `AIC()`",
  # adaptive_quadrature()
  "option `integral`: " = "", "the penalized likelihood has no integral" = "`adaptive_quadrature()` needs random effects, and the model has none",
  "the points integrate the effects of one grouping, and the model has none" = "`adaptive_quadrature()` needs random effects, and the model has none",
  "the points integrate the effects of one grouping, and the model has ([0-9]+)" =
    "`adaptive_quadrature()` integrates the effects of one grouping variable, and the model has \\1",
  "the points integrate the effects of one grouping, and here each level has ([0-9]+) effects: they take one or two" =
    "`adaptive_quadrature()` integrates one or two effects for each level, and here each level has \\1",
  "the points take effects with a smooth (law|distrib) of one number, .* over standard deviations and a correlation" =
    "`adaptive_quadrature()` takes effects that are independent, joined by a copula, or with `mvgaussian1_distrib()`",
  "the points integrate the effects of one grouping, and a parameter of their law has an equation" =
    "`adaptive_quadrature()` is not available when a hyperparameter has an equation",
  "the points integrate the effects of one grouping, and the coefficients of (.*) have a law too, which joins the groups" =
    "`adaptive_quadrature()` is not available with other penalized terms, and the model has \\1",
  "the points integrate the effects of one grouping, and with (.*) they are not available" = "`adaptive_quadrature()` is not available with \\1",
  "the points integrate the effects of one grouping, and " = "`adaptive_quadrature()` integrates the effects of one grouping variable, and ",
  "Leave the option out" = "Use `integral = laplace_approximation()`",
  "with the option `integral`, " = "with `adaptive_quadrature()`, ",
  "With ([0-9]+) points for each effect the logarithm of the likelihood at the estimates (.*): ([0-9]+) points are too few[.] Fit again with more points[.]" =
    "\\3 points of `adaptive_quadrature()` are too few: with \\1 the log-likelihood \\2. Fit again with more `points`.",
  "the ([0-9]+) points of a fit are too few for its likelihood: fit it again with more points" =
    "the \\1 points of `adaptive_quadrature()` in one of them are too few: fit it again with more `points`",
  "one fit integrates the effects by points and the other by the Laplace approximation: fit both with `adaptive_quadrature`" =
    "one integrates the random effects with `adaptive_quadrature()` and the other with `laplace_approximation()`: fit both with `adaptive_quadrature()`",
  "the law of the response has no hidden states" = "the model has no hidden states: its distrib is not a `hidden_markov_distrib()`",
  "the law of the response has no components" = "the model has no components: its distrib is not a `mixture_distrib()`",
  "the components of the response are hidden states" = "the model has hidden states, and not components",
  # what is written in another way in R
  "a linear term of a factor with the coding `full`" = "`0 + f`, with `f` a factor,",
  "Predict with `new_levels = at_zero` to take its effects at zero" =
    "Write `effects = estimated_effects(new_levels = TRUE)` to take its effects at 0",
  "[Uu]se `method = penalized_likelihood`, with every hyperparameter held" = "use `outer_criterion = NULL`, with every hyperparameter held",
  "`method = penalized_likelihood`" = "`outer_criterion = NULL`", "`marginal_laplace`" = "`ml()` or `reml()`",
  # the optimizers and the options of laplace_control()
  "`((?:inner|outer)_optimizer) = (newton|trust_region|bfgs|lbfgs|conjugate_gradient|barzilai_borwein|gradient_descent|adam|bundle|nelder_mead|compass|brent|proximal_newton|proximal_gradient)`" = "`\\1 = \\2_optimizer()`",
  "(Use |, |or )`(newton|trust_region|bfgs|lbfgs|conjugate_gradient|barzilai_borwein|gradient_descent|adam|bundle|nelder_mead|compass|brent|proximal_newton|proximal_gradient)`" = "\\1`\\2_optimizer()`",
  "`iteration_budget`" = "`max_iterations`", "`inner_curvature" = "`inner_information", "`kink_orthant_limit`" = "`orthant_limit`",
  "`least_distinct_values_per_segment`" = "`break_point_min_values`",
  "the law (.*) has a kink, and this optimizer would leave its penalty out of the fit" =
    "the model has a sparse penalty, which this optimizer cannot read",
  "it is for a penalty with a kink, and the model has none" = "it is for models with sparse penalties, and this model has none",
  "another of the optimizers for a smooth function" = "another optimizer that is not proximal",
  "the penalized likelihood has no search over a criterion" = "the model has no hyperparameters to estimate",
  "there is no inner fit" = "there is no search over the coefficients alone",
  "and the inner fit has" = "and the model has", "and the criterion has ([0-9]+)" = "and the outer search has \\1",
  "give the recursion a stationary start" = "use `stationary_init()` in `gas()`",
  "Leave `method` out" = "Use `outer_criterion = ml()`", "option `method`" = "`outer_criterion`",
  "`effects = at_zero`" = "`effects = zero_effects()`",
  "Ask for the probabilities of the states" = "Use `state_probabilities()`",
  "Ask for the probabilities of the components" = "Use `component_probabilities()`",
  "Give `series` if the data have several series" = "If the data have several series, give the column that tells them apart in `series`",
  "Give a `range` that holds the data" = "Give a smaller `lower` or a larger `upper` in the smoother",
  "outside the `range` of the basis, from (\\S+) to (\\S+)" = "outside `lower` and `upper` of the smoother, \\1 and \\2",
  "outside the `range` of the basis, which starts at" = "below `lower` of the smoother,",
  "outside the `range` of the basis, which ends at" = "above `upper` of the smoother,",
  "Hold it, or give candidate values and a rule that chooses among them" = "Give it a value in `hyper`",
  "has no value: the penalty has kinks, its hyperparameters are not estimated in this version and have no default value" =
    "must be given: a penalty that can set coefficients to 0 has no estimate of it in this version",
  "a hyperparameter has candidate values, and with a break-point term no choice among them is made in this version" =
    "`lasso()` and the other terms that choose their penalty on a path cannot be used with break-points in this version",
  "its coordinates are joined by a coupling, which has no compiled penalty in this version" =
    "effects joined by a copula must all be normal in this version",
  "the variance of its effects changes with the level, and the score test holds for one variance. Use a likelihood ratio test against the fit without this term" =
    "random effects whose standard deviation has an equation have no test here. Give `anova()` also the model without them",
  "an estimate of the term goes to infinity, where a Wald test does not see its effect. Use a likelihood ratio test against the fit without this term" =
    "a coefficient that goes to infinity has no Wald test. Give `anova()` also the model without its term",
  "`(.*)` is a share, which depends on the equations of all the shares, and cannot be read in this version" =
    "an equation cannot read `\\1`, which depends on the equations of all the probabilities of its kind",
  "`gamma1` transformed by `log` is the law of the coefficients themselves, and takes no (weights|differences)" =
    "`gamma1_distrib()` cannot be used with \\1 of the coefficients",
  "^In the (?=.* (goes to 0|grows without end) and )" = "",
  "the data do not tell the law of the effects from a Gaussian one. Use a Gaussian effect, or hold (`[^`]+`)" =
    "these data do not distinguish the distrib of the effects from a Gaussian one. Use `gaussian1_distrib()`, or give the value of \\1 with `fixed_distrib()`",
  "the data do not tell the law of the effects from its limit, a Gumbel law. Hold (`[^`]+`)" =
    "these data do not distinguish the distrib of the effects from its limit, a Gumbel distrib. Give the value of \\1 with `fixed_distrib()`",
  "which gives the mean of the effects, is estimated, and the rest of the model gives the same column to the predictor already: the two cannot be told apart" =
    "the mean of the effects, cannot be estimated beside the terms of the equation that have the same effect on it",
  "Hold (`[^`]+`), for example at ([01]), or leave out" = "Give the value of \\1 with `fixed_distrib()`, for example \\2, or leave out",
  "its effects have a law of positive values, which does not go with (.*) in this version" =
    "effects that are always positive cannot be used with \\1 in this version",
  "Transform the law by `log`, and the exponential of the effect has it, or use a Gaussian effect" =
    "Use `transformed_distrib()` with `log_transform()`, with which the exponential of the effect has this distrib, or `gaussian1_distrib()`",
  "the matrix (`[^`]+`) of its law leaves free ([0-9]+ combinations?) of the coefficients, and the rest of the model gives the same predictor already" =
    "the matrix \\1 puts no penalty on \\2 of the coefficients that the rest of the model, such as a constant, already has",
  "have laws that are not written in the same way, and these are compared only for Gaussian effects whose numbers are all estimated, with the structure `diagonal`, `scaled_identity` or `unstructured`" =
    "cannot be compared: when the effects of the two models differ, both must be Gaussian, with `diagonal_matrix()`, `scaled_identity_matrix()` or `unstructured_matrix()` and no value fixed",
  "the statistic has no known law" = "the statistic has no known distribution", "the statistic has no chi-squared law" = "the statistic has no chi-squared distribution",
  "Give a Gaussian law to some of them" = "Use `gaussian1_distrib()` for some of them",
  "the points do not take the law `exponential` in this version: `gamma1` with `phi` held at 1 is the same law" =
    "effects cannot have `exponential_distrib()` in this version, and `gamma1_distrib()` with `phi` fixed at 1 is the same distrib",
  "`exponential` cannot be joined by a coupling in this version" = "effects with `exponential_distrib()` cannot be joined by a copula in this version",
  "Give `gamma1` with `phi` held at 1, the same law" = "Use `gamma1_distrib()` with `phi` fixed at 1, which is the same distrib",
  "the effects cannot be (drawn from|averaged over) their law, because their law is `([a-z0-9_]+)`, which is not in this version" =
    "the random effects cannot be \\1 their distrib: this version of the package cannot do it with `\\2_distrib()`",
  "Simulate with the effects of the fit" = "Use `effects = estimated_effects()`",
  # `names_of_model()` writes the block and the name in the library as the path in R
  "The effects whose law has the parameter (`[^`]+`) of the (`[^`]+`) go to 0 \\(it is ([^)]+)\\), and then nothing determines their correlations with the others" =
    "The random effects with the hyperparameter \\2, \\1 go to 0 (its value is \\3), and the data then say nothing of their correlations with the others",
  "a coupling joins at most ([0-9]+) coordinates, and here there are ([0-9]+)" =
    "a copula joins at most \\1 random effects of a level, and here there are \\2",
  "`([a-z0-9_]+)` cannot be joined by a coupling: its density has a kink" =
    "effects with `\\1_distrib()` cannot be joined by a copula, because its density has a kink",
  "Use a smooth law, such as `logistic` or `student_t1`" = "Use another distrib, such as `logistic_distrib()` or `student_t1_distrib()`",
  "Give it one value, or let the fit estimate it" = "Give the term one value of `lambda`, or use `ridge()`",
  "a model with a break-point term takes no smooth and no penalized term in this version" =
    "smooths and penalized terms cannot be used with break-points that change from group to group in this version",
  "`position\\[" = "`psi[",
  "at places common to all the rows, and the search holds ([0-9]+)" = "and at most \\1 are possible",
  "at places common to all the rows" = "that are the same for all the rows",
  "a place common to all the rows" = "a break-point that is the same for all the rows",
  ": 3 before, between and after the places" = ": 3 on each side of every break-point",
  "Leave the transitions constant" = "Use `transition ~ 1`",
  "transitions: one has an equation beyond a constant, which needs 2 hidden states, and the law has ([0-9]+)" =
    "the equations of `transition` can have explanatory variables only with 2 states, and here there are \\1",
  "with ([0-9]+) hidden states each move is a constant in this version" = "with \\1 states `transition` can have the intercept only",
  "the model needs ([0-9]+) groupings and the engine holds ([0-9]+)" = "the model has \\1 groupings and can have at most \\2",
  "the margin of `(.*)`, `(.*)`, must be a continuous law of one number, without points of mass or components" =
    "`\\2_distrib()`, given for `\\1`, cannot be in a copula: it must be a continuous distrib for one response, without `inflated_distrib()`, `adjusted_distrib()` or `mixture_distrib()`",
  "a coupling of coefficients takes a correlation, and `correlation_inverse` is not one" =
    "a copula of random effects can have `graph_matrix(zeros_in_inverse = TRUE)` only if it is `gaussian_copula()` and every effect has `gaussian1_distrib()`",
  "`copula`: " = "",
  "the (mean of the )?counts needs? the number of trials of each row, the data field `size` of the law" =
    "`newdata` does not say the number of trials of each row",
  "Add its column to the new data" = "Add the columns of the response to `newdata`: their sum is the number of trials",
  "`[^`]+`: the parameter `([^`]+)` held in the form `[^`]*` for .*: not (verified|available) in this version" =
    "`fixed_distrib()` cannot fix `\\1` of this distrib in this version",
  "Give the parameter an equation, or hold it in a model of plain rows" =
    "Give its value as an offset: with a column `z` in the data, equal to the value after the link, such as `log(5)`, write `~ 0 + offset(z)` in its equation",
  "cannot be the law of a block: it is not a law on the whole real line; the laws of a block are .*" =
    "cannot be the distrib of an effect: its values do not cover the whole real line",
  "The places already found are taken as known, so the test may reject too seldom[.]" =
    "`max_score_test()` takes the break-points already found as known, so it can reject too seldom; `bootstrap_test()` estimates them again",
  "an average position" = "an average break-point",
  "the level of `" = "the `gas()` of `",
  # how a place is told
  "^response: " = "", "^parameter `" = "equation of `", "column `([^`]*)`: response: " = "column `\\1`: "
)

# Single words, replaced outside the names between backticks.
library_words <- c(
  "laws compiled" = "distribs available", "is not compiled" = "is not available", "not verified in this version" = "not available in this version",
  "a model with a break-point term" = "a model with break-points that change from group to group",
  "a break-point term" = "break-points", "the place of (a|the) (break-point|jump)" = "the position of \\1 \\2",
  "so the place has no" = "so the position has no",
  "The table of the break-points has the intervals of the average positions" = "`confint()` gives the intervals",
  "score-driven recursions" = "`gas()` recursions that are apart", "a score-driven recursion|a recursion driven by scores|the recursion|a recursion|recursion(?!s)" = "`gas()`",
  "latent classes" = "components for each group", "a latent class" = "a component",
  "points of mass" = "points with a probability of their own", "point of mass" = "point with a probability of its own", "a Box-Cox transform" = "`box_cox_response()`",
  "a Yeo-Johnson transform" = "`yeo_johnson_response()`",
  "a penalty with kinks|a kinked penalty" = "a penalty that can set coefficients to 0",
  "the law of the statistic" = "the distribution of the statistic", "with its usual law" = "with its usual distribution",
  "the law of a vector" = "a distrib of several responses", "is a law of several numbers" = "is a distrib of several responses",
  "the law of one number" = "a distrib of one response",
  "[Tt]he laws" = "the distribs", "\\blaws\\b" = "distribs", "\\blaw\\b" = "distrib", "\\bLaws\\b" = "Distribs",
  "linear predictors" = "equations", "linear predictor" = "equation",
  "[Tt]he candidate values" = "the values of the path", "candidate values" = "a path of values", "[Tt]he candidates" = "the values",
  "candidates" = "values", "candidate" = "value", "nodes" = "parts that are not linear", "auxiliary matrix" = "matrix",
  "at (its|the) kink( of its penalty)?" = "set to 0 by its penalty", "compiled penalty" = "penalty in this version",
  "in this version in this version" = "in this version", "the engine +holds" = "this version takes at most",
  "are on the criterion" = "are estimated with the hyperparameters", "is on the criterion" = "is estimated with the hyperparameters",
  "the numbers on the criterion" = "the hyperparameters", "marginal criterion" = "marginal likelihood",
  "information criterion" = "information\u00a0criterion", "([Tt])he criterion" = "\\1he marginal likelihood",
  "a worse criterion" = "a lower marginal likelihood", "information\u00a0criterion" = "information criterion",
  "a coordinate" = "an effect", "coordinates" = "effects"
)

plain_words <- function(text) {
  for (i in seq_along(library_sentences)) text <- gsub(names(library_sentences)[i], library_sentences[[i]], text, perl = TRUE)
  quoted <- gregexpr("`[^`]*`", text)
  regmatches(text, quoted, invert = TRUE) <- lapply(regmatches(text, quoted, invert = TRUE), function(x) {
    for (i in seq_along(library_words)) x <- gsub(names(library_words)[i], library_words[[i]], x, perl = TRUE)
    x
  })
  short_numbers(text)
}

# -0.203732579554743 becomes -0.2037326; the names between quotes stay.
short_numbers <- function(text) {
  at <- gregexpr("(?<![`\\w.])-?[0-9]+\\.[0-9]{8,}(e[-+]?[0-9]+)?", text, perl = TRUE)
  regmatches(text, at) <- lapply(regmatches(text, at), function(x) vapply(as.numeric(x), format, "", digits = 7L))
  text
}

# ---------------------------------------------------------------- what happened during a fit

# By name, what convergence() prints of an event of the search.
event_words <- c(
  shifted_curvature = "Some steps of the search were shortened, because the likelihood was not concave there.",
  floored_curvature = "Some steps of the search were shortened, because the likelihood was almost flat there.",
  decrement_from_floor = "Where the likelihood is almost flat, the distance from the maximum is approximate.",
  kinks_left_out = "Some steps of the search moved only the coefficients that were not 0.",
  damped_updates = "Some steps of the search were shortened.",
  decrement_from_proximal_step = "The distance from the maximum was measured with a simpler step.",
  last_step_not_taken = "The last step of a search was left out, because it moved a coefficient across 0.",
  dense_inverse = "Some derivatives were computed by a slower method.",
  expected_information = "Some steps of the search used the expected information in place of the observed one, because the likelihood was not concave there.",
  expectation_propagation = "The marginal likelihood is approximate: the coefficients that a penalty can set to 0 were integrated by Expectation Propagation.",
  expectation_propagation_damped = "Expectation Propagation needed shorter steps to converge.",
  indefinite_curvature_at_kink = "At some points of the search the likelihood had a maximum only with some coefficients at 0.",
  kinks_far_away = "Coefficients far from 0 were integrated with a simpler formula.",
  coefficient_search_failed = "At some points of the search the coefficients did not converge, and the search went around them.",
  curvature_not_positive_definite = "At some points of the search the likelihood had no maximum in the coefficients, and the search went around them.",
  expected_information_not_positive_definite = "At some points of the search the expected information could not be inverted, and the search went around them.",
  too_many_kinks = "At some points of the search too many coefficients were near 0 for the marginal likelihood to be computed.",
  mode_not_resolved = "At some points of the search the marginal likelihood had too few correct digits.",
  restricted_likelihood_inexact = "The restricted likelihood is approximate, and a check by random draws finds that its error is large. Fit the model again with `outer_criterion = ml()`.",
  restricted_likelihood_not_computed = "The restricted likelihood could not be computed: the estimates are those of `outer_criterion = ml()`.",
  expectation_propagation_failed = "At some points of the search Expectation Propagation did not converge.",
  points_at_a_lower_mode = "For some levels the points of `adaptive_quadrature()` are around a maximum that is not the highest one. The log-likelihood can be much too low: do not use this fit, and fit the model again with other starting values."
)

events_in_words <- function(events) {
  known <- events$name %in% names(event_words)
  events$text[known] <- event_words[events$name[known]]
  events$text[!known] <- vapply(events$text[!known], plain_words, "", USE.NAMES = FALSE)
  left <- events$name == "points_left_out"
  events$text[left] <- sub("the ([0-9]+) (candidates|values)", "the \\1 values tried for the penalty", events$text[left])
  events
}
