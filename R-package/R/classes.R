link_class <- S7::new_class(
  "laplace_link",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

smoother_class <- S7::new_class(
  "laplace_smoother",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

structure_class <- S7::new_class(
  "laplace_structure",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

transformer_class <- S7::new_class(
  "laplace_transformer",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

ordlink_class <- S7::new_class(
  "laplace_ordlink",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

response_class <- S7::new_class(
  "laplace_response",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

copula_class <- S7::new_class(
  "laplace_copula",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list,
    subformulas = S7::class_list,
    held = S7::class_numeric
  )
)

init_class <- S7::new_class(
  "laplace_init",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

block_class <- S7::new_class(
  "laplace_block",
  package = NULL,
  properties = list(
    kind = S7::class_character,
    block = S7::class_character,
    distrib = S7::class_any,
    subformulas = S7::class_list,
    hyper = S7::class_any
  )
)

distrib_class <- S7::new_class(
  "laplace_distrib",
  package = NULL,
  properties = list(
    name = S7::class_character,
    links = S7::class_list,
    held = S7::class_numeric,
    size = S7::class_any,
    matrix = S7::class_list,
    values = S7::class_list
  )
)

term_class <- S7::new_class(
  "laplace_term",
  package = NULL,
  properties = list(
    kind = S7::class_character,
    label = S7::class_character,
    text = S7::class_character,
    values = S7::class_list
  )
)

equation_class <- S7::new_class(
  "laplace_equation",
  package = NULL,
  properties = list(
    parameter = S7::class_character,
    link = S7::class_character,
    linear = S7::class_any,
    columns = S7::class_character,
    data_columns = S7::class_character,  # with the data: the name in the table of each column
    terms = S7::class_list,
    held = S7::class_list,
    equal = S7::class_list,
    same_as = S7::class_character
  )
)

model_class <- S7::new_class(
  "laplace_model",
  package = NULL,
  properties = list(
    response = response_class,
    distrib = S7::class_any,
    formula = S7::class_list,
    parameters = S7::class_list,
    equations = S7::class_list,
    copula_parameters = S7::class_list,
    copula_equations = S7::class_list,
    blocks = S7::class_list,
    contrasts = S7::class_list,
    given_blocks = S7::class_any,
    shared = S7::class_any,
    fixed = S7::class_any
  )
)

# The options of a fit: one class for each argument of laplace().
option_class <- S7::new_class(
  "laplace_option",
  package = NULL,
  properties = list(
    name = S7::class_character,
    values = S7::class_list
  )
)

outer_criterion_class <- S7::new_class("laplace_outer_criterion", parent = option_class, package = NULL)
information_class <- S7::new_class("laplace_information", parent = option_class, package = NULL)
integral_class <- S7::new_class("laplace_integral", parent = option_class, package = NULL)
sparse_criterion_class <- S7::new_class("laplace_sparse_criterion", parent = option_class, package = NULL)
# What laplace() gives. `data` is what model_data() made; `names` what library_names.R reads; `handle` an environment with
# the fitted model of the library, or its bytes after readRDS().
fit_class <- S7::new_class(
  "laplace_fit",
  package = NULL,
  properties = list(
    model = model_class,
    call = S7::class_any,
    options = S7::class_list,
    data = S7::class_list,
    names = S7::class_list,
    versions = S7::class_character,
    handle = S7::class_environment
  )
)
marginal_fit_class <- S7::new_class("laplace_marginal_fit", parent = fit_class, package = NULL)

# What check_model() and convergence() give: the answer of the library, tables, and what print() needs beside it.
check_class <- S7::new_class(
  "laplace_check",
  package = NULL,
  properties = list(
    route = S7::class_character, reason = S7::class_character, counts = S7::class_data.frame, coefficients = S7::class_data.frame,
    hyperparameters = S7::class_data.frame, sizes = S7::class_data.frame, options = S7::class_data.frame,
    notes = S7::class_character, title = S7::class_character
  )
)
convergence_class <- S7::new_class(
  "laplace_convergence",
  package = NULL,
  properties = list(
    state = S7::class_character, reason = S7::class_character, stopped = S7::class_logical, seconds = S7::class_numeric,
    starts = S7::class_numeric, searches = S7::class_data.frame, curvatures = S7::class_data.frame,
    boundary = S7::class_data.frame, at_kink = S7::class_character, events = S7::class_data.frame,
    code = S7::class_character, estimates = S7::class_data.frame,
    integral = S7::class_any
  )
)

summary_class <- S7::new_class(
  "laplace_summary",
  package = NULL,
  properties = list(
    coefficients = S7::class_data.frame, hyperparameters = S7::class_data.frame, level = S7::class_numeric,
    lines = S7::class_character
  )
)

linear_combination_class <- S7::new_class(
  "laplace_linear_combination",
  package = NULL,
  properties = list(table = S7::class_data.frame, joint = S7::class_data.frame)
)

device_class <- S7::new_class("laplace_device", parent = option_class, package = NULL)
covariance_class <- S7::new_class("laplace_covariance", parent = option_class, package = NULL)
test_class <- S7::new_class("laplace_test", parent = option_class, package = NULL)
df_class <- S7::new_class("laplace_df", parent = option_class, package = NULL)
break_point_method_class <- S7::new_class("laplace_break_point_test", parent = option_class, package = NULL)
quantity_class <- S7::new_class("laplace_quantity", parent = option_class, package = NULL)
residual_class <- S7::new_class("laplace_residual_type", parent = option_class, package = NULL)
effects_class <- S7::new_class("laplace_effects", parent = option_class, package = NULL)
interval_class <- S7::new_class("laplace_interval", parent = option_class, package = NULL)
series_class <- S7::new_class("laplace_series", parent = option_class, package = NULL)
plot_class <- S7::new_class("laplace_plot", parent = option_class, package = NULL)
band_class <- S7::new_class("laplace_band", parent = option_class, package = NULL)
optimizer_class <- S7::new_class("laplace_optimizer", parent = option_class, package = NULL)
control_class <- S7::new_class("laplace_control", parent = option_class, package = NULL)

# What profile() gives.
profile_class <- S7::new_class(
  "laplace_profile",
  package = NULL,
  properties = list(
    parameter = S7::class_character, level = S7::class_numeric, points = S7::class_data.frame, interval = S7::class_data.frame
  )
)

# What penalty_path() gives.
path_class <- S7::new_class(
  "laplace_penalty_path",
  package = NULL,
  properties = list(
    strengths = S7::class_character, criterion = S7::class_character, points = S7::class_data.frame,
    coefficients = S7::class_data.frame
  )
)
