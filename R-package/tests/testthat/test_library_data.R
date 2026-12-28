# The columns that model_data() makes, handed to the library, which checks them.
handed <- function(columns, matrices = list()) {
  laplace:::check_library_data(list(columns = columns, matrices = matrices), "`laplace()`")
}

for (path in list.files(test_path("models"), full.names = TRUE)) {
  local({
    lines <- readLines(path, warn = FALSE)
    test_that(paste("the library takes the columns of", basename(path)), {
      skip_without_library()
      skip_if(basename(path) == "A_levels_of_a_factor.txt", "three levels")
      m <- eval(parse(text = lines[seq_len(which(lines == "#----")[1L] - 1L)]), envir = new.env(parent = environment()))
      expect_null(laplace:::check_library_data(model_data(m, simulated_data(m), "`test()`"), "`test()`"))
    })
  })
}

test_that("every kind of column is taken", {
  skip_without_library()
  sparse <- NULL
  if (requireNamespace("Matrix", quietly = TRUE)) {
    sparse <- Matrix::sparseMatrix(i = c(1, 3, 3), j = c(1, 1, 3), x = c(1, 2, 3), dims = c(3, 3),
                                   dimnames = list(NULL, c("a", "b", "c")))
  }
  dense <- matrix(1:6, 3, dimnames = list(NULL, c("\u00e8", "b")))
  expect_null(handed(
    c(list(y = c(1, NA, 3), n = 1:3, g = factor(c("b", NA, "\u00e8")), o = factor(1:3, ordered = TRUE), X = dense),
      if (!is.null(sparse)) list(Z = sparse)),
    list(y = diag(2), `mu:id` = matrix(c(2L, 1L, 1L, 2L), 2, dimnames = list(c("a", "b"), c("a", "b"))))
  ))
  expect_null(handed(list(y = 1)))
})

test_that("what the library refuses in the data is an R error with its column", {
  skip_without_library()
  e <- error_of(handed(stats::setNames(list(c(1, 2), c(1, 2, 3)), c("y", "et\u00e0"))))
  expect_s3_class(e, "laplace_error_length_mismatch")
  expect_identical(e$column, "et\u00e0")
  expect_match(conditionMessage(e), "^`laplace\\(\\)`: .*`et\u00e0` has 3 rows .*`y`")  # not whole: the library may reword it
  expect_error(handed(list(y = c(1, 2), y = c(1, 2))), class = "laplace_error_duplicate_name")
  expect_error(handed(list(y = 1, X = matrix(1, 2, 2))), class = "laplace_error_length_mismatch")
  e <- error_of(handed(list(g = structure(c(1L, 3L), levels = c("a", "b"), class = "factor"))))
  expect_s3_class(e, "laplace_error_invalid_code")
  expect_identical(e$row, 2)
  twice <- matrix(c(1, 0, 0, 1), 2, dimnames = list(c("a", "a"), NULL))
  expect_error(handed(list(y = 1), list(K = twice)), class = "laplace_error_duplicate_label")
  skip_if_not_installed("Matrix")
  broken <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(1, 2))
  attr(broken, "p") <- c(0L, 2L, 1L)
  expect_error(handed(list(y = c(1, 2), Z = broken)), class = "laplace_error_invalid_sparse_structure")
})
