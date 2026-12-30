/* The compiled library of Laplace seen from R: it is opened by its path at the first use, and its functions are taken by
 * name. Nothing here raises an R error for what the library refuses: the errors go back to R as a list.
 *
 * R can leave a function at any allocation, so what the library makes is in an external pointer with a finalizer before R
 * allocates anything else. */
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <limits.h>
#include <stdio.h>
#include <Rinternals.h>
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include "laplace.h"

/* ---------------------------------------------------------------- opening */

#define FUNCTIONS(X) \
  X(laplace_interface_version) X(laplace_library_version) X(laplace_device) X(laplace_last_error) X(laplace_error_count) \
  X(laplace_error_at) X(laplace_error_name) X(laplace_error_unit) X(laplace_error_data) X(laplace_start) X(laplace_load_laws) X(laplace_read_law_library) X(laplace_law_unit_source) X(laplace_check_law_library) X(laplace_units_to_compile) X(laplace_threads) X(laplace_tables_count) X(laplace_table_describe) \
  X(laplace_table_column) X(laplace_tables_free) X(laplace_catalogue) X(laplace_data_create) \
  X(laplace_data_add_column) X(laplace_data_add_factor) X(laplace_data_add_matrix) X(laplace_data_add_sparse_matrix) \
  X(laplace_data_add_auxiliary_matrix) X(laplace_data_free) X(laplace_check) X(laplace_simulate) X(laplace_fit) X(laplace_query) \
  X(laplace_fitted_free) X(laplace_fitted_to_bytes) X(laplace_fitted_from_bytes)

typedef struct {
#define X(f) __typeof__(f)* f;
  FUNCTIONS(X)
#undef X
} library_functions;

static library_functions lib;
static int opened = 0;

#ifdef _WIN32
typedef HMODULE library_handle;
static library_handle open_file(const char* path, char* why, size_t size) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
  wchar_t* wide = (wchar_t*)R_alloc(n, sizeof(wchar_t));
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, n);
  const UINT mode = SetErrorMode(SEM_FAILCRITICALERRORS); /* no window of Windows on a file that is not a library */
  const library_handle file = LoadLibraryExW(wide, NULL, 0);
  if (!file) snprintf(why, size, "Windows error %lu", (unsigned long)GetLastError());
  SetErrorMode(mode);
  return file;
}
#define FIND(file, name) ((void*)GetProcAddress(file, name))
#else
typedef void* library_handle;
static library_handle open_file(const char* path, char* why, size_t size) {
  const library_handle file = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!file) snprintf(why, size, "%s", dlerror());
  return file;
}
#define FIND(file, name) dlsym(file, name)
#endif

static SEXP text(const char* s) { return Rf_mkCharCE(s, CE_UTF8); }

static SEXP texts(int count, const char* const* values) {
  SEXP out = PROTECT(Rf_allocVector(STRSXP, count));
  for (int i = 0; i < count; ++i) SET_STRING_ELT(out, i, text(values[i]));
  UNPROTECT(1);
  return out;
}

/* Opens the file `path`, in UTF-8. The answer is `opened` and the version, or why the file cannot be used: `not_a_library`
 * and the reason of the system, `function` and the name of the one that is missing, `interface` and the two versions,
 * `device`. A library that is in use stays in use when another file is refused. Files are never closed: the threads of the
 * library run its code until the process ends. */
SEXP open_library(SEXP path) {
  char why[512];
  const library_handle file = open_file(Rf_translateCharUTF8(STRING_ELT(path, 0)), why, sizeof why);
  if (!file) return texts(2, (const char*[]){"not_a_library", why});
  library_functions found;
#define X(f) \
  *(void**)&found.f = FIND(file, #f); \
  if (!found.f) return texts(2, (const char*[]){"function", #f});
  X(laplace_interface_version) /* first, since another interface can have other functions */
  if (found.laplace_interface_version() != LAPLACE_INTERFACE_VERSION) {
    char theirs[16], ours[16];
    snprintf(theirs, sizeof theirs, "%d", found.laplace_interface_version());
    snprintf(ours, sizeof ours, "%d", LAPLACE_INTERFACE_VERSION);
    return texts(3, (const char*[]){"interface", theirs, ours});
  }
  FUNCTIONS(X)
#undef X
  if (found.laplace_device() != LAPLACE_CPU) return texts(1, (const char*[]){"device"});
  lib = found;
  opened = 1;
  return texts(2, (const char*[]){"opened", lib.laplace_library_version()});
}

static void need_library(void) {
  if (!opened) Rf_error("the compiled library is not open");
}

/* ---------------------------------------------------------------- errors */

static SEXP named_list(int count, const char* const* names) {
  SEXP out = PROTECT(Rf_allocVector(VECSXP, count));
  Rf_setAttrib(out, R_NamesSymbol, texts(count, names));
  UNPROTECT(1);
  return out;
}

/* The errors that the last function of the library left, as a list of class `library_errors`; `code` is a name. To be called before any other
 * function of the library that returns a code. */
static SEXP library_errors(int code) {
  static const char* const names[] = {"code", "sentence", "remedy", "parameter", "term", "column", "level", "unit", "data", "row"};
  const int count = lib.laplace_error_count();
  SEXP out = PROTECT(Rf_allocVector(VECSXP, count ? count : 1));
  Rf_setAttrib(out, R_ClassSymbol, Rf_mkString("library_errors"));
  for (int i = 0; i < LENGTH(out); ++i) {
    laplace_error e = {code, "", lib.laplace_last_error(), "", "", "", "", "", 0};
    if (count) lib.laplace_error_at(i, &e);
    SEXP one = named_list(10, names);
    SET_VECTOR_ELT(out, i, one);
    char number[24];
    snprintf(number, sizeof number, "number_%d", e.code);
    const char* const name = lib.laplace_error_name(e.code); /* empty for a code that this library does not know */
    SET_VECTOR_ELT(one, 0, Rf_mkString(*name ? name : number));
    const char* const parts[] = {e.sentence, e.remedy, e.parameter, e.term, e.column, e.level, count ? lib.laplace_error_unit(i) : "",
                                 count ? lib.laplace_error_data(i) : "{}"};
    for (int k = 0; k < 8; ++k) SET_VECTOR_ELT(one, k + 1, texts(1, parts + k));
    SET_VECTOR_ELT(one, 9, Rf_ScalarReal((double)e.row));
  }
  UNPROTECT(1);
  return out;
}

/* ---------------------------------------------------------------- tables */

/* An empty external pointer. What the library makes is put in it at once. */
static SEXP pointer_with(R_CFinalizer_t finalizer) {
  SEXP pointer = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(pointer, finalizer, TRUE);
  UNPROTECT(1);
  return pointer;
}

static void free_tables(SEXP pointer) {
  laplace_tables* tables = R_ExternalPtrAddr(pointer);
  if (tables) lib.laplace_tables_free(tables);
  R_ClearExternalPtr(pointer);
}

static SEXP column_values(const laplace_column* column, int64_t rows) {
  if (column->numbers) {
    SEXP out = Rf_allocVector(REALSXP, rows);
    double* to = REAL(out);
    for (int64_t i = 0; i < rows; ++i) to[i] = ISNAN(column->numbers[i]) ? NA_REAL : column->numbers[i];
    return out;
  }
  SEXP out = PROTECT(Rf_allocVector(STRSXP, rows));
  for (int64_t i = 0; i < rows; ++i) SET_STRING_ELT(out, i, text(column->texts[i]));
  UNPROTECT(1);
  return out;
}

static SEXP data_frame(const laplace_tables* tables, int table, const laplace_table_info* info) {
  if (info->rows > INT_MAX) Rf_error("a table of the library has more rows than a data frame can have");
  const int columns = (int)info->columns;
  SEXP out = PROTECT(Rf_allocVector(VECSXP, columns)), names = PROTECT(Rf_allocVector(STRSXP, columns));
  for (int j = 0; j < columns; ++j) {
    laplace_column column;
    lib.laplace_table_column(tables, table, j, &column);
    SET_STRING_ELT(names, j, text(column.name));
    SET_VECTOR_ELT(out, j, column_values(&column, info->rows));
  }
  Rf_setAttrib(out, R_NamesSymbol, names);
  SEXP rows = PROTECT(Rf_allocVector(INTSXP, 2)); /* the short form of the row names 1, 2, ... */
  INTEGER(rows)[0] = NA_INTEGER;
  INTEGER(rows)[1] = -(int)info->rows;
  Rf_setAttrib(out, R_RowNamesSymbol, rows);
  Rf_setAttrib(out, R_ClassSymbol, Rf_mkString("data.frame"));
  UNPROTECT(3);
  return out;
}

/* The tables in `pointer` as a list of data frames with their names. The tables are freed. */
static SEXP data_frames(SEXP pointer) {
  const laplace_tables* tables = R_ExternalPtrAddr(pointer);
  const int count = lib.laplace_tables_count(tables);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, count)), names = PROTECT(Rf_allocVector(STRSXP, count));
  for (int i = 0; i < count; ++i) {
    laplace_table_info info;
    lib.laplace_table_describe(tables, i, &info);
    SET_STRING_ELT(names, i, text(info.name));
    SET_VECTOR_ELT(out, i, data_frame(tables, i, &info));
  }
  Rf_setAttrib(out, R_NamesSymbol, names);
  free_tables(pointer);
  UNPROTECT(2);
  return out;
}

SEXP library_catalogue(void) {
  need_library();
  SEXP pointer = PROTECT(pointer_with(free_tables));
  laplace_tables* tables = NULL;
  const int code = lib.laplace_catalogue(&tables);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = code ? library_errors(code) : data_frames(pointer);
  UNPROTECT(1);
  return out;
}

/* ---------------------------------------------------------------- data */

static void free_data(SEXP pointer) {
  laplace_data* data = R_ExternalPtrAddr(pointer);
  if (data) lib.laplace_data_free(data);
  R_ClearExternalPtr(pointer);
}

static const char** utf8(SEXP texts) {
  if (texts == R_NilValue) return NULL;
  const R_xlen_t n = XLENGTH(texts);
  const char** out = (const char**)R_alloc(n, sizeof(const char*));
  for (R_xlen_t i = 0; i < n; ++i) out[i] = Rf_translateCharUTF8(STRING_ELT(texts, i));
  return out;
}

static laplace_array numbers(SEXP x) {
  if (TYPEOF(x) == REALSXP) return (laplace_array){REAL_RO(x), LAPLACE_FLOAT64, XLENGTH(x), sizeof(double)};
  if (TYPEOF(x) == INTSXP) return (laplace_array){INTEGER_RO(x), LAPLACE_INT32, XLENGTH(x), sizeof(int)};
  Rf_error("a column is neither numbers nor a factor");
}

static laplace_matrix dense(SEXP x) {
  const laplace_array a = numbers(x);
  const int* dim = INTEGER_RO(Rf_getAttrib(x, R_DimSymbol));
  const int64_t rows = dim[0];
  return (laplace_matrix){a.data, a.element, rows, dim[1], a.stride, rows * a.stride};
}

static laplace_sparse sparse(SEXP x) {
  const int* dim = INTEGER_RO(R_do_slot(x, Rf_install("Dim")));
  return (laplace_sparse){
    LAPLACE_COMPRESSED_COLUMNS,
    dim[0],
    dim[1],
    numbers(R_do_slot(x, Rf_install("p"))),
    numbers(R_do_slot(x, Rf_install("i"))),
    numbers(R_do_slot(x, Rf_install("x")))
  };
}

static SEXP names_of(SEXP dimnames, int which) {
  return dimnames == R_NilValue ? R_NilValue : VECTOR_ELT(dimnames, which);
}

static int add_column(laplace_data* data, const char* name, SEXP x) {
  if (Rf_inherits(x, "dgCMatrix")) {
    const laplace_sparse m = sparse(x);
    SEXP names = names_of(R_do_slot(x, Rf_install("Dimnames")), 1);
    return lib.laplace_data_add_sparse_matrix(data, name, &m, utf8(names), Rf_length(names));
  }
  if (Rf_isFactor(x)) {
    const laplace_array codes = numbers(x);
    SEXP labels = Rf_getAttrib(x, R_LevelsSymbol);
    return lib.laplace_data_add_factor(data, name, &codes, 1, utf8(labels), Rf_length(labels));
  }
  if (Rf_isMatrix(x)) {
    const laplace_matrix m = dense(x);
    SEXP names = names_of(Rf_getAttrib(x, R_DimNamesSymbol), 1);
    return lib.laplace_data_add_matrix(data, name, &m, utf8(names), Rf_length(names));
  }
  const laplace_array a = numbers(x);
  return lib.laplace_data_add_column(data, name, &a);
}

static int add_matrix_apart(laplace_data* data, const char* name, SEXP x) {
  const laplace_matrix m = dense(x);
  SEXP labels = names_of(Rf_getAttrib(x, R_DimNamesSymbol), 0);
  return lib.laplace_data_add_auxiliary_matrix(data, name, &m, utf8(labels), Rf_length(labels));
}

static int fill_data(laplace_data* data, SEXP columns, SEXP matrices) {
  const char** names = utf8(Rf_getAttrib(columns, R_NamesSymbol));
  for (R_xlen_t i = 0; i < XLENGTH(columns); ++i) {
    const int code = add_column(data, names ? names[i] : "", VECTOR_ELT(columns, i));
    if (code) return code;
  }
  names = utf8(Rf_getAttrib(matrices, R_NamesSymbol));
  for (R_xlen_t i = 0; i < XLENGTH(matrices); ++i) {
    const int code = add_matrix_apart(data, names ? names[i] : "", VECTOR_ELT(matrices, i));
    if (code) return code;
  }
  return 0;
}

/* Puts the data in `pointer`, whose finalizer is free_data(). The library keeps the addresses of the vectors of R, which
 * stay in place because the data live only in one call from R. */
static int make_data(SEXP pointer, SEXP columns, SEXP matrices) {
  laplace_data* data = NULL;
  const int code = lib.laplace_data_create(&data);
  R_SetExternalPtrAddr(pointer, data);
  return code ? code : fill_data(data, columns, matrices);
}

SEXP check_data(SEXP columns, SEXP matrices) {
  need_library();
  SEXP pointer = PROTECT(pointer_with(free_data));
  const int code = make_data(pointer, columns, matrices);
  SEXP out = PROTECT(code ? library_errors(code) : R_NilValue);
  free_data(pointer);
  UNPROTECT(2);
  return out;
}

/* ---------------------------------------------------------------- fits */

static void free_fit(SEXP pointer) {
  laplace_fitted* fit = R_ExternalPtrAddr(pointer);
  if (fit) lib.laplace_fitted_free(fit);
  R_ClearExternalPtr(pointer);
}

/* A fitted model in R is a raw vector whose bytes, those of laplace_fitted_to_bytes(), are made only when R asks for them:
 * so saveRDS() writes a plain raw vector, and a fit that is not saved costs nothing. Its first datum is the external
 * pointer, the second the bytes once they are made. */
static R_altrep_class_t fitted_vector;

static const laplace_fitted* fitted_of(SEXP x) {
  return R_altrep_inherits(x, fitted_vector) ? R_ExternalPtrAddr(R_altrep_data1(x)) : NULL;
}

static R_xlen_t fitted_length(SEXP x) {
  int64_t size = 0;
  if (R_altrep_data2(x) != R_NilValue) return XLENGTH(R_altrep_data2(x));
  if (lib.laplace_fitted_to_bytes(fitted_of(x), NULL, 0, &size)) Rf_error("%s", lib.laplace_last_error());
  return (R_xlen_t)size;
}

static void* fitted_bytes(SEXP x, Rboolean writable) {
  (void)writable;
  if (R_altrep_data2(x) == R_NilValue) {
    int64_t size = fitted_length(x);
    SEXP bytes = PROTECT(Rf_allocVector(RAWSXP, size));
    if (lib.laplace_fitted_to_bytes(fitted_of(x), RAW(bytes), size, &size)) Rf_error("%s", lib.laplace_last_error());
    R_set_altrep_data2(x, bytes); /* ponytail: the copy stays after a save; free it if the memory is ever missed */
    UNPROTECT(1);
  }
  return RAW(R_altrep_data2(x));
}

/* The fitted model of a raw vector that was saved, or the errors of the library. */
SEXP read_fit(SEXP bytes) {
  need_library();
  SEXP pointer = PROTECT(pointer_with(free_fit));
  laplace_fitted* fit = NULL;
  const int code = lib.laplace_fitted_from_bytes(RAW_RO(bytes), XLENGTH(bytes), &fit);
  R_SetExternalPtrAddr(pointer, fit);
  SEXP out = code ? library_errors(code) : R_new_altrep(fitted_vector, pointer, R_NilValue);
  UNPROTECT(1);
  return out;
}

/* What the function of R answers: go on, stop and keep the fitted model as it is, or leave without it. */
enum { GO_ON = 0, STOP = 1, LEAVE = 2 };

typedef struct {
  SEXP report;            /* the function of R */
  int every;              /* whether it is called after every step, and not ten times a second */
  double next;            /* the time of its next call, in seconds from the start */
  const laplace_progress* now;
  int answer;
  int criterion_steps;
  int64_t searches;
  double seconds;
} watcher;

static SEXP state_of(const laplace_progress* now) {
  static const char* const names[] = {"phase", "iteration", "coefficient_searches", "value", "decrement", "elapsed_seconds"};
  SEXP out = PROTECT(named_list(6, names));
  SET_VECTOR_ELT(out, 0, Rf_mkString(
    now->phase == LAPLACE_CRITERION_SEARCH ? "criterion" : now->phase == LAPLACE_COEFFICIENT_SEARCH ? "coefficients" : "break-points"
  ));
  SET_VECTOR_ELT(out, 1, Rf_ScalarInteger(now->iteration));
  SET_VECTOR_ELT(out, 2, Rf_ScalarReal((double)now->coefficient_searches));
  SET_VECTOR_ELT(out, 3, Rf_ScalarReal(now->value));
  SET_VECTOR_ELT(out, 4, Rf_ScalarReal(ISNAN(now->decrement) ? NA_REAL : now->decrement));
  SET_VECTOR_ELT(out, 5, Rf_ScalarReal(now->elapsed_seconds));
  UNPROTECT(1);
  return out;
}

static void call_report(void* user) {
  watcher* w = user;
  R_CheckUserInterrupt();
  SEXP call = PROTECT(Rf_lang2(w->report, state_of(w->now)));
  w->answer = Rf_asInteger(Rf_eval(call, R_BaseEnv));
  UNPROTECT(1);
}

/* The library calls it after each step. No jump of R may cross the code of the library: R_ToplevelExec() ends it here, and
 * a jump that the function of R did not catch is an interrupt. */
static int watch(const laplace_progress* now, void* user) {
  watcher* w = user;
  w->criterion_steps += now->phase == LAPLACE_CRITERION_SEARCH;
  w->searches = now->coefficient_searches;
  w->seconds = now->elapsed_seconds;
  if (w->answer == GO_ON && (w->every || now->elapsed_seconds >= w->next)) {
    w->now = now;
    if (!R_ToplevelExec(call_report, w)) w->answer = LEAVE;
    w->next = now->elapsed_seconds + 0.1;
  }
  return w->answer;
}

/* Fits a model. The answer has `fit`, the fitted model, the errors of the library or NULL when the user left; `answer`, the
 * last one of `report`; and how far the fit went. */
SEXP fit_model(SEXP description, SEXP columns, SEXP matrices, SEXP options, SEXP report, SEXP every) {
  static const char* const names[] = {"fit", "answer", "criterion_steps", "coefficient_searches", "elapsed_seconds"};
  need_library();
  SEXP out = PROTECT(named_list(5, names));
  SEXP data = PROTECT(pointer_with(free_data)), pointer = PROTECT(pointer_with(free_fit));
  const char* model = Rf_translateCharUTF8(STRING_ELT(description, 0));
  const char* how = Rf_translateCharUTF8(STRING_ELT(options, 0));
  watcher w = {.report = report, .every = Rf_asLogical(every), .next = 0.1};
  laplace_fitted* fit = NULL;
  int code = make_data(data, columns, matrices);
  if (!code) code = lib.laplace_fit(model, R_ExternalPtrAddr(data), how, watch, &w, &fit);
  R_SetExternalPtrAddr(pointer, fit);
  if (w.answer == LEAVE) {
    free_fit(pointer);
  } else {
    SET_VECTOR_ELT(out, 0, code ? library_errors(code) : R_new_altrep(fitted_vector, pointer, R_NilValue));
  }
  free_data(data);
  SET_VECTOR_ELT(out, 1, Rf_ScalarInteger(w.answer));
  SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(w.criterion_steps));
  SET_VECTOR_ELT(out, 3, Rf_ScalarReal((double)w.searches));
  SET_VECTOR_ELT(out, 4, Rf_ScalarReal(w.seconds));
  UNPROTECT(3);
  return out;
}

/* The plan of a fit, as a list of data frames, or the errors of the model. */
SEXP check_fit(SEXP description, SEXP columns, SEXP matrices, SEXP options) {
  need_library();
  SEXP data = PROTECT(pointer_with(free_data)), pointer = PROTECT(pointer_with(free_tables));
  const char* model = Rf_translateCharUTF8(STRING_ELT(description, 0));
  const char* how = Rf_translateCharUTF8(STRING_ELT(options, 0));
  laplace_tables* tables = NULL;
  int code = make_data(data, columns, matrices);
  if (!code) code = lib.laplace_check(model, R_ExternalPtrAddr(data), how, &tables);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = PROTECT(code ? library_errors(code) : data_frames(pointer));
  free_data(data);
  UNPROTECT(3);
  return out;
}

/* Draws the response of a model whose numbers are in `request`, as a list of data frames, or the errors of the model. */
SEXP simulate_model(SEXP description, SEXP columns, SEXP matrices, SEXP request) {
  need_library();
  SEXP data = PROTECT(pointer_with(free_data)), pointer = PROTECT(pointer_with(free_tables));
  const char* model = Rf_translateCharUTF8(STRING_ELT(description, 0));
  const char* how = Rf_translateCharUTF8(STRING_ELT(request, 0));
  laplace_tables* tables = NULL;
  int code = make_data(data, columns, matrices);
  if (!code) code = lib.laplace_simulate(model, R_ExternalPtrAddr(data), how, &tables);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = PROTECT(code ? library_errors(code) : data_frames(pointer));
  free_data(data);
  UNPROTECT(3);
  return out;
}

/* Asks `request` of the fitted models in the list `fits`. `columns` is NULL for a question that reads no data. The answer is
 * a list of data frames, the errors of the library, or NULL when one of them is a saved one, for read_fit(). `report` is called
 * as in fit_model(), about ten times a second in a question that makes fits; FALSE is the answer when the user left. */
SEXP query_fits(SEXP fits, SEXP request, SEXP columns, SEXP matrices, SEXP report) {
  need_library();
  const int count = Rf_length(fits);
  const laplace_fitted** list = (const laplace_fitted**)R_alloc(count, sizeof *list);
  for (int i = 0; i < count; ++i)
    if (!(list[i] = fitted_of(VECTOR_ELT(fits, i)))) return R_NilValue;
  SEXP data = PROTECT(pointer_with(free_data)), pointer = PROTECT(pointer_with(free_tables));
  const char* question = Rf_translateCharUTF8(STRING_ELT(request, 0));
  watcher w = {.report = report, .next = 0.1};
  laplace_tables* tables = NULL;
  int code = columns == R_NilValue ? 0 : make_data(data, columns, matrices);
  if (!code) code = lib.laplace_query(list, count, question, R_ExternalPtrAddr(data), watch, &w, &tables);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = PROTECT(w.answer == LEAVE ? Rf_ScalarLogical(0) : code ? library_errors(code) : data_frames(pointer));
  free_data(data);
  UNPROTECT(3);
  return out;
}

/* ---------------------------------------------------------------- start */

/* Starts the library with a number of threads, 0 for its own choice, and gives the number with which it runs. */
SEXP start_library(SEXP threads) {
  need_library();
  const int code = lib.laplace_start(Rf_asInteger(threads));
  return code ? library_errors(code) : Rf_ScalarInteger(lib.laplace_threads());
}

/* The tables that a function of the library makes from one text. */
static SEXP tables_from(int (*make)(const char*, laplace_tables**), SEXP text) {
  SEXP pointer = PROTECT(pointer_with(free_tables));
  laplace_tables* tables = NULL;
  const int code = make(Rf_translateCharUTF8(STRING_ELT(text, 0)), &tables);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = code ? library_errors(code) : data_frames(pointer);
  UNPROTECT(1);
  return out;
}

/* Adds the forms of a library of compiled laws: a list of data frames, with a sentence for each form. */
SEXP load_laws(SEXP file) {
  need_library();
  return tables_from(lib.laplace_load_laws, file);
}

/* What such a library holds, without loading it. */
SEXP read_law_library(SEXP file) {
  need_library();
  return tables_from(lib.laplace_read_law_library, file);
}

/* The C++ source of a unit of compiled laws. */
SEXP law_unit_source(SEXP unit) {
  need_library();
  return tables_from(lib.laplace_law_unit_source, unit);
}

/* The units that a model needs and the library lacks, from its description alone. */
SEXP units_to_compile(SEXP description) {
  need_library();
  return tables_from(lib.laplace_units_to_compile, description);
}

/* The name of each check goes to a file before the check is made, so that it can be read after a law that stops the process. */
static void write_step(const char* check, void* steps) {
  fprintf((FILE*)steps, "%s\n", check);
  fflush((FILE*)steps);
}

/* Compares the functions of each law of a file with one another, in a process that is made for it. */
SEXP check_law_library(SEXP file, SEXP steps) {
  need_library();
  SEXP pointer = PROTECT(pointer_with(free_tables));
  laplace_tables* tables = NULL;
  const char* const path = Rf_translateCharUTF8(STRING_ELT(file, 0));
  FILE* const names = fopen(CHAR(STRING_ELT(steps, 0)), "w");
  const int code = lib.laplace_check_law_library(path, names ? write_step : NULL, names, &tables);
  if (names) fclose(names);
  R_SetExternalPtrAddr(pointer, tables);
  SEXP out = code ? library_errors(code) : data_frames(pointer);
  UNPROTECT(1);
  return out;
}

/* ---------------------------------------------------------------- registration */

static const R_CallMethodDef entries[] = {{"open_library", (DL_FUNC)&open_library, 1},
                                          {"library_catalogue", (DL_FUNC)&library_catalogue, 0},
                                          {"check_data", (DL_FUNC)&check_data, 2},
                                          {"check_fit", (DL_FUNC)&check_fit, 4},
                                          {"fit_model", (DL_FUNC)&fit_model, 6},
                                          {"query_fits", (DL_FUNC)&query_fits, 5},
                                          {"simulate_model", (DL_FUNC)&simulate_model, 4},
                                          {"read_fit", (DL_FUNC)&read_fit, 1},
                                          {"start_library", (DL_FUNC)&start_library, 1},
                                          {"load_laws", (DL_FUNC)&load_laws, 1},
                                          {"read_law_library", (DL_FUNC)&read_law_library, 1},
                                          {"law_unit_source", (DL_FUNC)&law_unit_source, 1},
                                          {"check_law_library", (DL_FUNC)&check_law_library, 2},
                                          {"units_to_compile", (DL_FUNC)&units_to_compile, 1},
                                          {NULL, NULL, 0}};

void R_init_laplace(DllInfo* dll) {
  fitted_vector = R_make_altraw_class("fitted_model", "laplace", dll);
  R_set_altrep_Length_method(fitted_vector, fitted_length);
  R_set_altvec_Dataptr_method(fitted_vector, fitted_bytes);
  R_registerRoutines(dll, NULL, entries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
