/* The C interface of Laplace: one header for C99, C++ and every language that can call C, over the shared library
 * laplace_cpu or laplace_gpu.
 *
 * Every function that returns a code returns 0 when it succeeds, and lets no C++ exception out. Texts are UTF-8 and end
 * with a zero. What a function gives through an `out` argument belongs to the caller, who frees it with the _free
 * function of its type; on an error it is set to null.
 */
#ifndef LAPLACE_C_LAPLACE_H
#define LAPLACE_C_LAPLACE_H

#include <stdint.h>

/** \ingroup c_interface
 * \brief Marks the functions of the shared library. A program that uses the library defines nothing. */
#if defined(LAPLACE_DOXYGEN)
#define LAPLACE_C_API
#elif defined(_WIN32) && defined(LAPLACE_C_BUILD)
#define LAPLACE_C_API __declspec(dllexport)
#elif defined(_WIN32)
#define LAPLACE_C_API __declspec(dllimport)
#elif defined(__GNUC__)
#define LAPLACE_C_API __attribute__((visibility("default")))
#else
#define LAPLACE_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- versions */

/** \ingroup c_interface
 * \brief The version of this header. It changes when a function or a struct of the header changes or goes, and not when
 * a function is added. */
#define LAPLACE_INTERFACE_VERSION 1

/** \ingroup c_interface
 * \brief Where a library computes. */
enum laplace_device_kind {
  LAPLACE_CPU = 0, /**< on the processor */
  LAPLACE_GPU = 1  /**< on the graphics card */
};

/** \ingroup c_interface
 * \brief The interface version of the library. A program compares it with \ref LAPLACE_INTERFACE_VERSION, and goes on
 * only when the two are equal.
 * \return The version. */
LAPLACE_C_API int laplace_interface_version(void);

/** \ingroup c_interface
 * \brief The version of the library.
 * \return A text such as "0.0.1", which is never freed. */
LAPLACE_C_API const char* laplace_library_version(void);

/** \ingroup c_interface
 * \brief The newest format of the text of a description that the library knows.
 * \return The number of the format. */
LAPLACE_C_API int laplace_description_format(void);

/** \ingroup c_interface
 * \brief Where the library computes. It never computes elsewhere.
 * \return A \ref laplace_device_kind. */
LAPLACE_C_API int laplace_device(void);

/* ---------------------------------------------------------------- errors */

/** \ingroup c_interface
 * \brief The codes of the errors. The numbers are stable. Those up to 199 are the codes of
 * laplace::model::model_error_code, under the same names; those from 200 belong to the C interface. */
enum laplace_error_code {
  LAPLACE_OK = 0,                        /**< no error */
  LAPLACE_EMPTY_NAME = 1,                /**< a column was given the empty name */
  LAPLACE_DUPLICATE_NAME = 2,            /**< the name is taken */
  LAPLACE_UNKNOWN_NAME = 3,              /**< nothing has the name */
  LAPLACE_LENGTH_MISMATCH = 4,           /**< two lengths that must agree differ */
  LAPLACE_WRONG_KIND = 5,                /**< the column is of another kind than is needed */
  LAPLACE_WRONG_ELEMENT_TYPE = 6,        /**< floating numbers where integers are needed */
  LAPLACE_INVALID_SHAPE = 7,             /**< a negative length, a null address, a wrong count */
  LAPLACE_INVALID_CODE = 8,              /**< a code of a factor has no label */
  LAPLACE_DUPLICATE_LABEL = 9,           /**< a label appears twice */
  LAPLACE_UNKNOWN_LABEL = 10,            /**< no row of an auxiliary matrix has the label */
  LAPLACE_INVALID_SPARSE_STRUCTURE = 11, /**< the offsets or the indices do not describe a matrix */
  LAPLACE_MISSING_VALUE = 12,            /**< a value is missing where all are needed */
  LAPLACE_INEXACT_INTEGER = 13,          /**< a 64-bit integer that no double holds exactly */
  LAPLACE_INVALID_NUMBER = 100,          /**< a number of a description is out of its range */
  LAPLACE_CONTRADICTORY_STATEMENT = 101, /**< a property that excludes another */
  LAPLACE_MISSING_STATEMENT = 102,       /**< a description needs something that was not given */
  LAPLACE_NOT_APPLICABLE = 103,          /**< the object does not have what is asked of it */
  LAPLACE_OUTSIDE_SUPPORT = 104,         /**< a value of the response that its law cannot take */
  LAPLACE_BOUNDS_OUT_OF_ORDER = 105,     /**< the lower end of an interval is not below the upper one */
  LAPLACE_CYCLIC_DEFINITION = 106,       /**< parts of a model read each other in a circle */
  LAPLACE_CAPACITY_EXCEEDED = 107,       /**< the model needs more of something than the engine holds */
  LAPLACE_UNSUPPORTED_COMBINATION = 108, /**< two parts that cannot be fitted together in this version */
  LAPLACE_NOT_CONSTANT_IN_LEVEL = 109,   /**< a column that must have one value within a level has several */
  LAPLACE_REPEATED_POSITION = 110,       /**< two rows have the same position in an order */
  LAPLACE_NOT_IDENTIFIED = 111,          /**< coefficients that no data can tell apart */
  LAPLACE_NOT_COMPILED = 112,            /**< the library does not hold the kernels of the law in the form asked */
  LAPLACE_INTERNAL_ERROR = 113,          /**< a failure that the checks should have prevented */
  LAPLACE_INVALID_FORMULA = 114,         /**< a formula cannot be read or differentiated */
  LAPLACE_LIBRARY_NOT_LOADED = 116,      /**< a file is not a library of compiled laws, or the system does not load it */
  LAPLACE_INCOMPATIBLE_LIBRARY = 117,    /**< a library of compiled laws was built otherwise than this library */
  LAPLACE_INVALID_TEXT = 118,            /**< a text that is not of the form that the function reads */
  LAPLACE_INVALID_FILE = 119,            /**< a file or its bytes are not a fitted model, or it cannot be read or written */
  LAPLACE_LAW_CHECK_FAILED = 120,        /**< two functions of a law that a user wrote disagree */
  LAPLACE_OUT_OF_MEMORY = 201,           /**< the memory is not enough */
  LAPLACE_INVALID_ARGUMENT = 202,        /**< a null pointer, or a number out of its range */
  LAPLACE_NOT_STARTED = 203,             /**< a function that computes was called before laplace_start() */
  LAPLACE_BUSY = 204,                    /**< a function that computes was called by a progress function */
  LAPLACE_OTHER_START = 205,             /**< the library runs, and its number of threads cannot change: in a process copied by fork, in a parallel region, or in a library without OpenMP */
  LAPLACE_STOPPED = 206                  /**< the progress function stopped a question, or a fit before the choice among candidate values */
};

/** \ingroup c_interface
 * \brief One error. A text that does not apply is empty, and never null. */
typedef struct laplace_error {
  int code;              /**< a \ref laplace_error_code */
  const char* text;      /**< the sentence and the remedy together */
  const char* sentence;  /**< what is wrong */
  const char* remedy;    /**< what to do about it */
  const char* parameter; /**< the parameter of the law */
  const char* term;      /**< the identifier of the term */
  const char* column;    /**< the column of the data */
  const char* level;     /**< the label of the level */
  int64_t row;           /**< the row, counted from one; 0: none */
} laplace_error;

/** \ingroup c_interface
 * \brief The text of the last error of the calling thread.
 * \return The text, empty when the last function that returns a code succeeded. It is valid until the next such function
 * of the same thread. */
LAPLACE_C_API const char* laplace_last_error(void);

/** \ingroup c_interface
 * \brief The number of errors that the last function that returns a code found, in the calling thread. The checks of a
 * model find all its errors at once.
 * \return The number; 0 after a success. */
LAPLACE_C_API int laplace_error_count(void);

/** \ingroup c_interface
 * \brief One of the errors of the calling thread. This function leaves them as they are, also when it fails.
 * \param index Which one, from zero.
 * \param out The error. Its texts are valid as long as that of laplace_last_error().
 * \return 0, or `LAPLACE_INVALID_ARGUMENT`. */
LAPLACE_C_API int laplace_error_at(int index, laplace_error* out);

/** \ingroup c_interface
 * \brief The unit to compile, when one of the errors of the calling thread is a law without the compiled form that is
 * asked (`LAPLACE_NOT_COMPILED`): a name of the list `LAPLACE_LAW_UNITS`. This function leaves the errors as they are.
 * \param index Which one, from zero.
 * \return The name, valid as long as the text of laplace_last_error(). Empty for the other errors, for a form that no
 * unit compiles and for an index that is not one of an error. */
LAPLACE_C_API const char* laplace_error_unit(int index);

/** \ingroup c_interface
 * \brief The facts of one of the errors of the calling thread as a JSON object, for a program that would otherwise read
 * them from its text. For `LAPLACE_NOT_COMPILED`: `missing_parts`, a list of codes. For `LAPLACE_CAPACITY_EXCEEDED`:
 * `counted`, a code, `needed` and `limit`, numbers, null when not known. The codes are in \ref model_error_codes. This
 * function leaves the errors as they are.
 * \param index From 0 to laplace_error_count() - 1.
 * \return The object, valid as long as the text of laplace_last_error(); `{}` for an error without facts and for an index
 * that is not one of an error. */
LAPLACE_C_API const char* laplace_error_data(int index);

/** \ingroup c_interface
 * \brief The name of a code, such as `unknown_name`. The names are stable, like the numbers.
 * \param code A \ref laplace_error_code.
 * \return The name; `ok` for 0, and an empty text for a number that is not a code. It is valid for the whole process. */
LAPLACE_C_API const char* laplace_error_name(int code);

/* ---------------------------------------------------------------- start */

/** \ingroup c_interface
 * \brief Starts the library, before the first function that computes, or changes its number of threads.
 *
 * A later call with 0 or with the same number does nothing. With another number the threads change, also those of the loaded
 * libraries of laws: the call waits for the end of what computes in another thread, and the fitted models stay valid. A
 * progress function cannot change the number (`LAPLACE_BUSY`). The library is never stopped and stays in memory until the
 * process ends.
 * \param threads The number of threads, at most 512. 0, at the first call: that of the environment variable
 * `KOKKOS_NUM_THREADS`, without it that of `OMP_NUM_THREADS`, and 1 without both.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_start(int threads);

/** \ingroup c_interface
 * \brief The number of threads with which the library runs.
 * \return The number; 0 before the start. */
LAPLACE_C_API int laplace_threads(void);

/* ---------------------------------------------------------------- data */

/** \ingroup c_interface
 * \brief The type of the numbers of an array. */
enum laplace_element {
  LAPLACE_FLOAT64 = 0, /**< `double` */
  LAPLACE_FLOAT32 = 1, /**< `float` */
  LAPLACE_INT32 = 2,   /**< signed integer of 32 bits */
  LAPLACE_INT64 = 3    /**< signed integer of 64 bits */
};

/** \ingroup c_interface
 * \brief An array of numbers in the memory of the caller. */
typedef struct laplace_array {
  const void* data; /**< the address of the first number; it need not be aligned */
  int element;      /**< a \ref laplace_element */
  int64_t length;   /**< how many numbers */
  int64_t stride;   /**< bytes from one number to the next; may be negative or zero */
} laplace_array;

/** \ingroup c_interface
 * \brief A dense matrix in the memory of the caller: entry (i, j) is `i * row_stride + j * column_stride` bytes after
 * `data`. */
typedef struct laplace_matrix {
  const void* data;      /**< the address of the first entry */
  int element;           /**< a \ref laplace_element */
  int64_t rows;          /**< number of rows */
  int64_t columns;       /**< number of columns */
  int64_t row_stride;    /**< bytes from one row to the next */
  int64_t column_stride; /**< bytes from one column to the next */
} laplace_matrix;

/** \ingroup c_interface
 * \brief The direction along which a sparse matrix is compressed. */
enum laplace_sparse_format {
  LAPLACE_COMPRESSED_ROWS = 0,   /**< the entries of a row are contiguous */
  LAPLACE_COMPRESSED_COLUMNS = 1 /**< the entries of a column are contiguous */
};

/** \ingroup c_interface
 * \brief A sparse matrix in the memory of the caller. */
typedef struct laplace_sparse {
  int format;            /**< a \ref laplace_sparse_format */
  int64_t rows;          /**< number of rows */
  int64_t columns;       /**< number of columns */
  laplace_array offsets; /**< integers: where each row (or column) starts, and the end of the last */
  laplace_array indices; /**< integers from zero: the column (or row) of each entry */
  laplace_array values;  /**< the entries */
} laplace_sparse;

/** \ingroup c_interface
 * \brief The data of a model: columns by name, and auxiliary matrices, which do not have a row for each observation.
 *
 * It holds addresses and not numbers: the arrays must stay where they are, unchanged, until laplace_data_free(). Names
 * and labels are copied. A missing number is a NaN. The checks are those of laplace::model::data_table. */
typedef struct laplace_data laplace_data;

/** \ingroup c_interface
 * \brief Makes data without columns.
 * \param out The data.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_create(laplace_data** out);

/** \ingroup c_interface
 * \brief Adds a column with one number for each row. The first column added fixes the number of rows.
 * \param data The data.
 * \param name The name.
 * \param values The numbers.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_column(laplace_data* data, const char* name, const laplace_array* values);

/** \ingroup c_interface
 * \brief Adds a factor.
 *
 * With `first_code` equal to 0 the codes are read in place, and a negative one is missing. Otherwise they are copied, and
 * every code below `first_code` is missing: with 1, the factors of R, whose missing code is the smallest integer.
 * \param data The data.
 * \param name The name.
 * \param codes The codes, integers.
 * \param first_code The code of the first label.
 * \param labels The labels.
 * \param label_count How many labels.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_factor(laplace_data* data, const char* name, const laplace_array* codes,
                                          int64_t first_code, const char* const* labels, int64_t label_count);

/** \ingroup c_interface
 * \brief Adds a dense matrix with one row for each row of the data.
 * \param data The data.
 * \param name The name.
 * \param values The matrix.
 * \param names The names of its columns, by which a model calls their coefficients; may be null when `name_count` is 0.
 * \param name_count How many names: 0, or one for each column.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_matrix(laplace_data* data, const char* name, const laplace_matrix* values,
                                          const char* const* names, int64_t name_count);

/** \ingroup c_interface
 * \brief Adds a sparse matrix with one row for each row of the data.
 * \param data The data.
 * \param name The name.
 * \param values The matrix.
 * \param names The names of its columns, by which a model calls their coefficients; may be null when `name_count` is 0.
 * \param name_count How many names: 0, or one for each column.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_sparse_matrix(laplace_data* data, const char* name, const laplace_sparse* values,
                                                 const char* const* names, int64_t name_count);

/** \ingroup c_interface
 * \brief Adds a dense auxiliary matrix, such as a penalty or a relationship between levels.
 * \param data The data.
 * \param name The name; the names of auxiliary matrices are apart from those of the columns.
 * \param values The matrix.
 * \param labels The labels of its rows; may be null when `label_count` is 0.
 * \param label_count How many labels; 0: none.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_auxiliary_matrix(laplace_data* data, const char* name, const laplace_matrix* values,
                                                    const char* const* labels, int64_t label_count);

/** \ingroup c_interface
 * \brief Adds a sparse auxiliary matrix.
 * \param data The data.
 * \param name The name; the names of auxiliary matrices are apart from those of the columns.
 * \param values The matrix.
 * \param labels The labels of its rows; may be null when `label_count` is 0.
 * \param label_count How many labels; 0: none.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_auxiliary_sparse_matrix(laplace_data* data, const char* name,
                                                           const laplace_sparse* values, const char* const* labels,
                                                           int64_t label_count);

/** \ingroup c_interface
 * \brief Frees the data, and not the arrays of the caller.
 * \param data The data; may be null. */
LAPLACE_C_API void laplace_data_free(laplace_data* data);

/* ---------------------------------------------------------------- tables */

/** \ingroup c_interface
 * \brief Results: one or more tables with a name, each with columns of numbers or of texts. */
typedef struct laplace_tables laplace_tables;

/** \ingroup c_interface
 * \brief What a table is. */
typedef struct laplace_table_info {
  const char* name; /**< its name */
  int64_t rows;     /**< number of rows */
  int64_t columns;  /**< number of columns */
} laplace_table_info;

/** \ingroup c_interface
 * \brief A column of a table: one of `numbers` and `texts` is null. */
typedef struct laplace_column {
  const char* name;         /**< its name */
  const double* numbers;    /**< the numbers, one for each row; NaN: the number does not exist */
  const char* const* texts; /**< the texts, one for each row */
} laplace_column;

/** \ingroup c_interface
 * \brief The number of tables.
 * \param tables The tables.
 * \return The number; 0 for a null pointer. */
LAPLACE_C_API int laplace_tables_count(const laplace_tables* tables);

/** \ingroup c_interface
 * \brief The name and the size of a table.
 * \param tables The tables.
 * \param table Which one, from zero.
 * \param out The answer, valid until the tables are freed.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_table_describe(const laplace_tables* tables, int table, laplace_table_info* out);

/** \ingroup c_interface
 * \brief A column of a table.
 * \param tables The tables.
 * \param table Which table, from zero.
 * \param column Which column, from zero.
 * \param out The answer, valid until the tables are freed.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_table_column(const laplace_tables* tables, int table, int64_t column, laplace_column* out);

/** \ingroup c_interface
 * \brief Frees the tables.
 * \param tables The tables; may be null. */
LAPLACE_C_API void laplace_tables_free(laplace_tables* tables);

/** \ingroup c_interface
 * \brief What the library knows by name: the laws in the tables `laws`, `parameters`, `data_fields` and `forms`, the maps that
 * a link can be in `maps`, and the functions that a formula can use in `formula_functions`.
 *
 * It needs no start.
 * \param out The tables.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_catalogue(laplace_tables** out);

/** \ingroup c_interface
 * \brief Loads a library of compiled laws, which the CMake target `laplace_law_plugin` makes, and adds its forms to the
 * catalogue. Every function finds them from then on.
 *
 * All the forms of the library are added or none. A library that was loaded stays in memory until the process ends, and
 * loading its file again changes nothing and gives the first answer. Loading runs the code of the file. It needs
 * laplace_start(), and no other thread may use the functions of this header until it returns.
 * \param file The path of the library, in UTF-8. A relative one starts from the current directory; no other directory is
 * searched.
 * \param out A table `forms` with the column `text`: a sentence for each form of the library. May be null.
 * \return 0 or a code: `LAPLACE_LIBRARY_NOT_LOADED` when there is no such file or it is not a library of compiled laws,
 * `LAPLACE_INCOMPATIBLE_LIBRARY` when it was built with other headers of Laplace, another compiler or another Kokkos,
 * `LAPLACE_DUPLICATE_NAME` when the catalogue has one of its forms already. */
LAPLACE_C_API int laplace_load_laws(const char* file, laplace_tables** out);

/** \ingroup c_interface
 * \brief Reads what a library of compiled laws holds, without loading it: none of its code runs.
 *
 * It needs no start. A library that was built for another version of Laplace is an answer, not an error.
 * \param file The path of the library, as for laplace_load_laws().
 * \param out Three tables. `library` has one row: `file`, the absolute path, and `matches`, whether laplace_load_laws()
 * accepts its build. `build` has the columns `name`, `in_library` and `in_program`: how it was built, beside this library.
 * `forms` has the column `form`: the name of each unit that it holds, or what a source file of the user gave to a macro.
 * \return 0 or a code: `LAPLACE_LIBRARY_NOT_LOADED` when there is no such file or it is not a library of compiled laws. */
LAPLACE_C_API int laplace_read_law_library(const char* file, laplace_tables** out);

/** \ingroup c_interface
 * \brief A function that is called with the name of a check, in words, before it is made. It must return, and call no
 * function of this header that computes. */
typedef void (*laplace_law_check_function)(const char* check, void* user);

/** \ingroup c_interface
 * \brief Loads a library of compiled laws and compares the functions of each law with one another.
 *
 * For a law that a user wrote. The library must have been compiled with `-DLAPLACE_CHECK_LAWS`. A wrong law can end the
 * process or never return, and the file stays open until the process ends: call this in a process of its own, which `step`
 * tells how far it is. It needs laplace_start().
 * \param file The path of the library, as for laplace_load_laws().
 * \param step Called before each check; may be null.
 * \param user Given to `step`.
 * \param out A table `checks` with one row for each check that did not fail and the columns `law`, `check`, `passed`, 0
 * when it could not be made, and `reason`, which then says why. May be null.
 * \return 0 or a code: `LAPLACE_LAW_CHECK_FAILED` at the first check that fails, whose text has the values and the two
 * numbers; those of laplace_load_laws(); `LAPLACE_NOT_APPLICABLE` when the library was compiled without the checks, or was
 * loaded before. */
LAPLACE_C_API int laplace_check_law_library(const char* file, laplace_law_check_function step, void* user,
                                            laplace_tables** out);

/** \ingroup c_interface
 * \brief The C++ source file of a unit of compiled laws, to be compiled with the kit that the CMake target `laplace_law_kit`
 * makes, and loaded by laplace_load_laws().
 *
 * It needs no start, and compiles nothing.
 * \param unit The name of the unit, as laplace_error_unit() gives it.
 * \param out A table `source` with the columns `unit` and `text`, and one row.
 * \return 0 or a code: `LAPLACE_UNKNOWN_NAME` when there is no such unit, `LAPLACE_NOT_APPLICABLE` for the kind
 * `breakpoint`, which no library adds. */
LAPLACE_C_API int laplace_law_unit_source(const char* unit, laplace_tables** out);

/* ---------------------------------------------------------------- fits */

/** \ingroup c_interface
 * \brief Which search made a step. */
enum laplace_fit_phase {
  LAPLACE_CRITERION_SEARCH = 0,     /**< over the numbers on the criterion */
  LAPLACE_COEFFICIENT_SEARCH = 1,   /**< over the coefficients, with those numbers fixed */
  LAPLACE_BREAK_POINT_STARTS = 2,   /**< with a break-point term: the search with few points from every start */
  LAPLACE_BREAK_POINT_SEARCH = 3,   /**< the searches from the best starts, with more points */
  LAPLACE_BREAK_POINT_CHECK = 4,    /**< the search with other points */
  LAPLACE_BREAK_POINT_LIMITS = 5,   /**< the hyperparameters whose likelihood may level off */
  LAPLACE_BREAK_POINT_INTERVALS = 6, /**< the intervals of the average positions */
  LAPLACE_BREAK_POINT_PLACES = 7,    /**< with places common to all the rows: the search for them */
  LAPLACE_BREAK_POINT_SAMPLES = 8    /**< break_point_test(): the simulated responses, each fitted again */
};

/** \ingroup c_interface
 * \brief Where a fit is, after a step of a search. */
typedef struct laplace_progress {
  int phase;                    /**< a \ref laplace_fit_phase */
  int iteration;                /**< the step in that search, from one */
  int64_t coefficient_searches; /**< the searches over the coefficients that have made a step so far */
  double value;                 /**< the function that the search minimizes */
  double decrement;             /**< the decrease that one more step predicts; NaN: not known */
  double elapsed_seconds;       /**< since the function was called */
  int fit;                      /**< which fit is in progress, from one, of a question or of a choice among candidate values */
  int fits;                     /**< how many fits there are; 0: not known. In laplace_fit() 1 without candidate values */
} laplace_progress;

/** \ingroup c_interface
 * \brief A function that is called after each step, on the thread that called the library.
 *
 * It must return, and not jump out nor throw an exception. It may call the functions that do not compute; one that
 * computes is refused with `LAPLACE_BUSY`.
 * \param now Where the fit is; valid during the call.
 * \param user The address given with the function.
 * \return 0 to go on; any other number to stop. */
typedef int (*laplace_progress_function)(const laplace_progress* now, void* user);

/** \ingroup c_interface
 * \brief A fitted model. It does not change, and several threads may read it at once. */
typedef struct laplace_fitted laplace_fitted;

/** \ingroup c_interface
 * \brief Checks a model without fitting it.
 *
 * Without data it checks what the description alone can tell, needs no start, and gives no table.
 * \param description The model, as the text of laplace::model::description_text().
 * \param data Its data, or null.
 * \param options The options of a fit, as the text of laplace::model::fit_options_text(); null or empty: the defaults.
 * \param out The plan: the tables `summary`, `links`, `terms`, `hyperparameters`, `counts`, `starts`, `remarks`, `rows`
 * and `coefficients`. Null after an error. To be freed with laplace_tables_free().
 * \return 0 or a code; every error of the model is found at once. */
LAPLACE_C_API int laplace_check(const char* description, const laplace_data* data, const char* options,
                                laplace_tables** out);

/** \ingroup c_interface
 * \brief The units that a model needs and this library lacks, without the data.
 *
 * As laplace::model::units_to_compile(). It needs no start.
 * \param description The model, as in laplace_check(). A factor is written by its name, as any other column.
 * \param out The table `units`, with the column `unit`: the names that laplace_law_unit_source() takes, and those that end
 * with `-breakpoint`; no rows when the library has them all. Null after an error. To be freed with laplace_tables_free().
 * \return 0 or a code; every error of the description is found at once. */
LAPLACE_C_API int laplace_units_to_compile(const char* description, laplace_tables** out);

/** \ingroup c_interface
 * \brief Fits a model.
 *
 * A fit that does not converge is not an error, and neither is one that `progress` stops: the certificate of the fitted
 * model says it. Only a stop before the choice among candidate values gives no fitted model, and `LAPLACE_STOPPED`. The
 * fitted model keeps nothing of the data, which may be freed.
 * \param description The model, as in laplace_check().
 * \param data Its data.
 * \param options The options, as in laplace_check().
 * \param progress Called after each step; may be null.
 * \param user Given to `progress`.
 * \param out The fitted model; null after an error. To be freed with laplace_fitted_free().
 * \return 0 or a code. */
LAPLACE_C_API int laplace_fit(const char* description, const laplace_data* data, const char* options,
                              laplace_progress_function progress, void* user, laplace_fitted** out);

/** \ingroup c_interface
 * \brief Answers a question on one or more fitted models.
 * \param fits The fitted models, in the order that the question says.
 * \param count How many.
 * \param request The question, an object of JSON such as `{"format": 1, "ask": "coefficients"}`. The module page lists
 * the questions, their members and their tables.
 * \param new_data The data that some questions read; null for the others.
 * \param progress Called after each step of the fits that the question makes; may be null. When it stops one, the
 * question ends with `LAPLACE_STOPPED` and gives nothing.
 * \param user Given to `progress`.
 * \param out The tables; null after an error. To be freed with laplace_tables_free().
 * \return 0 or a code. */
LAPLACE_C_API int laplace_query(const laplace_fitted* const* fits, int count, const char* request,
                                const laplace_data* new_data, laplace_progress_function progress, void* user,
                                laplace_tables** out);

/** \ingroup c_interface
 * \brief Draws the response of a model whose numbers are given, without a fit.
 *
 * As laplace::model::simulate().
 * \param description The model, as in laplace_check().
 * \param data The explanatory variables, the factors and the data fields of the law. It needs no column of the response,
 * except a factor that gives the categories.
 * \param request An object of JSON with `format`, which is 1; `values`, an array of objects with the members `parameter`,
 * `term`, `label` and `value`; and the members `draws`, `seed`, `effects` and `missing` of the question `simulation` of
 * laplace_query().
 * \param out The table `simulation`; null after an error. To be freed with laplace_tables_free().
 * \return 0 or a code. */
LAPLACE_C_API int laplace_simulate(const char* description, const laplace_data* data, const char* request,
                                   laplace_tables** out);

/** \ingroup c_interface
 * \brief The bytes of a fitted model, from which laplace_fitted_from_bytes() makes it again.
 *
 * With `bytes` null it only gives the size. The same fitted model has the same bytes. It needs no start.
 * \param fit The fitted model.
 * \param bytes Where to write; may be null.
 * \param capacity How many bytes there are at `bytes`. When they are too few nothing is written, and the code is
 * `LAPLACE_INVALID_ARGUMENT`.
 * \param size The number of bytes of the fitted model, also when `capacity` is too small.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_fitted_to_bytes(const laplace_fitted* fit, void* bytes, int64_t capacity, int64_t* size);

/** \ingroup c_interface
 * \brief The fitted model of the bytes that laplace_fitted_to_bytes() gave. It needs no start.
 * \param bytes The bytes. They are not trusted, and are not needed after the call.
 * \param size How many.
 * \param out The fitted model; null after an error. To be freed with laplace_fitted_free().
 * \return 0 or a code; `LAPLACE_INVALID_FILE` when the bytes are not a fitted model or are damaged. */
LAPLACE_C_API int laplace_fitted_from_bytes(const void* bytes, int64_t size, laplace_fitted** out);

/** \ingroup c_interface
 * \brief Writes a fitted model to a file, which has the bytes of laplace_fitted_to_bytes().
 *
 * A file that was there is replaced by a whole one, or stays as it was.
 * \param fit The fitted model.
 * \param file The path, UTF-8 on every system.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_fitted_save(const laplace_fitted* fit, const char* file);

/** \ingroup c_interface
 * \brief Reads the file that laplace_fitted_save() wrote.
 * \param file The path, UTF-8 on every system.
 * \param out The fitted model; null after an error. To be freed with laplace_fitted_free().
 * \return 0 or a code. */
LAPLACE_C_API int laplace_fitted_load(const char* file, laplace_fitted** out);

/** \ingroup c_interface
 * \brief Frees a fitted model.
 *
 * It may be called while another thread computes, and does not wait for it: a fitted model is plain data, but for the
 * knots of its smooths, and the memory of Kokkos that these hold is freed by Kokkos under locks of its own.
 * \param fit The fitted model, or null. */
LAPLACE_C_API void laplace_fitted_free(laplace_fitted* fit);

#ifdef __cplusplus
}
#endif

#endif /* LAPLACE_C_LAPLACE_H */
