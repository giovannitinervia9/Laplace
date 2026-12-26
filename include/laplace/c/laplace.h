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
  LAPLACE_INVALID_TEXT = 118,            /**< a text that is not of the form that the function reads */
  LAPLACE_OUT_OF_MEMORY = 201,           /**< the memory is not enough */
  LAPLACE_INVALID_ARGUMENT = 202,        /**< a null pointer, or a number out of its range */
  LAPLACE_OTHER_START = 205              /**< the library runs already, with another number of threads */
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

/* ---------------------------------------------------------------- start */

/** \ingroup c_interface
 * \brief Starts the library. It is called once in a process, before the first function that computes.
 *
 * A second call with 0 or with the same number does nothing. The number cannot be changed: another one is refused with
 * `LAPLACE_OTHER_START`. The library is never stopped and stays in memory until the process ends.
 * \param threads The number of threads, at most 1024. 0: that of the environment variable `KOKKOS_NUM_THREADS`, or the
 * one that Kokkos chooses.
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
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_matrix(laplace_data* data, const char* name, const laplace_matrix* values);

/** \ingroup c_interface
 * \brief Adds a sparse matrix with one row for each row of the data.
 * \param data The data.
 * \param name The name.
 * \param values The matrix.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_data_add_sparse_matrix(laplace_data* data, const char* name, const laplace_sparse* values);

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
 * \brief The laws that the library knows, as the tables `laws`, `parameters`, `data_fields` and `forms`.
 *
 * It needs no start.
 * \param out The tables.
 * \return 0 or a code. */
LAPLACE_C_API int laplace_catalogue(laplace_tables** out);

#ifdef __cplusplus
}
#endif

#endif /* LAPLACE_C_LAPLACE_H */
