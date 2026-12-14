// display - every object as a block of its fields, as JSON, and as code that builds it again
//
// An object of the library (a set, a system, a reachable set, a network, a specification) lists
// its fields once, in its record(): the class, a summary ("dimension 2, 3 generators") and the
// fields with their values. Everything else is made from that list, so that the three never
// differ: the block that operator<< and Python's str() print (the class bold in blue, then one
// line per field after the grey pipe, the last after the corner), its JSON object, and its code
// in Python, C++ or MATLAB (each calls the constructor with the fields; MATLAB's takes the
// generators as columns). A value larger than 10 rows or columns
// shows its first and last 3 with "⋮" and "…" and its shape, "(200 × 50)". The numbers of the
// code are the shortest that read back as the same double. With set_output(OutputFormat::json)
// (or CORA_OUTPUT=json) an object prints as its JSON object.
//
// Syntax:
//           std::string text = display(obj);
//           std::string text = display(record, style);
//           std::string html = display_html(record);
//           std::string json = to_json(obj);
//           std::string code = print(obj);
//           std::string code = print(obj, format);
//           std::string head = header(record);
//           std::string number = shortest(x);
//           std::string count = counted(n, noun);
//           std::string count = counted(n, noun, plural);
//           std::string shape = dims_text(dims);
//           std::string batch = batch_text(dims, elem_rank);
//           Tensor E = integer_rows(rows, cols);
//           Tensor id = integer_list(values);
//           Format format = code_format(name);
//           write_display(out, record);
//
// Inputs:
//           obj - an object with record(): a set, a system, a ReachSet, ...
//           record - the fields of an object
//           style - what the text may use: colours, Unicode (terminal.h)
//           format - the language of the code:
//             Format::cpp (default)   the C++ statement that builds the object
//             Format::python          the Python expression
//             Format::matlab          the MATLAB statement: Z = zonotope(c, G);
//           x - the number to write
//           n - a count
//           noun - what is counted, in the singular
//           plural - the plural of the noun; optional, default: the noun and "s"
//           dims - the sizes of a shape
//           elem_rank - the number of dimensions of an element of a batch
//           rows - rows of integers, each of cols entries
//           cols - the number of entries of a row
//           values - integers
//           name - the name of a format: "python", "cpp" or "matlab"
//           out - a stream
//
// Outputs:
//           text - the block of the object; its JSON object with OutputFormat::json
//           html - the block as HTML, for Jupyter
//           json - {"kind":"object","type":...,"summary":...,"fields":{...}}
//           code - the code that builds the object
//           head - "Zonotope (dimension 2, 3 generators)"
//           number - the shortest text that reads back as x ("0.1", "1e-05", "inf")
//           count - "1 generator", "3 generators"
//           shape - "2 × 3"
//           batch - ", batch 4 × 2", "" without a batch
//           E - the integers of the rows (rows, cols)
//           id - the integers (n)
//
// See also: cora/global/terminal.h, cora/global/table.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: global/functions/verbose/display/displayMatrixVector.m
// CORA: global/functions/verbose/display/displayGenerators.m
// CORA: global/functions/verbose/display/dispUpToLength.m
// CORA: global/functions/verbose/display/dispEmptySet.m
// CORA: global/functions/verbose/display/dispRn.m
// CORA: global/functions/verbose/print/printMatrix.m
// CORA: global/functions/verbose/print/printCell.m
// CORA: global/functions/verbose/print/printStruct.m
// CORA: global/functions/verbose/print/printInterval.m
// CORA: contSet/@contSet/printSet.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <variant>
#include <vector>

namespace cora {
// Records -----------------------------------------------------------------------------------------

/// The language of the code that print writes.
enum class Format {
    /// The Python expression: Zonotope(center=[1.0, 0.0], generators=[[1.0, 0.0]]).
    python,
    /// The C++ statement: Zonotope Z(Tensor({1.0, 0.0}), Tensor({{1.0, 0.0}}));.
    cpp,
    /// The MATLAB statement: Z = zonotope([1; 0], [1; 0]);.
    matlab,
};

struct Record;

/// The value of a field: none, a truth value, an integer, a number, a text, a tensor, one object
/// or a list of objects.
using RecordValue = std::variant<std::monostate, bool, std::int64_t, double, std::string, Tensor,
                                 std::shared_ptr<const Record>, std::vector<Record>>;

/// One field of an object: its name (in the block, in JSON and as Python's keyword), its value,
/// and how it is shown and printed.
struct RecordField {
    /// How a field is shown and printed; the flags combine.
    enum Flag : unsigned {
        /// An argument of the constructor, shown.
        plain = 0,
        /// Shown and in JSON, but no argument of the constructor.
        derived = 1,
        /// In JSON and in the code, not in the block.
        hidden = 2,
        /// Transposed in MATLAB: points as columns.
        transposed = 4,
        /// Transposed in Python (an exponent matrix, one column per generator).
        python_transposed = 8,
        /// A tensor of integers: printed without ".0", in C++ as nested braces.
        integer = 16,
        /// A duration in seconds: shown with format_duration.
        duration = 32,
        /// Passed by position in Python too (an argument without a keyword of its own).
        positional = 64,
    };

    /// The name.
    std::string name;
    /// The value.
    RecordValue value;
    /// The flags.
    unsigned flags = plain;
};

/// An object as data: its class, a summary, and its fields in the order of its constructor.
struct Record {
    /// The class, "Zonotope".
    std::string type = "";
    /// What the header says after the class, "dimension 2, 3 generators"; "" for nothing.
    std::string summary = "";
    /// The fields.
    std::vector<RecordField> fields = {};
    /// The named constructor that builds it ("matrix", "empty"); "" for the constructor.
    std::string factory = "";
    /// The constructor of MATLAB CORA ("zonotope"); "" if MATLAB has none.
    std::string matlab = "";
    /// The arguments of MATLAB's constructor in its order, by name; empty: as in `fields`.
    std::vector<std::string> matlab_order = {};
    /// The variable of a printed statement ("Z"); "" for "obj".
    std::string variable = "";
    /// Whether code can build the object (no functions, no state of a run, no recorded data).
    bool printable = true;
};

/// An object that lists its fields.
template <class T>
concept HasRecord = requires(const T &obj) {
    { obj.record() } -> std::convertible_to<Record>;
};

/// The value of a field that may be absent: none, or the value.
template <class T>
RecordValue optional_field(const std::optional<T> &value) {
    return value ? RecordValue(*value) : RecordValue();
}


// The forms of an object --------------------------------------------------------------------------

/// The header line of an object without its colon: "Zonotope (dimension 2, 3 generators)".
std::string header(const Record &record);

/// The block of an object in a style: the header, then one line per shown field; no newline at the
/// end (print and std::endl add it).
std::string display(const Record &record, const terminal::Style &style);

/// The block of an object as HTML (a <pre> in the colours of the terminal), for Jupyter.
std::string display_html(const Record &record);

/// The object as one JSON object: kind, type, summary and the fields by name.
std::string to_json(const Record &record);

/// The code that builds the object in a language; Error::not_supported for an object that code
/// cannot build, or that MATLAB has no constructor of.
std::string print(const Record &record, Format format = Format::cpp);

/// The format of a name: "python", "cpp" or "matlab"; Error::wrong_value for another.
Format code_format(const std::string &name);

/// Writes what operator<< prints: the block in the style of the stream (std::cout, std::cerr:
/// the terminal's; another: plain), or the JSON object with OutputFormat::json.
void write_display(std::ostream &out, const Record &record);

/// What the object prints on standard output: its block, or its JSON object.
template <HasRecord T>
std::string display(const T &obj) {
    return output_format() == OutputFormat::json
               ? to_json(obj.record())
               : display(obj.record(), terminal::style(terminal::Stream::out));
}

/// The object as one JSON object.
template <HasRecord T>
std::string to_json(const T &obj) {
    return to_json(obj.record());
}

/// The code that builds the object in a language.
template <HasRecord T>
std::string print(const T &obj, Format format = Format::cpp) {
    return print(obj.record(), format);
}


// The helpers of the summaries --------------------------------------------------------------------

/// A count and its noun, plural unless 1: "1 generator", "3 generators"; `plural` for a noun
/// whose plural is not the noun and "s" ("vertices").
std::string counted(int64_t n, const std::string &noun, const std::string &plural = "");

/// A shape as the header shows it: "2 × 3" ("2 x 3" without Unicode on standard output).
std::string dims_text(const std::vector<int64_t> &shape);

/// The batch of a set whose data has the shape `shape` and elements of `elem_rank` dimensions, for
/// its summary: ", batch 4" ("" without a batch).
std::string batch_text(const std::vector<int64_t> &shape, int64_t elem_rank);

/// Rows of integers as a tensor (rows, cols), the value of a field with RecordField::integer (an
/// exponent matrix).
Tensor integer_rows(const std::vector<std::vector<int>> &rows, int64_t cols);

/// A list of integers as a tensor (n), the value of a field with RecordField::integer.
Tensor integer_list(const std::vector<int64_t> &values);

/// The shortest text that reads back as x: "0.1", "1e-05", "-0", "inf", "nan".
std::string shortest(double x);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
