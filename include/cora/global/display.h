// display - every object as a block of its fields, as JSON, and as code that builds it again
//
// An object of the library (a set, a system, a reachable set, a network, a specification) lists
// its fields once, in its record(): the class, a summary ("dimension 2, 3 generators") and the
// fields with their values. Everything else is made from that list, so that the three never
// differ: the block that operator<< and Python's str() print (the class bold in blue, then one
// line per field after the grey pipe, the last after the corner), its JSON object, and its code
// in Python, C++ or MATLAB (each calls the constructor with the fields; MATLAB's takes the
// generators as columns). A value larger than 10 rows or columns shows its first and last 3 with
// "⋮" and "…" and its muted shape, "(200 × 50)"; a table shows at most max_rows rows. A record
// that holds a graph (a network) draws it in the terminal (graph) and prints it as Mermaid or DOT.
// The numbers of the code are the shortest that read back as the same double. With
// set_output(OutputFormat::json) (or CORA_OUTPUT=json) an object prints as its JSON object.
//
// Syntax:
//           std::string text = display(obj);
//           std::string text = display(record, style);
//           std::string text = display(record, style, options);
//           std::string drawing = graph(record, style);
//           std::string drawing = graph(record, style, options);
//           set_display_options(options);
//           DisplayOptions options = display_options();
//           std::string html = display_html(record);
//           std::string json = to_json(obj);
//           std::string code = print(obj);
//           std::string code = print(obj, format);
//           std::string source = graph_source(record, format);
//           std::string head = header(record);
//           std::string number = shortest(x);
//           std::string count = counted(n, noun);
//           std::string count = counted(n, noun, plural);
//           std::string shape = dims_text(dims);
//           std::string shown = shown_shape(text, style);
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
//           options - the rows of a table and the width of a drawing; optional, default: those
//             of set_display_options (at most 20 rows, the terminal's width)
//           format - the language of the code:
//             Format::cpp (default)   the C++ statement that builds the object
//             Format::python          the Python expression
//             Format::matlab          the MATLAB statement: Z = zonotope(c, G);
//             Format::mermaid         the Mermaid flowchart of a graph (a network)
//             Format::dot             the Graphviz DOT digraph of a graph
//           x - the number to write
//           n - a count
//           noun - what is counted, in the singular
//           plural - the plural of the noun; optional, default: the noun and "s"
//           dims - the sizes of a shape
//           text - a shape as text: "200 × 50", "16 → 8"
//           elem_rank - the number of dimensions of an element of a batch
//           rows - rows of integers, each of cols entries
//           cols - the number of entries of a row
//           values - integers
//           name - the name of a format: "python", "cpp", "matlab", "mermaid" or "dot"
//           out - a stream
//
// Outputs:
//           text - the block of the object; its JSON object with OutputFormat::json
//           drawing - the graph of the record drawn in the terminal, or one line that says it is
//             too wide or not a chain of paths and names the Mermaid and DOT forms
//           html - the block as HTML, for Jupyter
//           json - {"kind":"object","type":...,"summary":...,"fields":{...}}
//           code - the code that builds the object
//           source - the Mermaid or DOT source of the graph of the record
//           head - "Zonotope (dimension 2, 3 generators)"
//           number - the shortest text that reads back as x ("0.1", "1e-05", "inf")
//           count - "1 generator", "3 generators"
//           shape - "2 × 3"
//           shown - "(16 → 8)", muted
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
    /// The Mermaid flowchart of a graph: flowchart TD, x["x (4)"] --> linear_1[...].
    mermaid,
    /// The Graphviz DOT digraph of a graph: digraph network { ... }.
    dot,
};

/// What a block shows of a long table and how wide a drawing may be.
struct DisplayOptions {
    /// The most rows a table shows: the first and last ones, the count of the others between;
    /// none: every row.
    std::optional<int64_t> max_rows = 20;
    /// The columns a drawing may take; 0: the terminal's (COLUMNS, else 100).
    int64_t width = 0;
};

/// Sets the options of every block printed from now on (net.display() and print without options).
void set_display_options(const DisplayOptions &options);

/// The options of the blocks: set_display_options, else the defaults.
DisplayOptions display_options();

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
        /// A shape as text ("16 → 8", "3×32×32"): shown in parentheses, muted.
        shape = 128,
        /// Shown to the right of the field before, its rows beside that field's (b beside A).
        beside = 256,
        /// A right-hand side ("x1'"): cut with "…" when long; of many, the first and last 3.
        equation = 512,
        /// A list of the nodes of a graph (inputs, layers, outputs): a line per input or output,
        /// the layers as a table with the paths of a composite nested under it.
        nodes = 1024,
        /// Kept in the code without a value, also as the last argument: the number of arguments
        /// picks the constructor.
        kept = 2048,
    };

    /// The name.
    std::string name;
    /// The value.
    RecordValue value;
    /// The flags.
    unsigned flags = plain;
    /// The names of the axes of a tensor of three or more dimensions, in the singular ("run",
    /// "time point", "state"): shown as the first and last run, each a matrix, and the shape with
    /// the names; an axis of 1 is left out of the shape. Empty: the shape alone.
    std::vector<std::string> axes = {};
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
std::string display(const Record &record, const terminal::Style &style,
                    const DisplayOptions &options = display_options());

// A node per line, the paths of a composite side by side, each ending in "▼" on its merge node.
/// The graph of a record with the node fields inputs, layers, outputs and edges, drawn in the
/// terminal; one line instead if wider than options.width or not a chain of paths. No newline.
std::string graph(const Record &record, const terminal::Style &style,
                  const DisplayOptions &options = display_options());

/// The block of an object as HTML (a <pre> in the colours of the terminal), for Jupyter.
std::string display_html(const Record &record);

/// The object as one JSON object: kind, type, summary and the fields by name.
std::string to_json(const Record &record);

/// The code that builds the object in a language, or the Mermaid or DOT source of its graph;
/// Error::not_supported for an object that code cannot build, that MATLAB has no constructor of,
/// or that has no graph.
std::string print(const Record &record, Format format = Format::cpp);

/// The Mermaid or DOT source of the graph of a record (graph); Error::not_supported without one.
std::string graph_source(const Record &record, Format format);

/// The format of a name: "python", "cpp", "matlab", "mermaid" or "dot"; Error::wrong_value for
/// another.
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

/// A shape as every block shows it after a value, in a table or a graph: in parentheses and muted,
/// "(200 × 50)", "(16 → 8)" ("->" and "x" without Unicode); every shape goes through it.
std::string shown_shape(const std::string &shape, const terminal::Style &style);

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
