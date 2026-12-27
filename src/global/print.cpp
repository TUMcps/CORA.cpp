// print - the code that builds an object again, in Python, C++ or MATLAB
//
// Python calls the constructor with the fields as keywords, Zonotope(center=[1.0, 0.0],
// generators=[[1.0, 0.0]]), a tensor as nested lists (np.zeros((0, 2)) if it holds nothing). C++
// declares the variable of the object with its fields in order, Zonotope Z(Tensor({1.0, 0.0}),
// Tensor({{1.0, 0.0}}));, a tensor of more than two dimensions as Tensor::from_data, a field
// without a value between others as std::nullopt. MATLAB calls the constructor of the class,
// Z = zonotope([1; 0], [1; 0]);: a vector as a column, the generators as columns, a whole
// number without ".0", a missing field between others as []. The numbers are the shortest that
// read back as the same double, so the code builds the same object bit for bit; a number that is
// not finite is float("inf"), INFINITY or Inf.
//
// Syntax:
//           std::string code = print(record);
//           std::string code = print(record, format);
//           Format format = code_format(name);
//
// See also: cora/global/display.h, src/global/display.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: global/functions/verbose/print/printMatrix.m
// CORA: global/functions/verbose/print/printCell.m
// CORA: global/functions/verbose/print/printStruct.m
// CORA: global/functions/verbose/print/printInterval.m
// CORA: contSet/@contSet/printSet.m
// CORA: matrixSet/@matrixSet/printSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Literals ----------------------------------------------------------------------------------------

/// A number as a literal of the language: ".0" after a whole number in Python and C++ (unless an
/// integer), the names of the numbers that are not finite.
std::string aux_number(double x, Format format, bool integer) {
    if (std::isnan(x)) {
        return format == Format::python ? "float(\"nan\")" : format == Format::cpp ? "NAN" : "NaN";
    }
    if (std::isinf(x)) {
        const std::string sign = x < 0 ? "-" : "";
        return sign + (format == Format::python ? "float(\"inf\")"
                       : format == Format::cpp  ? "INFINITY"
                                                : "Inf");
    }
    const std::string text = shortest(x);
    const bool whole = text.find_first_not_of("-0123456789") == std::string::npos;
    return whole && !integer && format != Format::matlab ? text + ".0" : text;
}

/// The values of a tensor from the offset `at` on, as nested lists of the shape from `axis`:
/// [a, b] in Python, {a, b} in C++.
std::string aux_nested(const std::vector<double> &v, const std::vector<int64_t> &shape,
                       std::size_t axis, std::size_t &at, Format format, bool integer) {
    if (axis == shape.size()) {
        return aux_number(v[at++], format, integer);
    }
    std::string out = format == Format::python ? "[" : "{";
    for (int64_t k = 0; k < shape[axis]; ++k) {
        out += (k > 0 ? ", " : "") + aux_nested(v, shape, axis + 1, at, format, integer);
    }
    return out + (format == Format::python ? "]" : "}");
}

/// A shape as a list of the language: "(0, 2)" in Python, "{0, 2}" in C++.
std::string aux_shape(const std::vector<int64_t> &shape, Format format) {
    std::string out;
    for (std::size_t k = 0; k < shape.size(); ++k) {
        out += (k > 0 ? ", " : "") + std::to_string(shape[k]);
    }
    return format == Format::python ? "(" + out + (shape.size() == 1 ? ",)" : ")")
                                    : "{" + out + "}";
}

/// A tensor in Python: nested lists, np.zeros of its shape if it holds nothing.
std::string aux_python_tensor(const Tensor &t, bool integer, bool transposed) {
    const Tensor u = transposed && t.ndim() == 2 ? t.matrix_transpose() : t;
    if (u.numel() == 0) {
        return "np.zeros(" + aux_shape(u.shape(), Format::python) + ")";
    }
    std::size_t at = 0;
    return aux_nested(u.data(), u.shape(), 0, at, Format::python, integer);
}

/// A tensor in C++: Tensor({...}) up to two dimensions, Tensor::from_data beyond and for a
/// number, Tensor::zeros if it holds nothing; nested braces for integers.
std::string aux_cpp_tensor(const Tensor &t, bool integer) {
    const std::vector<int64_t> shape = t.shape();
    std::size_t at = 0;
    if (integer) {
        return aux_nested(t.data(), shape, 0, at, Format::cpp, true);
    }
    if (t.numel() == 0) {
        return "Tensor::zeros(" + aux_shape(shape, Format::cpp) + ")";
    }
    if (shape.empty() || shape.size() > 2) {
        return "Tensor::from_data(" + aux_nested(t.data(), {t.numel()}, 0, at, Format::cpp, false) +
               ", " + aux_shape(shape, Format::cpp) + ")";
    }
    return "Tensor(" + aux_nested(t.data(), shape, 0, at, Format::cpp, false) + ")";
}

/// A tensor in MATLAB: a number, a column of a vector, the rows of a matrix (transposed:
/// the columns), zeros(r,c) if it holds nothing; none of more than two dimensions.
std::string aux_matlab_tensor(const Tensor &t, bool transposed) {
    if (t.ndim() > 2) {
        CORA_FAIL(Error::not_supported,
                  "MATLAB has no constructor of a field of more than two dimensions");
    }
    // a vector is a column; a matrix as it is, or transposed
    const Tensor u = t.ndim() == 1                 ? t.expand_dims(-1)
                     : transposed && t.ndim() == 2 ? t.matrix_transpose()
                                                   : t;
    const std::vector<double> v = u.data();
    if (u.ndim() == 0 || u.numel() == 1) {
        return aux_number(v.front(), Format::matlab, false);
    }
    const int64_t rows = u.shape()[0], cols = u.shape()[1];
    if (v.empty()) {
        return "zeros(" + std::to_string(rows) + "," + std::to_string(cols) + ")";
    }
    std::string out = "[";
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            out += (j > 0   ? " "
                    : i > 0 ? "; "
                            : "") +
                   aux_number(v[std::size_t(i * cols + j)], Format::matlab, false);
        }
    }
    return out + "]";
}

/// A text as a literal of the language: in double quotes, in single quotes in MATLAB.
std::string aux_text(const std::string &text, Format format) {
    const char quote = format == Format::matlab ? '\'' : '"';
    std::string out(1, quote);
    for (const char ch : text) {
        out += ch == quote && format == Format::matlab ? std::string(2, quote)
               : ch == quote || ch == '\\'             ? std::string("\\") + ch
                                                       : std::string(1, ch);
    }
    return out + quote;
}


// Values and arguments ----------------------------------------------------------------------------

/// The expression of an object inside a value (aux_expression, passed in as it calls these).
using Expression = std::string (*)(const Record &, Format);

/// The value of a field as code of the language; `expression` writes an object inside it.
std::string aux_value(const RecordField &field, Format format, Expression expression) {
    // a truth value, an integer, a number, a text
    const RecordValue &value = field.value;
    if (const auto *b = std::get_if<bool>(&value)) {
        return format == Format::python ? (*b ? "True" : "False") : (*b ? "true" : "false");
    }
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return std::to_string(*i);
    }
    if (const auto *x = std::get_if<double>(&value)) {
        return aux_number(*x, format, false);
    }
    if (const auto *s = std::get_if<std::string>(&value)) {
        return aux_text(*s, format);
    }
    // a tensor in the form of the language, an object, a list of objects, none
    if (const auto *t = std::get_if<Tensor>(&value)) {
        const bool integer = (field.flags & RecordField::integer) != 0U;
        return format == Format::python
                   ? aux_python_tensor(*t, integer,
                                       (field.flags & RecordField::python_transposed) != 0U)
               : format == Format::cpp
                   ? aux_cpp_tensor(*t, integer)
                   : aux_matlab_tensor(*t, (field.flags & RecordField::transposed) != 0U);
    }
    if (const auto *r = std::get_if<std::shared_ptr<const Record>>(&value)) {
        return expression(**r, format);
    }
    if (const auto *list = std::get_if<std::vector<Record>>(&value)) {
        std::string out;
        for (std::size_t k = 0; k < list->size(); ++k) {
            out += (k > 0 ? ", " : "") + expression((*list)[k], format);
        }
        return format == Format::python ? "[" + out + "]" : "{" + out + "}";
    }
    return format == Format::python ? "None" : format == Format::cpp ? "std::nullopt" : "[]";
}

/// The fields that are arguments of the constructor, in the order of the language (MATLAB's own
/// order where it has one).
std::vector<const RecordField *> aux_arguments(const Record &record, Format format) {
    std::vector<const RecordField *> args;
    if (format == Format::matlab && !record.matlab_order.empty()) {
        // a name that is not a field is an argument without a value: []
        static const RecordField none{"", RecordValue()};
        for (const std::string &name : record.matlab_order) {
            const auto f = std::find_if(record.fields.begin(), record.fields.end(),
                                        [&name](const RecordField &g) { return g.name == name; });
            args.push_back(f == record.fields.end() ? &none : &*f);
        }
        return args;
    }
    for (const RecordField &f : record.fields) {
        if ((f.flags & RecordField::derived) == 0U) {
            args.push_back(&f);
        }
    }
    return args;
}

/// The arguments of the constructor: keywords in Python (those without a value left out), in
/// order in C++ and MATLAB (those without a value at the end left out).
std::string aux_argument_list(const Record &record, Format format, Expression expression) {
    std::vector<const RecordField *> args = aux_arguments(record, format);
    while (!args.empty() && std::holds_alternative<std::monostate>(args.back()->value) &&
           (args.back()->flags & RecordField::kept) == 0U) {
        args.pop_back();
    }
    std::string out;
    for (const RecordField *f : args) {
        if (format == Format::python && std::holds_alternative<std::monostate>(f->value)) {
            continue;
        }
        const bool keyword = format == Format::python && (f->flags & RecordField::positional) == 0U;
        out += (out.empty() ? "" : ", ") + (keyword ? f->name + "=" : "") +
               aux_value(*f, format, expression);
    }
    return out;
}


// Expressions -------------------------------------------------------------------------------------

/// The expression that builds the object: its constructor or named constructor with the
/// arguments.
std::string aux_expression(const Record &record, Format format) {
    if (format == Format::matlab && record.matlab.empty()) {
        CORA_FAIL(Error::not_supported, "MATLAB CORA has no constructor of " + record.type);
    }
    const std::string name =
        format == Format::matlab ? record.matlab
        : record.factory.empty()
            ? record.type
            : record.type + (format == Format::python ? "." : "::") + record.factory;
    return name + "(" + aux_argument_list(record, format, aux_expression) + ")";
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string print(const Record &record, Format format) {
    // 1. a graph as Mermaid or DOT
    if (format == Format::mermaid || format == Format::dot) {
        return graph_source(record, format);
    }
    // 2. an object that code cannot build
    if (!record.printable) {
        CORA_FAIL(Error::not_supported, record.type + " cannot be printed as code: it holds " +
                                            "functions, the state of a computation or data");
    }
    // 3. the expression, the variable of a statement
    const std::string expression = aux_expression(record, format);
    const std::string variable = record.variable.empty() ? "obj" : record.variable;
    // 4. result: Python's expression, an assignment in MATLAB
    if (format != Format::cpp) {
        return format == Format::python ? expression : variable + " = " + expression + ";";
    }
    // 5. C++: the constructor's arguments after the variable, a named constructor assigned
    const std::string args = aux_argument_list(record, format, aux_expression);
    return record.factory.empty()
               ? record.type + " " + variable + (args.empty() ? "" : "(" + args + ")") + ";"
               : record.type + " " + variable + " = " + expression + ";";
}

Format code_format(const std::string &name) {
    // 1. the formats by name
    static const std::vector<std::pair<std::string, Format>> formats = {
        {"python", Format::python},
        {"cpp", Format::cpp},
        {"matlab", Format::matlab},
        {"mermaid", Format::mermaid},
        {"dot", Format::dot}};
    const auto found = std::find_if(formats.begin(), formats.end(),
                                    [&](const auto &known) { return known.first == name; });
    // 2. result: the format of the name
    if (found != formats.end()) {
        return found->second;
    }
    // 3. any other name
    CORA_FAIL(Error::wrong_value,
              "the format must be 'python', 'cpp', 'matlab', 'mermaid' or 'dot', got '" + name +
                  "'");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
