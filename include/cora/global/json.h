// json - a JSON value: read from text, written as text, built and read member by member
//
// The one JSON type of the library: the wire format of the CORALean oracle, the records of help
// (help_json), the benchmark files and the MCP server use it. A number keeps the text it was read
// from, so that a value passes through unchanged (the oracle's exact numbers); number() reads it as
// a double. The members of an object keep their order. parse accepts RFC 8259 JSON (escapes,
// \uXXXX with surrogate pairs, nesting up to 512 levels) and refuses everything else with
// Error::converter_issue and the offset; dump writes compact text, or indented by `indent` spaces.
//
// Syntax:
//           j = Json::parse(text);
//           text = j.dump();
//           text = j.dump(indent);
//           j = Json::object().set(key, value);
//           j = Json::array().push(value);
//           value = j[key];
//           value = j[index];
//           found = j.find(key);
//           x = j.number();
//           n = j.integer();
//
// Inputs:
//           text - the JSON text of one value
//           indent - the spaces per level of nesting; optional, default -1 (compact, one line)
//           key - the name of a member of an object
//           value - a Json, a string, a bool, an integer, a double or nullptr
//           index - the place of an element of an array, from 0
//
// Outputs:
//           j - the value
//           text - the JSON text
//           found - a pointer to the member, nullptr if the object has none
//           x - the number as a double
//           n - the number as an integer
//
// See also: cora/global/help.h, cora/global/oracle/oracle.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB reads JSON with jsondecode; the library needs its own for C++.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora {

/// A JSON value: null, a boolean, a number (kept as written), a string, an array or an object.
class Json {
  public:
    /// What a JSON value holds.
    enum class Kind {
        /// Nothing: null.
        null,
        /// A boolean.
        boolean,
        /// A number.
        number,
        /// A string.
        string,
        /// An array.
        array,
        /// An object.
        object,
    };

    /// What the value holds.
    Kind kind = Kind::null;
    /// The value, if it is a boolean.
    bool boolean = false;
    /// The string, or the number as written.
    std::string text;
    /// The elements, if it is an array.
    std::vector<Json> items;
    /// The members, if it is an object, in their order.
    std::vector<std::pair<std::string, Json>> members;

    /// The null value.
    Json() = default;

    /// The null value.
    Json(std::nullptr_t) {}

    /// A string value.
    Json(const char *s) : kind(Kind::string), text(s) {}

    /// A string value.
    Json(std::string s) : kind(Kind::string), text(std::move(s)) {}

    /// A boolean value.
    Json(bool b) : kind(Kind::boolean), boolean(b) {}

    /// A number value of an integer.
    template <std::integral T>
        requires(!std::same_as<T, bool>)
    Json(T n) : kind(Kind::number), text(std::to_string(n)) {}

    /// A number value of a double, written with the fewest digits that read back the same; a NaN
    /// or an infinity, which JSON has no number for, raises Error::wrong_value.
    Json(double x);

    /// An empty array.
    static Json array();

    /// An empty object.
    static Json object();

    /// Appends to an array.
    Json &push(Json v);

    /// Sets a member of an object: replaces the value of `key`, or appends the member.
    Json &set(const std::string &key, Json v);

    /// The member `key`, or nullptr.
    const Json *find(const std::string &key) const;

    /// The member `key`; a missing one raises Error::wrong_value.
    const Json &at(const std::string &key) const;

    /// The member `key`; a missing one raises Error::wrong_value.
    const Json &operator[](const std::string &key) const { return at(key); }

    /// The element `index` of an array; out of range raises Error::wrong_value.
    const Json &operator[](std::size_t index) const;

    /// Whether the value is null.
    bool is_null() const { return kind == Kind::null; }

    /// The number of elements of an array or members of an object; 0 otherwise.
    std::size_t size() const;

    /// The number as a double; a value that is no number raises Error::wrong_value.
    double number() const;

    /// The number as an integer (truncated); a value that is no number raises Error::wrong_value.
    int64_t integer() const;

    /// The text; compact if `indent` is negative, else one member per line indented by `indent`.
    std::string dump(int indent = -1) const;

    /// Parses one value; malformed input or trailing text raises Error::converter_issue.
    static Json parse(const std::string &text);

    /// Whether two values are the same: numbers by their value, objects by their members in order.
    bool operator==(const Json &other) const;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
