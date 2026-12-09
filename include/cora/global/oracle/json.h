// json - a minimal JSON value with parse and dump, the wire format of the CORALean oracle
//
// Syntax:
//           Json j = Json::parse(text);
//           std::string text = j.dump();
//
// Supports:
//           null, booleans, strings (with \" \ \n escapes), numbers (kept as text), arrays and
//           objects (insertion order)
//
// See also: lean/oracle.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A JSON value, the wire format of the CORALean oracle.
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
    /// The string, or the number as written.
    std::string text;
    /// The elements, if it is an array.
    std::vector<Json> items;
    /// The members, if it is an object.
    std::vector<std::pair<std::string, Json>> members;

    /// The null value.
    Json() = default;

    /// A string value.
    Json(const char *s) : kind(Kind::string), text(s) {}

    /// A string value.
    Json(std::string s) : kind(Kind::string), text(std::move(s)) {}

    /// A boolean value.
    Json(bool b) : kind(Kind::boolean), boolean(b) {}

    /// A number value of an integer.
    Json(int64_t n) : kind(Kind::number), text(std::to_string(n)) {}

    /// An empty array.
    static Json array() {
        Json j;
        j.kind = Kind::array;
        return j;
    }

    /// An empty object.
    static Json object() {
        Json j;
        j.kind = Kind::object;
        return j;
    }

    /// Appends to an array.
    Json &push(Json v) {
        items.insert(items.end(), std::move(v));
        return *this;
    }

    /// Sets a member of an object (appended; keys are not deduplicated).
    Json &set(const std::string &key, Json v) {
        members.insert(members.end(), {key, std::move(v)});
        return *this;
    }

    /// The member `key`, or nullptr.
    const Json *find(const std::string &key) const;

    /// The member `key`; throws if it is missing.
    const Json &at(const std::string &key) const;

    /// The compact text.
    std::string dump() const;

    /// Parses one value; throws on malformed input or trailing text.
    static Json parse(const std::string &s);
};

/// Whether a wire-form tensor or interval has only zero entries ("0*2^0" is the text of zero).
bool zero_valued(const Json &j);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
