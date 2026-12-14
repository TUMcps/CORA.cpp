// dump - a JSON value written as text, on one line or indented
//
// The writer escapes ", \ and the control characters (\n, \t, ... and \u00XX for the others) and
// leaves the other bytes as they are, so UTF-8 passes unchanged. A number is written as its text.
//
// Syntax:
//           text = j.dump();
//           text = j.dump(indent);
//
// Inputs:
//           j - a JSON value
//           indent - the spaces per level of nesting; optional, default -1 (one line)
//
// Outputs:
//           text - the JSON text
//
// See also: parse, json

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB reads JSON with jsondecode; the library needs its own for C++.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"

#include <cstddef>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The parts ---------------------------------------------------------------------------------------

/// The string as a JSON string literal.
void aux_dump_string(const std::string &s, std::string &out) {
    out += '"';
    for (const char ch : s) {
        const auto u = static_cast<unsigned char>(ch);
        // the two signs that end or escape a string, then the control characters
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\t') {
            out += "\\t";
        } else if (ch == '\r') {
            out += "\\r";
            // the control characters with a short escape, then the others as \u00XX
        } else if (ch == '\b') {
            out += "\\b";
        } else if (ch == '\f') {
            out += "\\f";
        } else if (u < 0x20) {
            static const char *const hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[u >> 4];
            out += hex[u & 0xf];
        } else {
            out += ch;
        }
    }
    out += '"';
}

/// A line break and the indentation of a level; nothing on one line.
void aux_break(std::string &out, int indent, int level) {
    if (indent >= 0) {
        out += '\n';
        out.append(static_cast<std::size_t>(indent) * static_cast<std::size_t>(level), ' ');
    }
}

/// The value appended to `out`, at a level of nesting.
void aux_dump(const Json &j, std::string &out, int indent, int level) {
    switch (j.kind) {
    case Json::Kind::null:
        out += "null";
        break;
    case Json::Kind::boolean:
        out += j.boolean ? "true" : "false";
        break;
    // the scalars
    case Json::Kind::number:
        out += j.text;
        break;
    case Json::Kind::string:
        aux_dump_string(j.text, out);
        break;
    case Json::Kind::array:
        // the items separated by commas, one per line if indented
        out += '[';
        for (std::size_t i = 0; i < j.items.size(); ++i) {
            out += i == 0 ? "" : ",";
            aux_break(out, indent, level + 1);
            aux_dump(j.items[i], out, indent, level + 1);
        }
        if (!j.items.empty()) {
            aux_break(out, indent, level);
        }
        out += ']';
        break;
    default:
        // an object: the members as "key": value
        out += '{';
        for (std::size_t i = 0; i < j.members.size(); ++i) {
            out += i == 0 ? "" : ",";
            aux_break(out, indent, level + 1);
            aux_dump_string(j.members[i].first, out);
            out += indent >= 0 ? ": " : ":";
            aux_dump(j.members[i].second, out, indent, level + 1);
        }
        if (!j.members.empty()) {
            aux_break(out, indent, level);
        }
        out += '}';
        break;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Json::dump(int indent) const {
    // 1. the text of the value and of everything in it
    std::string out;
    aux_dump(*this, out, indent, 0);
    // 2. result
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
