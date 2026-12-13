// message - the record of a message: its names, its line, its JSON form, the descriptions of ids
//
// Syntax:
//           std::string line = m.line();
//           std::string json = m.json();
//           std::string d = id_description(MessageKind::warning, "approximation");
//
// See also: cora/global/message.h, cora/global/error.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA prints its messages as text only.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/message.h"
#include "cora/global/error.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// "CORA:approximation" without its "CORA:".
std::string_view aux_bare(const char *identifier) {
    const std::string_view s(identifier);
    return s.starts_with("CORA:") ? s.substr(5) : s;
}

/// `"key":value`, after a comma unless it is the first field.
void aux_field(std::string &out, std::string_view key, const std::string &value) {
    out += out.size() > 1 ? "," : "";
    out += json_string(key) + ":" + value;
}

/// The meaning column of the error or warning `id`; "" for an unknown id.
template <typename Table>
std::string aux_meaning(std::string_view id) {
    for (int i = 0; i < Table::count; ++i) {
        if (aux_bare(Table::identifier(typename Table::Id(i))) == id) {
            return Table::meaning(typename Table::Id(i));
        }
    }
    return "";
}

/// A character as JSON writes it inside a string.
std::string aux_escaped(char c) {
    if (c == '"' || c == '\\') {
        return std::string{'\\', c};
    }
    if (c == '\n') {
        return "\\n";
    }
    if (static_cast<unsigned char>(c) < 0x20) {
        char code[8];
        std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(c));
        return code;
    }
    return std::string(1, c);
}

/// The field "description" of an id that has one.
void aux_description(std::string &out, MessageKind kind, const std::string &id) {
    const std::string description = id_description(kind, id);
    if (!description.empty()) {
        aux_field(out, "description", json_string(description));
    }
}

/// The arguments of help as a JSON array.
std::string aux_array(const std::vector<std::string> &items) {
    std::string out = "[";
    for (const std::string &a : items) {
        out += (out.size() > 1 ? "," : "") + json_string(a);
    }
    return out + "]";
}

/// Adds the field "time_s", the seconds as a JSON number, if there are any.
void aux_time(std::string &out, std::optional<double> time_s) {
    if (time_s) {
        char seconds[32];
        std::snprintf(seconds, sizeof seconds, "%.17g", *time_s);
        aux_field(out, "time_s", seconds);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

const char *kind_name(MessageKind kind) noexcept {
    // 1. result: the name of the kind, in the order of MessageKind
    static constexpr std::array<const char *, 4> names = {"error", "warning", "info", "result"};
    return names[static_cast<std::size_t>(kind)];
}

std::string id_description(MessageKind kind, std::string_view id) {
    // 1. result: the meaning column of errors.def or warnings.def; none for the other kinds
    return kind == MessageKind::error     ? aux_meaning<Error>(id)
           : kind == MessageKind::warning ? aux_meaning<Warning>(id)
                                          : "";
}

std::string json_string(std::string_view text) {
    // 1. the opening quote
    std::string out = "\"";
    // 2. the characters, those JSON escapes escaped
    for (const char c : text) {
        out += aux_escaped(c);
    }
    // 3. result: closed by a quote
    return out + "\"";
}

std::string Message::names() const {
    // 1. result: the call, with the inner one as a hint
    return inner_call.empty() ? call : call + " (in " + inner_call + ")";
}

std::string Message::line() const {
    // 1. the names in front of the text, if there are any
    const std::string front = names();
    // 2. result
    return front.empty() ? text : front + ": " + text;
}

std::string Message::json() const {
    // 1. kind and id
    std::string out = "{";
    aux_field(out, "kind", json_string(kind_name(kind)));
    aux_field(out, "id", json_string(id));
    // 2. the description of the id, if it has one
    aux_description(out, kind, id);
    // 3. the names
    aux_field(out, "call", json_string(call));
    aux_field(out, "inner_call", json_string(inner_call));
    // 4. the text and the arguments of help
    aux_field(out, "text", json_string(text));
    aux_field(out, "help", aux_array(help));
    // 5. the duration as a number, if any
    aux_time(out, time_s);
    // 6. result
    return out + "}";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
