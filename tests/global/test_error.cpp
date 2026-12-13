// test_error - what(), message(), identifier() and the record of a cora::Error and of warnings

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: the identifier in front of what() is CORA.cpp's (#492)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "testing.h"

#include <exception>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The error that CORA_FAIL raises with this identifier and message.
Error aux_raised(Error::Id id, const std::string &message) {
    try {
        CORA_FAIL(id, message);
    } catch (const Error &e) {
        return e;
    }
    return Error(Error::report_to_dev, "nothing was raised");
}

/// what() is the plain block, message() the line, identifier() the identifier.
void what_message_and_identifier() {
    const Error e = aux_raised(Error::wrong_value, "reach: unknown alg 'standrad'");
    check(std::string(e.what()) ==
              "CORA error (wrongValue):\n\u2570 reach: unknown alg 'standrad'\n",
          "what() is the block of the error");
    check(std::string(e.message()) == "reach: unknown alg 'standrad'",
          "message() is the text alone");
    check(std::string(e.identifier()) == "CORA:wrongValue" && e.id() == Error::wrong_value,
          "identifier() and id()");
    // an empty message, and the last identifiers of the table
    check(std::string(Error(Error::deadline, "").message()).empty(), "an empty message");
    check(std::string(Error(Error::out_of_float_range, "x").what()) ==
              "CORA error (outOfFloatRange):\n\u2570 x\n",
          "the identifiers of the table all have the header");
}

/// A program that catches std::exception sees the identifier, and a copy keeps both texts.
void through_std_exception_and_copies() {
    try {
        CORA_FAIL(Error::dimension_mismatch, "contains: dimension 2 against 3");
    } catch (const std::exception &e) {
        check(std::string(e.what()).starts_with("CORA error (dimensionMismatch):\n"),
              "a std::exception shows where the error came from");
    }
    const std::vector<Error> copies{aux_raised(Error::not_supported, "a text")};
    check(std::string(copies[0].message()) == "a text" &&
              std::string(copies[0].what()) == "CORA error (notSupported):\n\u2570 a text\n",
          "a copy keeps both");
}

/// The record of an error: its kind, id and text, and a message of several lines.
void the_record() {
    const Error e(Error::wrong_value, Message{MessageKind::info,
                                              "x",
                                              "LinearSys.reach",
                                              "Zonotope.plus",
                                              "first\nsecond",
                                              {"LinearSys.reach"}});
    const Message &r = e.record();
    check(r.kind == MessageKind::error && r.id == "wrongValue" && r.call == "LinearSys.reach",
          "kind and id come from the identifier");
    check(std::string(e.message()) == "LinearSys.reach (in Zonotope.plus): first\nsecond",
          "message() names both calls");
    check(std::string(e.what()) == "CORA error (wrongValue):\n\u2502 LinearSys.reach (in "
                                   "Zonotope.plus): first\n\u2502 second\n\u2570 help: "
                                   "cora::help(\"LinearSys.reach\")\n",
          "a line break starts a new line under the pipe; the help call last");
}

/// Every identifier of errors.def and warnings.def has a description, and the records find it.
void every_id_is_described() {
    for (int i = 0; i < Error::count; ++i) {
        check(std::string(Error::meaning(Error::Id(i))).size() > 10,
              std::string("a description of ") + Error::identifier(Error::Id(i)));
    }
    for (int i = 0; i < Warning::count; ++i) {
        check(std::string(Warning::meaning(Warning::Id(i))).size() > 10,
              std::string("a description of ") + Warning::identifier(Warning::Id(i)));
    }
    check(id_description(MessageKind::warning, "approximation") ==
              Warning::meaning(Warning::approximation),
          "a warning's description");
    check(id_description(MessageKind::error, "wrongValue") == Error::meaning(Error::wrong_value),
          "an error's description");
    check(id_description(MessageKind::info, "example").empty() &&
              id_description(MessageKind::error, "noSuchId").empty(),
          "no description for an info or an unknown id");
    check(std::string(Warning::name(Warning::ignored_input)) == "ignored_input",
          "the C++ name of a warning kind");
}

/// The JSON form of a record: one line, the fields escaped.
void the_json_form() {
    const Message m{MessageKind::warning,   "approximation",
                    "Zonotope.mink_diff",   "",
                    "a \"quoted\"\nline\t", {"Zonotope.mink_diff", "method"}};
    const std::string json = m.json();
    check(json.starts_with("{\"kind\":\"warning\",\"id\":\"approximation\",\"description\":\""),
          "kind, id and description first");
    check(json.find("\"text\":\"a \\\"quoted\\\"\\nline\\u0009\"") != std::string::npos,
          "quotes, line breaks and control characters are escaped");
    check(json.ends_with(R"("help":["Zonotope.mink_diff","method"]})"), "the help arguments");
    check(json.find('\n') == std::string::npos, "one line");
    check(std::string(kind_name(MessageKind::result)) == "result" &&
              std::string(kind_name(MessageKind::info)) == "info",
          "the names of the kinds");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    what_message_and_identifier();
    through_std_exception_and_copies();
    the_record();
    every_id_is_described();
    the_json_form();
    return test::finish("error");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
