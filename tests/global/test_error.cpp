// test_error - what(), message() and identifier() of a cora::Error

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the identifier in front of what() is CORA.cpp's (#492)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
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

/// what() starts with the identifier, message() is the text alone, identifier() the identifier.
void what_message_and_identifier() {
    const Error e = aux_raised(Error::wrong_value, "reach: unknown alg 'standrad'");
    check(std::string(e.what()) == "CORA:wrongValue: reach: unknown alg 'standrad'",
          "what() starts with the identifier");
    check(std::string(e.message()) == "reach: unknown alg 'standrad'",
          "message() is the text alone");
    check(std::string(e.identifier()) == "CORA:wrongValue" && e.id() == Error::wrong_value,
          "identifier() and id()");
    // an empty message, and the last identifiers of the table
    check(std::string(Error(Error::deadline, "").message()).empty(), "an empty message");
    check(std::string(Error(Error::out_of_float_range, "x").what()) == "CORA:outOfFloatRange: x",
          "the identifiers of the table all have the prefix");
}

/// A program that catches std::exception sees the identifier, and a copy keeps both texts.
void through_std_exception_and_copies() {
    try {
        CORA_FAIL(Error::dimension_mismatch, "contains: dimension 2 against 3");
    } catch (const std::exception &e) {
        check(std::string(e.what()).rfind("CORA:dimensionMismatch: ", 0) == 0,
              "a std::exception shows where the error came from");
    }
    const std::vector<Error> copies{aux_raised(Error::not_supported, "a text")};
    check(std::string(copies[0].message()) == "a text" &&
              std::string(copies[0].what()) == "CORA:notSupported: a text",
          "a copy keeps both");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    what_message_and_identifier();
    through_std_exception_and_copies();
    return test::finish("error");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
