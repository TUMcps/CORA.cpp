// test_cont_set_vertices - ContSet::vertices: two-dimensional sets only

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set of three dimensions is refused; an interval has four vertices.
void only_two_dimensions() {
    const Interval I3 = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    const ContSet &S3 = I3;
    check(test::raises([&] { S3.vertices(); }, Error::not_supported), "three dimensions");
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const ContSet &S = I;
    check(S.vertices()[0].size() == 4, "an interval has four vertices");
    ChecksScope off(false);
    check(S.vertices()[0].size() == 4, "the checks off");
}

/// The message of the refusal reads as a sentence: it names the dimension, no placeholder.
void message_names_the_set() {
    const Interval I3 = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    const ContSet &S3 = I3;
    std::string text;
    try {
        (void)S3.vertices();
    } catch (const Error &e) {
        text = e.message();
    }
    check(text.find("this one has 3 dimensions") != std::string::npos &&
              text.find("(&self)") == std::string::npos,
          "the message: " + text);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    only_two_dimensions();
    message_names_the_set();
    return test::finish("cont_set vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
