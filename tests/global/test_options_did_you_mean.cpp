// test_options_did_you_mean - the hint that names the closest option to a mistyped one

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions has no hint for a mistyped option.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::vector<std::string> kNames{"time_step", "t_final", "taylor_terms"};

/// A name one letter off is answered with the closest candidate.
void names_the_closest_candidate() {
    check(did_you_mean("time_stp", kNames) == " (did you mean 'time_step'?)", "one letter missing");
    check(did_you_mean("t_finl", kNames) == " (did you mean 't_final'?)", "another candidate");
    check(did_you_mean("taylor_term", kNames) == " (did you mean 'taylor_terms'?)", "a plural");
    check(did_you_mean("time_step", kNames) == " (did you mean 'time_step'?)", "an exact name");
}

/// A name far from every candidate, or without candidates, gets no hint.
void stays_silent_when_nothing_is_close() {
    check(did_you_mean("zonotope_order", kNames).empty(), "far from every name");
    check(did_you_mean("time_step", {}).empty(), "no candidates");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    names_the_closest_candidate();
    stays_silent_when_nothing_is_close();
    return test::finish("did_you_mean");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
