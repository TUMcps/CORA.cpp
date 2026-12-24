// test_taylm_empty - Taylm::empty

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@taylm/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: n models in n variables, no terms, the remainder [1, 0].
void known_values(const std::string &b) {
    const std::vector<Taylm> none = Taylm::empty(2);
    check(none.size() == 2 && none[0].num_vars() == 2 && none[1].get_coef().empty() &&
              none[0].remainder()[0] == 1.0 && none[0].remainder()[1] == 0.0,
          b + ": the empty models");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Taylm::empty(0); }, Error::wrong_value), b + ": no dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Taylm::empty(1).size() == 1, "with the checks off");
    return test::finish("taylm empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
