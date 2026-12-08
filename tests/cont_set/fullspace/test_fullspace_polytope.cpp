// test_fullspace_polytope - Fullspace::polytope: the whole space as a polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope of R^n has no rows and holds every point.
void conversions(const std::string &b) {
    for (const int64_t n : {int64_t{1}, int64_t{3}}) {
        const Polytope P{Fullspace(n)};
        check(Fullspace(n).polytope().dim() == n && Fullspace(n).polytope().A().shape()[0] == 0,
              b + ": the member gives the constructor's polytope");
        check(P.dim() == n && P.A().shape()[0] == 0 && P.representsa("fullspace"),
              b + ": R^" + std::to_string(n));
    }
    check(Polytope(Fullspace(2)).contains(Tensor::ones({2}) * 1e9), b + ": every point");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(conversions);
    // the input is the whole space: a negative dimension is refused
    check(test::raises([] { Fullspace(-1); }, Error::wrong_input_in_constructor),
          "Fullspace: n >= 0");
    ChecksScope off(false);
    check(Polytope(Fullspace(2)).dim() == 2, "Polytope(Fullspace): the same with the checks off");
    return test::finish("fullspace polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
