// test_capsule_poly_zonotope - the polynomial zonotope of a capsule holds it

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Capsule C(vec({1.0, 2.0}), vec({2.0, 0.0}), 0.5);
        const PolyZonotope pz = C.poly_zonotope();
        check(test::close(pz.interval().inf(), {-1.5, 1.5}), b + ": the lower bounds");
        check(test::close(pz.interval().sup(), {3.5, 2.5}), b + ": the upper bounds");
        check(test::close(PolyZonotope(C).interval().sup(), {3.5, 2.5}), b + ": the constructor");
    });
    check(test::raises([] { Capsule(vec({0.0}), vec({1.0}), -1.0); }, Error::wrong_value),
          "a negative radius");
    ChecksScope off(false);
    check(Capsule(vec({0.0}), vec({1.0})).poly_zonotope().dim() == 1, "with the checks off");
    return test::finish("capsule poly zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
