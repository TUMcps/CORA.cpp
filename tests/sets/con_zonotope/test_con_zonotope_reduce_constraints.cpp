// test_con_zonotope_reduce_constraints - fewer constraints, the same or a larger set

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@conZonotope/reduceConstraints.m
// PROPERTY: contSet/@conZonotope/reduceConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Three factors and the constraints x1 + x2 + x3 = 1 and x1 - x2 = 0.
ConZonotope two_constraints() {
    return {vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
            Tensor({{1.0, 1.0, 1.0}, {1.0, -1.0, 0.0}}), vec({1.0, 0.0})};
}

/// Whether the points of the set lie in the reduced one.
bool holds(const ConZonotope &reduced, const ConZonotope &cz) {
    Rng rng(5);
    return reduced.contains(cz.rand_point(20, rng), "exact", 1e-7).all();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ConZonotope cz = two_constraints();
        const ConZonotope same = cz.reduce_constraints();
        check(holds(same, cz) && holds(cz, same), b + ": without nr_con the same set");
        const ConZonotope none = cz.reduce_constraints(0);
        check(none.b().numel() == 0 && holds(none, cz), b + ": no constraint left");
        const ConZonotope one = cz.reduce_constraints(1);
        check(one.b().numel() <= 1 && holds(one, cz), b + ": one constraint left");
        const ConZonotope free(vec({0.0}), Tensor({{1.0}}));
        check(free.reduce_constraints(0).nr_generators() == 1, b + ": nothing to remove");
    });
    check(test::raises([] { two_constraints().reduce_constraints(-1); }, Error::wrong_value),
          "a negative nr_con");
    ChecksScope off(false);
    check(two_constraints().reduce_constraints(1).b().numel() <= 1, "with the checks off");
    return test::finish("con zonotope reduce constraints");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
