// test_poly_zonotope_is_intersecting - PolyZonotope is_intersecting: a polytope may be met

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "poly_zonotope_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// pZ = {(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t}: generators on a and a b, one independent.
PolyZonotope known() {
    return {vec({1.0, 0.0}),
            Tensor::from_data({1, 1, 0, 2}, {2, 2}),
            Tensor::from_data({0, 1}, {1, 2}),
            {{1, 0}, {1, 1}},
            {1, 2}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const PolyZonotope P = known();
        // x1 in [0, 2]: the halfspace x1 <= -1 is missed, x1 <= 1 is met
        const Polytope miss(Tensor::from_data({1.0, 0.0}, {1, 2}), vec({-1.0}));
        const Polytope hit(Tensor::from_data({1.0, 0.0}, {1, 2}), vec({1.0}));
        check(!P.is_intersecting(miss) && P.is_intersecting(hit), b + ": a halfspace");
        const Polytope plane(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                             Tensor::from_data({1.0, 0.0}, {1, 2}), vec({5.0}));
        check(!P.is_intersecting(plane), b + ": a hyperplane outside the range");
        // no tolerance by default: a hyperplane 1e-15 beyond the range is missed, unless tol
        // or a ToleranceScope relaxes
        const Polytope near_plane(Tensor::zeros({0, 2}), Tensor::zeros({0}),
                                  Tensor::from_data({1.0, 0.0}, {1, 2}), vec({2.0 + 1e-15}));
        check(!P.is_intersecting(near_plane), b + ": no default tolerance");
        check(P.is_intersecting(near_plane, 1e-12), b + ": an explicit tolerance");
        ToleranceScope loose(1e-12);
        check(P.is_intersecting(near_plane), b + ": the tolerance of the scope");
        check(is_intersecting(P, miss) == false, b + ": through the registry");
    });
    check(test::raises([] { known().is_intersecting(Polytope(Tensor::zeros({1, 3}), vec({0.0}))); },
                       Error::dimension_mismatch),
          "is_intersecting: dimension");
    ChecksScope off(false);
    check(!known().is_intersecting(Polytope(Tensor::from_data({1.0, 0.0}, {1, 2}), vec({-1.0}))),
          "is_intersecting: valid with the checks off");
    return test::finish("poly_zonotope is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
