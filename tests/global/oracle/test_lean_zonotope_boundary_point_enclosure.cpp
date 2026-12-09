// test_lean_zonotope_boundary_point_enclosure - Zonotope::boundary_point against the CORALean
//
// oracle, as enclosure
//
// The oracle gives the interval swept from `start` to an upper bound of the exit step
// (`boundaryPoint`), nothing if no facet row bounds the ray, and states that CORA's single point
// lies in it. So the check is that CORA.cpp's point lies in the interval; the interval is not a
// point at nearest, so no bit-exact test exists and there is no ORACLE tag.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>
#include <utility>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("zonotope.boundaryPoint", [](test::oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 6}, {4, 8}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor dir = rnd.point(n);
            // from the center, and from a point of the zonotope off the center
            const Tensor inside = Z.center() + Z.generators().slice(-2, 0, 1).squeeze(-2) * 0.5;
            for (const Tensor &start : {Z.center(), inside}) {
                const Tensor x = Z.boundary_point(dir, start);
                const std::optional<lean::Interval> box = lean::Zonotope(Z).boundary_point(
                    lean::Tensor::from(dir), lean::Tensor::from(start));
                test::check(box.has_value(), "zonotope.boundaryPoint: the oracle bounds the ray");
                if (box) {
                    test::oracle::check_inside(Interval(x, x), *box);
                }
            }
        }
    });
    return test::finish("lean zonotope boundary_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
