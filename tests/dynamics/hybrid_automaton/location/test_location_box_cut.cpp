// test_location_box_cut - the interval of the cut of a set by a guard, by each of the methods
//
// The three methods (Fourier-Motzkin passes, the certificates of the linear programs, both) give an
// interval that holds the cut of the set by the polytope, and both lie in each of the others; a
// method that is none of the three is refused with wrong_value.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the choice of the box of a cut belongs to this library's guard intersection.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the cut of a zonotope by the half-space x1 + x2 >= 1 holds the points of the zonotope
/// in it; the box of "both" lies in the boxes of the others; an unknown method is refused.
void methods_agree() {
    const Zonotope Z(test::vec({1.0, 1.0}), Tensor({{1.0, 0.2}, {0.3, 0.8}, {0.1, -0.5}}));
    const Polytope guard(Tensor({{-1.0, -1.0}}), test::vec({-1.0}));
    const ConZonotope::Cut cut = ConZonotope(Z).cut(guard);
    const Interval fm = priv_box_cut(cut, alg::CutBox::fm, 3);
    const Interval cert = priv_box_cut(cut, alg::CutBox::cert, 3);
    const Interval both = priv_box_cut(cut, alg::CutBox::both, 3);
    // 1. the points of the zonotope that the guard keeps lie in every box
    Rng rng(6);
    const Tensor P = Z.rand_point(400, rng);
    const std::vector<double> p = P.data();
    for (const Interval &box : {fm, cert, both}) {
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        bool inside = true;
        for (std::size_t k = 0; k + 1 < p.size(); k += 2) {
            if (p[k] + p[k + 1] >= 1.0) {
                inside = inside && p[k] >= lo[0] - 1e-9 && p[k] <= hi[0] + 1e-9 &&
                         p[k + 1] >= lo[1] - 1e-9 && p[k + 1] <= hi[1] + 1e-9;
            }
        }
        check(inside, "the box holds the cut");
    }
    // 2. both is in each of the others
    const auto within = [](const Interval &in, const Interval &out) {
        return test::close(in.inf().maximum(out.inf()), in.inf(), 1e-9) &&
               test::close(in.sup().minimum(out.sup()), in.sup(), 1e-9);
    };
    check(within(both, fm) && within(both, cert), "both lies in fm and in cert");
    // 3. a method that is none of the three
    check(test::raises([&] { (void)priv_box_cut(cut, static_cast<alg::CutBox>(99), 3); },
                       Error::wrong_value),
          "an unknown method is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    methods_agree();
    return test::finish("location box cut");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
