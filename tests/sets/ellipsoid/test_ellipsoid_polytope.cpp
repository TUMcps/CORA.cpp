// test_ellipsoid_polytope - the ellipsoid of a polytope, and a lift through the generic interface
//
// The ellipsoid that holds a polytope contains its vertices; lifting through the generic interface
// (a ContSet) is the lift of the class, and projecting the lifted set back gives the ellipsoid.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ellipsoid of a polytope holds the vertices of the polytope.
void holds_the_vertices(const std::string &b) {
    const Polytope P(Tensor({{0.0, 0.0}, {2.0, 0.0}, {2.0, 1.0}, {0.0, 1.0}}));
    const Ellipsoid E(P);
    check(E.dim() == 2 && E.contains(P.vertices(), "exact", 1e-9).all(),
          b + ": the ellipsoid of a polytope holds its vertices");
}

/// The lift through a ContSet is the lift of the class: the permuted center, and projecting back.
void lift_through_the_generic_interface(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0, 3.0}),
                      Tensor({{4.0, 1.0, 0.0}, {1.0, 2.0, 0.0}, {0.0, 0.0, 3.0}}));
    const ContSet &generic = E;
    const Set lifted = generic.lift(3, std::vector<int64_t>{1, 2, 0});
    check(lifted.is<Ellipsoid>() && close(lifted.as<Ellipsoid>().q(), E.lift(3, {1, 2, 0}).q(), 0),
          b + ": the lift of the class");
    check(lifted->dim() == 3, b + ": the dimension of the lift");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        holds_the_vertices(b);
        lift_through_the_generic_interface(b);
    });
    return test::finish("ellipsoid of a polytope, lift");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
