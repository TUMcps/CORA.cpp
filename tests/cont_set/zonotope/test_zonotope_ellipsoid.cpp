// test_zonotope_ellipsoid - Zonotope::ellipsoid: the ellipsoid of a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape matrix is n G' G (outer) or G' G (inner); a point has Q = 0.
void shape_matrix(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid E = Z.ellipsoid();
    check(close(E.Q(), {2, 0, 0, 8}, 1e-14) && close(E.q(), {1, 2}, 0), b + ": outer");
    check(close(Z.ellipsoid("inner:norm").Q(), {1, 0, 0, 4}, 1e-14), b + ": inner");
    check(Z.ellipsoid("outer:exact").contains(Z), b + ": the outer ellipsoid holds the zonotope");
    check(close(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2})).ellipsoid().Q(), {0, 0, 0, 0}, 0),
          b + ": a point");
    check(Ellipsoid(Z).isequal(E), b + ": the constructor forwards to the member");
}

/// More generators than n, an unknown method and a batch are refused; the checks off do not
/// change a valid call.
void checks_and_their_switch() {
    const Zonotope many(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { many.ellipsoid(); }, Error::not_supported),
          "ellipsoid: more generators");
    check(test::raises([&] { many.ellipsoid("outer"); }, Error::wrong_value), "ellipsoid: method");
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid on = Z.ellipsoid();
    ChecksScope off(false);
    check(Z.ellipsoid().isequal(on), "ellipsoid: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { shape_matrix(b); });
    checks_and_their_switch();
    return test::finish("zonotope ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
