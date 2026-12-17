// test_ellipsoid_con_poly_zono - Ellipsoid::con_poly_zono and ConPolyZono(Ellipsoid)
//
// Hand case: a ball around (1, 0) has one factor per generator and the constraint
// -beta / 2 + sum alpha^2 = 1 / 2. The stated property on random ellipsoids: the generators have
// the Gram matrix Q and the constructor forwards; an empty ellipsoid has none, and the answer is
// the same with the checks off.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/conPolyZono.m
// PROPERTY: contSet/@ellipsoid/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exponents, the constraint and the center of a ball.
void con_poly_zono_hand_case(const std::string &b) {
    const Ellipsoid ball(vec({1.0, 0.0}), Tensor::eye(2));
    const ConPolyZono set = ball.con_poly_zono();
    check(set.exponents().size() == 2 && set.exponents()[1][1] == 1 && set.exponents()[1][2] == 0,
          b + ": one factor per generator");
    check(close(set.A(), Tensor({{-0.5, 1.0, 1.0}}), 0) && close(set.b(), vec({0.5}), 0),
          b + ": the constraint -beta / 2 + sum alpha^2 = 1 / 2");
    check(close(set.c(), ball.q(), 0), b + ": the center");
}

/// The generators have the shape Q as their Gram matrix.
void con_poly_zono_property(const std::string &b) {
    Rng rng(4);
    for (const int64_t n : {2, 3}) {
        const Ellipsoid E = test::random_ellipsoid(rng, n);
        const ConPolyZono set = E.con_poly_zono();
        check(close(set.generators().matrix_transpose().matmul(set.generators()), E.Q(), 1e-8),
              b + ": the generators have the shape Q");
        check(ConPolyZono(E).exponents() == set.exponents(), b + ": the constructor forwards");
    }
}

/// An empty ellipsoid has no conversion; the answer is the same with the checks off.
void checks_and_their_switch() {
    check(test::raises([&] { Ellipsoid::empty(2).con_poly_zono(); }, Error::empty_set),
          "con_poly_zono: empty");
    const Ellipsoid E(Tensor::eye(2));
    const Tensor on = E.con_poly_zono().generators();
    ChecksScope off(false);
    check(close(E.con_poly_zono().generators(), on, 0),
          "con_poly_zono: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        con_poly_zono_hand_case(b);
        con_poly_zono_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
