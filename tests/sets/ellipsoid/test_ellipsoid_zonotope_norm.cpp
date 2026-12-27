// test_ellipsoid_zonotope_norm - the zonotopes of an ellipsoid by the norm methods

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@ellipsoid/zonotope.m
// CORA: contSet/@ellipsoid/private/priv_encZonotope.m
// CORA: contSet/@ellipsoid/private/priv_inscZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether A holds B in random directions.
bool holds(const ContSet &A, const ContSet &B, Rng &rng) {
    for (int k = 0; k < 60; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(A.dim()));
        if (test::support(B, d) > test::support(A, d) + 1e-7) {
            return false;
        }
    }
    return true;
}

/// The unit disc: with two generators the square around and in it, with many a close polygon.
void disc(const std::string &b) {
    const Ellipsoid ball(Tensor::eye(2));
    check(test::close(ball.zonotope("outer:norm", 2).generators().abs().sum().item(), 2.0),
          b + ": the square around the disc");
    check(test::close(ball.zonotope("inner:norm", 2).generators().abs().sum().item(),
                      2.0 / std::sqrt(2.0)),
          b + ": the square in the disc");
    // the 2 m-gon around the unit disc has the vertices at 1 / cos(pi / (2 m))
    const Zonotope Z = ball.zonotope("outer:norm", 8);
    check(Z.nr_generators() == 8 && test::close(Z.norm(Tensor::Norm::two, "exact").item(),
                                                1.0 / std::cos(std::acos(-1.0) / 16.0), 1e-6),
          b + ": the regular 16-gon");
}

/// Full-dimensional and flat ellipsoids: the outer set holds E, the inner ones lie in it, and more
/// generators are closer.
void enclosures(const std::string &b) {
    Rng rng(2);
    const Ellipsoid E(vec({1.0, 0.0, -1.0}),
                      Tensor({{4.0, 1.0, 0.0}, {1.0, 2.0, 0.3}, {0.0, 0.3, 1.0}}));
    const Ellipsoid flat(vec({0.0, 1.0, 0.0}),
                         Tensor({{1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 0.0, 4.0}}));
    for (const Ellipsoid &S : {E, flat}) {
        double last = 1e9;
        for (const int64_t m : {3, 5, 10}) {
            const Zonotope outer = S.zonotope("outer:norm", m);
            check(outer.nr_generators() == m && holds(outer, S, rng), b + ": outer:norm");
            check(holds(S, S.zonotope("inner:norm", m), rng), b + ": inner:norm");
            check(holds(S, S.zonotope("inner:norm_bnd", m), rng), b + ": inner:norm_bnd");
            last = std::min(last, outer.generators().abs().sum().item());
        }
    }
    const double size3 = E.zonotope("outer:norm", 3).volume().item(),
                 size12 = E.zonotope("outer:norm", 12).volume().item();
    check(size12 < size3, b + ": more generators, a smaller set");
}

/// A line, the default number of generators, and what is refused.
void special() {
    const Ellipsoid line(vec({1.0}), Tensor({{4.0}}));
    for (const auto *method : {"outer:norm", "inner:norm", "inner:norm_bnd"}) {
        const Zonotope Z = line.zonotope(method, 3);
        check(test::close(Z.interval().inf(), {-1.0}) && test::close(Z.interval().sup(), {3.0}),
              std::string("a line: ") + method);
    }
    const Ellipsoid E(Tensor({{4.0, 1.0}, {1.0, 2.0}}));
    check(E.zonotope("outer:norm").nr_generators() == 2, "the rank is the default");
    using test::raises;
    check(raises([&] { E.zonotope("outer:norm", 1); }, Error::wrong_value), "too few");
    check(raises([&] { E.zonotope("outer:norm_bnd", 3); }, Error::not_supported), "outer:norm_bnd");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        disc(b);
        enclosures(b);
    });
    special();
    return test::finish("ellipsoid zonotope norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
