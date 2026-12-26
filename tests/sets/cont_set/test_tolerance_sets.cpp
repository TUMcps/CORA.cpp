// test_tolerance_sets - tol is a distance in every set class, whatever the size of the set
//
// For each class a point at 0.5 tol beyond the set is in and one at 2 tol is out, for a set of the
// size 1 and of the size 1000 at the same tol; with nothing set a set of the size 1e6 holds itself.

// Authors:       Claude Sonnet 5.6
// Written:       26-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's containment tolerances are relative

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kTol = 0.1;

/// Whether S holds the point (x, 0) at kTol.
template <class SetT>
bool aux_holds(const SetT &S, double x) {
    return S.contains(test::vec({x, 0.0}), "exact", kTol).all();
}

/// S reaches to (s, 0) along the first axis: 0.5 tol beyond is in, 2 tol beyond is out.
template <class SetT>
void aux_beyond(const std::string &name, const SetT &S, double s) {
    const std::string what = name + " of the size " + std::to_string(int(s));
    check(aux_holds(S, s + 0.5 * kTol), what + ": 0.5 tol beyond is in");
    check(!aux_holds(S, s + 2 * kTol), what + ": 2 tol beyond is out");
}

/// |x| + |y| <= s as a zonotope.
Zonotope aux_diamond(double s) {
    return Zonotope(test::vec({0.0, 0.0}), Tensor({{s / 2, s / 2}, {s / 2, -s / 2}}));
}

/// The same as halfspaces and as vertices.
Polytope aux_halfspaces(double s) {
    return Polytope(Tensor({{1.0, 1.0}, {1.0, -1.0}, {-1.0, 1.0}, {-1.0, -1.0}}),
                    test::vec({s, s, s, s}));
}
Polytope aux_vertex_form(double s) {
    return Polytope(Tensor({{s, 0.0}, {0.0, s}, {-s, 0.0}, {0.0, -s}}));
}


// Cases -------------------------------------------------------------------------------------------

void points_beyond_every_class() {
    for (const double s : {1.0, 1000.0}) {
        const Interval I(test::vec({-s, -s}), test::vec({s, s}));
        check(I.contains(test::vec({s + 0.5 * kTol, 0.0}), kTol).all(), "interval: 0.5 tol");
        check(!I.contains(test::vec({s + 2 * kTol, 0.0}), kTol).all(), "interval: 2 tol");
        // |x| + |y| <= s in every class that holds it
        const Zonotope Z = aux_diamond(s);
        aux_beyond("zonotope", Z, s);
        aux_beyond("constrained zonotope", ConZonotope(Z), s);
        aux_beyond("zonotope bundle", ZonoBundle({Z, Z}), s);
        aux_beyond("halfspace polytope", aux_halfspaces(s), s);
        aux_beyond("vertex polytope", aux_vertex_form(s), s);
        const Ellipsoid E(Tensor({{s * s, 0.0}, {0.0, s * s / 4}}));
        aux_beyond("ellipsoid", E, s);
        const Capsule C(test::vec({0.0, 0.0}), test::vec({s / 2, 0.0}), s / 2);
        check(C.contains(test::vec({s + 0.5 * kTol, 0.0}), kTol).all(), "capsule: 0.5 tol");
        check(!C.contains(test::vec({s + 2 * kTol, 0.0}), kTol).all(), "capsule: 2 tol");
    }
}

void sets_beyond_a_set() {
    for (const double s : {1.0, 1000.0}) {
        const auto point = [&](double x) {
            return Zonotope(test::vec({x, 0.0}), Tensor::zeros({0, 2}));
        };
        const auto box = [&](double x) {
            return Interval(test::vec({x, 0.0}), test::vec({x, 0.0}));
        };
        // the sets that hold, and the point sets and boxes beyond them
        const Zonotope Z = aux_diamond(s);
        const Polytope P = aux_halfspaces(s);
        const Ellipsoid E(Tensor({{s * s, 0.0}, {0.0, s * s / 4}}));
        for (const char *method : {"exact", "exact:venum", "exact:polymax", "approx"}) {
            check(Z.contains(point(s + 0.5 * kTol), method, kTol),
                  "zonotope holds, " + std::string(method));
            check(!Z.contains(point(s + 2 * kTol), method, kTol),
                  "zonotope refuses, " + std::string(method));
        }
        // every other class that holds sets
        check(P.contains(box(s + 0.5 * kTol), "exact", kTol), "polytope holds a box");
        check(!P.contains(box(s + 2 * kTol), "exact", kTol), "polytope refuses a box");
        check(P.contains(point(s + 0.5 * kTol), "exact", kTol), "polytope holds a zonotope");
        check(!P.contains(point(s + 2 * kTol), "exact", kTol), "polytope refuses a zonotope");
        check(E.contains(point(s + 0.5 * kTol), "exact", kTol), "ellipsoid holds a zonotope");
        check(!E.contains(point(s + 2 * kTol), "exact", kTol), "ellipsoid refuses a zonotope");
        const ZonoBundle B({Z, Z});
        check(B.contains(point(s + 0.5 * kTol), "exact", kTol), "bundle holds a zonotope");
        check(!B.contains(point(s + 2 * kTol), "exact", kTol), "bundle refuses a zonotope");
    }
}

// halfspaces moved out alone would hold (-10, 0), which is 10 away from the wedge
void a_sharp_corner() {
    const Polytope wedge(Tensor({{0.0, -1.0}, {-0.01, 1.0}}), test::vec({0.0, 0.0}));
    check(!aux_holds(wedge, -10.0), "10 before the corner is out");
    check(aux_holds(wedge, -0.05), "0.05 before the corner is in");
}

// numbers keep CORA's withinTol: absolute or relative
void numbers_stay_relative() {
    const Interval I(test::vec({0.0}), test::vec({1000.0}));
    const Interval J(test::vec({0.0}), test::vec({1001.0}));
    check(I.isequal(J, 0.01), "isequal: relative to the numbers");
    check(within_tol(1000.0, 1001.0, 0.01) && !within_distance(1000.0, 1001.0, 0.01),
          "within_tol is relative, within_distance is not");
    // opposite infinities are no distance apart at any tol
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor apart = within_distance(Tensor({inf, inf}), Tensor({-inf, inf}), 0.1);
    check(!within_distance(inf, -inf, 0.1) && test::close(apart, {0, 1}), "opposite infinities");
}

void the_default_forgives_rounding() {
    const double s = 1e6;
    const Tensor c = test::vec({s / 3, -s / 7});
    const Tensor G = Tensor({{s / 3, s / 7}, {s / 11, -s / 13}, {s / 17, s / 19}});
    const Zonotope Z(c, G);
    const Interval I = Z.interval();
    check(I.contains(I.inf()).all() && I.contains(I.sup()).all(), "interval holds its corners");
    // every class against itself
    check(Z.contains(Z), "zonotope holds itself");
    check(Z.contains(Zonotope(c, G * 1.0)), "zonotope holds its copy");
    const Polytope P = Z.polytope();
    check(P.contains(P), "polytope holds itself");
    const Ellipsoid E(c, Tensor({{s * s, s}, {s, s * s / 3}}));
    check(E.contains(E), "ellipsoid holds itself");
    const Capsule C(c, test::vec({s / 3, s / 7}), s / 11);
    check(C.contains(C), "capsule holds itself");
    const ZonoBundle B({Z, Z});
    check(B.contains(B), "bundle holds itself");
    check(ConZonotope(Z).contains(Z), "constrained zonotope holds its zonotope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Trial only: a conversion that MSVC refuses and GCC accepts, to see feedback-windows find it.
int narrowed(std::size_t n) { return n; }

int main() {
    points_beyond_every_class();
    sets_beyond_a_set();
    a_sharp_corner();
    numbers_stay_relative();
    the_default_forgives_rounding();
    return test::finish("tolerance of the sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
