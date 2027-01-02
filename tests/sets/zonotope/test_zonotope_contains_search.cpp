// test_zonotope_contains_search - the searches for a counterexample of Zonotope::contains

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_zonoSampling.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_zonoSampling.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_zonoSamplingDual.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_zonoSamplingDual.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSampling.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSampling.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSamplingDual.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSamplingDual.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_geneticMaximization.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_geneticMaximization.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_DIRECTMaximization.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_DIRECTMaximization.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrakeDual.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrakeDual.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const char *const kSearches[] = {"sampling", "sampling:primal", "sampling:dual", "opt"};

/// A hexagon: generators (1, 0), (0, 1) and (0.5, 0.5).
Zonotope hexagon() {
    return Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
}

/// The diamond |x| + |y| <= 2.
Zonotope diamond() { return Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, -1.0}})); }

/// The square of half width r.
Zonotope square(double r) { return Zonotope(vec({0.0, 0.0}), Tensor({{r, 0.0}, {0.0, r}})); }

/// The disc of radius r about the origin.
Ellipsoid disc(double r) {
    return Ellipsoid(vec({0.0, 0.0}), Tensor({{r * r, 0.0}, {0.0, r * r}}));
}

/// Corners on the boundary are no counterexample, corners beyond it are.
void squares_in_a_diamond(const std::string &b) {
    const Zonotope Z = diamond();
    for (const std::string method : kSearches) {
        check(Z.contains(square(1.0), method), b + ": " + method + ", touching");
        check(!Z.contains(square(1.5), method), b + ": " + method + ", outside");
        check(Z.contains(Z, method), b + ": " + method + ", itself");
        check(Z.contains(Zonotope(vec({1.0, 1.0}), Tensor({{0.0, 0.0}})), method),
              b + ": " + method + ", a point of the boundary");
        Rng rng(3);
        check(!Z.contains(square(1.5), method, rng, 50), b + ": " + method + " with a generator");
        check(!Z.contains(square(1.5), method, rng, 50, 0.1), b + ": " + method + ", tol 0.1");
        check(Z.contains(square(1.04), method, rng, 50, 0.1), b + ": " + method + ", within tol");
    }
    // a method that draws nothing, with a generator
    Rng rng(4);
    check(Z.contains(square(0.5), "exact", rng) && !Z.contains(square(1.5), "exact", rng, 5),
          b + ": exact with a generator");
    check(Z.contains(square(1.0), "approx:stDual") && !Z.contains(square(1.5), "approx:stDual"),
          b + ": the dual program of approx:st");
}

/// Discs: CORA samples the boundary of the inverse ellipsoid, so it refuses the small one.
void discs_in_a_hexagon(const std::string &b) {
    const Zonotope Z = hexagon();
    for (const std::string method : {"sampling", "sampling:primal", "sampling:dual"}) {
        check(Z.contains(disc(0.1), method), b + ": " + method + ", a small disc");
        check(!Z.contains(disc(3.0), method), b + ": " + method + ", a large disc");
        Rng rng(5);
        check(!Z.contains(disc(3.0), method, rng, 40), b + ": " + method + " with a generator");
    }
    check(Z.contains(disc(0.9)) && !Z.contains(disc(3.0)), b + ": exact on discs");
    check(Z.contains(disc(0.9), "exact:polymax") && Z.contains(disc(0.9), "approx"),
          b + ": polymax and approx on discs");
    check(!square(1.0).contains(disc(1.001)) && square(1.0).contains(disc(0.999)),
          b + ": around the inscribed disc");
    Rng rng(6);
    check(Z.contains(disc(0.9), "approx", rng), b + ": approx with a generator");
    check(Z.contains(Ellipsoid::empty(2)) && Z.contains(Ellipsoid::empty(2), "sampling"),
          b + ": the empty ellipsoid");
}

/// A flat zonotope: a segment holds its parts only; one dimension; a point as outer set.
void flat_and_small(const std::string &b) {
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    const Zonotope part(vec({0.2, 0.2}), Tensor({{0.5, 0.5}}));
    const Zonotope longer(vec({0.0, 0.0}), Tensor({{1.5, 1.5}}));
    const Zonotope across(vec({0.0, 0.0}), Tensor({{0.5, -0.5}}));
    for (const std::string method : kSearches) {
        check(segment.contains(part, method), b + ": " + method + ", a part of a segment");
        check(!segment.contains(longer, method), b + ": " + method + ", beyond the segment");
        check(!segment.contains(across, method), b + ": " + method + ", across the segment");
        const Zonotope line(vec({1.0}), Tensor({{2.0}}));
        check(line.contains(Zonotope(vec({0.0}), Tensor({{0.5}, {0.5}})), method) &&
                  !line.contains(Zonotope(vec({0.0}), Tensor({{1.5}})), method),
              b + ": " + method + " in one dimension");
        const Zonotope point(vec({0.0, 0.0}), Tensor({{0.0, 0.0}}));
        check(!point.contains(part, method), b + ": " + method + ", a point holds no segment");
        const Zonotope edge(vec({0.0, 0.0, 0.0}), Tensor({{1.0, 0.0, 0.0}}));
        check(edge.contains(edge * 0.5, method) && !edge.contains(edge * 2.0, method),
              b + ": " + method + ", a segment in space");
    }
}

/// On random sets a search never says no where the exact test says yes, and holds scaled copies.
void random_sets(const std::string &b) {
    Rng rng(17);
    for (int trial = 0; trial < 12; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 6);
        const Zonotope other = Zonotope::generate_random(rng, 3, std::nullopt, 4);
        const Zonotope inside = (0.5 * Z) + (Z.center() * 0.5);
        const Zonotope S(Z.center(), other.generators() * (trial % 3 + 1) * 0.2);
        const Tensor shape = Tensor::like(Z.center(), {1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3});
        const Ellipsoid E(Z.center(), shape * (0.01 * (trial + 1)));
        for (const std::string method : kSearches) {
            check(Z.contains(Z, method, rng, 60), b + ": " + method + ", Z in Z");
            check(Z.contains(inside, method, rng, 60), b + ": " + method + ", a scaled copy");
            const bool found = !Z.contains(S, method, rng, 60);
            check(!found || !Z.contains(S), b + ": " + method + ", no wrong no");
            if (method != "opt") {
                check(Z.contains(E, method, rng, 60) || !Z.contains(E),
                      b + ": " + method + ", no wrong no for an ellipsoid");
            }
        }
        check(!Z.contains(Z * 30.0 + Z.center() * -29.0, "sampling"), b + ": far larger");
    }
}

/// float32 sets are searched in double precision.
void single_precision(const std::string &b) {
    const Zonotope Z(vec({0.1, 0.3}).to(DType::float32),
                     Tensor({{0.7, 0.1}, {0.2, 0.9}, {0.3, 0.3}}).to(DType::float32));
    for (const std::string method : kSearches) {
        check(Z.contains(Z, method), b + ": " + method + ", float32");
        check(!Z.contains(Z * 2.0, method), b + ": " + method + ", float32 outside");
    }
}

/// The searches refuse what they do not take.
void refusals() {
    const Zonotope Z = diamond();
    Rng rng(1);
    for (const std::string method : kSearches) {
        check(test::raises([&] { Z.contains(vec({0.0, 0.0}), method); }, Error::no_specific_alg),
              "points: " + method);
        check(test::raises([&] { Z.contains(Interval(vec({0.0, 0.0}), vec({1.0, 1.0})), method); },
                           Error::no_specific_alg),
              "an interval: " + method);
    }
    for (const std::string method : {"opt", "approx:st", "approx:stDual", "exact:venum"}) {
        check(test::raises([&] { Z.contains(disc(1.0), method); }, Error::no_specific_alg),
              "an ellipsoid: " + method);
    }
    check(test::raises([&] { Z.contains(Z, "sampling", rng, 0); }, Error::wrong_value),
          "max_eval 0");
    check(test::raises([&] { Z.contains(disc(1.0), "simplex"); }, Error::no_specific_alg),
          "an unknown method");
    check(test::raises([&] { Z.contains(Ellipsoid::empty(3)); }, Error::dimension_mismatch),
          "an ellipsoid of another dimension");
    ChecksScope off(false);
    check(Z.contains(square(0.5), "sampling"), "with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        squares_in_a_diamond(b);
        discs_in_a_hexagon(b);
        flat_and_small(b);
        random_sets(b);
        single_precision(b);
    });
    refusals();
    return test::finish("zonotope contains search");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
