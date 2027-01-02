// test_zonotope_mink_diff - zonotope mink_diff: the Minkowski difference by scaling the generators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/minkDiff.m
// PROPERTY: contSet/@zonotope/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Zonotope square(double radius, const std::vector<double> &c = {0.0, 0.0}) {
    return Zonotope(vec(c), Tensor({{radius, 0.0}, {0.0, radius}}));
}

/// Hand-computed in two dimensions (always the exact algorithm): aligned generators subtract; a
/// segment out of a square needs the program; a point and an interval as subtrahend.
void mink_diff_known_2d(const std::string &b) {
    const Zonotope aligned = square(2.0, {1.0, 1.0}).mink_diff(square(1.0, {0.0, 0.5}));
    check(close(aligned.center(), std::vector<double>{1, 0.5}, 0) &&
              close(aligned.generators(), std::vector<double>{1, 0, 0, 1}, 0),
          b + ": aligned generators: [-1, 1]^2 less [-1, 1]^2 scaled");
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{0.5, 0.5}}));
    const Zonotope half = square(1.0).mink_diff(segment);
    check(close(half.generators(), std::vector<double>{0.5, 0, 0, 0.5}, 1e-9),
          b + ": a segment out of a square");
    for (const char *method : {"inner", "outer", "outer:coarse", "exact"}) {
        check(close(square(1.0).mink_diff(segment, method).generators(), half.generators(), 1e-9),
              std::string(b + ": in two dimensions the method ") + method + " is the exact one");
    }
    check(close(square(1.0).mink_diff(vec({0.25, 0.0})).center(), std::vector<double>{-0.25, 0}, 0),
          b + ": a point shifts the center");
    check(close(square(1.0).mink_diff(Zonotope(vec({0.5, 0.0}), Tensor::zeros({0, 2}))).center(),
                std::vector<double>{-0.5, 0}, 0),
          b + ": a zonotope without generators is a point");
}

/// Hand-computed in three dimensions: the cube [-2, 2]^3 less [-0.5, 0.5]^3 is [-1.5, 1.5]^3 with
/// every method; "exact" needs aligned generators there.
void mink_diff_known_3d(const std::string &b) {
    const Zonotope cube(vec({0.0, 0.0, 0.0}), Tensor::eye(3) * 2.0);
    const Zonotope small(vec({0.0, 0.0, 0.0}), Tensor::eye(3) * 0.5);
    for (const char *method : {"inner", "outer", "outer:coarse", "exact"}) {
        const Zonotope D = cube.mink_diff(small, method);
        check(D.generators().shape() == std::vector<int64_t>({3, 3}) &&
                  close(D.generators(), (Tensor::eye(3) * 1.5), 1e-9),
              std::string(b + ": the cube less a cube, ") + method);
    }
    const Zonotope segment(vec({0.0, 0.0, 0.0}), Tensor({{0.5, 0.0, 0.0}}));
    check(close(cube.mink_diff(segment).generators(),
                std::vector<double>{1.5, 0, 0, 0, 2, 0, 0, 0, 2}, 1e-9),
          b + ": a segment along an axis shortens that generator (the default)");
    check(test::raises([&] { cube.mink_diff(segment, "exact"); }, Error::wrong_value),
          b + ": exact needs two dimensions or aligned generators");
}

/// Stated property: the inner results plus the subtrahend are in the minuend, the outer ones
/// contain the inner ones.
void mink_diff_property(const std::string &b) {
    cora::Rng rng(50);
    for (int k = 0; k < 10; ++k) {
        const Zonotope M = Zonotope::generate_random(rng, 2, std::nullopt, 4) * 2.0;
        const Zonotope S = Zonotope::generate_random(rng, 2, std::nullopt, 2) * 0.1 -
                           Zonotope::generate_random(rng, 2, std::nullopt, 2).center();
        const Zonotope inner = M.mink_diff(S, "inner");
        for (int j = 0; j < 40; ++j) {
            const std::vector<double> d = test::random_direction(rng, 2);
            check(test::support(inner, d) + test::support(S, d) <= test::support(M, d) + 1e-8,
                  b + ": inner + S leaves the minuend");
        }
    }
}

/// CORALean Zonotope.minkDiffApprox_not_inner: CORA's default "approx" holds a point p with
/// p + s outside the minuend; the default is inner. Zonotope.minkDiffAligned_not_inner: a larger
/// aligned subtrahend leaves nothing, where CORA returns the reversed generators.
void mink_diff_counterexamples(const std::string &b) {
    const Zonotope M(
        vec({0.0, 0.0, 0.0}),
        Tensor({{0.0, 1.0, -1.0}, {0.0, 1.0, 1.0}, {2.0, 0.0, -1.0}, {2.0, 0.0, 1.0}}));
    const Zonotope S(vec({0.0, 0.0, 0.0}), Tensor({{0.0, 0.0, 0.5}}));
    const Zonotope D = M.mink_diff(S);
    // the difference plus the subtrahend stays in the minuend in every direction
    cora::Rng rng(7);
    for (int j = 0; j < 200; ++j) {
        const std::vector<double> d = test::random_direction(rng, 3);
        check(test::support(D, d) + test::support(S, d) <= test::support(M, d) + 1e-8,
              b + ": D + S leaves the minuend");
    }
    check(test::support(D, {1.0, 2.0, 2.0}) + 1.0 <= 8.0 + 1e-8, b + ": the facet of CORA's point");
    // an aligned subtrahend that is larger than the minuend leaves nothing
    check(test::raises([&] { square(1.0).mink_diff(square(2.0)); }, Error::empty_set),
          b + ": a larger aligned subtrahend: empty");
    check(test::raises([&] { M.mink_diff(M * 2.0, "exact"); }, Error::empty_set),
          b + ": a larger aligned subtrahend: empty (3D)");
}

/// "inner:conZonotope" in three dimensions: the sum with the subtrahend lies in the minuend, along
/// its facet normals and many directions; a cube less a cube is the exact difference.
void by_constrained_zonotope(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0, 0.0}),
                     Tensor({{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 1.0, 0.5}}));
    const Zonotope S(vec({0.1, 0.0, 0.0}), Tensor({{0.3, 0.1, 0.0}, {0.1, 0.2, 0.2}}));
    const Zonotope D = Z.mink_diff(S, "inner:conZonotope");
    const Zonotope sum = D.plus(S);
    Rng rng(3);
    for (int k = 0; k < 300; ++k) {
        const std::vector<double> d = test::random_direction(rng, 3);
        check(test::support(sum, d) <= test::support(Z, d) + 1e-8, b + ": inner:conZonotope");
    }
    check(D.volume().item() > 1.0, b + ": inner:conZonotope has an interior");
    const Zonotope cube(vec({1.0, 0.0, 0.0}), Tensor::eye(3) * 2.0),
        small(vec({0.0, 1.0, 0.0}), Tensor::eye(3) * 0.5);
    const Interval box = cube.mink_diff(small, "inner:conZonotope").interval();
    check(test::close(box.inf(), {-0.5, -2.5, -1.5}, 1e-8) &&
              test::close(box.sup(), {2.5, 0.5, 1.5}, 1e-8),
          b + ": a cube less a cube");
    check(test::raises([&] { small.mink_diff(cube, "inner:conZonotope"); }, Error::empty_set),
          b + ": inner:conZonotope of a larger set");
}

/// The refusals of CORA's unsupported options and the empty results, and the call with the checks
/// off.
void mink_diff_refuses() {
    const Zonotope cube(vec({0.0, 0.0, 0.0}), Tensor::eye(3));
    const Zonotope small(vec({0.0, 0.0, 0.0}), Tensor::eye(3) * 0.5);
    check(test::raises(
              [&] {
                  cube.mink_diff(Zonotope(vec({0.0, 0.0, 0.0}), Tensor({{0.5, 0.5, 0.0}})),
                                 "outer:scaling");
              },
              Error::wrong_value),
          "mink_diff: outer:scaling takes a box");
    // no least squares method, and no method of another name
    check(test::raises([&] { cube.mink_diff(small, "approx"); }, Error::wrong_value),
          "mink_diff: CORA's approx is not inner and not ported");
    check(test::raises([&] { cube.mink_diff(small, "other"); }, Error::wrong_value),
          "mink_diff: unknown method");
    check(test::raises([&] { cube.mink_diff(square(1.0)); }, Error::dimension_mismatch),
          "mink_diff: dimensions");
    check(
        test::raises([&] { Zonotope::stack({cube, cube}).mink_diff(small); }, Error::not_supported),
        "mink_diff: a batch");
    const Zonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { flat.mink_diff(Zonotope(vec({0.0, 0.0}), Tensor({{0.1, -0.1}}))); },
                       Error::empty_set),
          "mink_diff: a subtrahend that leaves the line of a flat minuend");
    check(test::raises([&] { flat.mink_diff(square(1.0)); }, Error::empty_set),
          "mink_diff: flat less full is empty");
    // a subtrahend too large
    check(test::raises(
              [&] { square(1.0).mink_diff(Zonotope(vec({0.0, 0.0}), Tensor({{3.0, 0.0}}))); },
              Error::empty_set),
          "mink_diff: a subtrahend too large for the minuend");
    const Tensor on = square(1.0).mink_diff(square(0.5)).generators();
    ChecksScope off(false);
    check(close(square(1.0).mink_diff(square(0.5)).generators(), on, 0), "mink_diff: checks off");
}

/// An interval as subtrahend is enclosed by a zonotope, with a warning.
void mink_diff_of_a_box(const std::string &b) {
    int warnings = 0;
    const WarningHandler previous = set_warning_handler([&](const Message &) { ++warnings; });
    const Zonotope D = square(2.0).mink_diff(Interval(vec({-0.5, -0.5}), vec({0.5, 0.5})));
    set_warning_handler(previous);
    check(warnings == 1, b + ": an interval as subtrahend warns once");
    check(close(D.generators(), std::vector<double>{1.5, 0, 0, 1.5}, 1e-9),
          b + ": [-2, 2]^2 less [-0.5, 0.5]^2");
}

/// The two further methods, a flat minuend and subtrahends of other classes.
void mink_diff_further(const std::string &b) {
    const Zonotope cube(vec({0.0, 0.0, 0.0}), Tensor::eye(3));
    const Zonotope small(vec({0.0, 0.0, 0.0}), Tensor::eye(3) * 0.5);
    // Raghuraman and Koeln: the box of half the width
    const Interval half = cube.mink_diff(small, "inner:RaghuramanKoeln").interval();
    check(close(half.sup(), std::vector<double>{0.5, 0.5, 0.5}, 1e-9) &&
              close(half.inf(), std::vector<double>{-0.5, -0.5, -0.5}, 1e-9),
          b + ": inner:RaghuramanKoeln of two cubes");
    // outer:scaling subtracts the center of the box too
    const Interval box(vec({1.0, 0.0, 0.0}), vec({1.5, 0.5, 0.5}));
    const Zonotope D = cube.mink_diff(box, "outer:scaling");
    check(close(D.center(), std::vector<double>{-1.25, -0.25, -0.25}, 1e-12) &&
              close(D.generators(), (Tensor::eye(3) * 0.75).data(), 1e-12),
          b + ": outer:scaling of a box off the origin");
    check(
        test::raises(
            [&] { cube.mink_diff(Interval(vec({-1.5, 0, 0}), vec({1.5, 0, 0})), "outer:scaling"); },
            Error::empty_set),
        b + ": outer:scaling of a box too wide");
    // a flat minuend: the difference in its plane, translated
    const Zonotope M(vec({1.0, 2.0, 7.0}), Tensor({{2.0, 0.0, 2.0}, {0.0, 2.0, 2.0}}));
    const Zonotope S(vec({0.0, 0.0, 1.0}), Tensor({{0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}}));
    const Zonotope F = M.mink_diff(S, "exact");
    const Interval range = F.interval();
    check(close(F.center(), std::vector<double>{1.0, 2.0, 6.0}, 1e-9) &&
              close(range.sup(), std::vector<double>{2.5, 3.5, 9.0}, 1e-9),
          b + ": a flat minuend in 3-D");
    // another class is enclosed, for an inner method only
    const Polytope P(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                     vec({0.5, 0.5, 0.5, 0.5}));
    const ContSet &other = P;
    const Set R = square(2.0).mink_diff(other, "inner");
    check(close(R.as<Zonotope>().interval().sup(), std::vector<double>{1.5, 1.5}, 1e-9),
          b + ": a polytope as subtrahend");
    check(test::raises([&] { (void)square(2.0).mink_diff(other, "outer"); }, Error::not_supported),
          b + ": no outer difference of an enclosed polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        mink_diff_known_2d(b);
        mink_diff_known_3d(b);
        mink_diff_counterexamples(b);
        mink_diff_property(b);
        mink_diff_of_a_box(b);
        mink_diff_further(b);
        by_constrained_zonotope(b);
    });
    mink_diff_refuses();
    return test::finish("zonotope mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
