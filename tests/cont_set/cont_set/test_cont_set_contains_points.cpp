// test_cont_set_contains_points - ContSet::contains: every class answers one flag per point

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the entry on ContSet and the mask of one flag per point are CORA.cpp's.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "unregistered_set.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Four points: the center, one inside, one far outside, one inside.
Tensor points() { return Tensor({{0.0, 0.0}, {0.5, 0.5}, {3.0, 3.0}, {-0.5, 0.2}}); }

/// The expression x^2 + y^2 - r^2 of the states 0 and 1: the disc of radius r around the origin.
tensor::Expr aux_disc(double r) {
    const tensor::Expr x = tensor::Expr::var(0), y = tensor::Expr::var(1);
    return tensor::pow(x, 2) + tensor::pow(y, 2) - r * r;
}

/// A set of one class and the flags it answers for points(): most hold the points 0, 1 and 3 and
/// not the point 2, the empty set holds none and the whole space every one.
struct Case {
    std::string name;
    Set set;
    std::vector<double> flags;
};

/// One set of each class with point containment, around the origin.
std::vector<Case> cases() {
    const std::vector<double> mixed = {1.0, 1.0, 0.0, 1.0};
    const Tensor I2 = Tensor::eye(2);
    const Zonotope Z(vec({0.0, 0.0}), I2);
    const Tensor corners({{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}});
    return {
        {"Zonotope", Set(Z), mixed},
        {"Interval", Set(Interval(vec({-1.0, -1.0}), vec({1.0, 1.0}))), mixed},
        {"Capsule", Set(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 1.0)), mixed},
        {"Ellipsoid", Set(Ellipsoid(vec({0.0, 0.0}), I2)), mixed},
        // the polytope in both forms
        {"Polytope (halfspaces)",
         Set(Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                      vec({1.0, 1.0, 1.0, 1.0}))),
         mixed},
        {"Polytope (vertices)", Set(Polytope(corners)), mixed},
        {"ConZonotope", Set(ConZonotope(Z)), mixed},
        {"ZonoBundle", Set(ZonoBundle({Z, Z})), mixed},
        // the sets of the other families
        {"LevelSet", Set(LevelSet(aux_disc(1.5), 2, CompOp::le)), mixed},
        {"Polygon", Set(Polygon(corners)), mixed},
        {"EmptySet", Set(EmptySet(2)), {0.0, 0.0, 0.0, 0.0}},
        {"Fullspace", Set(Fullspace(2)), {1.0, 1.0, 1.0, 1.0}},
    };
}

/// The flags of the mask are the expected ones, in the shape of the points without their last axis.
void flags_per_point(const std::string &b, const Case &c) {
    const ContSet &S = *c.set;
    const Mask m = S.contains(points());
    check(m.tensor().shape() == Shape({4}) && test::close(m.tensor(), c.flags),
          b + ": " + c.name + ": a flag per point");
    check(m.all() == std::all_of(c.flags.begin(), c.flags.end(), [](double f) { return f != 0.0; }),
          b + ": " + c.name + ": all() is every flag");
}

/// Each flag is what the set answers for the point alone, and that answer is a 0-d mask.
void agrees_with_each_point(const std::string &b, const Case &c) {
    const ContSet &S = *c.set;
    const Tensor P = points();
    const Mask all = S.contains(P);
    bool same = true, scalar = true;
    for (int64_t k = 0; k < 4; ++k) {
        const Mask one = S.contains(P.slice(0, k, k + 1).reshape(Shape{2}));
        scalar = scalar && one.tensor().ndim() == 0;
        same = same && test::close(one.tensor().reshape(Shape{1}), all.tensor().slice(0, k, k + 1));
    }
    check(scalar, b + ": " + c.name + ": one point, a 0-d mask");
    check(same, b + ": " + c.name + ": each flag is the answer for the point alone");
}

/// Points (2, 2, n) give flags (2, 2); no points give no flags, in the shape of the points.
void shapes(const std::string &b, const Case &c) {
    const ContSet &S = *c.set;
    const Tensor grid = points().reshape(Shape{2, 2, 2});
    const Mask g = S.contains(grid);
    check(g.tensor().shape() == Shape({2, 2}) && test::close(g.tensor().reshape(Shape{4}), c.flags),
          b + ": " + c.name + ": the shape of the points without the last axis");
    check(S.contains(Tensor::zeros({0, 2})).tensor().shape() == Shape({0}),
          b + ": " + c.name + ": no points, an empty mask");
    check(S.contains(Tensor::zeros({3, 0, 2})).tensor().shape() == Shape({3, 0}) &&
              S.contains(Tensor::zeros({0, 2})).all(),
          b + ": " + c.name + ": no points in a batch, an empty mask, all() true");
}

/// A negative tolerance and points of another dimension are refused, for every class alike.
void refusals(const std::string &b, const Case &c) {
    const ContSet &S = *c.set;
    check(test::raises([&] { S.contains(points(), "exact", -1.0); }, Error::wrong_value),
          b + ": " + c.name + ": tol < 0");
    check(test::raises([&] { S.contains(Tensor::zeros({2, 3})); }, Error::dimension_mismatch),
          b + ": " + c.name + ": points of another dimension");
}

/// The mask of a polynomial level set is the same: a flag per point, 0-d for one point.
void poly_level_set(const std::string &b) {
    const PolyLevelSet line(Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({1.0}, {1}),
                            {{1, 0}, {0, 1}}, 2);
    const Tensor P = Tensor({{1.0, -0.5}, {0.5, 0.0}, {1.0, 0.9}, {1.0, 2.0}});
    const Mask m = line.contains(P);
    check(m.tensor().shape() == Shape({4}) && test::close(m.tensor(), {1.0, 0.0, 1.0, 0.0}),
          b + ": PolyLevelSet: a flag per point");
    check(line.contains(vec({1.0, -0.5})).tensor().ndim() == 0 &&
              line.contains(Tensor::zeros({0, 2})).tensor().shape() == Shape({0}),
          b + ": PolyLevelSet: one point, no points");
}

/// A class without point containment raises Error::noops.
void without_points() {
    const test::UnregisteredSet U;
    check(test::raises([&] { U.contains(Tensor::zeros({2, 2})); }, Error::noops),
          "contains: a class without points is noops");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const Case &c : cases()) {
            flags_per_point(b, c);
            agrees_with_each_point(b, c);
            shapes(b, c);
            refusals(b, c);
        }
        poly_level_set(b);
    });
    without_points();
    return test::finish("cont_set contains points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
