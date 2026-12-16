// test_level_set_property - the constraints of a level set against their direct evaluation
//
// On seeded random points and boxes, with the constraints written twice (as expressions and as
// host functions): the values at points are the host functions', the values over a box enclose
// those of every sampled point of it, the partial derivatives agree with central finite
// differences, `contains` says what the brute force says on points and never accepts a box that
// has a point outside, `is_intersecting` never misses a sampled point of the set it is given, and
// the empty and the whole level set hold no point and every point.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/levelSet/functions
// PROPERTY: contSet/@levelSet/contains_.m
// PROPERTY: contSet/@levelSet/isIntersecting_.m
// PROPERTY: contSet/@levelSet/empty.m
// PROPERTY: contSet/@levelSet/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "level_set_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// f0 = (x - 0.2)^2 + (y + 0.1)^2 - 1.44 and f1 = x y + sin(x) - 0.3, as host functions.
double host_f0(const std::vector<double> &p) {
    return (p[0] - 0.2) * (p[0] - 0.2) + (p[1] + 0.1) * (p[1] + 0.1) - 1.44;
}
double host_f1(const std::vector<double> &p) { return p[0] * p[1] + std::sin(p[0]) - 0.3; }

/// The same as expressions.
std::vector<Expr> expressions() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    return {pow(x - 0.2, 2) + pow(y + 0.1, 2) - 1.44, x * y + sin(x) - 0.3};
}

/// A random box in [-2, 2]^2 and a random point of it.
struct Box {
    Interval I;
    std::vector<double> lo, hi;
    std::vector<double> point(Rng &rng) const {
        return {rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])};
    }
};

Box random_box(Rng &rng, double width) {
    const std::vector<double> lo = rng.uniform(2, -2.0, 1.5), w = rng.uniform(2, 0.0, width);
    const std::vector<double> hi = {lo[0] + w[0], lo[1] + w[1]};
    return {test::box(lo, hi), lo, hi};
}

/// The values at points are the host's, over a box they enclose the values at its points, and the
/// derivatives are those of the finite differences.
void values_and_derivatives(Rng &rng) {
    const LevelSet L(expressions(), 2, {CompOp::le, CompOp::lt});
    for (int rep = 0; rep < 30; ++rep) {
        const std::vector<double> p = rng.uniform(2, -2.0, 2.0);
        const std::vector<double> y = L.fun_han(Tensor::from_data(p, {1, 2})).data();
        check(std::abs(y[0] - host_f0(p)) < 1e-12 && std::abs(y[1] - host_f1(p)) < 1e-12,
              "fun_han: the values at a point");
        // the partial derivatives against central differences of the host functions
        const double h = 1e-6;
        bool close = true;
        for (int64_t j = 0; j < 2; ++j) {
            std::vector<double> pp(p), pm(p);
            pp[size_t(j)] += h;
            pm[size_t(j)] -= h;
            const double d0 = (host_f0(pp) - host_f0(pm)) / (2 * h),
                         d1 = (host_f1(pp) - host_f1(pm)) / (2 * h);
            close = close && std::abs(L.gradient(0, j).eval(p) - d0) < 1e-5 &&
                    std::abs(L.gradient(1, j).eval(p) - d1) < 1e-5;
        }
        check(close, "gradient: the partial derivatives are the finite differences");
        // the values over a box enclose the values at its points
        const Box B = random_box(rng, 1.5);
        const Interval J = L.fun_han(B.I);
        const std::vector<double> lo = J.inf().data(), hi = J.sup().data();
        bool encloses = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> q = B.point(rng);
            encloses = encloses && host_f0(q) >= lo[0] - 1e-12 && host_f0(q) <= hi[0] + 1e-12 &&
                       host_f1(q) >= lo[1] - 1e-12 && host_f1(q) <= hi[1] + 1e-12;
        }
        check(encloses, "fun_han: the values over a box enclose those of its points");
    }
}

/// `contains` against the brute force, and the boxes it accepts hold only points of the set.
void containment(Rng &rng) {
    const LevelSet closed(expressions(), 2, {CompOp::le, CompOp::le}),
        open(expressions(), 2, {CompOp::lt, CompOp::lt});
    for (int rep = 0; rep < 40; ++rep) {
        const std::vector<double> p = rng.uniform(2, -2.0, 2.0);
        const bool in = host_f0(p) <= 0 && host_f1(p) <= 0,
                   in_open = host_f0(p) < 0 && host_f1(p) < 0;
        check(closed.contains(Tensor::from_data(p, {1, 2})).all() == in, "contains: a point, <=");
        check(open.contains(Tensor::from_data(p, {1, 2})).all() == in_open, "contains: a point, <");
        // a box that is accepted has no sampled point outside
        const Box B = random_box(rng, 0.6);
        if (closed.contains(B.I)) {
            bool all = true;
            for (int s = 0; s < 20; ++s) {
                const std::vector<double> q = B.point(rng);
                all = all && host_f0(q) <= 1e-12 && host_f1(q) <= 1e-12;
            }
            check(all, "contains: an accepted box holds only points of the set");
        }
    }
    // the points on a circle satisfy an equality, those off it do not
    const LevelSet circle(test::circle(0.2, -0.1, 1.2), 2, CompOp::eq);
    for (int rep = 0; rep < 10; ++rep) {
        const double a = rng.uniform(0.0, 6.28);
        const Tensor on = Tensor::from_data({0.2 + 1.2 * std::cos(a), -0.1 + 1.2 * std::sin(a)},
                                            {1, 2}),
                     off = Tensor::from_data({0.2 + 1.5 * std::cos(a), -0.1 + 1.5 * std::sin(a)},
                                             {1, 2});
        check(circle.contains(on).all() && !circle.contains(off).all(),
              "contains: a point on a circle");
    }
}

/// `is_intersecting` has no false negative: a sampled point of the set given that lies in the
/// level set makes it answer yes; a no means that no sampled point lies in it.
void intersection(Rng &rng) {
    const LevelSet L(expressions(), 2, {CompOp::le, CompOp::le});
    int yes = 0, no = 0;
    for (int rep = 0; rep < 60; ++rep) {
        const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 3);
        const Zonotope shifted(Tensor::from_data(rng.uniform(2, -1.5, 1.5), {2}),
                               Z.generators() * 0.6);
        const bool answer = L.is_intersecting(shifted);
        const Tensor points = shifted.rand_point(30, "standard", rng);
        const std::vector<double> all = points.data();
        bool some_inside = false;
        for (int s = 0; s < 30; ++s) {
            const std::vector<double> q = {all[2 * size_t(s)], all[2 * size_t(s) + 1]};
            some_inside = some_inside || (host_f0(q) <= 0 && host_f1(q) <= 0);
        }
        check(answer || !some_inside, "is_intersecting: a sampled point inside means yes");
        (answer ? yes : no)++;
    }
    check(yes > 3 && no > 3,
          "is_intersecting: both answers occur on the draws, " + std::to_string(yes) + " yes");
}

/// The empty level set holds no point, the whole space holds every point.
void empty_and_whole(Rng &rng) {
    const LevelSet none = LevelSet::empty(2), all = LevelSet::inf(2);
    for (int rep = 0; rep < 20; ++rep) {
        const Tensor p = Tensor::from_data(rng.uniform(2, -5.0, 5.0), {1, 2});
        check(!none.contains(p).all() && all.contains(p).all(), "empty and Inf: a point");
        const Box B = random_box(rng, 2.0);
        check(!none.contains(B.I) && all.contains(B.I) && !none.is_intersecting(B.I) &&
                  all.is_intersecting(B.I),
              "empty and Inf: a box");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(27);
    values_and_derivatives(rng);
    containment(rng);
    intersection(rng);
    empty_and_whole(rng);
    return test::finish("level_set property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
