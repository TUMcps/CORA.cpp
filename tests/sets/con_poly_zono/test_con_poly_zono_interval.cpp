// test_con_poly_zono_interval - the interval by every method, the zonotope and the polynomial part

// Authors:       Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       25-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/interval.m
// CORA: contSet/@conPolyZono/zonotope.m
// CORA: contSet/@conPolyZono/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The methods on S = known(), by hand and as CORA gives them: a1 = 0.7 + 0.5 a2 with a2 in
/// [-1, 0.6], so x1 is in [0.95, 2.25] by every method; every point lies in every interval, and the
/// methods are tighter than the interval that ignores the constraint.
void the_methods(const std::string &b) {
    const ConPolyZono S = known();
    const Interval cz = S.interval("conZonotope"), box = S.interval("interval"),
                   split = S.interval("split");
    check(test::close(cz.inf(), {0.95, -0.084}) && test::close(cz.sup(), {2.25, 1.116}),
          b + ": conZonotope");
    check(test::close(box.inf(), {0.95, -0.468}) && test::close(box.sup(), {2.25, 1.5}),
          b + ": interval");
    check(test::close(split.inf(), {0.95, 0.2566875}) && test::close(split.sup(), {2.25, 0.86}),
          b + ": split");
    for (int k = 0; k <= 64; ++k) {
        const double a2 = -1.0 + 1.6 * k / 64;
        const std::vector<double> x = point(S, {0.7 + 0.5 * a2, a2}, {k % 2 == 0 ? 1.0 : -1.0});
        for (const Interval &I : {cz, box, split, S.interval()}) {
            check(I.contains(vec(x), 1e-9).all(), b + ": a point of the set");
        }
    }
}

/// A set that its constraint makes empty (a = 3 for a in [-1, 1]) has the empty interval; without a
/// constraint the methods agree with the interval of the zonotope.
void empty_and_unconstrained() {
    const ConPolyZono none(vec({5.0}), Tensor({{1.0}}), {{1}}, Tensor({{1.0}}), vec({3.0}), {{1}},
                           Tensor::zeros({0, 1}), {1});
    const ConPolyZono half(vec({5.0}), Tensor({{1.0}}), {{1}}, Tensor({{1.0}}), vec({0.5}), {{1}},
                           Tensor::zeros({0, 1}), {1});
    const ConPolyZono free(Zonotope(vec({1.0, 2.0}), Tensor({{1.0, 0.5}, {0.0, 1.0}})));
    for (const char *method : {"conZonotope", "interval", "split"}) {
        check(none.interval(method).is_empty(), std::string("empty: ") + method);
        // the point 5.5, which CORA's 'quadProg' misses with an error
        const Interval I = half.interval(method);
        check(test::close(I.inf(), {5.5}) && test::close(I.sup(), {5.5}),
              std::string("a point: ") + method);
        const Interval J = free.interval(method);
        check(test::close(J.inf(), {0.0, 0.5}) && test::close(J.sup(), {2.0, 3.5}),
              std::string("no constraint: ") + method);
    }
    check(!none.interval().is_empty(), "interval() ignores the constraint");
}

/// "quadProg": the point of the constrained set up to the program's accuracy, and an interval that
/// holds the points; another method is wrong.
void refusals() {
    const ConPolyZono half(vec({5.0}), Tensor({{1.0}}), {{1}}, Tensor({{1.0}}), vec({0.5}), {{1}},
                           Tensor::zeros({0, 1}), {1});
    const Interval point = half.interval("quadProg");
    check(point.contains(vec({5.5}), 1e-6).all() && point.sup().item() - point.inf().item() < 1e-5,
          "quadProg: a point");
    check(test::raises([] { (void)known().interval("box"); }, Error::wrong_value), "unknown");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        check(in_box(S, x0) && in_box(S.zonotope(), x0) && in_box(S.poly_zonotope(), x0),
              bk + ": the enclosures");
        the_methods(bk);
    });
    empty_and_unconstrained();
    refusals();
    {
        ChecksScope off(false);
        (void)known().interval();
        (void)known().interval("interval");
    }
    return test::finish("con_poly_zono interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
