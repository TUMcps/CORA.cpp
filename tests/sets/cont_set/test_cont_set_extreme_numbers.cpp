// test_cont_set_extreme_numbers - very large and very small numbers
//
// No wrong answer and no set that is too small; an error is a good answer.
//
// The witnesses are those of scripts/search_extreme.py.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether call() raises an error of CORA++.
template <class Call>
bool aux_refuses(const Call &call) {
    try {
        call();
    } catch (const Error &) {
        return true;
    }
    return false;
}

/// Whether call() says `answer`, or refuses with an error.
template <class Call>
bool aux_says_or_refuses(const Call &call, bool answer) {
    try {
        return call() == answer;
    } catch (const Error &) {
        return true;
    }
}

/// The point tests whose programs have entries the solver's absolute tolerances cannot judge.
void aux_points(const std::string &b) {
    const Zonotope Z(Tensor({-549755813888.0, -61572651155456.0}),
                     Tensor({{0.0, 1.0831975343747077e+27},
                             {-4.642275147320176e+26, -1.0831975343747077e+27},
                             {-3.094850098213451e+26, 0.0},
                             {0.0, -1.5474250491067253e+26},
                             {-7.737125245533627e+26, -1.0831975343747077e+27}}));
    const Tensor p({-1.547425049106726e+27, -1.2379400392854418e+27});
    check(aux_says_or_refuses([&] { return Z.is_intersecting(p).all(); }, true),
          b + ": a zonotope meets its own point");
    // rows of 1e307 next to rows of 1
    const Polytope P(
        Tensor({{1.1235582092889474e+307, 1.1235582092889474e+307},
                {1.1235582092889474e+307, -1.1235582092889474e+307},
                {-140737488355328.0, 140737488355328.0},
                {-4.0, -4.0}}),
        Tensor({4.213343284833553e+306, 7.16268358421704e+307, -791648371998720.0, 1.5}));
    const Interval I(Tensor({3.0, -3.0}), Tensor({3.511119404027961e+305, -3.0}));
    check(aux_says_or_refuses([&] { return P.is_intersecting(I); }, true),
          b + ": a polytope with huge rows meets an interval");
    // sets of 1e-39
    const ZonoBundle tiny({Zonotope(Tensor({-1.401298464324817e-44, 7.46761833343337e-60}),
                                    Tensor({{1.4693679385278594e-39, 0.0},
                                            {-4.9784122222889134e-60, 1.1210387714598537e-44}})),
                           Zonotope(Tensor({0.0, 0.0}), Tensor({{1.4693819515125033e-39, 0.0},
                                                                {0.0, 1.121038771459855e-44}}))});
    check(aux_says_or_refuses(
              [&] { return tiny.contains(Tensor({-2.938763903025005e-39, 0.0})).all(); }, false),
          b + ": a tiny bundle does not hold a far point");
}

/// Flat generators lose no center, and a center that the sum of the bounds would overflow.
void aux_sets(const std::string &b) {
    const Zonotope line(Tensor({2.0, 3.0}), Tensor({{1.0, 0.0}}));
    const Interval box = line.reduce_meth_f().interval();
    check(box.contains(Tensor({1.0, 3.0})).all() && box.contains(Tensor({3.0, 3.0})).all(),
          b + ": methF of one generator in the plane keeps the set");
    const Zonotope parallel(Tensor({2.0, 3.0}), Tensor({{1.0, 0.0}, {2.0, 0.0}, {0.5, 0.0}}));
    check(parallel.reduce_meth_f().interval().contains(Tensor({-1.5, 3.0})).all(),
          b + ": methF of parallel generators keeps the set");
    const Interval huge(Tensor({1.0e308, -1.0e308}), Tensor({1.5e308, 1.5e308}));
    check(close(huge.center(), Tensor({1.25e308, 0.25e308}), 1e-15),
          b + ": the center of huge ends");
    check(std::isfinite(huge.zonotope().generators().abs().max().item()),
          b + ": the zonotope of huge ends");
}

/// Intervals beyond the range of a period or of the doubles.
void aux_intervals(const std::string &b) {
    // the periods of 2.5e306 cannot be taken off in double
    const Interval far(Tensor({2.4577835828195725e+306, 1.0e16}),
                       Tensor({2.4577835828195725e+306, 1.0e16 + 2}));
    const Interval waves = far.sin();
    check(waves.contains(Tensor({std::sin(2.4577835828195725e+306), std::sin(1.0e16 + 2)})).all(),
          b + ": the sine far out");
    check(far.cos().contains(Tensor({std::cos(2.4577835828195725e+306), std::cos(1.0e16)})).all(),
          b + ": the cosine far out");
    // an end that overflows is no infinity, so what follows stays a bound
    const Interval big(Tensor({1.0e308}), Tensor({1.5e308}));
    const Interval sum = big.plus(big), square = big.times(big);
    check(std::isfinite(sum.inf().item()) && std::isinf(sum.sup().item()), b + ": the sum");
    check(std::isfinite(square.inf().item()), b + ": the product");
    const Interval least(Tensor({1.0e-320}), Tensor({1.0e-320}));
    check(least.rdivide(least).contains(Tensor({1.0})).all(), b + ": a quotient of the least");
}

/// Methods that square their numbers, and tolerances against numbers of their size.
void aux_scales(const std::string &b) {
    const Zonotope wide(Tensor({-14.0, -10.0}), Tensor({{2.8e307, 0.0},
                                                        {-5.6e306, 0.0},
                                                        {0.0, 1.2e306},
                                                        {-2.8e14, -5.3e-51},
                                                        {5.6e307, 0.0}}));
    for (const std::string method : {"methA", "methB", "methC", "methF"}) {
        check(aux_refuses([&] { wide.reduce(method, 1); }),
              b + ": " + method + " refuses generators whose products overflow");
    }
    const Zonotope small(Tensor({0.0, 0.0}), Tensor({{1.0e-20, 0.0}, {0.0, 1.0e-20}}));
    check(small.compact().nr_generators() == 2, b + ": compact keeps a small set");
    const Ellipsoid point(Tensor({0.0, -5.097894115623847e-56}), Tensor::zeros({2, 2}));
    check(!point.contains(Tensor({0.0, 1.0195788231247695e-55})).all(),
          b + ": a small point ellipsoid holds no other point");
}

/// Sets that a set does not contain, of sizes the absolute tolerances cannot judge.
void aux_containment(const std::string &b) {
    // radii of 1e-50: a point 1e6 radii away, and a set around it
    const Ellipsoid dot(Tensor({2.2420775429197073e-43, 4.484155085839415e-44}),
                        Tensor({{0.0, 0.0}, {0.0, 4.5719495651291e-100}}));
    const Tensor far({4.484155085839415e-43, 0.0});
    check(aux_says_or_refuses([&] { return dot.contains(far).all(); }, false),
          b + ": a tiny ellipsoid and a far point");
    check(aux_says_or_refuses([&] { return dot.contains(Zonotope(far, Tensor::zeros({0, 2}))); },
                              false),
          b + ": a tiny ellipsoid and a far set");
    check(dot.contains(dot.q()).all(), b + ": a tiny ellipsoid holds its center");
    // bundles in bundles, entries of 1e291
    const Zonotope box(Tensor({0.0, 0.0}),
                       Tensor({{8.108101257484801e+291, 0.0}, {0.0, 8.108101257484801e+291}}));
    const std::vector<Zonotope> narrow{
        Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0e+200, 0.0}, {0.0, 1.0e+200}}))};
    const std::vector<Zonotope> wide{box};
    check(aux_says_or_refuses([&] { return ZonoBundle(narrow).contains(ZonoBundle(wide)); }, false),
          b + ": a bundle and a far larger one");
}

/// Conversions of sets beyond 2^60 and below 2^-60 lost points: they are refused.
void aux_conversions(const std::string &b) {
    const Ellipsoid huge(Tensor({-9.2e18, -9.8e14}), Tensor({{1.5e51, 0.0}, {0.0, 5.2e33}}));
    check(aux_refuses([&] { return huge.zonotope(); }), b + ": the zonotope of a huge ellipsoid");
    check(aux_refuses([&] { return huge.plus(huge); }), b + ": a sum of huge ellipsoids");
    const Zonotope Z(Tensor({1.0e300, 0.0}), Tensor({{1.0e300, 0.0}, {0.0, 1.0}}));
    check(aux_refuses([&] { return Z.ellipsoid(); }) && aux_refuses([&] { return Z.volume(); }),
          b + ": the ellipsoid and the volume of a huge zonotope");
    const Ellipsoid unit(Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(!aux_refuses([&] { return unit.zonotope(); }), b + ": an ordinary one");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        aux_points(b);
        aux_sets(b);
        aux_intervals(b);
        aux_scales(b);
        aux_containment(b);
        aux_conversions(b);
    });
    return test::finish("cont_set extreme numbers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
