// test_zonotope_reduce_scale - Zonotope reduce_scale: Girard's template scaled to the least length
//
// The stated property on random zonotopes: the result holds the zonotope, keeps the center and has
// at most order * n generators. Its generators are the template's, scaled.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScale.m
// PROPERTY: contSet/@zonotope/private/priv_reduceScale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z =
            Zonotope(Tensor({0.0, 0.0}),
                     Tensor({{3.0, 0.0}, {0.0, 2.0}, {0.1, 0.1}, {0.2, -0.1}, {0.05, 0.0}}));
        check(close(Z.reduce_scale(3).generators(), Z.generators()), b + ": few generators stay");
        const Zonotope R = Z.reduce_scale(1), T = Z.reduce(1);
        check(R.nr_generators() == T.nr_generators() &&
                  R.generators().abs().sum().item() <=
                      T.generators().abs().sum().item() * (1 + 1e-9) + 1e-9,
              b + ": not longer than the template");
        // an order below 1 is refused
        check(test::raises([&] { Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_scale(0); },
                           Error::wrong_value),
              b + ": order");
        // at any scale: checked, proved to contain the zonotope; unchecked, the optimal template
        Rng scales(5);
        for (int trial = 0; trial < 10; ++trial) {
            const Zonotope Y = Zonotope::generate_random(scales, 2 + trial % 2, std::nullopt, 7);
            for (const double s : {1.0, 1e-10, 1e-200, 1e200}) {
                const Zonotope Ys(Y.center() * 0.0, Y.generators() * s);
                const auto reduced = [&](const std::string &setting) {
                    const LinProgCheckScope scope(setting);
                    const Zonotope Yred = Ys.reduce_scale(2);
                    // at the size one: a tol is a distance, and these sets span 1e-200 to 1e200
                    const auto unit = [&](const Zonotope &A) {
                        return Zonotope(A.center() * (1 / s), A.generators() * (1 / s));
                    };
                    check(unit(Yred).contains(unit(Ys), "approx", 1e-9),
                          b + ": contains it, check " + setting);
                    return Yred;
                };
                const Zonotope Yr = reduced("on"), Yo = reduced("off");
                check((b == "lean" ? Yr : Yo).generators().data() ==
                          Ys.reduce_scale(2).generators().data(),
                      b + ": auto checks on lean only");
                for (std::size_t i = 0; i < Yr.generators().data().size(); ++i) {
                    const double wide = Yr.generators().data()[i], best = Yo.generators().data()[i];
                    check(best == 0.0 ? wide == 0.0
                                      : std::abs(wide / best - (1 + 0x1p-40)) < 0x1p-48,
                          b + ": only the check widens the template, by 2^-40");
                }
                // the lengths at the size one, where their squares neither vanish nor overflow
                const auto length = [&](const Zonotope &X) {
                    const Tensor G = X.generators() * (1 / s);
                    return G.vector_norm(Tensor::Norm::two, -1).sum().item();
                };
                check(length(Yr) <= length(Ys.reduce(2)) * (1 + 1e-9),
                      b + ": not longer than the template at any scale");
            }
        }
        // the stated property on random zonotopes
        Rng rng(2026);
        test::check_reduction(
            "scale", rng, [](const Zonotope &Y, int order) { return Y.reduce_scale(order); },
            [](int order, int64_t n) { return order * n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_scale(1).nr_generators() == 1,
          ".reduce_scale(1): valid with the checks off");
    return test::finish("zonotope reduce_scale");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
