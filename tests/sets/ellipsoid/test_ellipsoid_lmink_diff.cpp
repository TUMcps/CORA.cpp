// test_ellipsoid_lmink_diff - Ellipsoid::lmink_diff, and mink_diff with directions
//
// Hand case: a ball of radius 2 minus the unit ball is the unit ball in every direction. The stated
// properties on random ellipsoids with E1 bigger than E2: a point x with x + E2 inside E1 lies in
// the outer ellipsoid of every direction, the points of the inner ellipsoid keep E2 inside E1, and
// mink_diff with directions is the intersection of the outer ones or the first inner one.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_lminkDiff.m
// CORA: contSet/@ellipsoid/private/priv_minkDiffEllipsoid.m
// PROPERTY: contSet/@ellipsoid/private/priv_lminkDiff.m
// PROPERTY: contSet/@ellipsoid/private/priv_minkDiffEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ball of radius 2 minus the unit ball.
void lmink_diff_hand_cases(const std::string &b) {
    const Ellipsoid big(Tensor::eye(2) * 4.0), unit(Tensor::eye(2));
    const Tensor L = Tensor({{1.0, 0.0}, {1.0, 2.0}});
    for (const std::string method : {"outer", "inner"}) {
        for (const Ellipsoid &E : big.lmink_diff(unit, L, method)) {
            check(close(E.Q(), Tensor::eye(2), 1e-9), b + ": the unit ball, " + method);
        }
        check(close(big.mink_diff(unit, method, L).Q(), Tensor::eye(2), 1e-9),
              b + ": mink_diff with directions, " + method);
    }
}

/// The values of CORA for two ellipsoids and four directions.
void lmink_diff_values_of_cora(const std::string &b) {
    const Ellipsoid A(vec({1.0, 1.0}), Tensor({{4.0, 1.0}, {1.0, 3.0}})),
        B(Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    const Tensor L = Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}, {1.0, -1.0}});
    const Tensor outer_Q =
        Tensor({{1.09641209282398, 0.565321623690037}, {0.565321623690037, 1.05700557950443}});
    check(close(A.mink_diff(B, "outer", L).Q(), outer_Q, 1e-8) &&
              close(A.mink_diff(B, "outer", L).q(), vec({1.0, 1.0}), 1e-12),
          b + ": CORA's outer difference");
    check(close(A.mink_diff(B, "inner", L).Q(), Tensor({{1.0, 0.5}, {0.5, 1.0}}), 1e-8),
          b + ": CORA's inner difference");
    check(close(A.mink_diff(B).Q(), outer_Q, 1e-8),
          b + ": CORA's difference by the default directions");
}

/// An ellipsoid with the sum of E2 and a larger shape: the difference contains the center shift.
void lmink_diff_property(const std::string &b) {
    Rng rng(3);
    for (int k = 0; k < 5; ++k) {
        const Ellipsoid E2 = test::random_ellipsoid(rng, 3);
        const Ellipsoid E1(test::normal_matrix(rng, 3, 1).squeeze(-1),
                           E2.Q() * 4.0 + Tensor::eye(3));
        const Tensor L = test::normal_matrix(rng, 6, 3);
        const std::vector<bool> bad = E1.is_bad_dir(E2, L);
        std::vector<bool> good(bad.size());
        for (std::size_t i = 0; i < bad.size(); ++i) {
            good[i] = !bad[i];
        }
        const Tensor Lg = test::select_rows(L, good);
        if (Lg.shape()[0] == 0) {
            continue;
        }
        const std::vector<Ellipsoid> outer = E1.lmink_diff(E2, Lg, "outer"),
                                     inner = E1.lmink_diff(E2, Lg, "inner");
        // candidates x with x + E2 in E1 lie in the outer ellipsoid of every direction
        const Ellipsoid joint = E1.mink_diff(E2, "outer", Lg), by_default = E1.mink_diff(E2);
        const Tensor X = (E1.q() - E2.q()) + test::normal_matrix(rng, 300, 3) * 0.4;
        int found = 0;
        for (int64_t i = 0; i < 300; ++i) {
            const Tensor x = X.slice(0, i, i + 1).reshape({3});
            if (E1.contains(Ellipsoid(x + E2.q(), E2.Q()), "exact", 1e-9)) {
                ++found;
                bool in_all = joint.contains(x.reshape({1, 3}), "exact", 1e-6).all() &&
                              by_default.contains(x.reshape({1, 3}), "exact", 1e-6).all();
                for (const Ellipsoid &E : outer) {
                    in_all = in_all && E.contains(x.reshape({1, 3}), "exact", 1e-6).all();
                }
                check(in_all, b + ": the difference lies in every outer ellipsoid");
            }
        }
        check(found > 0, b + ": the candidates reach the difference");
        // the inner ellipsoids keep E2 inside E1
        for (const Ellipsoid &E : inner) {
            const Tensor Y = test::ellipsoid_points(E, rng, 60, true);
            bool inside = true;
            for (int64_t i = 0; i < 60; ++i) {
                const Tensor y = Y.slice(0, i, i + 1).reshape({3});
                inside = inside && E1.contains(Ellipsoid(y + E2.q(), E2.Q()), "exact", 1e-6);
            }
            check(inside, b + ": the inner ellipsoid keeps E2 inside E1");
        }
        check(E1.mink_diff(E2, "inner", Lg).isequal(inner.front()),
              b + ": mink_diff inner is the first");
    }
}

/// A bad direction, only bad directions, the wrong columns and a bad method are refused; the
/// answer is the same with the checks off.
void checks_and_their_switch() {
    const Ellipsoid big(Tensor({{4.0, 0.0}, {0.0, 1.0}})), small(Tensor({{1.0, 0.0}, {0.0, 0.81}}));
    check(test::raises([&] { big.lmink_diff(small, Tensor({{1.0, 0.0}})); }, Error::wrong_value),
          "lmink_diff: a bad direction");
    check(test::raises([&] { big.mink_diff(small, "outer", Tensor({{1.0, 0.0}})); },
                       Error::empty_set),
          "mink_diff: only bad directions");
    check(
        test::raises([&] { big.lmink_diff(small, Tensor({{1.0, 0.0, 0.0}})); }, Error::wrong_value),
        "lmink_diff: columns");
    check(test::raises([&] { big.lmink_diff(small, Tensor({{0.0, 1.0}}), "other"); },
                       Error::wrong_value),
          "lmink_diff: method");
    const Ellipsoid on = big.lmink_diff(small, Tensor({{0.0, 1.0}})).front();
    ChecksScope off(false);
    check(big.lmink_diff(small, Tensor({{0.0, 1.0}})).front().isequal(on),
          "lmink_diff: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        lmink_diff_hand_cases(b);
        lmink_diff_values_of_cora(b);
        lmink_diff_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid lmink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
