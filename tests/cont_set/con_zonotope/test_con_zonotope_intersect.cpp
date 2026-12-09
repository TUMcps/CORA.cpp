// test_con_zonotope_intersect - ConZonotope::intersect: the exact intersection with a set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@conZonotope/and_.m
// PROPERTY: contSet/@conZonotope/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: [0, 2] and [1, 3] meet in [1, 2], through the agreement row; a zonotope and an
/// interval.
void intersect_known(const std::string &b) {
    const ConZonotope A(vec({1.0}), Tensor({{1.0}}));
    const ConZonotope B(vec({2.0}), Tensor({{1.0}}));
    const ConZonotope R = A.intersect(B);
    check(close(R.c().expand_dims(-1), {1}, 0) &&
              close(R.generators().matrix_transpose(), {1, 0}, 0),
          b + ": the first set's generators");
    check(close(R.A(), {1, -1}, 0) && close(R.b(), {1}, 0),
          b + ": one agreement row c + G x = c2 + G2 x2");
    check(close(R.interval().inf(), {1}, 1e-9) && close(R.interval().sup(), {2}, 1e-9),
          b + ": the intersection [1, 2]");
    // the constraints of both sets stay; zero columns and rows go
    const ConZonotope C(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{1.0, 1.0}}),
                        vec({1.0}));
    const ConZonotope D = C.intersect(Zonotope(vec({0.5, 0.5}), Tensor({{0.0, 0.0}})));
    check(close(D.interval().inf(), {0.5, 0.5}, 1e-9), b + ": a point of the segment");
    const ConZonotope E = A.intersect(Interval(vec({1.5}), vec({4.0})));
    check(close(E.interval().inf(), {1.5}, 1e-9) && close(E.interval().sup(), {2}, 1e-9),
          b + ": an interval");
    check(A.intersect(Interval(vec({5.0}), vec({6.0}))).interval().is_empty(),
          b + ": disjoint sets");
    const Set via_set = intersect(A, Set(B));
    check(via_set.is<ConZonotope>(), b + ": through the registry");
}

/// Stated property: a point is in the intersection exactly if it is in both sets.
void intersect_property(const std::string &b) {
    cora::Rng rng(26);
    for (int k = 0; k < 4; ++k) {
        const ConZonotope A = test::random_con_zonotope(rng, 2, 4, 1);
        const ConZonotope B = test::random_con_zonotope(rng, 2, 3, 1);
        const ConZonotope R = A.intersect(B);
        const Tensor points = test::sample_points(A, rng, 60);
        for (int64_t j = 0; j < points.shape()[1]; ++j) {
            const Tensor p = points.slice(1, j, j + 1);
            const bool in_both = B.contains(p.squeeze(-1), "exact", 1e-7);
            check(R.contains(p.squeeze(-1), "exact", 1e-7) == in_both,
                  b + ": in the intersection iff in both");
        }
    }
}

/// Wrong operands are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const ConZonotope A(vec({1.0}), Tensor({{1.0}}));
    check(test::raises([&] { A.intersect(ConZonotope(vec({1.0, 2.0}), Tensor({{1.0, 1.0}}))); },
                       Error::dimension_mismatch),
          "intersect: different dimensions");
    const Tensor on = A.intersect(A).A();
    ChecksScope off(false);
    check(close(A.intersect(A).A(), on, 0), "intersect: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        intersect_known(b);
        intersect_property(b);
    });
    checks_and_their_switch();
    return test::finish("con_zonotope intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
