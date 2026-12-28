// test_lean_atomic_proposition - AtomicProposition's tests of boxes against the CORALean oracle
//
// evaluate_point, can_be_false and can_be_true of a proposition on a box, without a tolerance
// (can_be_true in a ToleranceScope of 0): random boxes and points, and the cases at the boundary,
// on it and one double beyond it, in and outside the locations of the proposition and on a
// selection of the dimensions. Both answers are compared.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       24-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: specification/atomicProposition.m:evaluatePoint
// ORACLE: specification/atomicProposition.m:canBeFalse
// ORACLE: specification/atomicProposition.m:canBeTrue

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box [lo, hi] of the numbers.
Interval aux_box(const std::vector<double> &lo, const std::vector<double> &hi) {
    const std::vector<int64_t> shape{int64_t(lo.size())};
    return {Tensor::from_data(lo, shape), Tensor::from_data(hi, shape)};
}

/// The proposition on the box A over the dimensions dims of a state x, against the oracle: at the
/// point x and on the box S, in the location loc.
void aux_compare(const std::string &what, const Interval &A, const std::vector<int64_t> &dims,
                 const std::vector<double> &x, const Interval &S, int64_t loc) {
    const std::vector<int64_t> locs{0, 2};
    const AtomicProposition ap(Set(A), dims, locs);
    const Tensor point = Tensor::from_data(x, {int64_t(x.size())});
    const auto ask = [&](const char *op, const lean::Operand &operand) {
        return lean::ask(op, {{"set", lean::Interval(A)},
                              {"dims", dims},
                              {"locs", locs},
                              {"loc", loc},
                              operand})
            .get<bool>("value");
    };
    oracle::check(ap.evaluate_point(point, loc), ask("atomicProposition.evaluatePoint",
                                                     {"x", lean::Tensor(point.expand_dims(-1))}));
    test::check(ap.can_be_false(Set(S), loc) ==
                    ask("atomicProposition.canBeFalse", {"S", lean::Interval(S)}),
                "canBeFalse " + what);
    // the oracle's test for a common point is exact; the default tolerance forgives rounding
    const ToleranceScope exact(0.0);
    test::check(ap.can_be_true(Set(S), loc) ==
                    ask("atomicProposition.canBeTrue", {"S", lean::Interval(S)}),
                "canBeTrue " + what);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("atomicProposition.canBeFalse")) {
        return 0;
    }
    oracle::run("boxPropositions", [](oracle::Random &rnd) {
        // random boxes, points and sets over two of three dimensions, in and outside a location
        for (int rep = 0; rep < 8; ++rep) {
            const Interval A = rnd.box(2), S = rnd.box(3);
            const std::vector<double> x = {rnd.scalar(), rnd.scalar(), rnd.scalar()};
            aux_compare("random", A, {2, 0}, x, S, rep % 3);
            aux_compare("inside", aux_box({-9.0, -9.0}, {9.0, 9.0}), {2, 0}, x, S, rep % 3);
        }
        // boxes apart from [0, 1], touching an end of it, and one double beyond that
        for (const double gap : {0.0, 0x1p-52, 0.5}) {
            aux_compare("above", aux_box({0.0}, {1.0}), {0}, {1.0 + gap},
                        aux_box({1.0 + gap}, {3.0}), 0);
            aux_compare("below", aux_box({0.0}, {1.0}), {0}, {-gap}, aux_box({-3.0}, {-gap}), 2);
        }
        // on the boundary of [0, 1] and one double beyond it, below and above
        const Interval unit = aux_box({0.0}, {1.0});
        const double above = std::nextafter(1.0, 2.0), below = std::nextafter(0.0, -1.0);
        for (const double v : {0.0, 1.0, above, below}) {
            const double lo = v < 0.5 ? v : 0.5, hi = v < 0.5 ? 0.5 : v;
            aux_compare("boundary", unit, {0}, {v}, aux_box({lo}, {hi}), 0);
        }
    });
    return test::finish("lean atomic proposition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
