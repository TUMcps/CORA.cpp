// test_lean_expr_range_arithmetic - the arithmetic of ranges against CORALean's intervals
//
// The sum, difference, product, scaling and square of tensor::Range against interval.plus, minus,
// times and power (Interval.plus, minus, times, power), entry by entry and bit for bit at nearest.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/range_arithmetic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using cora::tensor::Range;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void aux_same(const std::string &what, const Range &mine, const lean::Interval &its) {
    const auto [lo, hi] = its.gather();
    test::check(mine.lo.data() == lo.data() && mine.hi.data() == hi.data(), what);
}

/// A range of n entries: two points in order; some entries on one side of 0, some across.
Range aux_range(oracle::Random &rnd, int64_t n) {
    const Tensor a = rnd.point(n), b = rnd.point(n);
    return {a.minimum(b), a.maximum(b)};
}

void aux_arithmetic(oracle::Random &rnd) {
    const int64_t n = 8;
    const Range a = aux_range(rnd, n), b = aux_range(rnd, n);
    const lean::Interval A = lean::Interval::from(a.lo, a.hi), B = lean::Interval::from(b.lo, b.hi);
    aux_same("the sum", a + b, A.plus(B));
    aux_same("the difference", a - b, A.minus(B));
    aux_same("the product", a * b, A.times(B));
    for (const double s : {1.7, -0.3}) {
        const Tensor factor = a.lo.full_like({n}, s);
        aux_same("scaled", a * s, A.times(lean::Interval::from(factor, factor)));
    }
    aux_same("the square", tensor::square(a), A.power(2));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("interval.power")) {
        return test::finish("lean expr range arithmetic");
    }
    oracle::run("interval.power", aux_arithmetic);
    return test::finish("lean expr range arithmetic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
