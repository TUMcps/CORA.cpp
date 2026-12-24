// test_lean_directed_rounding - the directed rounding of doubles against CORALean

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/directed_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

using cora::Json;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A finite double of any magnitude, the subnormal ones included; zeros and neighbours of 1.
double aux_number(oracle::Random &rnd) {
    const double kind = rnd.uniform(0.0, 1.0);
    if (kind < 0.05) {
        return 0;
    }
    if (kind < 0.1) {
        return 1.0 + std::floor(rnd.uniform(-4.0, 4.0)) * 0x1p-52;
    }
    // a range of exponents: near 1, near the underflow, near the overflow, or any
    const double range = kind < 0.35 ? 0 : kind < 0.65 ? -1000 : kind < 0.7 ? 1000 : -2;
    const int e =
        range == -2 ? int(rnd.uniform(-1074.0, 1023.0)) : int(range + rnd.uniform(-70.0, 23.0));
    return std::ldexp(rnd.uniform(-2.0, 2.0), e);
}

/// CORA.cpp's result is the oracle's: null is NaN.
void aux_same(const std::string &what, double mine, const Json &theirs) {
    const bool same = theirs.is_null() ? std::isnan(mine) : mine == cora::lean::read_scalar(theirs);
    test::check(same, what + ": the oracle's result");
}

/// Every directed operation on the pairs (a[i], b[i]).
void aux_compare(const std::vector<double> &a, const std::vector<double> &b) {
    Json request = Json::object();
    request.set("op", "floatPrimitives.directed")
        .set("dtype", cora::lean::dtype())
        .set("a", cora::lean::wire_scalars(a))
        .set("b", cora::lean::wire_scalars(b));
    const Json r = cora::lean::call(request);
    // each operation on each pair
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        const std::string at = " of pair " + std::to_string(i) + " (" + std::to_string(x) + ", " +
                               std::to_string(y) + ")";
        aux_same("add_up" + at, cora::detail::add_up(x, y), r.at("addUp")[i]);
        aux_same("add_down" + at, cora::detail::add_down(x, y), r.at("addDown")[i]);
        aux_same("sub_up" + at, cora::detail::sub_up(x, y), r.at("subUp")[i]);
        aux_same("sub_down" + at, cora::detail::sub_down(x, y), r.at("subDown")[i]);
        aux_same("mul_up" + at, cora::detail::mul_up(x, y), r.at("mulUp")[i]);
        aux_same("mul_down" + at, cora::detail::mul_down(x, y), r.at("mulDown")[i]);
        aux_same("div_down" + at, cora::detail::div_down(x, y), r.at("divDown")[i]);
        const cora::detail::ScalarInterval w = cora::detail::widen({x, y});
        aux_same("widen lo" + at, w.lo, r.at("widen")[i][0]);
        aux_same("widen hi" + at, w.hi, r.at("widen")[i][1]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("floatPrimitives.directed", [](oracle::Random &rnd) {
        // 1. pairs that reach every branch: overflow, underflow, the tiny dividends
        constexpr double kMax = std::numeric_limits<double>::max();
        constexpr double kLeast = std::numeric_limits<double>::denorm_min();
        std::vector<double> a = {kMax,        -kMax, 1e200,    1e-200,   -1e-200, 3 * kLeast,
                                 -3 * kLeast, kMax,  0x1p-901, 0x1p-899, 1.0,     0.0};
        std::vector<double> b = {kMax,        -kMax,  1e200, 1e-200, 1e-200,  1 + 0x1p-52,
                                 1 + 0x1p-52, kLeast, 3.0,   3.0,    0x1p-60, -1.0};
        // 2. random pairs
        for (int i = 0; i < 400; ++i) {
            a.push_back(aux_number(rnd));
            b.push_back(aux_number(rnd));
        }
        aux_compare(a, b);
    });
    return test::finish("lean directed rounding");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
