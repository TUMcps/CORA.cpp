// test_lean_scalar_interval - the sum and the product of two intervals of scalars against CORALean
//
// CORA.cpp's ScalarInterval against global.scalarInterval (scalarPlusFloat, scalarTimesFloat) bit
// for bit at nearest: operator+ and times_zero_inf, a corner with a factor 0 being 0, on seeded
// random intervals and on points, zeros, infinite ends and overflows (the wire carries one zero).

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/scalar_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "global/scalar_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using cora::detail::ScalarInterval;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar for the wire: the infinities are "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isinf(x)) {
        return x > 0 ? "inf" : "-inf";
    }
    return cora::lean::Tensor::encode(x);
}

/// A scalar of the wire: NaN is null.
double aux_read(const Json &j) {
    if (j.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (j.text == "inf" || j.text == "-inf") {
        return j.text == "inf" ? std::numeric_limits<double>::infinity()
                               : -std::numeric_limits<double>::infinity();
    }
    return cora::lean::Tensor::decode(j.text);
}

/// The two ends of CORA.cpp against those of the reply, bit for bit.
void aux_same(const std::string &name, const ScalarInterval &mine, const Json &theirs) {
    test::check(theirs.items.size() == 2, name + ": two ends");
    if (theirs.items.size() == 2) {
        oracle::check(name + " lo", mine.lo, aux_read(theirs.items[0]));
        oracle::check(name + " hi", mine.hi, aux_read(theirs.items[1]));
    }
}

/// The sum and the product of x and y against the oracle's.
void aux_compare(const std::string &name, const ScalarInterval &x, const ScalarInterval &y) {
    const auto ends = [](const ScalarInterval &a) {
        Json out = Json::array();
        out.push(aux_scalar(a.lo));
        out.push(aux_scalar(a.hi));
        return out;
    };
    const Json request = Json::object()
                             .set("op", "global.scalarInterval")
                             .set("dtype", cora::lean::dtype())
                             .set("a", ends(x))
                             .set("b", ends(y));
    const Json reply = cora::lean::call(request);
    aux_same(name + " sum", x + y, reply.at("sum"));
    aux_same(name + " product", cora::detail::times_zero_inf(x, y), reply.at("product"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.scalarInterval", [](oracle::Random &rnd) {
        // intervals on either side of zero, across it, and points
        for (int k = 0; k < 40; ++k) {
            const double a = rnd.uniform(-3.0, 3.0), b = rnd.uniform(-3.0, 3.0);
            aux_compare("random " + std::to_string(k),
                        {a, a + (k % 4 == 0 ? 0.0 : rnd.uniform(0.0, 2.0))},
                        {b, b + (k % 5 == 0 ? 0.0 : rnd.uniform(0.0, 2.0))});
        }
        // the ends a product can trip on: zeros, infinities and overflows
        const double inf = std::numeric_limits<double>::infinity();
        const std::vector<ScalarInterval> ends{{0.0, 0.0},     {-3.0, 0.0},      {0.0, inf},
                                               {-inf, 0.0},    {-inf, inf},      {-2.0, 3.0},
                                               {1e200, 1e300}, {-1e300, -1e200}, {0x1p-1074, 1.0}};
        for (std::size_t i = 0; i < ends.size(); ++i) {
            for (std::size_t j = 0; j < ends.size(); ++j) {
                aux_compare("ends " + std::to_string(i) + " " + std::to_string(j), ends[i],
                            ends[j]);
            }
        }
    });
    return test::finish("lean scalar interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
