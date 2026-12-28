// test_lean_within_tol - the comparison up to a tolerance
//
// within_tol against global.withinTol (withinTolQuot), pair for pair: near and far numbers, large
// and small magnitudes, zeros and equal numbers. The theorem is at the reals.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/within_tol [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The numbers as the exact fields `m*2^e`.
Json aux_exact(const std::vector<double> &values) {
    Json out = Json::array();
    for (const double x : values) {
        int exponent = 0;
        const double mantissa = std::frexp(x, &exponent);
        out.push(x == 0 ? std::string("0*2^0")
                        : std::to_string(static_cast<int64_t>(std::ldexp(mantissa, 53))) + "*2^" +
                              std::to_string(exponent - 53));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("global.withinTol", [](oracle::Random &rnd) {
        for (const double tol : {1e-12, 1e-6, 0.25}) {
            std::vector<double> a, b;
            // pairs on both sides of the absolute and of the relative bound
            for (const double scale : {1e-9, 1.0, 1e9}) {
                for (int k = 0; k < 20; ++k) {
                    const double x = rnd.uniform(-1.0, 1.0) * scale;
                    a.push_back(x);
                    b.push_back(x + rnd.uniform(-2.0, 2.0) * tol * (k % 2 == 0 ? 1.0 : scale));
                }
            }
            // zeros and equal numbers
            for (const auto &[x, y] :
                 {std::pair{0.0, 0.0}, {0.0, tol}, {0.0, 2 * tol}, {3.0, 3.0}}) {
                a.push_back(x);
                b.push_back(y);
            }
            const Json request = Json::object()
                                     .set("op", "global.withinTol")
                                     .set("dtype", cora::lean::dtype())
                                     .set("a", aux_exact(a))
                                     .set("b", aux_exact(b))
                                     .set("tol", aux_exact({tol}));
            const Json reply = cora::lean::call(request);
            const Tensor mine = cora::within_tol(Tensor::from_data(a, {int64_t(a.size())}),
                                                 Tensor::from_data(b, {int64_t(b.size())}), tol);
            const std::vector<double> answers = mine.data();
            bool same = reply.at("value").size() == a.size();
            for (std::size_t i = 0; same && i < a.size(); ++i) {
                same = reply.at("value")[i].dump() == (answers[i] != 0 ? "true" : "false");
            }
            test::check(same, "within_tol: the oracle's answers, tol " + std::to_string(tol));
        }
    });
    return test::finish("lean within tol");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
