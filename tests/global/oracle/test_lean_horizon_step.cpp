// test_lean_horizon_step - the step size over a horizon
//
// horizon_step against global.horizonStep (Reach.horizonStep, horizonStep_covers), bit for bit:
// steps that reach the horizon stay, steps that end before it are raised to the smallest double
// that reaches it.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/horizon_step

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "global/horizon_step.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

using cora::Json;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A double as the exact field `m*2^e`, and back.
std::string aux_exact(double x) {
    if (x == 0) {
        return "0*2^0";
    }
    int exponent = 0;
    const double mantissa = std::frexp(x, &exponent);
    return std::to_string(static_cast<int64_t>(std::ldexp(mantissa, 53))) + "*2^" +
           std::to_string(exponent - 53);
}
double aux_read(const std::string &field) {
    const std::size_t star = field.find('*'), hat = field.find('^');
    return std::ldexp(std::strtod(field.substr(0, star).c_str(), nullptr),
                      std::atoi(field.substr(hat + 1).c_str()));
}

/// The step over [start, final] against the oracle's.
void aux_compare(double step, double start, double final_time) {
    const Json request = Json::object()
                             .set("op", "global.horizonStep")
                             .set("dtype", cora::lean::dtype())
                             .set("timeStep", aux_exact(step))
                             .set("tStart", aux_exact(start))
                             .set("tFinal", aux_exact(final_time));
    const Json reply = cora::lean::call(request);
    oracle::check("horizon_step", cora::horizon_step(step, final_time, start),
                  aux_read(reply.at("timeStep").text));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("global.horizonStep", [](oracle::Random &rnd) {
        // decimal steps, whose count ends next to the horizon, and random ones
        for (const double step : {0.1, 0.01, 0.3, 0.7, 1.0 / 3}) {
            for (const int k : {1, 3, 7, 10, 30, 100}) {
                aux_compare(step, 0, step * k);
                aux_compare(step, 0.5, 0.5 + step * k);
                aux_compare(step, 0, rnd.uniform(0.1, 9.0));
            }
        }
    });
    return test::finish("lean horizon step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
