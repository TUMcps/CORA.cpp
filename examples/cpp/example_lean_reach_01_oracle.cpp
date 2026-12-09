// example_lean_reach_01_oracle - reachable sets with CORALean as the oracle, in floating point
//
// CORALean computes zonotopes whose float operations are sound: a nominal zonotope plus an error
// interval that encloses every rounding error. Here a damped oscillator is propagated in binary64
// and in binary32, the nominal part and the error interval are taken apart, and both are compared
// with CORA.cpp's own reachable set. A value crosses back into CORA.cpp only when it is exact.
//
// Syntax:
//           CORACPP_ORACLE="cd CORALean && lake exe oracle"
//             build/examples/cpp/example_lean_reach_01_oracle
//
// Outputs:
//           per dtype the final interval of the nominal part, the width of the error interval, and
//             whether the lean set encloses CORA.cpp's; without an oracle a note and exit code 0
//
// See also: example_linear_reach_01_5dim, lean/zonotope.h

// Authors:       Claude Sonnet 5.5
// Written:       30-September-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!std::getenv("CORACPP_ORACLE")) {
        std::cout << "set CORACPP_ORACLE to the command that starts the CORALean oracle\n";
        // CI sets CORACPP_REQUIRE_ORACLE: a missing oracle is then a failure, not a skip
        const char *required = std::getenv("CORACPP_REQUIRE_ORACLE");
        return required && *required && std::string(required) != "0" ? 1 : 0;
    }


    // Parameters ------------------------------------------------------------------------------

    // every value is a dyadic number, so it is exact in binary64 and in binary32
    const Tensor A({{0.0, 1.0}, {-1.0, -0.25}});
    const Zonotope X0(Tensor({1.0, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.25}}));
    const double time_step = 0.125, t_final = 2.0; // a power of two: exact in every dtype
    const int taylor_terms = 8, zonotope_order = 10;

    // CORA.cpp's own result, in double without a rounding-error account
    const ReachSet<> ref =
        LinearSys(A).reach({.initial_set = X0, .t_final = t_final},
                           alg::Standard{.time_step = time_step, .taylor_terms = taylor_terms});
    const Interval last = ref.time_point.back().interval();
    std::cout << "CORA.cpp:  x1 in [" << last.inf().data()[0] << ", " << last.sup().data()[0]
              << "]\n";


    // The Oracle ------------------------------------------------------------------------------

    for (const std::string dtype : {"binary64", "ieee:binary32"}) {
        const lean::DTypeScope scope(dtype); // the lean objects below are created in this dtype
        const lean::ReachSet R =
            lean::LinearSys(A).reach(lean::Zonotope(X0), t_final,
                                     alg::Standard{.time_step = time_step,
                                                   .taylor_terms = taylor_terms,
                                                   .zonotope_order = zonotope_order});

        // the nominal zonotope and the error interval that the sound float operations added
        const lean::Zonotope &Z = R.time_point.back();
        const auto [nominal, error] = Z.gather();
        const Interval hull = nominal.interval();
        std::cout << dtype << ": x1 in [" << hull.inf().data()[0] << ", " << hull.sup().data()[0]
                  << "], error interval radius " << error.sup().data()[0] << "\n";

        // the enclosure (nominal plus error) must contain CORA.cpp's interval at every time
        bool encloses = true;
        for (std::size_t k = 0; k < R.time_point.size(); ++k) {
            const auto [lo, hi] = R.time_point[k].interval().gather();
            const Interval I = ref.time_point[k].interval();
            for (int64_t i = 0; i < 2; ++i) {
                encloses = encloses && lo.data()[i] <= I.inf().data()[i] + 1e-9 &&
                           hi.data()[i] >= I.sup().data()[i] - 1e-9;
            }
        }
        std::cout << "  encloses the CORA.cpp sets at all " << R.time_point.size()
                  << " time points: " << (encloses ? "yes" : "NO") << "\n";
    }


    // Rounding --------------------------------------------------------------------------------

    // 0.1 is no binary32 number: round_to returns the rounded value and an enclosure of the error
    const auto [value, error] = lean::Tensor::from(Tensor({{0.1}})).round_to("ieee:binary32");
    const auto [inf, sup] = error.gather();
    std::cout << "0.1 in binary32 is " << value.gather().data()[0] << ", the error lies in ["
              << inf.data()[0] << ", " << sup.data()[0] << "]\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
