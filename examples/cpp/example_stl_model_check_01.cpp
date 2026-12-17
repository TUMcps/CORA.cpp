// example_stl_model_check_01 - model checking an STL formula on a reachable set
//
// A damped oscillator from a small box. The formula asks that the first state leaves the band x1 >=
// -0.3 within the first three seconds and stays above -0.9 for the first four seconds. Each method
// answers true only if every trajectory in the reachable set satisfies the formula: "rtl" through
// reachset temporal logic, "signals" through three-valued signals and "incremental" through the
// online analyzer, which stops as soon as the verdict is known.
//
// Syntax:
//           build/examples/cpp/example_stl_model_check_01
//
// Outputs:
//           the formula, and the verdict of each method
//
// See also: example_linear_reach_03_specification

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <iostream>
#include <string>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    const double t_final = 6.0;
    const Zonotope R0(Tensor({1.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));


    // Reachability Settings -------------------------------------------------------------------

    const double time_step = 0.1;
    const int taylor_terms = 8;


    // System Dynamics -------------------------------------------------------------------------

    const LinearSys sys(Tensor({{-0.1, 1.0}, {-1.0, -0.1}}));


    // Specification ---------------------------------------------------------------------------

    // Leave x1 >= -0.3 within [0, 3], and stay above x1 = -0.9 on [0, 4].
    const auto x = StlExpr::variables("x", 2);
    const Stl phi =
        (x[0] < -0.3).finally(StlInterval(0, 3)) & (x[0] > -0.9).globally(StlInterval(0, 4));


    // Reachability Analysis -------------------------------------------------------------------

    const ReachSet<> R =
        sys.reach({.initial_set = R0, .t_final = t_final},
                  alg::Standard{.time_step = time_step, .taylor_terms = taylor_terms});


    // Verification ----------------------------------------------------------------------------

    std::cout << std::boolalpha << "phi = " << phi.to_string() << "\n";
    for (const std::string method : {"rtl", "signals", "incremental"}) {
        std::cout << method << ": " << phi.model_check_reach_set(R, method) << "\n";
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
