// example_linear_reach_04_backends - the same code on Eigen and on libtorch
//
// The backend is chosen once, with a BackendScope (or CORACPP_BACKEND from outside); every tensor
// is made on it and everything built from a tensor stays there. Nothing else in the code changes.
//
// Syntax:
//           build/examples/cpp/example_linear_reach_04_backends
//
// Outputs:
//           the last enclosure's interval enclosure on each backend, and how much the two differ
//
// See also: example_linear_reach_06_gpu

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// The reachable set of a damped oscillator, on whichever backend is current.
ReachSet<> reach_oscillator() {
    // Parameters --------------------------------------------------------------------------

    const Zonotope R0(Tensor({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));


    // System Dynamics ---------------------------------------------------------------------

    const LinearSys sys(Tensor({{-0.1, 1.0}, {-1.0, -0.1}}));


    // Reachability Analysis ---------------------------------------------------------------

    return sys.reach({.initial_set = R0, .t_final = 1.0},
                     alg::Standard{.time_step = 0.1, .taylor_terms = 8});
}


// ===========================================  MAIN  =========================================== //

int main() {
    // Backends --------------------------------------------------------------------------------

    std::vector<std::string> backends{"eigen"};
#ifdef CORACPP_TORCH
    backends.push_back("torch");
#endif


    // Reachability Analysis -------------------------------------------------------------------

    std::vector<std::vector<double>> centers;
    for (const std::string &spec : backends) {
        const BackendScope scope(spec);
        const ReachSet<> R = reach_oscillator();
        centers.push_back(R.time_interval.back().center().data());
        std::cout << spec << ": the last center is (" << centers.back()[0] << ", "
                  << centers.back()[1] << ")\n";
    }


    // Evaluation ------------------------------------------------------------------------------

    for (std::size_t i = 1; i < centers.size(); ++i) {
        std::cout << "eigen and " << backends[i] << " differ by "
                  << std::max(std::abs(centers[0][0] - centers[i][0]),
                              std::abs(centers[0][1] - centers[i][1]))
                  << "\n";
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
