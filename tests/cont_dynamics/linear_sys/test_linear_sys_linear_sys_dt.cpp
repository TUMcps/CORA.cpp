// test_linear_sys_linear_sys_dt - linearSys linearSysDT: MATLAB CORA and the runs at the samples
//
// The sampled matrices equal MATLAB CORA's; runs of the sampled system under a constant input are
// those of the continuous system at the sample times (two random starts, a fixed seed); dt 0 is
// refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/linearSysDT.m
// PROPERTY: contDynamics/@linearSys/linearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_conform;

/// Sampling matches.
void sampling_matches(const std::string &b) {
    const LinearSys sys(Tensor({{-0.7, -2.0}, {2.0, -0.7}}), Tensor({{1.0}, {0.5}}));
    const LinearSysDT dt = sys.linear_sys_dt(0.05);
    check(test::close(dt.A(), ref::disc_A, 1e-12) && test::close(*dt.B(), ref::disc_B, 1e-12),
          b + ": the sampled matrices of MATLAB CORA");
    // runs under a constant input are those of the continuous system at the sample times
    Rng rng(8);
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(2, rng);
    const std::vector<Tensor> x =
        sys.simulate({.initial_state = x0, .input = test::vec({0.5}), .t_final = 0.5},
                     alg::Exact{.time_step = 0.05})
            .points();
    const Trajectory T = dt.simulate(x0, 0.5, test::vec({0.5}));
    for (std::size_t k = 0; k < x.size(); ++k) {
        check(test::close(T.x()->slice(2, int64_t(k), int64_t(k) + 1).reshape(Shape{2, 2}), x[k],
                          1e-12),
              b + ": the run at " + std::to_string(k));
    }
    check(test::raises([&] { sys.linear_sys_dt(0.0); }, Error::wrong_value), b + ": dt 0");
    ChecksScope off(false);
    check(test::close(sys.linear_sys_dt(0.05).A(), dt.A(), 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { sampling_matches(b); });
    return test::finish("linearSys linearSysDT");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
