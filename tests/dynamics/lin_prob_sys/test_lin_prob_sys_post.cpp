// test_lin_prob_sys_post - the step after a step
//
//   HAND       two steps give the laws of reach, value for value
//   ERROR      no step size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = -x + u + w and the laws N(m, 0.04), m in [0.9, 1.1].
LinProbSys aux_system() { return LinProbSys(Tensor({{-1.0}}), Tensor({{1.0}})); }

ProbZonotope aux_laws() {
    return ProbZonotope(Zonotope(vec({1.0}), Tensor({{0.1}})), Tensor({{0.2}}), 3);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const alg::ProbStandard alg{.time_step = 0.25};
    const ProbStep first = aux_system().init_reach(aux_laws(), std::nullopt, alg);
    const ProbStep second = aux_system().post(first, std::nullopt, alg);
    const ReachSet<ProbZonotope> R =
        aux_system().reach({.initial_set = aux_laws(), .t_final = 0.5}, alg);
    check(second.time_point.sigma().item() == R.time_point[2].sigma().item() &&
              second.time_interval.sigma().item() == R.time_interval[1].sigma().item() &&
              second.time_interval.mean().generators().data() ==
                  R.time_interval[1].mean().generators().data(),
          "the second step of reach");
    check(test::raises([&] { aux_system().post(first, std::nullopt, {}); }, Error::wrong_value),
          "refused: no step size");
    ChecksScope off(false);
    check(aux_system().post(first, std::nullopt, alg).time_point.dim() == 1,
          "valid with checks off");
    return test::finish("lin_prob_sys post");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
