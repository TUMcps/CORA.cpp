// test_linear_sys_dt_output_set - linearSysDT outputSet, by hand
//
// The box [-1, 1]^2 through y = (x1 + x2) + 2 (U + u(k)) + 0.5 + V: its center and radius by hand
// at two time points of the nominal input; the identity output without C, D, k and V; a set of the
// wrong dimension is refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// By hand.
void by_hand(const std::string &b) {
    const LinearSysDT sys(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{1.0}, {0.0}}), std::nullopt,
                          Tensor({{1.0, 1.0}}), Tensor({{2.0}}), test::vec({0.5}), std::nullopt,
                          Tensor({{1.0}}), 0.1);
    const Zonotope R(test::vec({0.0, 0.0}), Tensor::eye(2));
    ReachProblem<> P;
    P.input_set = Zonotope(test::vec({0.0}), Tensor({{0.1}}));
    P.noise_set = Zonotope(test::vec({0.0}), Tensor({{0.05}}));
    P.input = Tensor({{1.0}, {3.0}});
    // center 2 u(k) + 0.5, radius 2 + 0.2 + 0.05
    const Interval Y0 = sys.output_set(R, P, 0).interval(), Y1 = sys.output_set(R, P, 1).interval();
    check(test::close(Y0.inf(), {2.5 - 2.25}) && test::close(Y0.sup(), {2.5 + 2.25}),
          b + ": k = 0");
    check(test::close(Y1.inf(), {6.5 - 2.25}) && test::close(Y1.sup(), {6.5 + 2.25}),
          b + ": k = 1");
    // the identity output keeps the set
    const LinearSysDT plain(Tensor::eye(2), 0.1);
    check(test::close(plain.output_set(R, ReachProblem<>{}).generators(), R.generators(), 0),
          b + ": y = x");
    check(test::raises([&] { sys.output_set(Zonotope(test::vec({0.0}), Tensor({{1.0}})), P); },
                       Error::dimension_mismatch),
          b + ": a set of the wrong dimension");
    ChecksScope off(false);
    check(test::close(sys.output_set(R, P, 1).interval().sup(), Y1.sup(), 0), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    return test::finish("linearSysDT outputSet");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
