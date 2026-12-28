// test_lin_prob_sys_lin_prob_sys - the constructor and the sizes
//
//   HAND       the sizes; without C the noise enters every state; the flow of the means
//   ERROR      a matrix A that is not square, B or C with other rows

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/linProbSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    const LinProbSys sys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{0.0}, {1.0}}));
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.output_dim() == 2 &&
              close(sys.C(), {1.0, 0.0, 0.0, 1.0}),
          "the sizes, and the identity as C");
    check(close(sys.dynamics(Tensor({{1.0, 2.0}}), Tensor({{3.0}})), {2.0, 3.0}),
          "the flow of the means");
    const LinProbSys free(Tensor({{-1.0}}), std::nullopt, Tensor({{1.0, 2.0}}));
    check(free.input_dim() == 0 && !free.B() && free.C().size(1) == 2, "two sources of noise");
    const Tensor A({{0.0, 1.0}, {0.0, 0.0}});
    check(test::raises([&] { LinProbSys(Tensor({{1.0, 2.0}})); },
                       Error::wrong_input_in_constructor) &&
              test::raises([&] { LinProbSys(A, Tensor({{1.0}})); },
                           Error::wrong_input_in_constructor) &&
              test::raises([&] { LinProbSys(A, std::nullopt, Tensor({{1.0}})); },
                           Error::wrong_input_in_constructor),
          "refused: A not square, B and C of one row");
    ChecksScope off(false);
    check(LinProbSys(A).dim() == 2, "valid with checks off");
    return test::finish("lin_prob_sys");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
