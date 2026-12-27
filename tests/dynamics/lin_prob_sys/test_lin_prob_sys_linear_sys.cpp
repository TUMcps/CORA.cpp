// test_lin_prob_sys_linear_sys - the system of the means
//
//   HAND       the matrices A and B

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    const LinProbSys sys(Tensor({{-1.0}}), Tensor({{2.0}}));
    check(close(sys.linear_sys().A(), {-1.0}) && close(*sys.linear_sys().B(), {2.0}) &&
              LinProbSys(Tensor({{-1.0}})).linear_sys().input_dim() == 0,
          "A and B");
    ChecksScope off(false);
    check(sys.linear_sys().dim() == 1, "valid with checks off");
    return test::finish("lin_prob_sys linear_sys");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
