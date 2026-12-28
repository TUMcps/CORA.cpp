// test_lin_param_sys_at - the linear system of one matrix of the set
//
//   HAND       the matrix C + p1 G1 + p2 G2, with B and c kept
//   ERROR      a parameter outside [-1, 1], a vector of the wrong length

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // A(p) = [p1 1; 0 p2] with the parameters (0.5, -1)
    const Tensor G = Tensor({{1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}}).reshape({2, 2, 2});
    const LinParamSys sys(Zonotope::matrix(Tensor({{0.0, 1.0}, {0.0, 0.0}}), G),
                          Tensor({{1.0}, {2.0}}), vec({3.0, 4.0}));
    const LinearSys member = sys.at(vec({0.5, -1.0}));
    check(close(member.A(), {0.5, 1.0, 0.0, -1.0}) && close(*member.B(), {1.0, 2.0}) &&
              close(*member.c(), {3.0, 4.0}),
          "by hand");
    check(test::raises([&] { sys.at(vec({1.5, 0.0})); }, Error::wrong_value) &&
              test::raises([&] { sys.at(vec({0.5})); }, Error::dimension_mismatch),
          "refused: outside the set, a wrong length");
    ChecksScope off(false);
    check(close(sys.at(vec({1.0, 1.0})).A(), {1.0, 1.0, 0.0, 1.0}), "valid with checks off");
    return test::finish("lin_param_sys at");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
