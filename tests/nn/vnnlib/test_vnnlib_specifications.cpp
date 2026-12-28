// test_vnnlib_specifications - the unsafe sets of a case
//
//   HAND       two polytopes, two specifications
//   ERROR      a case that is not there

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/vnnlib/vnnlib.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::nn;
using cora::specification::Specification;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const VnnLibProperty P = parse_vnnlib("(declare-const X_0 Real)(declare-const Y_0 Real)"
                                          "(assert (>= X_0 0))(assert (<= X_0 1))"
                                          "(assert (or (and (<= Y_0 0)) (and (>= Y_0 1))))");
    const std::vector<Specification> spec = P.specifications();
    check(spec.size() == 2 && spec[0].check_points(Tensor({{0.5}})) &&
              !spec[0].check_points(Tensor({{-1.0}})) && !spec[1].check_points(Tensor({{2.0}})),
          "unsafe below 0 and above 1");
    check(raises([&] { P.specifications(1); }, Error::out_of_domain), "one case only");
    ChecksScope off(false);
    check(P.specifications(0).size() == 2, "valid with checks off");
    return test::finish("vnnlib specifications");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
