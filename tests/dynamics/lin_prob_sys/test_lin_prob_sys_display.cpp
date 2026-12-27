// test_lin_prob_sys_display - the text of the system
//
//   HAND       the equation and the matrices, B only with inputs

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linProbSys/display.m
// CORA: contDynamics/@linProbSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::string s = LinProbSys(Tensor({{-1.0}})).display();
    const auto has = [](const std::string &text, const char *part) {
        return text.find(part) != std::string::npos;
    };
    check(has(s, "LinProbSys") && has(s, "A x + C w") && !has(s, "B u"), "without inputs");
    check(has(LinProbSys(Tensor({{-1.0}}), Tensor({{2.0}})).display(), "A x + B u + C w"),
          "with inputs");
    check(test::raises([] { LinProbSys(Tensor({1.0})); }, Error::wrong_input_in_constructor),
          "a vector is no matrix");
    ChecksScope off(false);
    check(!LinProbSys(Tensor({{-1.0}})).display().empty(), "valid with checks off");
    return test::finish("lin_prob_sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
