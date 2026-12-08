// display - the text that describes a linear system: its equations and matrices
//
// The text names the type, the state-space equation (with Bu only if the system has B), the
// matrix A, the input matrix B if there is one, and the output equation: y = x without C, else
// y = C x with the matrix C. The matrices are printed with format_matrix, indented by four spaces.
// In Python the text is repr(sys).
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//
// Inputs:
//           sys - a linear system
//
// Outputs:
//           text - the lines "Type", "State-space equation", "System matrix", "Input matrix" (if
//             B),
//             "Output equation" and "Output matrix" (if C)
//
// See also: isequal

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::string LinearSys::display() const {
    // check inputs
    InputChecks checks;

    // 1. the system
    const LinearSys &sys = *this;
    // 2. the type of the system
    std::string text = "Type: Linear continuous-time time-invariant system\n";
    // 3. the state-space equation
    text += sys.B() ? "State-space equation: x' = Ax + Bu\n" : "State-space equation: x' = Ax\n";
    // 4. the system matrix
    text += "System matrix:\n" + format_matrix(sys.A(), "    ");
    // 5. the input matrix, if any
    if (sys.B()) {
        text += "Input matrix:\n" + format_matrix(*sys.B(), "    ");
    }
    // 6. the identity output without a matrix C
    if (!sys.C()) {
        return text + "Output equation: y = x\n";
    }
    // 7. the output equation and matrix
    return text + "Output equation: y = Cx\nOutput matrix:\n" + format_matrix(*sys.C(), "    ");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
