// test_nonlinear_sys_dt_display - the block and the JSON of a discrete-time nonlinear system

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinearSysDT/display.m
// CORA: contDynamics/@nonlinearSysDT/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block and the JSON object; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const NonlinearSysDT S([](const std::vector<Expr> &x) { return std::vector<Expr>{0.5 * x[0]}; },
                           1, 0.1);
    check(display(S.record(), kPlain) == "NonlinearSysDT (1 state, 0 inputs, 1 output):\n"
                                         "│ x1(k+1)    0.5*x1\n"
                                         "╰ time_step  0.1",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"NonlinearSysDT\",\"summary\":\"1 state, 0 "
                        "inputs, 1 output\",\"fields\":{\"x1(k+1)\":\"0.5*x1\",\"time_step\":"
                        "0.1}}",
          b + ": the JSON: " + to_json(S));
    check(test::raises([&] { (void)print(S, Format::python); }, Error::not_supported),
          b + ": no code builds it");
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A system with an output equation shows its outputs y(k) as well as the states, one line each.
void the_outputs_are_shown() {
    const NonlinearSysDT S([](const std::vector<Expr> &x,
                              const std::vector<Expr> &) { return std::vector<Expr>{0.5 * x[0]}; },
                           1, 0, 0.1,
                           [](const std::vector<Expr> &x, const std::vector<Expr> &) {
                               return std::vector<Expr>{2.0 * x[0], x[0] * x[0]};
                           },
                           2);
    const std::string text = display(S.record(), kPlain);
    check(text.find("x1(k+1)") != std::string::npos && text.find("y1(k)") != std::string::npos &&
              text.find("y2(k)") != std::string::npos &&
              text.find("2 outputs") != std::string::npos,
          "the block lists the states and both outputs: " + text);
    // the system with the identity output shows no output lines
    const NonlinearSysDT identity(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{0.5 * x[0]}; }, 1, 0.1);
    check(display(identity.record(), kPlain).find("y1(k)") == std::string::npos,
          "the identity output is not listed");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_block_the_json_and_the_code(b); });
    the_outputs_are_shown();
    return test::finish("nonlinear sys dt display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
