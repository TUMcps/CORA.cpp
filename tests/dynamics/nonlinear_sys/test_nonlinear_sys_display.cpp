// test_nonlinear_sys_display - the block and the JSON of a nonlinear system: its equations

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinearSys/display.m
// CORA: contDynamics/@nonlinearSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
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

/// 24-bit colours on a dark background.
const terminal::Style kColour{16777216, true, false};

/// The block of the van der Pol oscillator in colour.
const char *const kColourBlock =
    "\x1b[1m\x1b[38;2;69;150;255mNonlinearSys\x1b[0m\x1b[0m\x1b[1m (2 states, 1 input, 2 "
    "outputs):\x1b[0m\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mx1'\x1b[0m  x2\n"
    "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mx2'\x1b[0m  (1 - x1*x1)*x2 - x1 + u1/2\n"
    "\x1b[38;2;107;114;128m╰\x1b[0m \x1b[38;2;107;114;128my  \x1b[0m  x";

/// The block and the JSON object (the outputs are the states: y = x); no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const NonlinearSys S([](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -x[0]}; },
                         2);
    check(display(S.record(), kPlain) == "NonlinearSys (2 states, 0 inputs, 2 outputs):\n"
                                         "│ x1'  x2\n"
                                         "│ x2'  -x1\n"
                                         "╰ y    x",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"NonlinearSys\",\"summary\":\"2 states, 0 "
              "inputs, 2 outputs\",\"fields\":{\"x1'\":\"x2\",\"x2'\":\"-x1\",\"y\":\"x\"}}",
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

/// The van der Pol oscillator: its equations with the fewest parentheses, plain and in colour; of
/// 12 states the first and last 3, a long right-hand side cut.
void the_equations(const std::string &b) {
    const NonlinearSys vdp(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0] / 2};
        },
        2, 1);
    check(display(vdp.record(), kPlain) == "NonlinearSys (2 states, 1 input, 2 outputs):\n"
                                           "│ x1'  x2\n"
                                           "│ x2'  (1 - x1*x1)*x2 - x1 + u1/2\n"
                                           "╰ y    x",
          b + ": van der Pol: " + display(vdp.record(), kPlain));
    check(display(vdp.record(), kColour) == kColourBlock,
          b + ": in colour: " + display(vdp.record(), kColour));
    // twelve states, one with a long right-hand side
    const NonlinearSys chain(
        [](const std::vector<Expr> &x) {
            std::vector<Expr> f(x.begin(), x.end());
            for (int k = 0; k < 30; ++k) {
                f[11] = f[11] + sin(x[std::size_t(k % 12)]);
            }
            return f;
        },
        12);
    const std::string text = display(chain.record(), kPlain);
    check(text.find("│ x3'   x3\n│       ⋮\n│ x11'  x11\n") != std::string::npos &&
              text.find("│ x12'  x12 + sin(x1) + sin(x2) + ") != std::string::npos &&
              text.find("…\n╰ y     x") != std::string::npos &&
              to_json(chain).find("sin(x6) + sin(x7)") != std::string::npos,
          b + ": twelve states: " + text);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        the_equations(b);
    });
    return test::finish("nonlinear sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
