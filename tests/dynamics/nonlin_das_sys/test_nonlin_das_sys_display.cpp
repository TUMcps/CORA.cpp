// test_nonlin_das_sys_display - the block and the JSON of a differential-algebraic system

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@nonlinDASys/display.m
// CORA: contDynamics/@nonlinDASys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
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
    using Vars = std::vector<Expr>;
    const NonlinDASys S(
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{-1 * x[0] + y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{y[0] - 0.5 * x[0] - u[0]}; },
        1, 1, 1);
    check(display(S.record(), kPlain) == "NonlinDASys (1 state, 1 input, 1 output):\n"
                                         "│ x1'        -1*x1 + y1\n"
                                         "│ g1         y1 - 0.5*x1 - u1\n"
                                         "╰ algebraic  1",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"NonlinDASys\",\"summary\":\"1 state, 1 "
              "input, 1 output\",\"fields\":{\"x1'\":\"-1*x1 + y1\",\"g1\":\"y1 - 0.5*x1 - "
              "u1\",\"algebraic\":1}}",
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_block_the_json_and_the_code(b); });
    return test::finish("nonlin das sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
