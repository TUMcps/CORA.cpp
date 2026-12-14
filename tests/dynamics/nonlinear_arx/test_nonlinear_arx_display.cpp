// test_nonlinear_arx_display - the block and the JSON of a nonlinear ARX model, which has no code

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow, Tobias Ladner
// CORA: contDynamics/@nonlinearARX/display.m
// CORA: contDynamics/@nonlinearARX/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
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
    const NonlinearARX S(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * y[0] + u[0] + 0.25 * u[1]};
        },
        1, 1, 1, 0.5);
    check(display(S.record(), kPlain) == "NonlinearARX (1 state, 1 input, 1 output):\n"
                                         "│ y1(k)      0.5*y1(k-1) + u1(k-1) + 0.25*u1(k)\n"
                                         "│ order      1\n"
                                         "╰ time_step  0.5",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"NonlinearARX\",\"summary\":\"1 state, 1 "
                        "input, 1 output\",\"fields\":{\"y1(k)\":\"0.5*y1(k-1) + u1(k-1) + "
                        "0.25*u1(k)\",\"order\":1,\"time_step\":0.5}}",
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
    return test::finish("nonlinear arx display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
