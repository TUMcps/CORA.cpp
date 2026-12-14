// test_dynamics_display - the block of any system through Dynamics, its stream and its JSON output

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@contDynamics/display.m
// CORA: contDynamics/@contDynamics/getPrintSystemInfo.m
// CORA: contDynamics/@contDynamics/printSystem.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "testing.h"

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

/// A system through Dynamics: the block of its class, the stream, the same with the checks off.
void every_system_through_dynamics(const std::string &b) {
    const LinearSys lin(Tensor({{-1.0, 0.0}, {1.0, -2.0}}), Tensor({{1.0}, {0.0}}));
    const NonlinearSys non([](const std::vector<Expr> &x) { return std::vector<Expr>{-x[0]}; }, 1);
    for (const Dynamics *sys : std::vector<const Dynamics *>{&lin, &non}) {
        const std::string text = display(sys->record(), kPlain);
        check(text.starts_with(sys->name() + " ("), b + ": the class: " + text);
        std::ostringstream out;
        out << *sys;
        check(out.str() == text, b + ": the stream prints the block");
        const std::string on = sys->display();
        ChecksScope off(false);
        check(sys->display() == on, b + ": the same with the checks off");
    }
    check(header(lin.record()) == "LinearSys (2 states, 1 input, 2 outputs)", b + ": the sizes");
    check(header(non.record()) == "NonlinearSys (1 state, 0 inputs, 1 output)",
          b + ": the sizes of a nonlinear system");
    check(test::raises([&] { (void)print(non, Format::cpp); }, Error::not_supported),
          b + ": a system of functions has no code");
}

/// With the JSON output, display and the stream give the JSON object, one line.
void the_json_output(const std::string &b) {
    const LinearSys lin(Tensor({{-1.0}}));
    set_output(OutputFormat::json);
    const std::string text = lin.display();
    std::ostringstream out;
    out << static_cast<const Dynamics &>(lin);
    set_output(OutputFormat::text);
    check(text == to_json(lin) + "\n", b + ": display: " + text);
    check(out.str() == to_json(lin) + "\n", b + ": the stream: " + out.str());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        every_system_through_dynamics(b);
        the_json_output(b);
    });
    return test::finish("dynamics display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
