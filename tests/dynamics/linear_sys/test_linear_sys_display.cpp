// test_linear_sys_display - the block, the JSON and the code of a linear system

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linearSys/display.m
// CORA: contDynamics/@linearSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const LinearSys S(Tensor({{0.0, 1.0}, {-1.0, -0.5}}), Tensor({{0.0}, {1.0}}),
                      Tensor({{1.0, 0.0}}));
    check(display(S.record(), kPlain) == "LinearSys (2 states, 1 input, 1 output):\n"
                                         "│ A  [  0.0    1.0 ]\n"
                                         "│    [ -1.0   -0.5 ]\n"
                                         "│ B  [ 0.0 ]\n"
                                         "│    [ 1.0 ]\n"
                                         "╰ C  [  1.0    0.0 ]",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"LinearSys\",\"summary\":\"2 states, 1 input, 1 "
              "output\",\"fields\":{\"A\":[[0,1],[-1,-0.5]],\"B\":[[0],[1]],\"C\":[[1,0]]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "LinearSys(A=[[0.0, 1.0], [-1.0, -0.5]], B=[[0.0], [1.0]], C=[[1.0, 0.0]])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "LinearSys sys(Tensor({{0.0, 1.0}, {-1.0, -0.5}}), "
                                   "Tensor({{0.0}, {1.0}}), Tensor({{1.0, 0.0}}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "sys = linearSys([0 1; -1 -0.5], [0; 1], [], [1 0]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        LinearSys sys(Tensor({{0.0, 1.0}, {-1.0, -0.5}}), Tensor({{0.0}, {1.0}}),
                      Tensor({{1.0, 0.0}}));
        check(to_json(sys) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// An autonomous system has no B and no C; the stream prints the block.
void autonomous(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}));
    check(print(sys, Format::python) == "LinearSys(A=[[-1.0]])", b + ": Python");
    check(print(sys, Format::matlab) == "sys = linearSys(-1);", b + ": MATLAB");
    std::ostringstream out;
    out << static_cast<const Dynamics &>(sys);
    check(out.str() == display(sys.record(), kPlain), b + ": the stream");
}

/// A and C have two columns each and share one format; B, of one column, keeps its own.
void a_and_c_share_their_columns(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0, 0.5}, {0.0, -2.0}}), Tensor({{1.0}, {0.0}}),
                        Tensor({{100.25, 0.0}}));
    check(display(sys.record(), kPlain) == "LinearSys (2 states, 1 input, 1 output):\n"
                                           "│ A  [  -1.0      0.5  ]\n"
                                           "│    [   0.0     -2.0  ]\n"
                                           "│ B  [ 1.0 ]\n"
                                           "│    [ 0.0 ]\n"
                                           "╰ C  [ 100.25     0.0  ]",
          b + ": the columns: " + display(sys.record(), kPlain));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        autonomous(b);
        a_and_c_share_their_columns(b);
    });
    return test::finish("linear sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
