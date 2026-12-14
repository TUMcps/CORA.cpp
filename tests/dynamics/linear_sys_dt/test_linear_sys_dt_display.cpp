// test_linear_sys_dt_display - the block, the JSON and the code of a discrete-time linear system

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linearSysDT/display.m
// CORA: contDynamics/@linearSysDT/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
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
    const LinearSysDT S(Tensor({{1.0, 0.1}, {0.0, 1.0}}), Tensor({{0.0}, {0.1}}), std::nullopt,
                        Tensor({{1.0, 0.0}}), std::nullopt, std::nullopt, std::nullopt,
                        std::nullopt, 0.1);
    check(display(S.record(), kPlain) == "LinearSysDT (2 states, 1 input, 1 output):\n"
                                         "│ A          [ 1.0   0.1 ]\n"
                                         "│            [ 0.0   1.0 ]\n"
                                         "│ B          [ 0.0 ]\n"
                                         "│            [ 0.1 ]\n"
                                         "│ C          [ 1.0   0.0 ]\n"
                                         "╰ time_step  0.1\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"LinearSysDT\",\"summary\":\"2 states, 1 input, 1 "
              "output\",\"fields\":{\"A\":[[1,0.1],[0,1]],\"B\":[[0],[0.1]],\"c\":null,\"C\":[[1,0]"
              "],\"D\":null,\"k\":null,\"E\":null,\"F\":null,\"time_step\":0.1}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "LinearSysDT(A=[[1.0, 0.1], [0.0, 1.0]], B=[[0.0], [0.1]], "
                                      "C=[[1.0, 0.0]], time_step=0.1)",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "LinearSysDT sys(Tensor({{1.0, 0.1}, {0.0, 1.0}}), "
                                   "Tensor({{0.0}, {0.1}}), std::nullopt, Tensor({{1.0, 0.0}}), "
                                   "std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.1);",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) ==
              "sys = linearSysDT([1 0.1; 0 1], [0; 0.1], [], [1 0], [], [], [], [], 0.1);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        LinearSysDT sys(Tensor({{1.0, 0.1}, {0.0, 1.0}}), Tensor({{0.0}, {0.1}}), std::nullopt,
                        Tensor({{1.0, 0.0}}), std::nullopt, std::nullopt, std::nullopt,
                        std::nullopt, 0.1);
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_block_the_json_and_the_code(b); });
    return test::finish("linear sys dt display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
