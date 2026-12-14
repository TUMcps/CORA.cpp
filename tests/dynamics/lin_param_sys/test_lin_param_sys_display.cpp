// test_lin_param_sys_display - the block, the JSON and the code of a linear parametric system

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linParamSys/display.m
// CORA: contDynamics/@linParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const LinParamSys S(Zonotope::matrix(Tensor({{-1.0, 0.0}, {0.0, -2.0}}),
                                         Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {1, 2, 2})),
                        Tensor({{1.0}, {0.0}}));
    check(display(S.record(), kPlain) == "LinParamSys (2 states, 1 input, 2 outputs):\n"
                                         "│ A     Zonotope (2 × 2 matrices, 1 generator)\n"
                                         "│         center      [ -1.0    0.0 ]\n"
                                         "│                     [  0.0   -2.0 ]\n"
                                         "│         generators  [  0.1    0.0 ]  (1 × 2 × 2)\n"
                                         "│                     [  0.0    0.1 ]\n"
                                         "│ B     [ 1.0 ]\n"
                                         "│       [ 0.0 ]\n"
                                         "│ c     [ 0.0   0.0 ]\n"
                                         "╰ type  constant",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"LinParamSys\",\"summary\":\"2 states, 1 input, 2 "
              "outputs\",\"fields\":{\"A\":{\"kind\":\"object\",\"type\":\"Zonotope\",\"summary\":"
              "\"2 × 2 matrices, 1 "
              "generator\",\"fields\":{\"center\":[[-1,0],[0,-2]],\"generators\":[[[0.1,0],[0,0.1]]"
              "]}},\"B\":[[1],[0]],\"c\":[0,0],\"type\":\"constant\"}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "LinParamSys(A=Zonotope.matrix(center=[[-1.0, 0.0], [0.0, -2.0]], generators=[[[0.1, "
              "0.0], [0.0, 0.1]]]), B=[[1.0], [0.0]], c=[0.0, 0.0])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "LinParamSys sys(Zonotope::matrix(Tensor({{-1.0, 0.0}, {0.0, "
                                   "-2.0}}), Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {1, 2, 2})), "
                                   "Tensor({{1.0}, {0.0}}), Tensor({0.0, 0.0}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(test::raises([&] { (void)print(S, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        LinParamSys sys(Zonotope::matrix(Tensor({{-1.0, 0.0}, {0.0, -2.0}}),
                                         Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {1, 2, 2})),
                        Tensor({{1.0}, {0.0}}), Tensor({0.0, 0.0}));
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

/// A system of varying parameters has no code (C++ names the type as an enum).
void varying(const std::string &b) {
    const LinParamSys sys(Zonotope::matrix(Tensor({{-1.0}}), Tensor::from_data({0.1}, {1, 1, 1})),
                          std::nullopt, std::nullopt, ParamType::varying);
    check(display(sys.record(), kPlain).find("type  varying") != std::string::npos,
          b + ": the type");
    check(test::raises([&] { (void)print(sys, Format::python); }, Error::not_supported),
          b + ": no code");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        varying(b);
    });
    return test::finish("lin param sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
