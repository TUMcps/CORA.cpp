// test_linear_arx_display - the block, the JSON and the code of a linear ARX model

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Tobias Ladner
// CORA: contDynamics/@linearARX/display.m
// CORA: contDynamics/@linearARX/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const LinearARX S(Tensor::stack({Tensor({{0.5}})}, 0),
                      Tensor::stack({Tensor({{1.0}}), Tensor({{0.25}})}, 0), 0.5);
    check(display(S.record(), kPlain) == "LinearARX (1 state, 1 input, 1 output, order 1):\n"
                                         "│ A_bar      [ 0.5 ]  (1 × 1 × 1)\n"
                                         "│ B_bar      […]  (2 × 1 × 1)\n"
                                         "╰ time_step  0.5\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"LinearARX\",\"summary\":\"1 state, 1 input, 1 "
              "output, order "
              "1\",\"fields\":{\"A_bar\":[[[0.5]]],\"B_bar\":[[[1]],[[0.25]]],\"time_step\":0.5}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "LinearARX(A_bar=[[[0.5]]], B_bar=[[[1.0]], [[0.25]]], time_step=0.5)",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "LinearARX sys(Tensor::from_data({0.5}, {1, 1, 1}), "
                                   "Tensor::from_data({1.0, 0.25}, {2, 1, 1}), 0.5);",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(test::raises([&] { (void)print(S, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        LinearARX sys(Tensor::from_data({0.5}, {1, 1, 1}),
                      Tensor::from_data({1.0, 0.25}, {2, 1, 1}), 0.5);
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
    return test::finish("linear arx display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
