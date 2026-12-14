// test_con_poly_zono_display - block, JSON and code of a constrained polynomial zonotope

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@conPolyZono/display.m
// CORA: contSet/@conPolyZono/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const ConPolyZono S(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{1, 0}, {0, 1}},
                        Tensor({{1.0, -1.0}}), Tensor({0.5}), {{1, 0}, {0, 2}},
                        Tensor({{0.1, 0.1}}), {1, 2});
    check(display(S.record(), kPlain) ==
              "ConPolyZono (dimension 2, 2 dependent generators, 1 constraint, 2 factors):\n"
              "│ c   [  0.0    0.0 ]\n"
              "│ G   identity  (2 × 2)\n"
              "│ E   identity  (2 × 2)\n"
              "│ A   [  1.0   -1.0 ]\n"
              "│ b   [ 0.5 ]\n"
              "│ EC  [ 1   0 ]\n"
              "│     [ 0   2 ]\n"
              "│ GI  [  0.1    0.1 ]\n"
              "╰ id  [ 1   2 ]",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"ConPolyZono\",\"summary\":\"dimension 2, 2 "
              "dependent generators, 1 constraint, 2 "
              "factors\",\"fields\":{\"c\":[0,0],\"G\":[[1,0],[0,1]],\"E\":[[1,0],[0,1]],\"A\":[[1,"
              "-1]],\"b\":[0.5],\"EC\":[[1,0],[0,2]],\"GI\":[[0.1,0.1]],\"id\":[1,2]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "ConPolyZono(c=[0.0, 0.0], G=[[1.0, 0.0], [0.0, 1.0]], E=[[1, 0], [0, 1]], A=[[1.0, "
              "-1.0]], b=[0.5], EC=[[1, 0], [0, 2]], GI=[[0.1, 0.1]], id=[1, 2])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) ==
              "ConPolyZono cpz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{1, 0}, {0, "
              "1}}, Tensor({{1.0, -1.0}}), Tensor({0.5}), {{1, 0}, {0, 2}}, Tensor({{0.1, 0.1}}), "
              "{1, 2});",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "cpz = conPolyZono([0; 0], [1 0; 0 1], [1 0; 0 1], [1 -1], "
                                      "0.5, [1 0; 0 2], [0.1; 0.1], [1; 2]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        ConPolyZono cpz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{1, 0}, {0, 1}},
                        Tensor({{1.0, -1.0}}), Tensor({0.5}), {{1, 0}, {0, 2}},
                        Tensor({{0.1, 0.1}}), {1, 2});
        check(to_json(cpz) == to_json(S), b + ": the C++ code builds it again");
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
    return test::finish("con poly zono display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
