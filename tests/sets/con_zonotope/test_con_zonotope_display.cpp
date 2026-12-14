// test_con_zonotope_display - the block, the JSON and the code of a constrained zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@conZonotope/display.m
// CORA: contSet/@conZonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const ConZonotope S(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                        Tensor({{1.0, 1.0, 1.0}}), Tensor({1.0}));
    check(display(S.record(), kPlain) == "ConZonotope (dimension 2, 3 generators, 1 constraint):\n"
                                         "│ c  [ 0.0   0.0 ]\n"
                                         "│ G  [ 1.0   0.0 ]\n"
                                         "│    [ 0.0   1.0 ]\n"
                                         "│    [ 1.0   1.0 ]\n"
                                         "│ A  [ 1.0   1.0   1.0 ]\n"
                                         "╰ b  [ 1.0 ]\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"ConZonotope\",\"summary\":\"dimension 2, "
                        "3 generators, 1 "
                        "constraint\",\"fields\":{\"c\":[0,0],\"G\":[[1,0],[0,1],[1,1]],\"A\":[[1,"
                        "1,1]],\"b\":[1]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "ConZonotope(c=[0.0, 0.0], G=[[1.0, 0.0], [0.0, 1.0], [1.0, "
                                      "1.0]], A=[[1.0, 1.0, 1.0]], b=[1.0])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, "
                                   "1.0}, {1.0, 1.0}}), Tensor({{1.0, 1.0, 1.0}}), Tensor({1.0}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "cz = conZonotope([0; 0], [1 0 1; 0 1 1], [1 1 1], 1);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                       Tensor({{1.0, 1.0, 1.0}}), Tensor({1.0}));
        check(to_json(cz) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// Without constraints, A and b are left out.
void no_constraints(const std::string &b) {
    const ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}}));
    check(print(cz, Format::cpp) == "ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}}));",
          b + ": C++: " + print(cz, Format::cpp));
    check(display(cz.record(), kPlain).find("A ") == std::string::npos, b + ": no A shown");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        no_constraints(b);
    });
    return test::finish("con zonotope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
