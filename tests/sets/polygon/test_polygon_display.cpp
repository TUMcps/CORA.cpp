// test_polygon_display - the block, the JSON and the code of a polygon

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/display.m
// CORA: contSet/@polygon/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/polygon/polygon.h"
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
    const Polygon S(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    check(display(S.record(), kPlain) == "Polygon (4 vertices, 1 piece):\n"
                                         "│ V  [ 0.0   0.0 ]\n"
                                         "│    [ 1.0   0.0 ]\n"
                                         "│    [ 1.0   1.0 ]\n"
                                         "╰    [ 0.0   1.0 ]\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Polygon\",\"summary\":\"4 vertices, 1 "
                        "piece\",\"fields\":{\"V\":[[0,0],[1,0],[1,1],[0,1]]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "Polygon(V=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) ==
              "Polygon pgon(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "pgon = polygon([0 1 1 0; 0 0 1 1]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Polygon pgon(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
        check(to_json(pgon) == to_json(S), b + ": the C++ code builds it again");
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
    return test::finish("polygon display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
