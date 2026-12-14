// test_capsule_display - the block, the JSON and the code of a capsule

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@capsule/display.m
// CORA: contSet/@capsule/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/capsule/capsule.h"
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
    const Capsule S(Tensor({1.0, 2.0}), Tensor({3.0, 4.0}), 0.5);
    check(display(S.record(), kPlain) == "Capsule (dimension 2):\n"
                                         "│ c  [ 1.0   2.0 ]\n"
                                         "│ g  [ 3.0   4.0 ]\n"
                                         "╰ r  0.5\n",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Capsule\",\"summary\":\"dimension "
                        "2\",\"fields\":{\"c\":[1,2],\"g\":[3,4],\"r\":0.5}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "Capsule(c=[1.0, 2.0], g=[3.0, 4.0], r=0.5)",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "Capsule C(Tensor({1.0, 2.0}), Tensor({3.0, 4.0}), 0.5);",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "C = capsule([1; 2], [3; 4], 0.5);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Capsule C(Tensor({1.0, 2.0}), Tensor({3.0, 4.0}), 0.5);
        check(to_json(C) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A batch of capsules keeps its radii as a tensor and has no MATLAB form.
void a_batch(const std::string &b) {
    const Capsule batch(Tensor::zeros({2, 2}), Tensor::ones({2, 2}), Tensor({0.5, 0.25}));
    check(header(batch.record()) == "Capsule (dimension 2, batch 2)", b + ": the header");
    check(print(batch, Format::python).ends_with("r=[0.5, 0.25])"), b + ": the radii");
    check(test::raises([&] { (void)print(batch, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        a_batch(b);
    });
    return test::finish("capsule display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
