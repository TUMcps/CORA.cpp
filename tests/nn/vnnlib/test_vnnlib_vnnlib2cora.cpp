// test_vnnlib_vnnlib2cora - the property of a file
//
//   HAND       a file read as its text
//   ERROR      a missing file

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/vnnlib/vnnlib.h"
#include "testing.h"

#include <filesystem>
#include <fstream>
#include <string>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::close;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::filesystem::path file =
        std::filesystem::temp_directory_path() / "cora_test_vnnlib.vnnlib";
    std::ofstream(file) << "(declare-const X_0 Real)\n(declare-const Y_0 Real)\n"
                           "(assert (>= X_0 -1))\n(assert (<= X_0 2))\n(assert (>= Y_0 3))\n";
    const VnnLibProperty P = vnnlib2cora(file.string());
    check(P.cases.size() == 1 && close(P.cases[0].lo, {-1.0}) && close(P.cases[0].hi, {2.0}) &&
              close(P.cases[0].polytopes.at(0).b, {-3.0}),
          "the property of the file");
    {
        ChecksScope off(false);
        check(vnnlib2cora(file.string()).num_outputs == 1, "valid with checks off");
    }
    std::filesystem::remove(file);
    check(raises([&] { vnnlib2cora(file.string()); }, Error::file_not_found), "no file");
    return test::finish("vnnlib vnnlib2cora");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
