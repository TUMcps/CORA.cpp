// test_power_system_load_power_system_case - load_power_system_case of a four-bus case file
//
// The admittance matrix of random case files (with taps, phase shifts, a shunt and branches out of
// service, fixed seed) equals the one computed here with complex numbers; the buses, loads and
// parameters are read; files that cannot be read are refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: converter/powerSystem2cora/loadPowerSystemCase.m
// PROPERTY: converter/powerSystem2cora/loadPowerSystemCase.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/power_system/power_system.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A branch of a case file: from, to, r, x, b, ratio, shift (degrees), status.
struct Branch {
    int from, to;
    double r, x, b, ratio, shift;
    int status;
};

/// The case file of four buses (one reference, one PV, two PQ) with the branches; a capacitor at
/// bus 3.
std::string aux_case(const std::vector<Branch> &branches) {
    std::ostringstream s;
    s << "function mpc = grid4\n% a four bus grid\nmpc.version = '2';\nmpc.baseMVA = 100;\n"
      << "mpc.bus = [\n"
      << "  1 3 0  0  0 0 1 1.06 0 0 1 1.1 0.9;\n"
      << "  2 2 20 10 0 0 1 1.04 0 0 1 1.1 0.9;  % generator\n"
      << "  3 1 90 30 0 5 1 1 0 0 1 1.1 0.9;\n"
      << "  4 1 60 20 0 0 1 1 0 0 1 1.1 0.9\n];\n"
      << "mpc.branch = [\n";
    for (const Branch &b : branches) {
        s << "  " << b.from << ", " << b.to << ", " << b.r << " " << b.x << " " << b.b << " 0 0 0 "
          << b.ratio << " " << b.shift << " " << b.status << " -360 360;\n";
    }
    s << "];\n";
    return s.str();
}

/// The file of the text in the temporary folder.
std::string aux_file(const std::string &name, const std::string &text) {
    // a folder per test: the tests run at the same time
    const auto folder = std::filesystem::temp_directory_path() / "cora_test_load_power_system_case";
    std::filesystem::create_directories(folder);
    const auto path = folder / name;
    std::ofstream(path) << text;
    return path.string();
}

/// The branches of CORA's comparison, without taps.
std::vector<Branch> aux_plain() {
    return {{1, 2, 0.01, 0.1, 0.02, 0, 0, 1},
            {2, 3, 0.02, 0.2, 0.04, 0, 0, 1},
            {3, 4, 0.03, 0.25, 0, 0, 0, 1},
            {4, 1, 0.01, 0.15, 0.01, 0, 0, 1}};
}

/// The admittances of the branches by complex arithmetic, as the model of a branch states them.
std::vector<std::complex<double>> aux_ybus(const std::vector<Branch> &branches) {
    const std::complex<double> j(0, 1);
    std::vector<std::complex<double>> Y(16, 0.0);
    Y[2 * 4 + 2] += j * 0.05;
    for (const Branch &b : branches) {
        if (b.status == 0) {
            continue;
        }
        const std::size_t f = std::size_t(b.from - 1), t = std::size_t(b.to - 1);
        const std::complex<double> y = 1.0 / (b.r + j * b.x), half = j * b.b / 2.0;
        const std::complex<double> tap =
            (b.ratio == 0 ? 1.0 : b.ratio) * std::exp(j * b.shift * std::acos(-1.0) / 180.0);
        Y[f * 4 + f] += (y + half) / (tap * std::conj(tap));
        Y[t * 4 + t] += y + half;
        Y[f * 4 + t] -= y / std::conj(tap);
        Y[t * 4 + f] -= y / tap;
    }
    return Y;
}

/// The admittance matrix of random branches with taps, shifts and branches out of service.
void admittances_of_random_branches() {
    Rng rng(4);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<Branch> branches = aux_plain();
        const std::vector<double> d = rng.uniform(24, 0.0, 1.0);
        for (std::size_t i = 0; i < 4; ++i) {
            branches[i].r = 0.01 + 0.05 * d[6 * i];
            branches[i].x = 0.1 + 0.2 * d[6 * i + 1];
            branches[i].b = 0.05 * d[6 * i + 2];
            branches[i].ratio = d[6 * i + 3] < 0.5 ? 0 : 0.9 + 0.2 * d[6 * i + 3];
            branches[i].shift = 20 * d[6 * i + 4] - 10;
            branches[i].status = d[6 * i + 5] < 0.2 ? 0 : 1;
        }
        const PowerSystemCase grid =
            load_power_system_case(aux_file("cora_grid4.m", aux_case(branches)), "grid4");
        const auto Y = aux_ybus(branches);
        std::vector<double> G, B;
        for (const auto &y : Y) {
            G.push_back(y.real());
            B.push_back(y.imag());
        }
        // the file holds six digits of the numbers
        check(close(grid.G.reshape(Shape{16}), G, 1e-4) &&
                  close(grid.B.reshape(Shape{16}), B, 1e-4),
              "the admittance matrix");
    }
}

/// The buses, loads and parameters of the file.
void case_is_read() {
    const PowerSystemCase grid =
        load_power_system_case(aux_file("cora_grid4.m", aux_case(aux_plain())));
    check(grid.name == "cora_grid4", "the name is that of the file");
    check(grid.generator == std::vector<int64_t>{0, 1} && grid.load == std::vector<int64_t>{2, 3} &&
              grid.slack == std::vector<int64_t>{0},
          "the buses");
    check(grid.Pd == std::vector<double>{0, 0.2, 0.9, 0.6} && grid.VM[0] == 1.06, "the loads");
    check(grid.parameters.Y_m == std::vector<double>{5, 5}, "the parameters");
}

/// Files that cannot be read are refused; with the checks off a valid file is still read.
void refusals() {
    check(
        test::raises([] { (void)load_power_system_case("no_such_case.m"); }, Error::file_not_found),
        "a missing file");
    check(test::raises([] { (void)load_power_system_case(aux_file("cora_grid.raw", "0, 100\n")); },
                       Error::not_supported),
          "a PSS/E file");
    check(test::raises(
              [] {
                  (void)load_power_system_case(
                      aux_file("cora_code.m", aux_case(aux_plain()) + "mpc.branch(:, 3) = 0;\n"));
              },
              Error::not_supported),
          "a case changed by code");
    check(test::raises([] { (void)load_power_system_case(aux_file("cora_empty.m", "x = 1;\n")); },
                       Error::wrong_value),
          "no matrices");
    ChecksScope off(false);
    check(load_power_system_case(aux_file("cora_grid4.m", aux_case(aux_plain()))).Pd.size() == 4,
          "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    case_is_read();
    admittances_of_random_branches();
    refusals();
    return test::finish("load_power_system_case");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
