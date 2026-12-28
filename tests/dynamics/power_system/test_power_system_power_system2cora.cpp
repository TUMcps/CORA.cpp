// test_power_system_power_system2cora - power_system2cora of a four-bus grid
//
// The equations at random points of random grids (fixed seed) equal those computed with complex
// phasors; they equal those of CORA's converter at a point (run in
// MATLAB R2024b on the same Y, loads and parameters), also with a short circuit; grids that do not
// fit are refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: converter/powerSystem2cora/powerSystem2cora.m
// PROPERTY: converter/powerSystem2cora/powerSystem2cora.m
// CORA: converter/powerSystem2cora/private/priv_reorderBuses.m
// PROPERTY: converter/powerSystem2cora/private/priv_reorderBuses.m
// CORA: converter/powerSystem2cora/private/priv_symPowerVariables.m
// PROPERTY: converter/powerSystem2cora/private/priv_symPowerVariables.m
// CORA: converter/powerSystem2cora/private/priv_generateConstraintEquations.m
// PROPERTY: converter/powerSystem2cora/private/priv_generateConstraintEquations.m
// CORA: converter/powerSystem2cora/private/priv_generateDynamicEquations.m
// PROPERTY: converter/powerSystem2cora/private/priv_generateDynamicEquations.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/power_system/power_system.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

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
    const auto folder = std::filesystem::temp_directory_path() / "cora_test_power_system2cora";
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

/// The point of the comparison with CORA.
struct Point {
    Tensor x = vec({0.1, 0.2, 377.1, 376.8, 0.7, 0.9});
    Tensor y = vec({1.1, 1.05, 1.01, 0.98, 0.05, -0.1, -0.02});
    Tensor u = vec({0.7, 0.8, 0.01, -0.02, 0.03, 0.04});
};


// The properties ----------------------------------------------------------------------------------

/// The values of the system are those of CORA's converter.
void values_are_coras() {
    PowerSystemCase grid = load_power_system_case(aux_file("cora_grid4.m", aux_case(aux_plain())));
    const NonlinDASys sys = power_system2cora(grid);
    check(sys.dim() == 6 && sys.input_dim() == 6 && sys.constraint_dim() == 7, "the sizes");
    const Point p;
    const std::vector<double> f = {0.108881569224877, -0.191118430775134,   5.35402400827706,
                                   4.32185134232051,  -0.00577634665124549, -0.0898608523420528};
    const std::vector<double> g = {-0.306307802459409, 0.728715892337594,   -0.212310556796743,
                                   0.687010126245268,  -0.0348514670093349, 0.384082464914394,
                                   -0.455461267680144};
    check(close(sys.dynamics(p.x, p.y, p.u), f, 1e-9), "the dynamics of CORA");
    check(close(sys.constraints(p.x, p.y, p.u), g, 1e-9), "the constraints of CORA");
    // a fault at bus 2: its voltage is y(1), CORA's y(0), so the two agree where they are equal
    grid.fault = {1};
    const NonlinDASys faulted = power_system2cora(grid);
    Point q;
    q.y = vec({1.1, 1.1, 1.01, 0.98, 0.05, -0.1, -0.02});
    const std::vector<double> ff = {0.108881569224877, -0.191118430775134,   5.35402400827706,
                                    42.7717505783155,  -0.00577634665124549, -0.0898608523420528};
    const std::vector<double> gf = {-1.02644023677907, 1.71908990314154,  -0.286805128876904,
                                    0.687010126245268, 0.925739635545824, 0.0919342855077889,
                                    -0.455461267680144};
    check(close(faulted.dynamics(q.x, q.y, q.u), ff, 1e-9), "the dynamics with a fault");
    check(close(faulted.constraints(q.x, q.y, q.u), gf, 1e-9), "the constraints with a fault");
}

/// At random points of random grids, the balances and the swing equations equal those computed
/// with complex phasors.
void equations_at_random_points() {
    Rng rng(4);
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<Branch> branches = aux_plain();
        for (Branch &b : branches) {
            const std::vector<double> r = rng.uniform(2, 0.01, 0.3);
            b.r = r[0];
            b.x = r[1];
        }
        const PowerSystemCase grid =
            load_power_system_case(aux_file("cora_grid_random.m", aux_case(branches)));
        const std::vector<double> x = rng.uniform(6, 0.5, 1.5), y = rng.uniform(7, -0.3, 0.3),
                                  u = rng.uniform(6, -0.5, 0.5);
        // the phasors of the internal sources and the buses; y = (E, E, V, V, three phases)
        const std::vector<double> E = {1 + y[0], 1 + y[1]},
                                  V = {grid.VM[0], grid.VM[1], 1 + y[2], 1 + y[3]},
                                  th = {0.0, y[4], y[5], y[6]};
        std::vector<double> yy = y;
        yy[0] = E[0];
        yy[1] = E[1];
        yy[2] = V[2];
        yy[3] = V[3];
        std::vector<std::complex<double>> S(4), v;
        for (size_t k = 0; k < 4; ++k) {
            v.push_back(std::polar(V[k], th[k]));
        }
        std::vector<double> f(6), g;
        for (size_t k = 0; k < 4; ++k) {
            std::complex<double> current = 0.0;
            for (size_t n = 0; n < 4; ++n) {
                current +=
                    std::complex<double>(grid.G.data()[4 * k + n], grid.B.data()[4 * k + n]) * v[n];
            }
            S[k] = v[k] * std::conj(current) - std::complex<double>(u[2 + k], 0.0) +
                   std::complex<double>(grid.Pd[k], grid.Qd[k]);
        }
        // the generators: the current of the source behind its reactance
        const GeneratorParameters &p = grid.parameters;
        for (size_t i = 0; i < 2; ++i) {
            const std::complex<double> source = std::polar(E[i], x[i]),
                                       out = v[i] * std::conj((source - v[i]) *
                                                              std::complex<double>(0, -p.Y_m[i]));
            S[i] -= out;
            const double speed = x[2 + i] - p.omega_s;
            f[i] = speed;
            f[2 + i] = (x[4 + i] - p.D[i] * speed - out.real()) / p.M[i];
            f[4 + i] = (u[i] - x[4 + i] - speed / p.R_d[i]) / p.T_sv[i];
        }
        g = {S[0].real() + S[0].imag(),
             S[1].real(),
             S[2].real(),
             S[3].real(),
             S[1].imag(),
             S[2].imag(),
             S[3].imag()};
        const NonlinDASys sys = power_system2cora(grid);
        check(close(sys.dynamics(vec(x), vec(yy), vec(u)), f, 1e-9), "random dynamics");
        check(close(sys.constraints(vec(x), vec(yy), vec(u)), g, 1e-9), "random constraints");
    }
}

/// Grids that do not fit are refused.
void refusals() {
    PowerSystemCase grid = load_power_system_case(aux_file("cora_grid4.m", aux_case(aux_plain())));
    PowerSystemCase bad = grid;
    bad.load = {2};
    check(test::raises([&] { (void)power_system2cora(bad); }, Error::wrong_value),
          "a bus without a role");
    bad = grid;
    bad.fault = {2};
    check(test::raises([&] { (void)power_system2cora(bad); }, Error::not_supported),
          "a fault at a load bus");
    bad = grid;
    bad.slack = {1};
    check(test::raises([&] { (void)power_system2cora(bad); }, Error::wrong_value),
          "a slack bus that is not the first generator");
    // with the checks off a valid grid still gives its system
    ChecksScope off(false);
    check(power_system2cora(grid).dim() == 6, "the checks off");
}

/// A grid with an input bus: its voltage and phase are inputs.
void input_buses() {
    PowerSystemCase grid = load_power_system_case(aux_file("cora_grid4.m", aux_case(aux_plain())));
    grid.load = {2};
    grid.input = {3};
    const NonlinDASys sys = power_system2cora(grid);
    check(sys.input_dim() == 2 + 2 + 3 && sys.constraint_dim() == 5, "the sizes with an input bus");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    values_are_coras();
    equations_at_random_points();
    input_buses();
    refusals();
    return test::finish("powerSystem2cora");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
