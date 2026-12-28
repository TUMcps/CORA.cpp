// load_power_system_case - a MATPOWER case file as a PowerSystemCase
//
// Reads the assignments mpc.baseMVA, mpc.bus and mpc.branch of the case file (numbers only) and
// builds the admittance matrix as MATPOWER's makeYbus does: the series admittance of every branch
// in service, its charging susceptance, tap ratio and phase shift, and the shunts of the buses. The
// generator buses are the reference bus (type 3), then the PV buses (type 2); the load buses the PQ
// buses (type 1). The generator parameters are fixed: D = 0.04, M = 1 / (15 pi), R_d = 6 pi, T_sv =
// 1, Y_m = 5, Psi_g = -pi / 2, omega_s = 120 pi. Raises Error::file_not_found for a missing file,
// Error::not_supported for a PSS/E file and for a case that changes mpc by code after the matrices,
// Error::wrong_value for a case that cannot be read.
//
// Syntax:
//           PowerSystemCase grid = load_power_system_case(file);
//           PowerSystemCase grid = load_power_system_case(file, name);
//
// Inputs:
//           file - any string: the path of a MATPOWER case file (.m), format version 2
//           name - any string: the name of the grid; optional, default: the name of the file
//
// Outputs:
//           grid - the buses, the admittances, the loads and the generator parameters
//
// See also: power_system2cora
//
// References:
//    [1] R. Zimmerman et al. "MATPOWER: Steady-state operations, planning, and analysis tools for
//        power systems research and education", IEEE Transactions on Power Systems 26(1), 2011.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: converter/powerSystem2cora/loadPowerSystemCase.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/power_system/power_system.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Reading -----------------------------------------------------------------------------------------

/// The text of the file without the comments (% to the end of the line).
std::string aux_text(const std::string &file) {
    std::ifstream in(file);
    if (!in) {
        CORA_FAIL(Error::file_not_found, "there is no case file " + file);
    }
    std::string line, text;
    while (std::getline(in, line)) {
        text += line.substr(0, line.find('%')) + "\n";
    }
    return text;
}

/// The number that is the whole of the token.
double aux_number(const std::string &token, const std::string &where) {
    char *end = nullptr;
    const double v = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0') {
        CORA_FAIL(Error::wrong_value, "'" + token + "' in " + where + " is not a number");
    }
    return v;
}

/// The rows of the matrix mpc.<field> = [ ... ]; rows end at ; or a line break.
std::vector<std::vector<double>> aux_matrix(const std::string &text, const std::string &field,
                                            std::size_t columns) {
    const std::regex start("mpc\\." + field + "\\s*=\\s*\\[");
    std::smatch m;
    if (!std::regex_search(text, m, start)) {
        CORA_FAIL(Error::wrong_value, "the case file has no matrix mpc." + field);
    }
    const auto from = std::size_t(m.position(0) + m.length(0));
    const std::size_t to = text.find(']', from);
    if (to == std::string::npos) {
        CORA_FAIL(Error::wrong_value, "the matrix mpc." + field + " is not closed");
    }
    std::string body = text.substr(from, to - from);
    for (char &c : body) {
        c = c == ';' ? '\n' : (c == ',' ? ' ' : c);
    }
    // one row of numbers per line
    std::istringstream lines(body);
    std::vector<std::vector<double>> rows;
    for (std::string line; std::getline(lines, line);) {
        std::istringstream words(line);
        std::vector<double> row;
        for (std::string w; words >> w;) {
            row.push_back(aux_number(w, "mpc." + field));
        }
        if (row.empty()) {
            continue;
        }
        if (row.size() < columns) {
            CORA_FAIL(Error::wrong_value, "a row of mpc." + field + " has " +
                                              std::to_string(row.size()) + " columns, at least " +
                                              std::to_string(columns) + " are needed");
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

/// Raises for the files that this reader does not take.
void aux_check_inputs(const std::string &file) {
    if (std::filesystem::path(file).extension() == ".raw") {
        CORA_FAIL(Error::not_supported,
                  std::string("PSS/E files are not read, only MATPOWER case files"));
    }
}

/// Raises for a case that changes mpc by code.
void aux_check_content(const std::string &text) {
    if (std::regex_search(text, std::regex("mpc\\.(bus|branch|baseMVA)\\s*\\("))) {
        CORA_FAIL(Error::not_supported,
                  std::string("the case file changes mpc by code, which is not run; save the "
                              "converted case (savecase) and read that"));
    }
}


// The grid ----------------------------------------------------------------------------------------

/// The buses of the file: their positions by number, and the grid's lists, loads and shunts.
std::map<int64_t, int64_t> aux_buses(const std::vector<std::vector<double>> &bus, double base,
                                     PowerSystemCase &grid) {
    std::map<int64_t, int64_t> position;
    // the bus types give the roles; the reference bus leads the generators
    std::vector<int64_t> pv;
    for (std::size_t i = 0; i < bus.size(); ++i) {
        // columns: number, type, Pd, Qd, Gs, Bs, area, Vm
        const auto &row = bus[i];
        const auto type = int64_t(row[1]);
        if (!position.emplace(int64_t(row[0]), int64_t(i)).second) {
            CORA_FAIL(Error::wrong_value, std::string("two buses have the same number"));
        }
        grid.Pd.push_back(row[2] / base);
        grid.Qd.push_back(row[3] / base);
        grid.VM.push_back(row[7]);
        if (type == 1) {
            grid.load.push_back(int64_t(i));
        } else if (type == 2) {
            pv.push_back(int64_t(i));
        } else if (type == 3) {
            grid.slack.push_back(int64_t(i));
        } else {
            CORA_FAIL(Error::not_supported, std::string("isolated buses (type 4) are not read"));
        }
    }
    if (grid.slack.size() != 1) {
        CORA_FAIL(Error::wrong_value, std::string("the case needs one reference bus (type 3)"));
    }
    grid.generator = grid.slack;
    grid.generator.insert(grid.generator.end(), pv.begin(), pv.end());
    return position;
}

/// The admittance matrix of the branches and shunts, as MATPOWER's makeYbus.
CORA_FROM_NUMBERS void aux_admittance(const std::vector<std::vector<double>> &bus,
                                      const std::vector<std::vector<double>> &branch, double base,
                                      const std::map<int64_t, int64_t> &position,
                                      PowerSystemCase &grid) {
    const std::size_t n = bus.size();
    // the shunts on the diagonal, then the branches
    std::vector<double> G(n * n, 0.0), B(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        G[i * n + i] = bus[i][4] / base;
        B[i * n + i] = bus[i][5] / base;
    }
    // every branch in service adds its two-port admittances
    for (const auto &row : branch) {
        if (row[10] == 0.0) {
            continue; // out of service
        }
        const auto from = position.find(int64_t(row[0])), to = position.find(int64_t(row[1]));
        if (from == position.end() || to == position.end()) {
            CORA_FAIL(Error::wrong_value, std::string("a branch names a bus that does not exist"));
        }
        const auto f = std::size_t(from->second), t = std::size_t(to->second);
        // the series admittance 1 / (r + j x), the charging b and the tap a e^(j shift)
        const double r = row[2], x = row[3], b = row[4], den = r * r + x * x;
        if (den == 0.0) {
            CORA_FAIL(Error::wrong_value, std::string("a branch has no impedance"));
        }
        const double gs = r / den, bs = -x / den;
        const double a = row[8] == 0.0 ? 1.0 : row[8], shift = row[9] * std::acos(-1.0) / 180.0;
        const double cs = std::cos(shift), sn = std::sin(shift);
        G[t * n + t] += gs;
        B[t * n + t] += bs + b / 2;
        G[f * n + f] += gs / (a * a);
        B[f * n + f] += (bs + b / 2) / (a * a);
        // Yft = -Ys / conj(tap), Ytf = -Ys / tap
        G[f * n + t] -= (gs * cs - bs * sn) / a;
        B[f * n + t] -= (bs * cs + gs * sn) / a;
        G[t * n + f] -= (gs * cs + bs * sn) / a;
        B[t * n + f] -= (bs * cs - gs * sn) / a;
    }
    const auto N = int64_t(n);
    grid.G = Tensor::from_data(G, {N, N});
    grid.B = Tensor::from_data(B, {N, N});
}

/// The parameters, the same for every generator.
GeneratorParameters aux_parameters(std::size_t count) {
    const double pi = std::acos(-1.0);
    const auto all = [count](double v) { return std::vector<double>(count, v); };
    return {120 * pi, all(0.04), all(1 / (15 * pi)), all(6 * pi), all(1.0), all(5.0), all(-pi / 2)};
}

/// The base power and the matrices of the buses and branches of the case file.
struct Matrices {
    double base;
    std::vector<std::vector<double>> bus, branch;
};

Matrices aux_matrices(const std::string &text) {
    std::smatch m;
    if (!std::regex_search(text, m, std::regex("mpc\\.baseMVA\\s*=\\s*([^;\\s]+)"))) {
        CORA_FAIL(Error::wrong_value, std::string("the case file has no mpc.baseMVA"));
    }
    return {aux_number(m[1].str(), "mpc.baseMVA"), aux_matrix(text, "bus", 8),
            aux_matrix(text, "branch", 11)};
}

/// The grid of the matrices.
PowerSystemCase aux_grid(const Matrices &m, const std::string &name) {
    PowerSystemCase grid;
    grid.name = name;
    const std::map<int64_t, int64_t> position = aux_buses(m.bus, m.base, grid);
    aux_admittance(m.bus, m.branch, m.base, position, grid);
    grid.parameters = aux_parameters(grid.generator.size());
    return grid;
}

} // namespace


// ===========================================  MAIN  =========================================== //

PowerSystemCase load_power_system_case(const std::string &file, const std::string &name) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(file);
    }
    // 1. the text of the case file, which no code may change
    const std::string text = aux_text(file);
    aux_check_content(text);
    // 2. the matrices of the file, then the grid they describe
    return aux_grid(aux_matrices(text),
                    name.empty() ? std::filesystem::path(file).stem().string() : name);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
