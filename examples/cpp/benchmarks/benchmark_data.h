// benchmark_data - loads and runs an ARCH-COMP AFF instance from examples/data/benchmarks
//
// The instance files (<instance>.json and <instance>.bin) are written by
// benchmarks/matlab/exportBenchmarkData.m from the original CORA scripts; their format is
// described in benchmarks/README.md. run_instance verifies one instance and prints the line
// 'benchmark,instance,result,time' of the original scripts (details go to stderr).
//
// Syntax:
//           cora::bench::run_instance("ISSF01_ISS01");
//
// See also: contDynamics/linear_sys/linear_sys.h, cora/specification/specification.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_run.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cora::bench {

/// An instance: the system, what verify is given, and what MATLAB CORA returned.
struct Instance {
    std::string benchmark, label;
    dynamics::alg::LinearVerify alg;
    std::unique_ptr<dynamics::LinearSys> sys;
    std::unique_ptr<dynamics::ReachProblem<>> params;
    std::vector<specification::Specification> specs;
    Json expected;
};


// Loading ---------------------------------------------------------------------------------------

inline std::string read_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("benchmark data: cannot read " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

/// The matrix of a "matrices" entry as dense row-major values.
inline std::vector<double> read_matrix(const Json &entry, const std::string &bin) {
    const int64_t rows = entry["shape"][0].integer(), cols = entry["shape"][1].integer();
    const int64_t nnz = entry["nnz"].integer(), offset = entry["offset"].integer();
    std::vector<double> dense(static_cast<std::size_t>(rows * cols), 0.0);
    const char *p = bin.data() + offset;
    if (entry["storage"].text == "dense") {
        std::copy_n(reinterpret_cast<const double *>(p), nnz, dense.begin());
        return dense;
    }
    // coordinates: int32 rows, int32 columns, float64 values (0-based)
    const auto *ri = reinterpret_cast<const int32_t *>(p);
    const auto *ci = ri + nnz;
    const auto *vals = reinterpret_cast<const double *>(p + 8 * nnz);
    for (int64_t k = 0; k < nnz; ++k) {
        dense[ri[k] * cols + ci[k]] = vals[k];
    }
    return dense;
}

/// The matrix of a "coo" entry as a sparse matrix (the large state matrices).
inline SparseMatrix read_sparse(const Json &entry, const std::string &bin) {
    const int64_t nnz = entry["nnz"].integer(), offset = entry["offset"].integer();
    if (entry["storage"].text != "coo") {
        throw std::runtime_error("benchmark data: a sparse matrix must be stored as coo");
    }
    const auto *ri = reinterpret_cast<const int32_t *>(bin.data() + offset);
    const auto *vals = reinterpret_cast<const double *>(bin.data() + offset + 8 * nnz);
    return {entry["shape"][0].integer(), entry["shape"][1].integer(),
            std::vector<int64_t>(ri, ri + nnz), std::vector<int64_t>(ri + nnz, ri + 2 * nnz),
            std::vector<double>(vals, vals + nnz)};
}

/// A zonotope from MATLAB's center (n, 1) and generator columns (n, m), the one place the exported
/// columns become rows (#163); no generators become one zero one.
inline sets::Zonotope read_zonotope(const Json &matrices, const std::string &bin,
                                    const std::string &c, const std::string &G) {
    const int64_t n = matrices[c]["shape"][0].integer(), m = matrices[G]["shape"][1].integer();
    const Tensor center = Tensor::from_data(read_matrix(matrices[c], bin), {n});
    if (m == 0) {
        return sets::Zonotope(center, Tensor::zeros({1, n}));
    }
    return sets::Zonotope(
        center, Tensor::from_data(read_matrix(matrices[G], bin), {n, m}).matrix_transpose());
}

inline Tensor read_tensor(const Json &matrices, const std::string &bin, const std::string &name) {
    const Json &entry = matrices[name];
    return Tensor::from_data(read_matrix(entry, bin),
                             {entry["shape"][0].integer(), entry["shape"][1].integer()});
}


// Specifications --------------------------------------------------------------------------------

/// One specification: a polytope {y | A y <= b} that a safe set holds the reachable sets in, and
/// an unsafe set keeps them out of.
inline specification::Specification read_spec(const Json &spec) {
    std::vector<double> rows;
    const int64_t m = static_cast<int64_t>(spec["A"].items.size());
    int64_t n = 0;
    std::vector<double> offsets;
    for (std::size_t k = 0; k < spec["A"].items.size(); ++k) {
        n = static_cast<int64_t>(spec["A"][k].items.size());
        for (const Json &x : spec["A"][k].items) {
            rows.push_back(x.number());
        }
        offsets.push_back(spec["b"][k].number());
    }
    const sets::Polytope P(Tensor::from_data(rows, {m, n}), Tensor::from_data(offsets, {m}));
    if (spec["type"].text == "safeSet") {
        return specification::Specification::safe_set(P);
    }
    if (spec["type"].text != "unsafeSet") {
        throw std::runtime_error("benchmark data: unknown specification type " + spec["type"].text);
    }
    return specification::Specification::unsafe_set(P);
}

/// The metadata <name>.json and its binary file from examples/data/benchmarks (or
/// $CORACPP_BENCHMARK_DATA).
inline std::pair<Json, std::string> read_instance_files(const std::string &name) {
    const std::string folder = std::getenv("CORACPP_BENCHMARK_DATA")
                                   ? std::getenv("CORACPP_BENCHMARK_DATA")
                                   : CORACPP_BENCHMARK_DATA;
    Json meta = Json::parse(read_file(folder + "/" + name + ".json"));
    std::string bin = read_file(folder + "/" + meta["data"].text);
    return {std::move(meta), std::move(bin)};
}

/// The instance <name> for verify.
inline Instance load_instance(const std::string &name) {
    const auto [meta, bin] = read_instance_files(name);
    const Json &mat = meta["matrices"];

    // the algorithm name is the one of CORA's options.verifyAlg
    Instance inst;
    inst.benchmark = meta["benchmark"].text;
    inst.label = meta["label"].text;
    const std::string verify_alg = meta["verifyAlg"].text;
    if (verify_alg == "reachavoid:supportFunc") {
        inst.alg = dynamics::alg::ReachAvoidSupportFunction{};
    } else if (verify_alg == "reachavoid:zonotope") {
        inst.alg = dynamics::alg::ReachAvoidZonotope{};
    }
    // the Krylov support function algorithm of the scripts of RAND04-06 of the ARCH26 package
    else if (verify_alg == "reachavoid:krylovSuppFunc") {
        inst.alg = dynamics::alg::ReachAvoidKrylov{};
    } else {
        throw std::runtime_error("benchmark data: unknown verifyAlg " + verify_alg);
    }
    inst.sys = std::make_unique<dynamics::LinearSys>(
        read_tensor(mat, bin, "A"), read_tensor(mat, bin, "B"), read_tensor(mat, bin, "C"));
    inst.params = std::make_unique<dynamics::ReachProblem<>>(
        dynamics::ReachProblem<>{read_zonotope(mat, bin, "R0c", "R0G"),
                                 read_zonotope(mat, bin, "Uc", "UG"), meta["tFinal"].number()});
    for (const Json &spec : meta["specs"].items) {
        inst.specs.push_back(read_spec(spec));
    }
    inst.expected = meta["expected"];
    return inst;
}


// Running ---------------------------------------------------------------------------------------

/// Verifies the instance, prints 'benchmark,instance,result,time' and, on stderr, the iterations,
/// steps and step size next to those of MATLAB. The time is computation_time, else the wall clock.
/// Returns whether the verdict is MATLAB's (true without a recorded one).
inline bool run_instance(const std::string &name) {
    const Instance inst = load_instance(name);
    // what will run, before it does
    std::cerr << name << ": " << inst.params->initial_set->dim() << " states, " << inst.specs.size()
              << " specifications, " << dynamics::alg::name_of(inst.alg) << " algorithm, t_final "
              << inst.params->t_final << '\n';
    const auto start = std::chrono::steady_clock::now();
    const dynamics::VerifyResult res = inst.sys->verify(*inst.params, inst.specs, inst.alg);
    const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - start;

    print_line(inst.benchmark, inst.label, res.verified,
               res.computation_time > 0 ? res.computation_time : wall.count());
    std::cerr << "  iterations " << res.iterations << ", nrSteps " << res.num_steps << ", timeStep "
              << res.time_step;
    if (!inst.expected.is_null() && inst.expected.find("nrSteps") != nullptr) {
        std::cerr << "  (MATLAB: iterations " << inst.expected["iterations"].integer()
                  << ", nrSteps " << inst.expected["nrSteps"].integer() << ", timeStep "
                  << inst.expected["timeStep"].number() << ")";
    }
    std::cerr << '\n';
    if (inst.expected.is_null() || inst.expected.find("verified") == nullptr) {
        return true;
    }
    return res.verified == (inst.expected["verified"].number() != 0);
}

} // namespace cora::bench

// ---------------------------------------  END OF CODE  ---------------------------------------- //
