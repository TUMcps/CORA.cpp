// test_lean_linear_sys_init_reach_post - init_reach and the steps of post against CORALean
//
// The op linearSys.initReachPost (LinearSys.reachRunInput, an enclosure of every trajectory by
// LinearSys.IsCanonicalTrajectory.reachRunInput_outer) takes CORA.cpp's steps in its order and
// CORA.cpp's e^{A dt}. Every set of every step and the state that post hands on are compared bit
// for bit, for alg::Standard and alg::WrappingFree: with and without an input set, one off the
// origin, a constant input and an offset c, in the dimensions 1 to 3. Generators of zeros are left
// out on both sides.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/initReach.m
// ORACLE: contDynamics/@linearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSteps = 4;
constexpr int kTerms = 4;

/// The center and the generators of a zonotope, generator by generator, those of zeros left out.
std::vector<double> aux_nonzero(const Zonotope &Z) {
    std::vector<double> out = Z.center().data();
    const Tensor &G = Z.generators();
    const std::vector<double> data = G.data();
    const std::size_t n = out.size();
    for (std::size_t j = 0; n > 0 && j + n <= data.size(); j += n) {
        bool zero = true;
        for (std::size_t i = 0; i < n; ++i) {
            zero = zero && data[j + i] == 0.0;
        }
        if (!zero) {
            out.insert(out.end(), data.begin() + std::ptrdiff_t(j),
                       data.begin() + std::ptrdiff_t(j + n));
        }
    }
    return out;
}

/// CORA.cpp's set against the oracle's.
void aux_check(const std::string &what, const Zonotope &mine, const lean::Zonotope &theirs) {
    const std::vector<double> a = aux_nonzero(mine), b = aux_nonzero(theirs.gather().first);
    test::check(a.size() == b.size(), what + ": as many generators that are not zero");
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        oracle::check(what + " entry " + std::to_string(i), a[i], b[i]);
    }
}

/// The inputs of a run, any of them left out.
struct Input {
    std::optional<Zonotope> U;
    std::optional<Tensor> u, c;
};

/// The input of the run as the oracle reads it: it has no offset, so c enters as further inputs
/// before the others, whose columns of B are the identity and which U leaves at 0.
std::vector<lean::Operand> aux_input(const Tensor &B, const Input &in) {
    const int64_t n = B.shape()[0], m = B.shape()[1];
    if (!in.U && !in.u && !in.c) {
        return {};
    }
    const Tensor zero_n = B.zeros_like({n}), zero_m = B.zeros_like({m});
    const Tensor eye = B.matmul(B.matrix_transpose()).eye_like();
    std::vector<lean::Operand> fields{{"B", lean::Tensor(Tensor::concat({eye, B}, -1))}};
    if (in.U) {
        const Tensor &G = in.U->generators();
        const Zonotope U(Tensor::concat({zero_n, in.U->center()}, 0),
                         Tensor::concat({G.zeros_like({G.shape()[0], n}), G}, -1));
        fields.push_back({"U", lean::Zonotope(U)});
    }
    if (in.u || in.c) {
        const Tensor u = Tensor::concat({in.c.value_or(zero_n), in.u.value_or(zero_m)}, 0);
        fields.push_back({"u", lean::Tensor(u.expand_dims(-1))});
    }
    return fields;
}

/// The sets of the step k and its state against those of the reply.
void aux_check_step(const std::string &at, const ReachStep &mine, const lean::Reply &r) {
    const auto agree = [&](const char *name, const Zonotope &Z) {
        aux_check(at + " " + name, Z, r.get<lean::Zonotope>(name));
    };
    agree("timeInterval", mine.time_interval);
    agree("timePoint", mine.time_point);
    // the state
    agree("hom", mine.state.homogeneous);
    agree("homTp", mine.state.homogeneous_time_point);
    agree("aux", mine.state.aux);
    agree("par", mine.state.par);
    agree("trans", mine.state.trans);
}

/// The first step and the later ones of an algorithm.
void aux_compare(const LinearSys &sys, const Tensor &B, const Zonotope &X, const Input &in,
                 double dt, int order, bool wrapping_free, const std::string &at) {
    TaylorLinSys taylor(sys.A());
    std::vector<lean::Operand> fields = aux_input(B, in);
    fields.insert(fields.end(), {{"A", lean::Tensor(sys.A())},
                                 {"X", lean::Zonotope(X)},
                                 {"eAdt", lean::Tensor(taylor.e_adt(dt))},
                                 {"timeStep", dt},
                                 {"taylorTerms", kTerms},
                                 {"zonotopeOrder", wrapping_free ? 50 : order},
                                 {"wrappingFree", wrapping_free},
                                 {"steps", kSteps}});
    const std::vector<lean::Reply> theirs =
        lean::ask("linearSys.initReachPost", fields).list("steps");
    // the algorithm with the same options
    const alg::LinearReach alg = wrapping_free ? alg::LinearReach(alg::WrappingFree{dt, kTerms})
                                               : alg::LinearReach(alg::Standard{dt, kTerms, order});
    ReachStep mine = sys.init_reach(X, in.U, in.u, alg);
    for (int k = 0; k < kSteps; ++k) {
        if (k > 0) {
            mine = sys.post(mine.state, alg);
        }
        aux_check_step(at + ", step " + std::to_string(k), mine, theirs[std::size_t(k)]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSys.initReachPost", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            const int64_t m = n == 3 ? 1 : 2;
            const Tensor A = rnd.matrix(n, n), B = rnd.matrix(n, m), u = rnd.point(m);
            const Zonotope X = rnd.zonotope(n, 3), U = rnd.zonotope(m, 2);
            const Zonotope centered(U.center().zeros_like(), U.generators());
            const Tensor c = rnd.point(n);
            // an input set around 0 and off it, with and without the constant input and the offset
            const std::vector<Input> inputs{{},
                                            {centered, std::nullopt, std::nullopt},
                                            {U, std::nullopt, std::nullopt},
                                            {U, u, std::nullopt},
                                            {std::nullopt, u, std::nullopt},
                                            {std::nullopt, std::nullopt, c},
                                            {U, u, c}};
            for (std::size_t k = 0; k < inputs.size(); ++k) {
                const Input &in = inputs[k];
                const LinearSys sys = in.c ? LinearSys(A, B, in.c, std::nullopt) : LinearSys(A, B);
                // an order that reduces and one that does not
                for (const int order : {3, 100}) {
                    aux_compare(sys, B, X, in, rnd.uniform(0.01, 0.2), order, false,
                                "standard, input " + std::to_string(k));
                }
                aux_compare(sys, B, X, in, rnd.uniform(0.01, 0.2), 50, true,
                            "wrapping_free, input " + std::to_string(k));
            }
        }
    });
    return test::finish("lean linear sys init reach and post");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
