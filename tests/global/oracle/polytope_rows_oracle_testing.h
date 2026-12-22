// polytope_rows_oracle_testing - the rows of CORA.cpp and of the oracle's polytope.compactRows
//
// Shared by test_lean_polytope_compact_rows and test_lean_polytope_normalize_rows: the request,
// the bitwise comparison of the rows and the seeded polytopes with their special rows.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace test::rows {

using cora::Json;
using cora::sets::HostH;
using cora::sets::Row;
using cora::sets::Rows;
namespace oracle = test::oracle;

/// The rows for the wire.
Json aux_rows(const Rows &A) {
    Json out = Json::array();
    for (const Row &a : A) {
        out.push(cora::lean::wire_scalars(a));
    }
    return out;
}

/// The rows of the reply.
Rows aux_read_rows(const Json &j) {
    Rows out;
    for (std::size_t i = 0; i < j.size(); ++i) {
        out.push_back(cora::lean::read_scalars(j[i]));
    }
    return out;
}

/// The bits of two rows agree, a zero up to its sign.
bool aux_same(const Rows &a, const Rows &b) {
    bool same = a.size() == b.size();
    for (std::size_t i = 0; same && i < a.size(); ++i) {
        same = a[i].size() == b[i].size();
        for (std::size_t k = 0; same && k < a[i].size(); ++k) {
            // the wire carries no sign of a zero
            same = (a[i][k] == 0 && b[i][k] == 0) || oracle::agree_value(a[i][k], b[i][k]);
            if (!same) {
                std::cerr << "  row " << i << " entry " << k << ": " << a[i][k] << " vs " << b[i][k]
                          << "\n";
            }
        }
    }
    return same;
}

/// The oracle's answer of `f` on H.
Json aux_call(const HostH &H, const std::string &f, double tol) {
    Json P = Json::object()
                 .set("n", H.n)
                 .set("A", aux_rows(H.A))
                 .set("b", cora::lean::wire_scalars(H.b))
                 .set("Ae", aux_rows(H.Ae))
                 .set("be", cora::lean::wire_scalars(H.be));
    Json request = Json::object();
    request.set("op", "polytope.compactRows")
        .set("dtype", cora::lean::dtype())
        .set("P", P)
        .set("f", f)
        .set("tol", cora::lean::wire_scalar(tol));
    return cora::lean::call(request);
}

/// The rows of CORA.cpp and of the oracle agree, the equalities too unless `ineq_only`.
void aux_check(const std::string &what, const HostH &mine, const Json &theirs,
               bool ineq_only = false) {
    bool same = aux_same(mine.A, aux_read_rows(theirs.at("A"))) &&
                aux_same({mine.b}, {cora::lean::read_scalars(theirs.at("b"))});
    if (!ineq_only) {
        same = same && aux_same(mine.Ae, aux_read_rows(theirs.at("Ae"))) &&
               aux_same({mine.be}, {cora::lean::read_scalars(theirs.at("be"))});
    }
    test::check(same, what + ": exactly the oracle's rows");
}

/// A random polytope of n coordinates with the special rows of the header.
HostH aux_polytope(oracle::Random &rnd, int64_t n, int variant) {
    HostH H;
    H.n = n;
    const auto row = [&] {
        Row a(static_cast<std::size_t>(n));
        for (double &x : a) {
            x = rnd.uniform(-2.0, 2.0);
        }
        return a;
    };
    // 1. general rows, with offsets of both signs and zero
    for (int i = 0; i < 4; ++i) {
        H.A.push_back(row());
        H.b.push_back(i == 2 ? 0.0 : (i == 3 ? -0.0 : rnd.uniform(-3.0, 3.0)));
    }
    // 2. a zero row, a row zero up to eps, and (in variant 1) an infeasible zero row
    H.A.emplace_back(std::size_t(n), 0.0);
    H.b.push_back(1.0);
    H.A.emplace_back(std::size_t(n), 1e-17);
    H.b.push_back(0.5);
    if (variant == 1) {
        H.A.emplace_back(std::size_t(n), 0.0);
        H.b.push_back(-0.25);
    }
    // 3. the opposite of row 0 exactly, and of row 1 up to 1e-12
    Row neg0 = H.A[0], neg1 = H.A[1];
    for (std::size_t k = 0; k < neg0.size(); ++k) {
        neg0[k] = -neg0[k];
        neg1[k] = -neg1[k] + 1e-13;
    }
    H.A.push_back(neg0);
    H.b.push_back(-H.b[0]);
    H.A.push_back(neg1);
    H.b.push_back(-H.b[1] - 1e-13);
    // 4. equalities: one with an offset, one without, and (in variant 2) a zero one
    H.Ae.push_back(row());
    H.be.push_back(rnd.uniform(-1.0, 1.0));
    H.Ae.push_back(row());
    H.be.push_back(0.0);
    // variant 3: offsets within 1e-12 of 0, not 1e-14, and a row zero up to eps with b < 0
    if (variant == 3) {
        H.A.emplace_back(std::size_t(n), 1e-17);
        H.b.push_back(-1.0);
        H.A.emplace_back(std::size_t(n), 0.0);
        H.b.push_back(-1e-13);
        H.Ae.emplace_back(std::size_t(n), 0.0);
        H.be.push_back(1e-13);
    }
    if (variant == 2) {
        H.Ae.emplace_back(std::size_t(n), 0.0);
        H.be.push_back(0.5);
    }
    return H;
}

} // namespace test::rows

// ---------------------------------------  END OF CODE  ---------------------------------------- //
