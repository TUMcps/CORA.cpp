// test_lean_polytope_keep_rows - the rows a compaction leaves out against CORALean's keepRows
//
// The oracle's polytope.keepRows (LinProg.keepRowsCertified): the rows that priv_compact_all leaves
// out of random polytopes of two and three dimensions with redundant rows, some of them equal up to
// rounding, are proved to follow from the rows that stay, and on random choices of rows CORA.cpp's
// decision (priv_row_follows for every other row) is the oracle's.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/private/priv_compact_nD.m
// ORACLE: contSet/@polytope/private/priv_compact_2D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A polytope about the origin: the box of radius 1, random unit rows of which some cut it, and
/// copies of rows with a larger offset or one an ulp away.
HostH aux_polytope(oracle::Random &rnd, std::size_t n) {
    HostH H;
    H.n = int64_t(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (const double s : {1.0, -1.0}) {
            Row a(n, 0.0);
            a[i] = s;
            H.A.push_back(a);
            H.b.push_back(1.0);
        }
    }
    // random unit rows
    for (int k = 0; k < 6; ++k) {
        Row a(n);
        double norm = 0;
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = rnd.uniform(-1, 1);
            norm += a[i] * a[i];
        }
        for (double &v : a) {
            v /= std::sqrt(norm);
        }
        H.A.push_back(a);
        H.b.push_back(rnd.uniform(0.7, 2.0));
    }
    H.A.push_back(H.A[0]);
    H.b.push_back(1.5);
    H.A.push_back(H.A.back());
    H.b.push_back(std::nextafter(H.b.back(), 0.0));
    return H;
}

/// The data of the oracle's polytope.
lean::HalfspaceData aux_data(const HostH &H) { return {H.n, H.A, H.b, H.Ae, H.be}; }

/// Whether every row of H outside `keep` follows from those of `keep`.
bool aux_follows(const HostH &H, const std::vector<int64_t> &keep) {
    HostH kept{H.n, {}, {}, H.Ae, H.be};
    std::vector<bool> in(H.A.size(), false);
    for (const int64_t i : keep) {
        in[std::size_t(i)] = true;
        kept.A.push_back(H.A[std::size_t(i)]);
        kept.b.push_back(H.b[std::size_t(i)]);
    }
    bool ok = true;
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        ok = ok && (in[i] || priv_row_follows(kept, H.A[i], H.b[i]));
    }
    return ok;
}

/// One polytope: the compaction's rows, then random choices.
void aux_case(const std::string &what, oracle::Random &rnd, std::size_t n) {
    const HostH before = aux_polytope(rnd, n);
    HostH H = before;
    bool minimal = false;
    test::check(!priv_compact_all(H, 1e-10, minimal), what + ": not empty");
    // the positions of the rows that stay
    std::vector<int64_t> keep;
    bool all_found = true;
    for (std::size_t k = 0; k < H.A.size(); ++k) {
        std::size_t i = 0;
        while (i < before.A.size() && !(before.A[i] == H.A[k] && before.b[i] == H.b[k])) {
            ++i;
        }
        all_found = all_found && i < before.A.size();
        keep.push_back(int64_t(i));
    }
    test::check(all_found, what + ": the rows that stay are rows of the set");
    if (all_found) {
        test::check(lean::polytope_keep_rows(aux_data(before), keep), what + ": proved");
    }
    for (int k = 0; k < 6; ++k) {
        std::vector<int64_t> some;
        for (std::size_t i = 0; i < before.A.size(); ++i) {
            if (rnd.uniform(0, 1) < 0.7) {
                some.push_back(int64_t(i));
            }
        }
        test::check(lean::polytope_keep_rows(aux_data(before), some) == aux_follows(before, some),
                    what + ": choice " + std::to_string(k));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.keepRows", [](oracle::Random &rnd) {
        for (int k = 0; k < 15; ++k) {
            aux_case("2D " + std::to_string(k), rnd, 2);
            aux_case("3D " + std::to_string(k), rnd, 3);
        }
    });
    return test::finish("the rows a compaction leaves out against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
