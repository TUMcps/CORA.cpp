// test_lean_linprog_scale_rows - linprog_scale_rows against the CORALean oracle

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/linprog_scale_rows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::Json;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `count` numbers of one row's magnitude 2^e, some zeros, some far from it.
std::vector<double> aux_numbers(oracle::Random &rnd, std::size_t count, int e) {
    std::vector<double> out(count);
    for (double &v : out) {
        const double kind = rnd.uniform(0.0, 1.0);
        const int shift = kind < 0.1 ? int(rnd.uniform(-600.0, 600.0)) : 0;
        v = kind > 0.85
                ? 0
                : std::ldexp(rnd.uniform(-2.0, 2.0), std::max(-1074, std::min(1022, e + shift)));
    }
    return out;
}

/// The rows `A` (n columns) and their right-hand sides `b`, each row of a magnitude of its own.
void aux_rows(oracle::Random &rnd, std::size_t m, std::size_t n, std::vector<double> &A,
              std::vector<double> &b) {
    for (std::size_t i = 0; i < m; ++i) {
        const int e = int(rnd.uniform(-1070.0, 1022.0));
        const std::vector<double> row = aux_numbers(rnd, n + 1, i % 3 == 0 ? 0 : e);
        A.insert(A.end(), row.begin(), row.end() - 1);
        b.push_back(row.back());
    }
}

/// The scaled rows of lp are the oracle's.
void aux_compare(const cora::LinProg &lp, double keep) {
    const cora::LinProg mine = cora::linprog_scale_rows(lp, keep);
    Json request = Json::object();
    request.set("op", "global.linprogScale")
        .set("dtype", cora::lean::dtype())
        .set("n", int64_t(lp.n))
        .set("Aineq", cora::lean::wire_scalars(lp.Aineq))
        .set("bineq", cora::lean::wire_scalars(lp.bineq))
        .set("Aeq", cora::lean::wire_scalars(lp.Aeq))
        .set("beq", cora::lean::wire_scalars(lp.beq))
        .set("keep", cora::lean::wire_scalar(keep));
    const Json r = cora::lean::call(request);
    test::check(mine.Aineq == cora::lean::read_scalars(r.at("Aineq")), "Aineq");
    test::check(mine.bineq == cora::lean::read_scalars(r.at("bineq")), "bineq");
    test::check(mine.Aeq == cora::lean::read_scalars(r.at("Aeq")), "Aeq");
    test::check(mine.beq == cora::lean::read_scalars(r.at("beq")), "beq");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.linprogScale", [](oracle::Random &rnd) {
        // rows whose factor is limited: down by the smallest entry, up by the right-hand side
        cora::LinProg limited;
        limited.n = 2;
        limited.f = {1.0, 1.0};
        limited.Aineq = {0x1p500, 0x1p-800, 0x1.8p-500, 0x1p-600, 0x1p900, 0x1p-1060};
        limited.bineq = {1.0, 0x1.8p1000, -0x1p-1000};
        aux_compare(limited, 1.0);
        for (int k = 0; k < 40; ++k) {
            cora::LinProg lp;
            lp.n = 1 + k % 4;
            lp.f.assign(std::size_t(lp.n), 1.0);
            aux_rows(rnd, std::size_t(1 + k % 5), std::size_t(lp.n), lp.Aineq, lp.bineq);
            aux_rows(rnd, std::size_t(k % 3), std::size_t(lp.n), lp.Aeq, lp.beq);
            aux_compare(lp, k % 2 == 0 ? 1.0 : 0x1p10);
        }
    });
    return test::finish("lean linprog scale rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
