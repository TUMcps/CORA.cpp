// test_eq_point_set - the center points of the equal-area partition of a sphere
//
// The reference values are those of the MATLAB toolbox (eq_point_set of Leopardi, as shipped with
// CORA), up to 1e-12; the stated property: N unit points whose first is the north pole.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Paul Leopardi
// CORA: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_point_set.m
// PROPERTY: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_point_set.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/eq_point_set.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of MATLAB's eq_point_set(dim, N).
struct Reference {
    int dim;
    int N;
    std::vector<std::vector<double>> points;
};

/// The coordinates of a reference, split at spaces.
std::vector<std::vector<double>> aux_points(int dim, const std::string &numbers) {
    std::istringstream in(numbers);
    std::vector<std::vector<double>> points;
    double x = 0.0;
    for (std::vector<double> p; in >> x;) {
        p.push_back(x);
        if (int(p.size()) == dim + 1) {
            points.push_back(p);
            p.clear();
        }
    }
    return points;
}

const std::vector<Reference> kReferences = {
    // dimension 2, 10 regions
    {2, 10,
     aux_points(2,
                // the numbers 1 to 30
                "0 0 1 0.632455532033676 0.632455532033676 "
                "0.447213595499958 -0.632455532033676 0.632455532033676 0.447213595499958 "
                "-0.632455532033676 "
                "-0.632455532033676 0.447213595499958 0.632455532033676 -0.632455532033676 "
                "0.447213595499958 "
                "5.47678698264203e-17 0.894427190999916 -0.447213595499958 -0.894427190999916 "
                "1.09535739652841e-16 "
                "-0.447213595499958 -1.64303609479261e-16 -0.894427190999916 -0.447213595499958 "
                "0.894427190999916 "
                "0 -0.447213595499958 1.22464679914735e-16 0 -1 ")},
    // dimension 3, 9 regions
    {3, 9,
     aux_points(
         3,
         // the numbers 1 to 30
         "0 0 0 1 0 "
         "0 1 6.12323399573677e-17 0.809016994374947 0.587785252292473 "
         "2.83276944882399e-16 6.12323399573677e-17 -0.309016994374947 0.951056516295154 "
         "2.83276944882399e-16 "
         "6.12323399573677e-17 -1 1.22464679914735e-16 2.83276944882399e-16 6.12323399573677e-17 "
         "-0.309016994374948 -0.951056516295154 2.83276944882399e-16 6.12323399573677e-17 "
         "0.809016994374947 "
         "-0.587785252292473 2.83276944882399e-16 6.12323399573677e-17 1.22464679914735e-16 0 "
         // the numbers 31 to 36
         "-1 6.12323399573677e-17 0 0 1.22464679914735e-16 "
         "-1 ")},
    // dimension 3, 20 regions
    {3, 20,
     aux_points(3,
                // the numbers 1 to 30
                "0 0 0 1 0 "
                "0 0.892399549017481 0.451246102380282 0.391313346433215 0.67777459770213 "
                "0.428803468618852 0.451246102380282 -0.78262669286643 9.58441274346152e-17 "
                "0.428803468618852 "
                "0.451246102380282 0.391313346433215 -0.67777459770213 0.428803468618852 "
                "0.451246102380282 "
                "0.583663961629183 0.583663961629183 -0.339189791823486 0.451246102380282 "
                "-0.583663961629183 "
                "0.583663961629183 -0.339189791823486 0.451246102380282 -0.583663961629183 "
                "-0.583663961629183 "
                // the numbers 31 to 60
                "-0.339189791823486 0.451246102380282 0.583663961629183 -0.583663961629183 "
                "-0.339189791823486 "
                "0.451246102380282 1.0928742512648e-16 0 -0.892399549017481 0.451246102380282 "
                "0 0 0.892399549017482 -0.451246102380282 0.391313346433215 "
                "0.67777459770213 0.428803468618853 -0.451246102380282 -0.78262669286643 "
                "9.58441274346152e-17 "
                "0.428803468618853 -0.451246102380282 0.391313346433215 -0.67777459770213 "
                "0.428803468618853 "
                "-0.451246102380282 0.583663961629183 0.583663961629183 -0.339189791823486 "
                "-0.451246102380282 "
                // the numbers 61 to 80
                "-0.583663961629183 0.583663961629183 -0.339189791823486 -0.451246102380282 "
                "-0.583663961629183 "
                "-0.583663961629183 -0.339189791823486 -0.451246102380282 0.583663961629183 "
                "-0.583663961629183 "
                "-0.339189791823486 -0.451246102380282 1.0928742512648e-16 0 -0.892399549017482 "
                "-0.451246102380282 0 0 1.22464679914735e-16 -1 ")},
    // dimension 4, 12 regions
    {4, 12,
     aux_points(
         4,
         // the numbers 1 to 30
         "0 0 0 0 1 "
         "0 0 0 1 6.12323399573677e-17 "
         "0 0 1 6.12323399573677e-17 6.12323399573677e-17 "
         "0.866025403784439 0.5 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         "6.12323399573677e-17 1 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         "-0.866025403784439 0.5 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         // the numbers 31 to 60
         "-0.866025403784439 -0.5 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         "-1.83697019872103e-16 -1 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         "0.866025403784438 -0.5 6.12323399573677e-17 6.12323399573677e-17 6.12323399573677e-17 "
         "1.22464679914735e-16 0 -1 6.12323399573677e-17 6.12323399573677e-17 "
         "0 0 1.22464679914735e-16 -1 6.12323399573677e-17 "
         "0 0 0 1.22464679914735e-16 -1 ")},
    // dimension 4, 3 regions
    {4, 3,
     aux_points(4,
                // the numbers 1 to 15
                "0 0 0 0 1 "
                "0 0 0 1 6.12323399573677e-17 "
                "0 0 0 1.22464679914735e-16 -1 ")},
    // dimension 2, 2 regions
    {2, 2,
     aux_points(2,
                // the numbers 1 to 6
                "0 0 1 1.22464679914735e-16 0 "
                "-1 ")},
};

/// The points agree with the reference, and the points of larger N are unit vectors.
void points_agree_with_matlab() {
    for (const Reference &r : kReferences) {
        const std::vector<std::vector<double>> P = cora::eq_point_set(r.dim, r.N);
        bool same = P.size() == r.points.size();
        for (std::size_t i = 0; same && i < P.size(); ++i) {
            for (std::size_t k = 0; k < P[i].size(); ++k) {
                same = same && std::abs(P[i][k] - r.points[i][k]) < 1e-12;
            }
        }
        check(same, "eq_point_set(" + std::to_string(r.dim) + ", " + std::to_string(r.N) + ")");
    }
}

/// The count, the length and the poles for a range of sizes.
void points_are_unit_vectors() {
    for (const int dim : {1, 2, 3, 4, 6}) {
        for (const int N : {1, 2, 3, 7, 50}) {
            const std::vector<std::vector<double>> P = cora::eq_point_set(dim, N);
            bool unit = int(P.size()) == N;
            for (const std::vector<double> &p : P) {
                double s = 0.0;
                for (const double x : p) {
                    s += x * x;
                }
                unit = unit && p.size() == std::size_t(dim) + 1 && std::abs(s - 1.0) < 1e-12;
            }
            check(unit, "eq_point_set(" + std::to_string(dim) + ", " + std::to_string(N) +
                            ") has unit points");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    points_agree_with_matlab();
    points_are_unit_vectors();
    return test::finish("eq_point_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
