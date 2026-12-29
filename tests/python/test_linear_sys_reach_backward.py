"""test_linear_sys_reach_backward - LinearSys.reach_backward in Python against MATLAB CORA

The support functions of the sets at -t_final of the four time-point algorithms (AE and EA, outer
and inner) of a double integrator and a stable oscillator, with and without a disturbance, as CORA
computes them (R2024b); then forward simulations with extreme inputs that the definitions of the sets
(AE is forall u exists w, EA exists u forall w, as in the paper) must survive.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Mark Wetzlinger
# CORA: contDynamics/@linearSys/reachBackward.m
# CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
# CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m
# CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timeinterval.m
# CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timepoint.m
# PROPERTY: contDynamics/@linearSys/reachBackward.m
# PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
# PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m
# PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_EA_timeinterval.m
# PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_EA_timepoint.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


DIRS = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [-1, 2], [0.3, -0.7]], float)
ALGS = [
    ("backward_ae", "outer"),
    ("backward_ae", "inner"),
    ("backward_ea", "outer"),
    ("backward_ea", "inner"),
]
SYSTEMS = [np.array([[0, 1], [0, 0.0]]), np.array([[-1, -4], [4, -1.0]])]
# (system, with disturbance, algorithm): the support function of the set in DIRS, MATLAB CORA R2024b
REFERENCE = {
    # the double integrator without a disturbance (the AE sets are empty), then with one
    (1, 0, 2): [0.42, 0.2811, 0.4156, 0.6511, 0.89845, 0.315145],
    (1, 0, 3): [0.42, 0.2811, 0.4156, 0.6511, 0.8947, 0.31402],
    (1, 1, 0): [0.1750246344, 0.05868394382, 0.03854418564, 0.3337085782, 0.467392522, 0.163586151],
    (1, 1, 2): [0.3916101599, 0.2522478457, 0.3804502329, 0.5938580055, 0.8123558512, 0.2864315399],
    (1, 1, 3): [0.3911424946, 0.252074599, 0.3801558144, 0.5932170935, 0.8077916925, 0.2850449676],
    # the oscillator without a disturbance, then with one
    (2, 0, 0): [0.2628873423, 0.3927044018, 0.6079869631, -0.07495026016, 0.5701262422, 0.0505072377],
    (2, 0, 1): [0.2336577897, 0.3635442715, 0.5762254184, -0.1057098922, 0.514407396, 0.03087557082],
    (2, 0, 2): [0.6098336467, 0.7473376386, 0.936441886, 0.4700188626, 1.433483887, 0.3436519364],
    (2, 0, 3): [0.6038344439, 0.7182824551, 0.9057763537, 0.4432649023, 1.376075258, 0.3230460135],
    # with the disturbance
    (2, 1, 0): [0.3099853545, 0.440335726, 0.6552748767, -0.02080505108, 0.6657323012, 0.08395218784],
    (2, 1, 1): [0.2596261224, 0.3942981916, 0.613641254, -0.05972724864, 0.5886430318, 0.05612763538],
    (2, 1, 2): [0.5685289448, 0.7053606448, 0.8962041147, 0.421080962, 1.347790677, 0.313746274],
    (2, 1, 3): [0.5567364317, 0.6706511309, 0.8584884401, 0.3891196932, 1.280469199, 0.2896010633],
}
# (system, with disturbance, algorithm, step): the set over step k of the time intervals, [AE outer, EA inner]
INTERVALS = {
    # the double integrator, then the oscillator; without and with a disturbance
    (1, 0, 0, 1): [0.357135, 0.2561, 0.338435, 0.517105, 0.773205, 0.2575715],
    (1, 0, 0, 3): [0.309005, 0.2311, 0.3120175068, 0.539239642, 0.7564382098, 0.2622118926],
    (1, 0, 0, 6): [0.2414975, 0.1936, 0.2718481799, 0.4687623253, 0.7219130244, 0.2315346277],
    (1, 0, 1, 1): [0.3336005381, 0.2321213439, 0.3059122892, 0.4829411178, 0.7150624618, 0.2377308729],
    (1, 0, 1, 3): [0.345869363, 0.2371213439, 0.3231811141, 0.5106532522, 0.7387745961, 0.2479445132],
    (1, 0, 1, 6): [0.3633351003, 0.2446213439, 0.3481468514, 0.5512839538, 0.7752802977, 0.2646712237],
    (1, 1, 0, 1): [0.35966, 0.2571, 0.34196, 0.52063, 0.77773, 0.259029],
    (1, 1, 0, 3): [0.31673, 0.2341, 0.3226122318, 0.549964642, 0.7701632098, 0.2666293926],
    (1, 1, 0, 6): [0.2573975, 0.1996, 0.2931366389, 0.5030154523, 0.7498130244, 0.2491518166],
    (1, 1, 1, 1): [0.3303544827, 0.2292188038, 0.3020090137, 0.4782339702, 0.707452774, 0.2351577126],
    (1, 1, 1, 3): [0.336443899, 0.2284137236, 0.3116709679, 0.4958110474, 0.715224771, 0.2400088037],
    (1, 1, 1, 6): [0.345507046, 0.2272061033, 0.3258103662, 0.519437258, 0.7260183613, 0.2481511187],
    # the oscillator without a disturbance
    (2, 0, 0, 1): [0.3630928456, 0.3157017337, 0.3411953236, 0.5213186579, 0.8370203916, 0.2826762909],
    (2, 0, 0, 3): [0.3047676725, 0.3837215894, 0.3358796918, 0.5756973698, 0.8881860796, 0.3081549785],
    (2, 0, 0, 6): [0.08354459598, 0.4259382512, 0.5094828472, 0.5259363014, 1.049719044, 0.3347375726],
    (2, 0, 1, 1): [0.2186363788, 0.1632630035, 0.1484368282, 0.3411476008, 0.5044106043, 0.1676494817],
    (2, 0, 1, 3): [0.2046012523, 0.2448980146, 0.1449341085, 0.3859401553, 0.6501877227, 0.2063249871],
    (2, 0, 1, 6): [0.106791189, 0.3561040508, 0.3812607042, 0.3998763423, 0.8820203945, 0.2372033995],
    # the oscillator with a disturbance
    (2, 1, 0, 1): [0.3657752218, 0.3169922805, 0.3450353371, 0.5252397483, 0.8422320288, 0.2843688367],
    (2, 1, 0, 3): [0.3135286323, 0.3892571297, 0.347649632, 0.5890546596, 0.9064894086, 0.3141995312],
    (2, 1, 0, 6): [0.1020605269, 0.4415448752, 0.543605402, 0.5600588529, 1.092110795, 0.3512169872],
    (2, 1, 1, 1): [0.2150748514, 0.1595467468, 0.1443805626, 0.3362964193, 0.4958431661, 0.1647076245],
    (2, 1, 1, 3): [0.1927195898, 0.2325019158, 0.1303490555, 0.3701246393, 0.6275844794, 0.1983044042],
    (2, 1, 1, 6): [0.08644860166, 0.3372387866, 0.3445734252, 0.3630505312, 0.8287113596, 0.2195559312],
}


def target():
    G = np.array([[-0.3022, 0.1374], [0.0540, 0.1187]])
    return cora.sets.Polytope(cora.sets.Zonotope(np.zeros(2), G))


class ReachBackward(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_matches_matlab_cora(self):
        # 1. every case of the reference: the support functions of the set at -t_final
        U = cora.sets.Zonotope(np.array([0.2]), np.array([[0.3]]))
        for (system, w, k), ref in REFERENCE.items():
            W = cora.sets.Zonotope(np.zeros(2), np.diag([0.05, 0.02])) if w else None
            sys = cora.dynamics.LinearSys(SYSTEMS[system - 1], np.array([[1.0], [0.5]]))
            # 2. the set of the algorithm of the case
            name, approx = ALGS[k]
            R = sys.reach_backward(
                target(), 0.5, input_set=U, disturbance_set=W, alg=name, time_step=0.05, approximation=approx
            )
            values = [R.time_point[0].support_function(d) for d in DIRS]
            # 3. the series of CORA is adaptive: 1e-8 at most
            if not (w and k == 0):
                np.testing.assert_allclose(values, ref, atol=2e-8)
                continue
            # 4. the outer AE set bounds a disturbance by its values at the ends of a step: tighter
            self.assertTrue(np.all(np.array(values) <= np.array(ref) + 1e-4))
            np.testing.assert_allclose(values, ref, atol=6e-3)

    def test_the_time_intervals_match_matlab_cora(self):
        # 1. the sets over the steps [-t_k, -t_{k-1}] of AE (outer) and EA (inner), t_final 0.3
        U = cora.sets.Zonotope(np.array([0.2]), np.array([[0.3]]))
        algs = [("backward_ae", "outer"), ("backward_ea", "inner")]
        for (system, w, k, step), ref in INTERVALS.items():
            W = cora.sets.Zonotope(np.zeros(2), np.diag([0.05, 0.02])) if w else None
            sys = cora.dynamics.LinearSys(SYSTEMS[system - 1], np.array([[1.0], [0.5]]))
            name, approx = algs[k]
            R = sys.reach_backward(
                target(),
                0.3,
                input_set=U,
                disturbance_set=W,
                alg=name,
                time_step=0.05,
                approximation=approx,
                time="interval",
            )
            self.assertEqual(len(R.time_interval), 6)
            values = [R.time_interval[step - 1].support_function(d) for d in DIRS]
            np.testing.assert_allclose(values, ref, atol=2e-8)

    def test_the_inner_set_of_ae_survives_extreme_inputs(self):
        # 1. the inner set of AE for a box target, and constant extreme inputs
        A, B = SYSTEMS[1], np.array([[1.0], [0.5]])
        sys = cora.dynamics.LinearSys(A, B)
        box = cora.sets.Polytope(np.vstack([np.eye(2), -np.eye(2)]), np.ones(4))
        U = cora.sets.Zonotope(np.array([0.2]), np.array([[0.3]]))
        options = {"alg": "backward_ae", "time_step": 0.05, "approximation": "inner"}
        R = sys.reach_backward(box, 1.0, input_set=U, **options)
        x = R.time_point[0].rand_point(20, "extreme", rng=cora.Rng(2))
        # one constant extreme input per trajectory, the two extremes of U among them
        inputs = np.concatenate([U.rand_point(18, "extreme", rng=cora.Rng(4)), [[0.5], [-0.1]]])
        for u in inputs:
            run = sys.simulate(x, time_step=0.05, t_final=1.0, input=np.tile(u, (len(x), 1)))
            self.assertTrue(np.all(box.contains(run.points_at(20), "exact", 1e-6)))

    def test_an_algorithm_object_and_the_errors(self):
        sys = cora.dynamics.LinearSys(SYSTEMS[1], np.array([[1.0], [0.5]]))
        ea = cora.dynamics.alg.BackwardEa(time_step=0.05, approximation="outer")
        R = sys.reach_backward(target(), 0.5, alg=ea)
        self.assertEqual(len(R.time_point), 1)
        with self.assertRaises(cora.errors.WrongValue):
            sys.reach_backward(target(), 0.5, alg="backward_ae", time_step=0.05, approximation="middle")
        with self.assertRaises(cora.errors.RedundantNameValuePair):
            sys.reach_backward(target(), 0.5, alg="backward_ae", time_step=0.05, taylr_terms=3)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
