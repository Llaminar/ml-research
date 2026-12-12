#!/usr/bin/env python3
"""Track 107. Device-free audit and paired, synthetic dynamic MTP experiments.

All external facts below are immutable transcriptions of qfn-megakernels@ff587b6073.
No timing, filesystem input, model weights, or external packages are required.
"""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, product
from math import exp, fsum, isclose, log, sqrt
from random import Random
from statistics import fmean, pvariance

DEPTHS = range(1, 16)
LAWS = ("greedy", "stochastic")
PROMPTS = ("repetition", "python", "prose", "builtin", "long-python",
           "holdout-library", "holdout-workshop")
TRAIN = PROMPTS[:5]
HOLDOUT = PROMPTS[5:]
TAU = 0.05

# MTPDepthCostProfile.h:34-61. Index zero is unavailable on ROCm.
ROWS = {
    "greedy": (None, 33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849,
               76018, 81652, 85536, 90843, 95966, 101074, 104359),
    "stochastic": (None, 34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224,
                   76427, 82064, 86158, 91538, 96474, 101630, 104715),
}
# MTPDepthPolicyBellmanDinkelbach.h:148-219, microseconds in (c,V1,V4,V8,V16) order.
LEDGERS = {
    "rtx3090TP2Track79B": (Fraction(8106, 15), 7197, Fraction("9639.6"),
                           Fraction("12082.2"), 16114),
    "cudaTP2RTX3090Live": (870, 7250, 9490, 9490, 9500),
    "cudaTieredOverlay2x3090_4xMI50": (1900, 12600, 14100, 14100, 14700),
    "heterogeneousPP2x3090_4xMI50": (650, 7550, 11250, 12790, 17650),
}

# QFN_MTP_TP4_TUNING.md:79-86. Dynamic, fixed and reported percent, both laws.
TUNING = {
    "python": ((79.78, 79.74, .04), (81.15, 80.80, .43)),
    "repetition": ((101.19, 108.13, -6.41), (100.48, 107.79, -6.78)),
    "builtin": ((76.80, 89.26, -13.96), (79.23, 79.28, -.07)),
    "long-python": ((66.28, 70.27, -5.68), (60.38, 62.49, -3.38)),
    "prose": ((62.28, 64.76, -3.83), (75.78, 74.77, 1.35)),
}
# QFN_MTP_DEPTH_RETRAINING_20261027.md:189-205, in PROMPTS order.
# Old Dynamic, fresh fixed, frozen control depth, new Dynamic, reported change (%).
CAMPAIGN = {
    "greedy": (
        (89.60, 108.02, 5, 107.74, 20.25), (73.46, 79.50, 4, 76.09, 3.58),
        (62.89, 64.46, 4, 61.22, -2.67), (79.22, 89.04, 6, 87.12, 9.98),
        (65.86, 70.13, 4, 66.83, 1.47), (79.51, 84.46, 7, 80.40, 1.11),
        (67.13, 67.66, 4, 67.72, .89)),
    "stochastic": (
        (88.79, 108.39, 5, 108.03, 21.66), (75.68, 81.13, 6, 82.42, 8.91),
        (71.91, 75.32, 5, 75.07, 4.39), (72.80, 79.67, 6, 81.69, 12.22),
        (60.46, 62.84, 3, 58.90, -2.58), (64.59, 66.24, 3, 61.83, -4.27),
        (53.39, 55.54, 2, 50.58, -5.27)),
}
# Observed, corrected fit and TRAIN-only LOPO. Total, matched, economic, max loss %.
REPORTS = {
    "holdout greedy": (30, 30, 30, 1.6337), "holdout stochastic": (30, 24, 0, 9.3894),
    "LOPO greedy": (75, 71, 41, 20.59), "LOPO stochastic": (135, 131, 86, 20.56),
}

# Original ROCm:0 requests. The ordinal is the one-based tuple position.
# Each transaction retains (packed, token_witness, evaluated_windows). The eight
# canonical window fields from the *Expected tables are A,F,new,old,target,R,end,Z.
# Expand the constant runs=4 column for Confirmation/Stochastic.
# Final triple is utility probes, keeps, returns.
TRACES = {
    ("Survival", "kGreedyTrainPython"): (
        # Receipt ad57c2283fae52177ffce4ef329adb835db8cf58d695fca34d3f7661a97911d0
        (
            (167773525, 6, 0), (1241519381, 9, 0), (1778390293, 11, 0),
            (1644171541, 13, 1), (570425617, 14, 1), (33554705, 16, 1),
            (33554705, 18, 1), (33554705, 20, 2), (33554705, 22, 2),
            (33554705, 24, 2), (33554705, 26, 2), (67109393, 28, 3),
            (67109410, 31, 3), (67109410, 34, 3), (1140855314, 37, 3),
            (603980322, 39, 4), (67109410, 42, 4), (1140855314, 45, 4),
            (603980322, 47, 4), (1174409986, 49, 5), (1711280899, 50, 5),
            (637535027, 53, 5), (1174409987, 55, 5), (1677726211, 56, 6),
            (603980322, 58, 6), (67109410, 61, 6), (67109410, 64, 6),
            (67109410, 67, 6), (1140855298, 69, 6), (603980322, 71, 6),
            (1140855314, 74, 6), (671089698, 76, 7), (134218820, 81, 7),
            (134218820, 86, 7), (134218820, 91, 7), (134218820, 96, 8),
            (1207964724, 101, 8), (671089732, 105, 8), (1207964724, 110, 8),
            (637535044, 114, 9), (100664115, 118, 9), (100664115, 122, 9),
            (100664115, 126, 9), (100664115, 130, 10), (100664115, 134, 10),
            (100664115, 138, 10), (100664115, 142, 10), (1207964675, 144, 11),
            (1744835588, 145, 11), (1744835620, 148, 11), (671089732, 152, 11),
            (100664132, 157, 12), (100664115, 161, 12), (1174410019, 165, 12),
            (637535027, 168, 12), (100664115, 172, 12), (100664115, 176, 12),
            (100664115, 180, 12), (100664115, 184, 12), (167773491, 188, 13),
            (167773525, 194, 13), (167773525, 200, 13), (167773525, 206, 13),
            (1241519429, 212, 14), (704644437, 217, 14), (167773525, 223, 14),
            (167773525, 229, 14), (201328213, 235, 15), (201328230, 242, 15),
            (201328230, 249, 15), (1275074134, 256, 15),
        ),
        (
            (8, 1, 1, 5, 1, 4, 4, 0),
            (4, 4, 1, 1, 1, 4, 8, 0),
            (4, 4, 2, 1, 2, 4, 12, 0),
            (7, 3, 2, 2, 2, 4, 16, 0),
            (5, 2, 3, 2, 3, 4, 20, 1),
            (3, 1, 2, 3, 2, 4, 24, 3),
            (13, 6, 4, 2, 4, 8, 32, 1),
            (16, 4, 4, 4, 4, 4, 36, 0),
            (14, 2, 3, 4, 3, 4, 40, 0),
            (12, 4, 3, 3, 3, 4, 44, 0),
            (9, 3, 4, 3, 4, 4, 48, 1),
            (10, 2, 3, 4, 3, 4, 52, 1),
            (23, 7, 5, 3, 5, 8, 60, 0),
            (19, 3, 5, 5, 5, 4, 64, 0),
            (20, 4, 6, 5, 6, 4, 68, 0),
        ),
        (8, 5, 2)),
    ("Survival", "kStochasticTrainPython"): (
        # Receipt eb17114229cbd841e191972aa70d47b503f1b562aaf912d0e7618cdfba44f581
        (
            (1241519413, 5, 0), (704644437, 10, 0), (167773525, 16, 0),
            (1275074053, 18, 1), (1811944966, 19, 1), (1811944998, 22, 1),
            (1811944966, 23, 1), (704644454, 29, 2), (167773525, 35, 2),
            (167773525, 41, 2), (167773525, 47, 2), (167773525, 53, 2),
            (1241519413, 58, 2), (1778390277, 59, 2), (1778390293, 61, 2),
            (771753813, 66, 3), (1308628775, 70, 3), (771753847, 77, 3),
            (1308628823, 84, 3), (1778390327, 88, 4), (704644437, 93, 4),
            (1241519397, 97, 4), (704644437, 102, 4), (1241519381, 105, 4),
            (1778390293, 107, 4), (1778390325, 111, 4), (1778390309, 114, 4),
            (1711280933, 117, 5), (637535027, 120, 5), (100664115, 124, 5),
            (100664115, 128, 5), (100664115, 132, 6), (1174410003, 135, 6),
            (1711280931, 138, 6), (637535027, 141, 6), (134218803, 145, 7),
            (134218820, 150, 7), (134218820, 155, 7), (134218820, 160, 7),
            (134218820, 165, 8), (134218820, 170, 8), (134218820, 175, 8),
            (1207964724, 180, 8), (1778390276, 181, 9), (704644437, 186, 9),
            (167773525, 192, 9), (167773525, 198, 9), (167773525, 204, 10),
            (167773525, 210, 10), (167773525, 216, 10), (167773525, 222, 10),
            (1275074069, 225, 11), (738199142, 231, 11), (201328230, 238, 11),
            (201328230, 245, 11), (201328230, 252, 12), (201336374, 256, 12),
        ),
        (
            (13, 2, 6, 5, 6, 4, 4, 1),
            (8, 1, 5, 6, 5, 4, 8, 2),
            (29, 5, 7, 5, 7, 8, 16, 1),
            (17, 1, 5, 7, 5, 4, 20, 0),
            (21, 2, 3, 5, 3, 8, 28, 0),
            (12, 4, 3, 3, 3, 4, 32, 0),
            (9, 2, 4, 3, 4, 4, 36, 0),
            (16, 4, 4, 4, 4, 4, 40, 0),
            (11, 2, 5, 4, 5, 4, 44, 1),
            (20, 4, 5, 5, 5, 4, 48, 0),
            (16, 3, 6, 5, 6, 4, 52, 0),
            (24, 4, 6, 6, 6, 4, 56, 0),
        ),
        (6, 4, 2)),
    ("Confirmation", "kGreedyTrainPython"): (
        # Receipt 19a35570e0193bcf95f7c375bf1801d9d7f41b1e8183737db0f2c6cc9000f07a
        (
            (167773525, 6, 0), (1241519381, 9, 0), (1778390293, 11, 0),
            (1644172565, 13, 1), (570426709, 18, 1), (33555797, 24, 1),
            (1107301653, 27, 1), (738198869, 32, 2), (1275073813, 35, 2),
            (1811944725, 37, 2), (1811944725, 39, 2), (1644172597, 43, 3),
            (1644172565, 45, 3), (1644172597, 49, 3), (1644172549, 50, 3),
            (1711281477, 55, 4), (1711281413, 56, 4), (637535573, 61, 4),
            (100664661, 67, 4), (1275073797, 69, 5), (1811944741, 72, 5),
            (1811944741, 75, 5), (738198869, 80, 5), (201327957, 86, 6),
            (201327957, 92, 6), (201327957, 98, 6), (201327957, 104, 6),
            (1275074117, 110, 7), (738199142, 116, 7), (1275074054, 118, 7),
            (738199142, 124, 7), (167773542, 131, 8), (167773525, 137, 8),
            (167773525, 143, 8), (1241519365, 145, 8), (1778390309, 148, 8),
            (704644437, 153, 8), (1241519397, 157, 8), (1778390277, 158, 8),
            (1811944757, 162, 9), (1811944741, 165, 9), (738198869, 170, 9),
            (201327957, 176, 9), (234882389, 182, 10), (234882389, 188, 10),
            (234882389, 194, 10), (234882389, 200, 10), (1308628293, 206, 11),
            (1845499173, 209, 11), (1845499173, 212, 11), (771753301, 217, 11),
            (201327957, 223, 12), (201327957, 229, 12), (201327957, 235, 12),
            (201327957, 241, 12), (234882389, 247, 13), (234882389, 253, 13),
            (234890533, 256, 13),
        ),
        (
            (8, 1, 5, 5, 1, 4, 4, 0),
            (16, 3, 5, 5, 6, 4, 8, 0),
            (6, 0, 5, 5, 1, 4, 12, 0),
            (8, 0, 5, 5, 3, 4, 16, 1),
            (10, 2, 5, 5, 6, 4, 20, 2),
            (14, 2, 5, 5, 6, 4, 24, 0),
            (19, 3, 6, 5, 6, 4, 28, 0),
            (18, 3, 5, 6, 5, 4, 32, 1),
            (22, 3, 5, 5, 6, 8, 40, 2),
            (17, 3, 5, 5, 7, 4, 44, 0),
            (19, 3, 5, 5, 7, 4, 48, 0),
            (14, 2, 5, 5, 6, 4, 52, 0),
            (20, 4, 5, 5, 7, 4, 56, 0),
        ),
        (1, 0, 1)),
    ("Confirmation", "kStochasticTrainPython"): (
        # Receipt a968533dd447d08484ac297c52b5827236e013657a648c58bd81196ebfcfa74c
        (
            (1241519413, 5, 0), (704644437, 10, 0), (167773525, 16, 0),
            (1275073797, 18, 1), (1811944709, 19, 1), (1811944741, 22, 1),
            (1811944709, 23, 1), (603981141, 28, 2), (67110229, 34, 2),
            (67110229, 40, 2), (67110229, 46, 2), (1275073829, 50, 3),
            (1811944773, 55, 3), (1811944741, 58, 3), (1811944709, 59, 3),
            (1677726997, 61, 4), (603981141, 66, 4), (1140856101, 70, 4),
            (603981141, 75, 4), (201327957, 81, 5), (201327957, 87, 5),
            (1275073813, 90, 5), (738198869, 95, 5), (201327957, 101, 6),
            (1275073797, 103, 6), (1811944725, 105, 6), (1811944725, 107, 6),
            (1677727029, 111, 7), (1677727013, 114, 7), (1677727013, 117, 7),
            (603981141, 122, 7), (1174410517, 125, 8), (1711281461, 129, 8),
            (637535573, 134, 8), (1174410533, 138, 8), (738198869, 143, 9),
            (201327957, 149, 9), (1275073813, 152, 9), (738198869, 157, 9),
            (201327957, 163, 10), (201327957, 169, 10), (201327957, 175, 10),
            (1275073845, 180, 10), (1811944965, 181, 11), (738199142, 187, 11),
            (201328230, 194, 11), (201328230, 201, 11), (201328230, 208, 12),
            (201328230, 215, 12), (201328230, 222, 12), (1275074102, 227, 12),
            (771753574, 233, 13), (234882662, 240, 13), (234882662, 247, 13),
            (234882662, 254, 13), (234890774, 256, 13),
        ),
        (
            (13, 2, 5, 5, 6, 4, 4, 1),
            (7, 1, 5, 5, 2, 4, 8, 2),
            (17, 3, 5, 5, 6, 4, 12, 0),
            (7, 0, 5, 5, 2, 4, 16, 1),
            (17, 3, 5, 5, 6, 4, 20, 0),
            (16, 3, 5, 5, 6, 4, 24, 0),
            (5, 0, 5, 5, 2, 4, 28, 1),
            (10, 1, 5, 5, 3, 4, 32, 0),
            (15, 2, 5, 5, 6, 4, 36, 0),
            (16, 3, 5, 5, 6, 4, 40, 0),
            (13, 2, 6, 5, 6, 4, 44, 1),
            (24, 4, 6, 6, 6, 4, 48, 0),
            (21, 3, 6, 6, 7, 4, 52, 0),
        ),
        (1, 1, 0)),
    ("Recorded", "kGreedyRepetition"): (
        # Receipt 20f859e39a5925000f282f4b049fa9c82ac10cea2a767d7786f15633bd327133
        (
            (167773525, 6, 0), (167773525, 12, 0), (167773525, 18, 0),
            (167773525, 24, 0), (167773525, 30, 0), (167773525, 36, 0),
            (167773525, 42, 0), (167773525, 48, 0), (167773525, 54, 0),
            (167773525, 60, 0), (167773525, 66, 0), (167773525, 72, 0),
            (167773525, 78, 0), (167773525, 84, 0), (167773525, 90, 0),
            (167773525, 96, 1), (167773525, 102, 1), (167773525, 108, 1),
            (167773525, 114, 1), (167773525, 120, 1), (167773525, 126, 1),
            (167773525, 132, 1), (167773525, 138, 1), (167773525, 144, 1),
            (167773525, 150, 1), (167773525, 156, 1), (167773525, 162, 1),
            (167773525, 168, 1), (167777605, 174, 1), (167773525, 179, 1),
            (167773525, 185, 1), (167773525, 191, 2), (167773525, 197, 2),
            (167773525, 203, 2), (167773525, 209, 2), (167773525, 215, 2),
            (167773525, 221, 2), (167773525, 227, 2), (167773525, 233, 2),
            (167773525, 239, 2), (167773525, 245, 2), (167773525, 251, 2),
            (167781701, 256, 2),
        ),
        None,
        (0, 0, 0)),
    ("Recorded", "kStochasticRepetition"): (
        # Receipt 65b4d085b1e659ed4740fbab01aad2e3b8c5894ad58601f1640ac578027f364b
        (
            (167773525, 6, 0), (167773525, 12, 0), (167773525, 18, 0),
            (167773525, 24, 0), (167773525, 30, 0), (167773525, 36, 0),
            (167773525, 42, 0), (167773525, 48, 0), (167773525, 54, 0),
            (167773525, 60, 0), (167773525, 66, 0), (167773525, 72, 0),
            (167773525, 78, 0), (167773525, 84, 0), (167773525, 90, 0),
            (167773525, 96, 1), (167773525, 102, 1), (167773525, 108, 1),
            (167773525, 114, 1), (167773525, 120, 1), (167773525, 126, 1),
            (167773525, 132, 1), (167773525, 138, 1), (167773525, 144, 1),
            (167773525, 150, 1), (167773525, 156, 1), (167773525, 162, 1),
            (167773525, 168, 1), (167777605, 174, 1), (167773525, 179, 1),
            (167773525, 185, 1), (167773525, 191, 2), (167773525, 197, 2),
            (167773525, 203, 2), (167773525, 209, 2), (167773525, 215, 2),
            (167773525, 221, 2), (167773525, 227, 2), (167773525, 233, 2),
            (167773525, 239, 2), (167773525, 245, 2), (167773525, 251, 2),
            (167781701, 256, 2),
        ),
        None,
        (0, 0, 0)),
}

# MTPDepthPolicyGenerated.inc. Only the exact scoped ROCm rows, ordered by ABI.
# Depth -> tuples of (inclusive low ppm, inclusive high ppm, target).
FROZEN = {
    "greedy": {
        1: ((808510, 896713, 4), (896713, 1000000, 5)),
        2: ((721153, 819471, 4), (819471, 1000000, 5)),
        3: ((597069, 722583, 4), (722583, 1000000, 5)),
        4: ((524675, 717909, 4), (717909, 1000000, 5)),
        5: ((0, 603854, 4), (603854, 1000000, 5)),
        6: ((0, 558443, 4), (558443, 1000000, 5)),
        7: ((0, 517167, 4), (517167, 1000000, 5)),
        8: ((0, 505952, 4), (505952, 1000000, 5)),
        9: ((0, 436853, 4), (436853, 1000000, 5)),
        10: ((0, 388450, 4), (388450, 1000000, 5)),
        11: ((0, 380952, 4), (380952, 1000000, 5)),
        12: ((0, 346937, 4), (346937, 1000000, 5)),
        13: ((0, 328498, 4), (328498, 1000000, 5)),
        14: ((0, 298065, 4), (298065, 1000000, 5)),
        15: ((0, 281227, 4), (281227, 1000000, 5)),
    },
    "stochastic": {
        1: ((783216, 928315, 5), (928315, 943008, 4), (943008, 977099, 7), (977099, 1000000, 5)),
        2: ((702830, 856383, 5), (856383, 925537, 4), (925537, 979885, 7), (979885, 1000000, 5)),
        3: ((636015, 789118, 5), (789118, 884930, 4), (884930, 977273, 7), (977273, 1000000, 5)),
        4: ((540625, 742308, 5), (742308, 830792, 4), (830792, 947727, 7), (947727, 1000000, 5)),
        5: ((0, 621179, 4), (621179, 780952, 5), (780952, 926786, 7), (926786, 1000000, 5)),
        6: ((0, 583281, 4), (583281, 739699, 5), (739699, 1000000, 7)),
        7: ((0, 555256, 4), (555256, 742059, 5), (742059, 1000000, 7)),
        8: ((0, 496053, 4), (496053, 715476, 5), (715476, 1000000, 7)),
        9: ((0, 461758, 4), (461758, 662782, 5), (662782, 1000000, 7)),
        10: ((0, 395980, 4), (395980, 608293, 5), (608293, 1000000, 7)),
        11: ((0, 379977, 4), (379977, 564403, 5), (564403, 1000000, 7)),
        12: ((0, 343899, 4), (343899, 556433, 5), (556433, 1000000, 7)),
        13: ((0, 318910, 4), (318910, 529041, 5), (529041, 1000000, 7)),
        14: ((0, 314674, 4), (314674, 445050, 5), (445050, 1000000, 7)),
        15: ((0, 302309, 4), (302309, 452274, 5), (452274, 1000000, 7)),
    },
}


def bounds(d, k, runs, accepted, zero, full):
    """Attainable progress from aggregate same-exposure counts, including base."""
    n = runs - zero - full
    s = accepted - d * full
    assert n >= 0 and n <= s <= n * (d - 1)
    if k >= d:
        return runs + accepted, runs + accepted + (k - d) * full
    q, rem = divmod(s - n, max(d - 2, 1))
    lo = k * full + n + q * (k - 1) + min(rem, k - 1)
    hi = k * full + min(s, k * n)
    return runs + lo, runs + hi


def proposal(cost, d, window, rejected):
    r, a = len(window), sum(window)
    z, f = window.count(0), window.count(d)
    supported, unresolved = [], []
    for k in DEPTHS:
        if k == d:
            continue
        if rejected and k == rejected[0]:
            _, v, n = rejected
            if (r + a) * n * cost[k] >= v * r * cost[d]:
                continue
        lo, hi = bounds(d, k, r, a, z, f)
        tie = (abs(k - d), cost[k], k)
        if lo * cost[d] > (r + a) * cost[k]:
            supported.append((-lo / cost[k], *tie))
        elif hi * cost[d] > (r + a) * cost[k]:
            unresolved.append(tie)
    return min(supported or unresolved)[-1] if supported or unresolved else d


class Survival:
    """Disjoint windows, exact score intervals, confirmation, reversible trials."""
    def __init__(self, cost, confirmations=3):
        self.cost, self.required = cost, confirmations
        self.d = self.target = 5
        self.pending = self.rejected = None
        self.age, self.streak = 8, 0
        self.window, self.windows = [], []
        self.probes = self.keeps = self.returns = 0

    def observe(self, length, index):
        self.age += 1
        self.window.append(length)
        w, d = self.window, self.d
        r, a = len(w), sum(w)
        if r < 4 or (not self.pending and self.age < 8):
            return
        if self.pending:
            old, v, n = self.pending
            if (r + a) * n * self.cost[old] > v * r * self.cost[d]:
                self.keeps += 1
            else:
                self.d = old
                self.rejected = (d, r + a, r)
                self.returns += 1
            self.pending = None
            self.target = self.d
        else:
            k = proposal(self.cost, d, w, self.rejected)
            if k == d and r < 16:
                return
            self.streak = (self.streak + 1 if k == self.target else 1) if k != d else 0
            self.target = k
            if self.streak >= self.required:
                self.pending = (d, r + a, r)
                self.rejected = None
                self.probes += 1
                self.streak, self.d = 0, k
        self.windows.append((a, w.count(d), self.d, d, self.target, r, index, w.count(0)))
        if self.d != d:
            self.age = 0
        self.window = []


def audit_traces():
    print("\nExact ROCm:0 replay                 tx   windows  probes/keeps/returns   end")
    for (version, name), (records, expected, counts) in TRACES.items():
        law = "greedy" if "Greedy" in name else "stochastic"
        ctrl = Survival(ROWS[law], 1 if version == "Survival" else 3)
        debt = emitted = nw = 0
        for i, (packed, witness, evaluated) in enumerate(records, 1):
            d, length, post = (packed >> s & 15 for s in (0, 4, 8))
            rollback, clipped = packed >> 12 & 1, packed >> 13 & 1
            recommended = packed >> 25 & 15
            incoming, outgoing = packed >> 29 & 1, packed >> 30 & 1
            assert packed >> 31 == 0 and (packed >> 14 & 2047) == 0
            if expected is None:  # v2 reserved bits, infer debt from contiguous rollback.
                assert incoming == outgoing == 0
                incoming, outgoing = debt, rollback
            assert d == ctrl.d and length <= d and incoming == debt
            assert not clipped or i == len(records)
            assert witness - emitted == 1 + length + outgoing - incoming
            assert rollback == (length < d and not clipped)
            emitted, debt = witness, outgoing
            if expected is None:  # Historical v2 repetition has a different controller.
                assert d == post == recommended == 5 and evaluated == i // 16
            else:
                if not clipped:
                    ctrl.observe(length, i)
                assert (ctrl.d, ctrl.target, len(ctrl.windows)) == (post, recommended, evaluated), (
                    version, name, i, ctrl.windows[-1:], post, recommended, evaluated)
            nw = evaluated
        assert emitted == 256
        assert expected is None or tuple(ctrl.windows) == expected
        assert counts == (ctrl.probes, ctrl.keeps, ctrl.returns)
        print(f"{version + '/' + name:35} {len(records):2} {nw:8} "
              f"{'/'.join(map(str, counts)):>16} {ctrl.d:9}")


WIDE = (0, 3, 7, 8, 15)
ADJACENT = (0, 3, 6, 7, 15)


def bucket(d):
    return 1 if d == 0 else 2 if d <= 3 else 3 if d <= 7 else 4


def predict(params):
    return (params[1], *(params[0] * d + params[bucket(d)] for d in DEPTHS))


def fit_cost(samples):
    """Exactly five observations. Reject nonidentifying designs."""
    groups = [[d for d in samples if bucket(d) == b] for b in range(1, 5)]
    assert len(samples) == 5 and all(groups)
    a, b = next(g for g in groups if len(g) == 2)
    c = (Fraction(samples[b]) - Fraction(samples[a])) / (b - a)
    return (c, samples[0], *(samples[g[0]] - c * g[0] for g in groups[1:]))


def fit_rows(cost, design=WIDE):
    # None is an unobserved coordinate, never a priced ROCm action.
    params = fit_cost({d: cost[d] for d in design})
    return predict(params)


def maximum_error(actual, estimate):
    return max(abs(float(estimate[d] / actual[d]) - 1) for d in DEPTHS)


def jitter(cost, design, relative):
    """Integrate all 32 independent sign configurations, no Monte Carlo error."""
    amplitude = Fraction(1, 200)
    scale = min(c for c in cost if c is not None)
    slopes, errors, intercepts = [], [], []
    noiseless = fit_cost({d: cost[d] for d in design})
    a, b = (8, 15) if design == WIDE else (6, 7)
    for signs in product((-1, 1), repeat=5):
        points = {}
        for d, sign in zip(design, signs):
            c = cost[d]
            points[d] = None if c is None else c + sign*amplitude*(c if relative else scale)
        params = fit_cost(points)
        slopes.append(params[0] - noiseless[0])
        intercepts.append(params[bucket(a)] - noiseless[bucket(a)])
        errors.append(maximum_error(cost, predict(params)))
    expected = amplitude**2 * (cost[b]**2 + cost[a]**2 if relative else 2 * scale**2) / (b-a)**2
    assert sum(slopes) == 0 and pvariance(slopes) == expected
    # Reusing the lower endpoint gives covariance -Var(e_a)/(b-a).
    va = (amplitude*(cost[a] if relative else scale))**2
    assert pvariance(intercepts) == va + a*a*expected + 2*a*va/(b-a)
    return expected, max(errors)


def hardware():
    print("\n1. Offline calibration | latency error over positive rows and slope variance")
    print("Ledger                         clean max %  jitter max %    variance ratio adj/wide")
    print("                                 wide   adj   wide    adj       equal-us   relative")
    # Eliminating each bucket indicator leaves precisely the duplicated span.
    spans = Counter()
    reference = predict(LEDGERS["rtx3090TP2Track79B"])
    for design in combinations(range(16), 5):
        if len({bucket(d) for d in design}) < 4:
            continue
        a, b = next((i, j) for i, j in combinations(design, 2) if bucket(i) == bucket(j))
        spans[b-a] += 1
        assert b-a < 7 or (a, b) == (8, 15)
        parameters = fit_cost({d: reference[d] for d in design})
        assert parameters == LEDGERS["rtx3090TP2Track79B"]
    assert spans[7] == 12 and max(spans) == 7
    costs = {name: predict(params) for name, params in LEDGERS.items()}
    costs.update({"TP4 " + law: rows for law, rows in ROWS.items()})
    for name, cost in costs.items():
        fits = [fit_rows(cost, d) for d in (WIDE, ADJACENT)]
        if name in LEDGERS:
            assert all(row == cost for row in fits)
        else:
            assert all(row[0] is None and row != cost for row in fits)
        exact = [maximum_error(cost, row) for row in fits]
        wide, adj = [jitter(cost, d, True) for d in (WIDE, ADJACENT)]
        fixed = [jitter(cost, d, False)[0] for d in (WIDE, ADJACENT)]
        assert fixed[1] == 49 * fixed[0] and wide[0] < adj[0]
        print(f"{name:31} {exact[0]*100:5.2f} {exact[1]*100:5.2f} "
              f"{wide[1]*100:6.2f} {adj[1]*100:6.2f} {float(fixed[1]/fixed[0]):12.2f}"
              f" {float(adj[0]/wide[0]):10.2f}")
        for eps in (.005, .013):
            # Worst perturbation for the chosen depth against all competitors.
            utility = {d: sum(.84**k for k in range(d+1))/float(cost[d]) for d in DEPTHS}
            chosen = max(DEPTHS, key=utility.get)
            stress = {d: u/(1+eps if d == chosen else 1-eps) for d, u in utility.items()}
            assert 1 - stress[chosen]/max(stress.values()) <= 2*eps/(1+eps) + 1e-12
    print(f"Full-rank designs {sum(spans.values())}/4368, widest {spans[7]}."
          " TP4 lacks T(0), fit uses four positive rows.")
    for law, rows in ROWS.items():
        base = fit_rows(rows)
        residual = [rows[d]-base[d] for d in DEPTHS]
        assert all(base[d]+residual[d-1] == rows[d] for d in DEPTHS)
        print(f"TP4 {law:10} max |residual| {float(max(map(abs, residual))):.1f} us"
              " | with all row corrections 0 us")


def gmean(xs):
    return exp(fmean(map(log, xs)))


def summary(label, ratios):
    print(f"{label:25} {100*(gmean(ratios)-1):+8.2f} {100*max(0,1-min(ratios)):9.2f} "
          f"{sum(r >= 1-TAU for r in ratios):4}/{len(ratios)}")


def startups(rows):
    """Indices into a rectangular prompt x action matrix. Lower index breaks ties."""
    relative = [[v/max(row) for v in row] for row in rows]
    columns = list(zip(*relative))
    assert all(len(row) == len(columns) for row in rows)
    choices = [max(range(len(columns)), key=lambda j: objective(columns[j]))
               for objective in (gmean, min)]
    return [(j, columns[j]) for j in choices]


def campaign():
    assert 17 * 3 * (7 * 2 + 4) == 918
    assert sum(len(y) for x in FROZEN.values() for y in x.values()) == 80
    print("\nSource campaign | OFFLINE_GATE_FAILED (reported, fixed observations)")
    for label, (n, m, ok, loss) in REPORTS.items():
        assert 0 <= ok <= m <= n and loss > 0
        print(f"{label:21} matched {m:3}/{n}  pass {ok:3}/{n}  max matched loss {loss:.4f}%")
    print("\nMeasured Dynamic             GM Δ%   worst %   pass")
    ratios = [x/y for pair in TUNING.values() for x, y, _ in pair]
    assert sum(r >= .95 for r in ratios) == 6
    summary("Tuning / fixed", ratios)
    for law, data in CAMPAIGN.items():
        for old, fixed, d, new, delta in data:
            assert abs(100*(new/old-1)-delta) < .03 and d in DEPTHS and fixed > 0
        summary(law + " old / fixed", [r[0]/r[1] for r in data])
        summary(law + " new / fixed", [r[3]/r[1] for r in data])
        # Compare the two complete measured strategies against the same fixed controls.
        for obj in (gmean, min):
            best = max((0, 3), key=lambda k: obj([r[k]/r[1] for r in data[:5]]))
            print(f"  TRAIN {obj.__name__:<5} chooses {'old' if best == 0 else 'new'}"
                  f" Dynamic, holdout floor {min(r[best]/r[1] for r in data[5:]):.2%}")
        # Nonidentification from the fresh fixed controls alone. Two completions
        # preserve all seven reported winners and give different common startups.
        for common in (8, 9):
            completion = [[v*(1 if k == d else .99 if k == common else .6) for k in DEPTHS]
                          for _, v, d, _, _ in data]
            assert all(k+1 == common for k, _ in startups(completion))
    print("Only one fixed control per prompt is published. Depth startups below use a model.")
    geo, safe = startups([[1, .96, .5], [1, .96, .5], [.89, .96, 1]])
    assert geo[0] == 0 and safe[0] == 1 and min(geo[1]) < .90 and min(safe[1]) > .95
    for row in (geo[1], safe[1]):
        assert all(1-r <= -log(r)+1e-15 <= (1-r)/r+1e-14 for r in row)
    assert .95**2 < .95 and isclose(1-.95**2, .0975)
    print("Three-prompt witness | product winner loses 11%, minimax loses 4%.")


# Synthetic confidence cells in increasing order. The true conditional link is
# shared over hops in this data generator. No recorded trace contains these scores.
TRUTH = (.02, .20, .45, .69, .83, .91, .95, 1.)
BINS = range(len(TRUTH))


def pav(raw, weights):
    """Weighted isotonic least squares. Stack entries hold sufficient statistics."""
    blocks = []
    assert len(raw) == len(weights) and min(weights) > 0
    for i, (y, w) in enumerate(zip(raw, weights)):
        blocks.append((i, i+1, w*y, w))
        while len(blocks) > 1:
            l, _, u, a = blocks[-2]
            _, r, v, b = blocks[-1]
            if u*b <= v*a:
                break
            blocks[-2:] = [(l, r, u+v, a+b)]
    fitted = [s/n for l, r, s, n in blocks for _ in range(l, r)]
    # KKT multipliers for the constraints between consecutive cells.
    flow = 0
    for i, y in enumerate(fitted):
        flow += weights[i]*(raw[i]-y)
        assert flow >= -1e-9
        if i+1 == len(raw) or y < fitted[i+1]:
            assert abs(flow) < 1e-9
    assert fitted == sorted(fitted)
    return fitted


def platt(hits, counts):
    """Logistic regression on the scalar confidence score by Newton's method."""
    a, b = 0., 0.
    score = [(i-3.5)/2 for i in BINS]
    for _ in range(40):
        p = [1/(1+exp(-a-b*x)) for x in score]
        errors = [h-n*r for h, n, r in zip(hits, counts, p)]
        curv = [n*r*(1-r) for n, r in zip(counts, p)]
        ga, gb = fsum(errors), fsum(x*y for x, y in zip(score, errors))
        aa = fsum(curv)
        ab = fsum(x*y for x, y in zip(score, curv))
        bb = fsum(x*x*y for x, y in zip(score, curv))
        det = aa*bb - ab**2
        if abs(ga)+abs(gb) < 1e-10:
            return p
        a += (bb*ga-ab*gb)/det
        b += (aa*gb-ab*ga)/det
    raise ArithmeticError("Platt fit did not converge")


def calibrate(samples):
    counts = [0]*8
    hits = [0]*8
    for q, y in samples:
        counts[q] += 1
        hits[q] += y
    raw = [h/n for h, n in zip(hits, counts)]
    iso = pav(raw, counts)
    def risk(p):
        return fsum(n*(x-t)**2 for n, x, t in zip(counts, p, TRUTH))
    assert risk(iso) <= risk(raw)+1e-10
    return {"bin mean": raw, "PAV": iso, "Platt": platt(hits, counts)}


def token_experiment():
    def sample(seed, prompts):
        rng = Random(seed)
        return [[(i % 8, int(rng.random() < TRUTH[i % 8])) for i in range(256)]
                for _ in range(prompts)]
    metrics, pooled = {}, 0
    for repeat in range(64):
        train = sample(107+repeat, 5)
        test = sum(sample(710+repeat, 2), [])
        models = calibrate(sum(train, []))
        pooled += models["PAV"] != models["bin mean"]
        # Prompt-only probability comparator. Actual depth rules have no Brier output.
        rate = fmean(fmean(y for _, y in row) for row in train)
        models["prompt mean"] = [rate]*8
        for label, link in models.items():
            mse = fmean((link[i]-TRUTH[i])**2 for i in BINS)
            brier = fmean((link[i]-y)**2 for i, y in test)
            risk = fmean(t*(1-p)**2+(1-t)*p**2 for t, p in zip(TRUTH, link))
            assert isclose(risk, mse+fmean(t*(1-t) for t in TRUTH))
            metrics.setdefault(label, []).append((brier, mse))
    print("\nBalanced synthetic 5 x 256, 8 bins | 160 labels/cell, variance factor 32")
    print(f"PAV merged bins in {pooled}/64 replicates")
    print("Calibrator         test Brier    link MSE")
    for label, scores in metrics.items():
        brier, mse = map(fmean, zip(*scores))
        print(f"{label:17} {brier:10.6f} {mse:11.6f}")
    assert pooled > 0
    fit = pav([.9, .3, .4, .8], [2, 1, 3, 1])
    assert all(isclose(x, y) for x, y in zip(fit, [.55]*3+[.8]))


def law_curve(law, prompt):
    """Construct a survival law from one anchor. This is a workload generator."""
    _, speed, d, _, _ = CAMPAIGN[law][PROMPTS.index(prompt)]
    progress = speed * ROWS[law][d] / 1e6
    assert 1 < progress <= 1+d
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if sum(mid**k for k in range(d+1)) < progress:
            lo = mid
        else:
            hi = mid
    # Equal mixture of geometric survival and a flat burst up to the anchor.
    s = [1.] + [(.5*lo**k + .5*(progress-1)/d) for k in range(1, d+1)]
    assert isclose(sum(s), progress)
    return [s[k]/s[k-1] for k in range(1, d+1)] + [.30]*(15-d)


def confidence(p, rng):
    """A mean-preserving mixture of a local bracket and the two extremes."""
    hi = next(i for i in BINS if TRUTH[i] >= p)
    lo = hi-1
    if rng.random() < .55:
        lo, hi = 0, 7
    return hi if rng.random() < (p-TRUTH[lo])/(TRUTH[hi]-TRUTH[lo]) else lo


def tape(law, prompt, replica):
    """One latent path per committed offset. All policies see the same environment."""
    rng = Random(10700000 + 100000*LAWS.index(law) + 1000*PROMPTS.index(prompt) + replica)
    curve = law_curve(law, prompt)
    paths = []
    for _ in range(255):
        q = [confidence(p, rng) for p in curve]
        draws = [rng.random() for _ in q]
        length = next((i for i in range(15) if draws[i] >= TRUTH[q[i]]), 15)
        paths.append((q, length))
    return paths


def fixed15(paths):
    """Log confidence for drafted hops. Only reached Bernoulli trials are labels."""
    samples, hist, lengths = [], [Counter() for _ in DEPTHS], []
    offset = 0
    while offset < 255:
        q, length = paths[offset]
        cap = min(15, 254-offset)
        lengths.append(min(cap, length))
        for k in range(cap):
            hist[k][q[k]] += 1
            if k <= length:
                samples.append((q[k], int(k < length)))
        offset += 1 + min(cap, length)
    assert sum(lengths)+len(lengths) == 255 and len(samples) <= 255
    return samples, hist, lengths


def expected(survival):
    p, total = 1., 1.
    out = [1.]
    for s in survival:
        p *= s
        total += p
        out.append(total)
    return out


def relative_rates(values, cost):
    t = [0.] + [values[d]/cost[d] for d in DEPTHS]
    return [x/max(t) for x in t]


def lookup(rules, d, alpha, full):
    return next((k for l, h, k in rules[d] if l/1e6 <= alpha <= h/1e6
                 and (k <= d or full)), None)


def train_intervals(examples):
    """Population version of learn_rules for distinct, positive, full-supported inputs.

    Input pairs are (expected progress by depth, relative rates). Positive support
    follows from the synthetic law. Use midpoint PPM cuts and zero hold margin.
    """
    geo, _ = startups([r[1:] for _, r in examples])
    startup = geo[0]+1
    rules = {}
    for d in DEPTHS:
        points = sorted(((v[d]-1)/d, r) for v, r in examples)
        cuts = [0] + [int((x[0]+y[0])*500000+.5) for x, y in zip(points, points[1:])] + [1000000]
        assert all(x[0] <= c/1e6 < y[0] for x, c, y in zip(points, cuts[1:], points[1:]))
        dp = [(0, 0, 0., ())]
        for end in range(1, len(points)+1):
            choices = []
            allowed = set(DEPTHS)
            for start in reversed(range(end)):
                allowed &= {k for k in DEPTHS if points[start][1][k] >= 1-TAU}
                n, hits, score, path = dp[start]
                for k in sorted(allowed):
                    floor = int(Decimal(str(points[0][0]))*1000000) if not start and k >= d else cuts[start]
                    region = (floor, cuts[end], k)
                    choices.append((n+1, hits-(end-start)*(k == startup),
                                    score-fsum(log(r[k]) for _, r in points[start:end]), path+(region,)))
            dp.append(min(choices))
        rules[d] = dp[-1][-1]
        for x, r in points:
            assert r[lookup(rules, d, x, True)] >= 1-TAU
    return startup, rules


def interval_audit(law, examples):
    for label, tests in (("LOPO", TRAIN), ("holdout", HOLDOUT)):
        losses = []
        for name in tests:
            _, rules = train_intervals([examples[t] for t in TRAIN if t != name])
            v, r = examples[name]
            for d in DEPTHS:
                k = lookup(rules, d, (v[d]-1)/d, True)
                if k is not None:
                    losses.append(1-r[k])
        print(f"  Synthetic {law:10} {label:7} | matched {len(losses):2}/{15*len(tests)} "
              f"pass {sum(x <= TAU for x in losses):2}/{15*len(tests)} "
              f"max {max(losses):6.2%}")


def support_shift():
    """A synthetic support failure, independent of the historical aggregate report."""
    def example(p):
        v = expected(p)
        return v, relative_rates(v, ROWS["stochastic"])

    strong = [example([p]*5+[.2]*10) for p in (.94, .95, .96, .97, .98)]
    weak = [example([p, p, third]+[.2]*12) for p, third in ((.985, .30), (.995, .33))]
    for label, train, test in (("two held out", strong, weak),
                               ("rare LOPO fold", strong[:4], weak[:1])):
        startup, rules = train_intervals(train)
        assert startup == 5
        losses = []
        for v, r in test:
            for d in DEPTHS:
                k = lookup(rules, d, (v[d]-1)/d, True)
                if k is not None:
                    losses.append(1-r[k])
        assert min(losses) > TAU and max(losses) > .20
        print(f"Stress {label:15} | matched {len(losses)}/{15*len(test)} "
              f"pass 0/{15*len(test)}  max {max(losses):.2%}")


def check_gate():
    # Identical fixed totals, different switching economics in two time orders.
    worlds = (((2, 1), (1, 2)), ((1, 2), (2, 1)))
    assert all(sum(row) == 3 for world in worlds for row in world)
    switched = [(a[0]+b[1])/3 for a, b in worlds]
    assert min(switched) < 1-TAU < max(switched)
    for losses in product((0., TAU, 1.), repeat=3):
        matched = [v for v in losses if v <= TAU]
        coverage = len(matched)/len(losses)
        assert sum(matched) <= sum(losses)
        assert fmean(losses) <= coverage*TAU + 1-coverage + 1e-15


def forecast_audit(law, logs, population_rows):
    """Offline diagnostic with unlabeled q histograms from each test request.

    This extra information is unavailable at startup and is never used by the
    live policies. Evaluate one forecast per prompt on the modeled fixed sweep.
    """
    cost = fit_rows(ROWS[law])
    for label, group in (("LOPO", TRAIN), ("holdout", HOLDOUT)):
        losses = {"PAV": [], "Platt": []}
        for name in group:
            model = calibrate([s for t in TRAIN if t != name for s in logs[t][0]])
            for method in losses:
                p = model[method]
                curve = [fsum(p[q]*n for q, n in h.items())/sum(h.values())
                         for h in logs[name][1]]
                predicted = relative_rates(expected(curve), cost)
                depth = max(DEPTHS, key=predicted.__getitem__)
                losses[method].append(1-population_rows[name][1][depth])
        for method, values in losses.items():
            print(f"  Offline q {method:10} {label:7} | pass "
                  f"{sum(x <= TAU for x in values)}/{len(values)}   max {max(values):6.2%}")


def population(law, cost):
    result = {}
    for name in PROMPTS:
        v = expected(law_curve(law, name))
        result[name] = v, relative_rates(v, cost)
    return result


def training(law):
    # Each law uses its own five requests. Replica zero is never evaluated online.
    logs = [fixed15(tape(law, name, 0)) for name in TRAIN]
    data = [s for samples, _, _ in logs for s in samples]
    models = calibrate(data)
    hist = [sum((h[k] for _, h, _ in logs), Counter()) for k in range(15)]
    held = [fixed15(tape(law, name, 0)) for name in HOLDOUT]
    test = [s for samples, _, _ in held for s in samples]
    print(f"\n{law} synthetic fixed15 | {len(data)} reached labels, "
          f"{sum(sum(h.values()) for h in hist)} drafted hops, {len(test)} held-out labels")
    for label, p in models.items():
        brier = fmean((p[q]-y)**2 for q, y in test)
        excess = fmean((p[q]-TRUTH[q])**2 for q, _ in test)
        print(f"  {label:10} Brier {brier:.5f}   link MSE {excess:.5f}")
    cost = ROWS[law]
    pop = population(law, cost)
    interval_audit(law, pop)
    forecast_audit(law, dict(zip(PROMPTS, logs+held)), pop)
    # A censored d15 label also scores every shorter prefix on the same exposure.
    relative = [[fmean(1+min(x, d) for x in lengths)/cost[d] for d in DEPTHS]
                for _, _, lengths in logs]
    for label, (j, _) in zip(("geomean", "minimax"), startups(relative)):
        train = [pop[name][1][j+1] for name in TRAIN]
        hold = [pop[name][1][j+1] for name in HOLDOUT]
        print(f"  Modeled {label:7} d{j+1} | TRAIN floor {min(train):.2%}"
              f"  HOLD floor {min(hold):.2%}  all GM {gmean(train+hold):.2%}")
    return models["PAV"], hist


def bellman(cost, progress, horizon):
    """Dinkelbach price update with backward induction over all continuation spans."""
    price = 0.
    for _ in range(16):
        extra, stop = 0., horizon
        for k in range(horizon, 1, -1):
            extra += progress[k]-progress[k-1] - price*(cost[k]-cost[k-1])
            if extra <= 0:
                extra, stop = 0., k-1
        rate = progress[stop]/cost[stop]
        if rate <= price*(1+1e-12):
            assert isclose(rate, max(progress[k]/cost[k] for k in range(1, horizon+1)))
            return stop, rate
        price = rate
    raise ArithmeticError("Dinkelbach iteration bound exceeded")


def beta_moments(successes, failures):
    a, b = 1+successes, 1+failures
    return a/(a+b), sqrt(a*b/((a+b)**2*(a+b+1)))


def cuda_target(cost, d, w):
    """Two-stage MLE, pooled Beta extension, maturity, horizon and trust region."""
    r, a, z, f = len(w), sum(w), w.count(0), w.count(d)
    ready = (r >= 16 or (d > 1 and not a) or (d > 2 and r >= 6 and 2*a <= r)
             or (d <= 3 and r >= 8 and 4*f >= 3*r)
             or (d >= 7 and r >= 12 and f == r))
    if not ready:
        return d
    p0 = (r-z)/r
    tail = p0 if d == 1 or not a else (a-(r-z))/(a-f)
    mean, sd = beta_moments(a, r-f)
    ext = min(tail, max(0., mean-sd)) if f else 0.
    progress = expected([p0]+[tail]*(d-1)+[ext]*(15-d))
    horizon = d if not f else 7 if d < 7 or (d == 7 and (z or 4*f < 3*r)) else 15
    k, rate = bellman(cost, progress, horizon)
    margin = .02 + (.01*(r < 16)+.02*(d <= 7 < k) if k > d else 0.)
    incumbent = progress[d]/cost[d]
    if rate <= (1+margin)*incumbent:
        return d
    if k < d and a > r:
        clamped = max(k, 7 if d > 7 else d-1)
        if progress[clamped]/cost[clamped] <= 1.005*incumbent:
            return d
        return clamped
    return k


class Feedback:
    """Start high. Split exact rejection events and right censoring at lengths 0..15."""
    def __init__(self, cost):
        self.cost, self.d = cost, 15
        self.event, self.censor = [0]*16, [0]*16

    def observe(self, length, index):
        (self.censor if length == self.d else self.event)[length] += 1
        if index % 4:
            return
        # R_k counts those that faced hop k. Full at k-1 is censored before k.
        survived = 0
        success, risk = [0]*16, [0]*16
        for k in reversed(DEPTHS):
            survived += self.event[k]+self.censor[k]
            success[k], risk[k] = survived, survived+self.event[k-1]
        # The constant-tail likelihood omits both the first trial and zero runs.
        hits, misses = sum(success[2:]), sum(self.event[1:])
        assert hits == sum((k-1)*(self.event[k]+self.censor[k]) for k in DEPTHS)
        mean, sd = beta_moments(hits, misses)
        km, ucb = [1.], []
        upper = 1.
        for k in DEPTHS:
            n = risk[k]
            if n:
                p = success[k]/n
                optimism = p+sqrt(log(30*index**2)/(2*n))
            else:
                p, optimism = mean, mean+sd
            km.append(km[-1]*p)
            # IFR on the tail only. First-hop survival can have a separate dip.
            if k == 2:
                upper = 1.
            upper = min(upper, optimism)
            ucb.append(upper)
        assert all(a >= b for a, b in zip(ucb[1:], ucb[2:]))
        if not any(self.censor[:15]):  # With no early censoring, ordinary empirical survival.
            assert all(isclose(km[k], success[k]/index) for k in DEPTHS)
        self.d = bellman(self.cost, expected(ucb), 15)[0]


def thresholds(cost, link, hist, grid=2048):
    """Backward Bellman sweep in z = prefix survival / price, measured in us.

    Charge each hop before reading its q. The grid is linearly interpolated.
    Depth one is mandatory. Solve the initial zero surplus price separately.
    """
    step = 2*cost[15]/grid
    value = [0.]*(grid+1)
    cuts = [0.]*15
    for k in reversed(range(15)):
        dist = [(link[q], n/sum(hist[k].values())) for q, n in hist[k].items()]
        charge = cost[k+1] - (cost[k] if k else 0.)
        def surplus(i):
            total = 0.
            for p, weight in dist:
                u = p*i
                j = min(int(u), grid-1)
                continuation = value[j]+(u-j)*(value[j+1]-value[j])
                total += weight*(u*step+continuation)
            return total - charge + (i*step if k == 0 else 0.)
        gain = [surplus(i) for i in range(grid+1)]
        assert all(a <= b for a, b in zip(gain, gain[1:]))
        j = next(i for i, x in enumerate(gain) if x >= 0)
        assert j > 0
        cuts[k] = step*(j-gain[j]/(gain[j]-gain[j-1]))
        value = [max(0., x) for x in gain]
    # Slot 0 is a compulsory action. Its break-even value seeds the online price.
    price = 1/cuts[0]
    cuts[0] = 0.
    return price, cuts


class Confidence:
    def __init__(self, link, table):
        self.link = link
        price, self.cuts = table
        self.reward, self.elapsed = 4., 4./price

    def choose(self, q, cap):
        x = 1.
        price = self.reward/self.elapsed
        for k in range(cap):
            if x <= price*self.cuts[k]:
                return k
            x *= self.link[q[k]]
        return cap


POLICIES = ("BestFixedOracle", "Legacy1DTrainer", "ROCmSurvivalConfirm3",
            "CUDABellman2Stage", "Regime A (feedback)", "Regime B (PAV)")
PLATFORMS = {"ROCm TP4 ExactLogicalRows": None,
             "CUDA TP2 RTX 3090": "cudaTP2RTX3090Live",
             "TieredOverlay 2x3090+4xMI50": "cudaTieredOverlay2x3090_4xMI50"}


def simulate(paths, cost, policy, legacy, calibration):
    """255 after-prefill tokens. Read the realized outcome only after choosing."""
    offset = total = index = drafted = 0
    w = []
    if policy == POLICIES[1]:
        d, rules = legacy
    elif policy == POLICIES[2]:
        ctrl = Survival(cost)
    elif policy == POLICIES[3]:
        d = 7
    elif policy == POLICIES[4]:
        ctrl = Feedback(cost)
    elif policy == POLICIES[5]:
        stop = Confidence(*calibration)
    else:
        assert policy in DEPTHS
        d = policy
    while offset < 255:
        cap = max(1, min(15, 254-offset))
        if policy == POLICIES[5]:
            d = stop.choose(paths[offset][0], cap)
        elif policy in (POLICIES[2], POLICIES[4]):
            d = ctrl.d
        actual = min(d, cap)
        length = min(paths[offset][1], actual, 254-offset)
        total += cost[actual]
        drafted += actual
        index += 1
        if offset+d+1 <= 255:
            if policy == POLICIES[5]:
                stop.reward += 1+length
                stop.elapsed += cost[d]
            elif policy in (POLICIES[2], POLICIES[4]):
                ctrl.observe(length, index)
            elif policy in (POLICIES[1], POLICIES[3]):
                w.append(length)
                if len(w) >= 4:
                    if policy == POLICIES[1]:
                        k = lookup(rules, d, fmean(w)/d, d in w) or d
                    else:
                        k = cuda_target(cost, d, w)
                    if k != d or len(w) == 16:
                        d, w = k, []
        offset += 1+length
    assert offset == 255
    return total, drafted, index


def bakeoff(fits):
    print("\n2. Synthetic sequential bakeoff | paired 256-token requests, 16 replicas")
    for platform, key in PLATFORMS.items():
        ratios = {p: [] for p in POLICIES}
        diagnostics = {p: Counter() for p in POLICIES}
        for law in LAWS:
            cost = ROWS[law] if key is None else tuple(map(float, predict(LEDGERS[key])))
            if key is None:
                legacy = (5, FROZEN[law])
            else:
                examples = [expected(law_curve(law, t)) for t in TRAIN]
                legacy = train_intervals([(v, relative_rates(v, cost)) for v in examples])
            link, hist = fits[law]
            estimate = [float(x) if x is not None else None for x in fit_rows(cost)]
            table = thresholds(estimate, link, hist)
            fine = thresholds(estimate, link, hist, 4096)
            assert abs(table[0]/fine[0]-1) < .001
            assert max(abs(x-y) for x, y in zip(table[1], fine[1])) < .001*cost[15]
            for name in PROMPTS:
                runs = [tape(law, name, i) for i in range(1, 17)]
                def elapsed(policy):
                    times, drafts, steps = zip(*(simulate(paths, cost, policy, legacy, (link, table))
                                                 for paths in runs))
                    return fsum(times), sum(drafts), sum(steps)
                fixed = min(map(elapsed, DEPTHS))
                for policy in POLICIES:
                    time, drafts, steps = fixed if policy == POLICIES[0] else elapsed(policy)
                    diagnostics[policy].update(drafts=drafts, steps=steps)
                    ratios[policy].append(fixed[0]/time)
        print(f"\n{platform}")
        print("Policy                       GM Δ%   worst %   pass   HOLD GM Δ%   mean d")
        for policy, values in ratios.items():
            assert len(values) == 14 and min(values) > 0
            held = [v for i, v in enumerate(values) if i % 7 >= 5]
            mean_d = diagnostics[policy]["drafts"]/diagnostics[policy]["steps"]
            print(f"{policy:25} {100*(gmean(values)-1):+8.2f} {100*max(0,1-min(values)):9.2f} "
                  f"{sum(v >= 1-TAU for v in values):4}/14 {100*(gmean(held)-1):+11.2f} {mean_d:8.2f}")


def main():
    check_gate()
    campaign()
    hardware()
    token_experiment()
    support_shift()
    fits = {law: training(law) for law in LAWS}
    audit_traces()
    bakeoff(fits)
    print("\nBudget | 918 measured requests vs 5 micro-probes + 5 d15 runs per scope/law.")
    print("Fresh validation, warmups, exact-row fallback and trace capture are extra.")


if __name__ == "__main__":
    main()
