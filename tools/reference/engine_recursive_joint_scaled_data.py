"""Simulated panel for the criterion case of the DAX-shaped gas_joint model (test_recursion_joint_outer.cpp).

Usage: python -I engine_recursive_joint_scaled_data.py <series> <T> <seed> <out.csv>; the committed file
tests/data/reference/engine_recursive_joint_scaled_data.csv is 6 40 11. z, w standard normal, y = 0.3 - 0.4 z
+ 0.8 t_3 (four decimals, Python's random.Random). Columns as engine_recursive_joint_data.csv (x0, x1, count unused).
"""
import random, sys
n_series, T, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = random.Random(seed)
with open(out, "w", newline="\n") as f:
    f.write("series,order,z,w,y,x0,x1,count\n")
    for s in range(n_series):
        for t in range(T):
            z = round(r.gauss(0, 1), 4); w = round(r.gauss(0, 1), 4)
            chi = sum(r.gauss(0, 1) ** 2 for _ in range(3)) / 3
            y = round(0.3 - 0.4 * z + 0.8 * r.gauss(0, 1) / chi ** 0.5, 4)
            f.write("%d,%d,%s,%s,%s,0x0p+0,0x0p+0,0\n" % (s, t, float(z).hex(), float(w).hex(), float(y).hex()))
