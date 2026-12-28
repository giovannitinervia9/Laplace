"""Reference values for the confidence set of a common break-point, with mpmath at 30 digits.

The models are cases of engine_common_break_points.py, on its data. For every place b the coefficients (and the log
standard deviation, but for case 7, where it and the one of the groups are held at the reference values) are fitted
again, and the statistics come from their definitions:
    likelihood ratio  2 (F(b) - min F)
    score             F'(b)^2 v(b), v the entry of the working column -delta 1(z > b) in the inverse of the curvature
    gradient          max(0, F'(b) (b - place of min F))
    Wald              (b - place of min F)^2 / v at the minimum
At a value of z the statistics of the two sides differ, and a corner that is a minimum is in every set. With a jump F is
constant between two neighbouring values of z and only the likelihood ratio exists, with the limit
-2 log(1 - sqrt(level)); with two jumps the other place is any that keeps the order and three values of z on every side.

Usage (from the repository root):  python -I tools/reference/engine_common_break_point_interval.py

Reads engine_common_break_points_data.csv and engine_common_break_points.csv in tests/data/reference/ and writes there
engine_common_break_point_interval.csv (LF line endings, hexadecimal doubles):
    case,change,statistic,level,end,open,value
statistic is 0 Wald, 1 likelihood ratio, 2 score, 3 gradient; `end` numbers the ends in increasing order, lower and upper
of every piece; `open` is 1 where the set reaches the last place that the search admits.
"""

from pathlib import Path

import mpmath as mp

DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
mp.mp.dps = 30
SIDE = 3
STEPS = 12  # places inside every interval between two values of z where the statistics are looked at
LEVELS = ("0.95", "0.8")

CASES = (  # case, law, column, kind, changes, groups
    (0, "gaussian", "y0", "slope", 1, False),
    (2, "poisson", "c0", "slope", 1, False),
    (3, "gaussian", "y2", "jump", 1, False),
    (4, "gaussian", "y3", "jump", 2, False),
    (5, "poisson", "c1", "jump", 1, False),
    (6, "gaussian", "y2", "slope_and_jump", 1, False),
    (7, "gaussian", "y4", "slope", 1, True),
    (8, "gaussian", "y5", "slope", 1, False),
)


def read(name):
    lines = (DIR / name).read_text().split()
    return lines[0].split(","), [line.split(",") for line in lines[1:]]


def number(text):
    return mp.mpf(float.fromhex(text))


def solve(a, b):
    return mp.lu_solve(a, b)


class Model:
    def __init__(self, z, group, y, law, kind, held):
        self.z, self.group, self.y, self.law, self.kind, self.held = z, group, y, law, kind, held

    def columns(self, places):
        x = [[mp.mpf(1), v] for v in self.z]
        for b in places:
            for row, v in zip(x, self.z):
                if self.kind != "jump":
                    row.append(max(v - b, mp.mpf(0)))
                if self.kind != "slope":
                    row.append(mp.mpf(1 if v > b else 0))
        if self.held:
            for row, g in zip(x, self.group):
                row.extend(mp.mpf(1 if g == k else 0) for k in range(max(self.group) + 1))
        return mp.matrix(x)

    def ridge(self, width):
        """Curvature of the penalty of the groups, whose coefficients are the last ones."""
        r = mp.zeros(width, width)
        if self.held:
            for i in range(width - max(self.group) - 1, width):
                r[i, i] = mp.exp(-2 * self.held[1])
        return r

    def fit(self, places):
        """F, the coefficients, the residuals y - mean and the standard deviation (None for Poisson)."""
        x, y, n = self.columns(places), self.y, len(self.y)
        if self.law == "gaussian":
            r = self.ridge(x.cols)
            s2 = mp.exp(2 * self.held[0]) if self.held else mp.mpf(1)
            beta = solve(x.T * x / s2 + r, x.T * y / s2)
            e = y - x * beta
            rss = (e.T * e)[0]
            if not self.held:
                s2 = rss / n
            f = n * mp.log(2 * mp.pi * s2) / 2 + rss / (2 * s2)
            if self.held:
                groups = max(self.group) + 1
                f += (beta.T * r * beta)[0] / 2 + groups * (mp.log(2 * mp.pi) / 2 + self.held[1])
            return f, beta, e, s2
        beta = mp.zeros(x.cols, 1)
        beta[0] = mp.log(sum(y) / n)
        for _ in range(100):
            eta = x * beta
            mu = eta.apply(mp.exp)
            w = mp.diag(list(mu))
            step = solve(x.T * w * x, x.T * (y - mu))
            size = max(abs(v) for v in step)
            beta += step / max(1, size)
            if size < mp.mpf(10) ** (-25):
                break
        eta = x * beta
        mu = eta.apply(mp.exp)
        f = sum(mu[i] - y[i] * eta[i] + mp.loggamma(y[i] + 1) for i in range(n))
        return f, beta, y - mu, None

    def derivative(self, b, right):
        """F'(b) and the variance of the place, on the right or on the left of b, for one change of slope."""
        f, beta, e, s2 = self.fit([b])
        x, n = self.columns([b]), len(self.y)
        w = mp.matrix([-beta[2] if (v > b or (v == b and not right)) else mp.mpf(0) for v in self.z])
        scale = 1 / s2 if s2 is not None else mp.mpf(1)
        slope = -(w.T * e)[0] * scale
        k = x.cols
        free_sd = s2 is not None and not self.held
        size = k + 1 + (1 if free_sd else 0)
        full = mp.zeros(n, k + 1)
        full[:, 0:k] = x
        full[:, k] = w
        weight = mp.eye(n) * scale if s2 is not None else mp.diag([self.y[i] - e[i] for i in range(n)])
        h = mp.zeros(size, size)
        h[0:k + 1, 0:k + 1] = full.T * weight * full
        h[0:k, 0:k] = h[0:k, 0:k] + self.ridge(k)
        if free_sd:
            cross = 2 * (full.T * e) / s2
            for i in range(k + 1):
                h[i, k + 1] = h[k + 1, i] = cross[i]
            h[k + 1, k + 1] = 2 * (e.T * e)[0] / s2
        unit = mp.zeros(size, 1)
        unit[k] = 1
        return f, slope, solve(h, unit)[k]


def pieces(entries, limit, cross):
    """Ends of the accepted entries; an entry is (place, accepted)."""
    out = []
    for i, (b, yes) in enumerate(entries):
        if not yes:
            continue
        if i == 0:
            out.append((b, 1))
        elif not entries[i - 1][1]:
            out.append((cross(entries[i - 1][0], b, False), 0))
        if i + 1 == len(entries):
            out.append((b, 1))
        elif not entries[i + 1][1]:
            out.append((cross(b, entries[i + 1][0], True), 0))
    return out


def slope_sets(model, values, rows, case):
    m = len(values)
    inside = [values[i] + (values[i + 1] - values[i]) * j / STEPS for i in range(SIDE - 1, m - SIDE) for j in range(STEPS)]
    last = values[m - SIDE]  # not a place itself: only the places before it leave three values after them
    inside.append(last - mp.mpf(10) ** (-15))

    def right(b):
        return model.derivative(b, True)[1]

    # the lowest place: a corner whose slopes have opposite signs, or a zero of the slope inside an interval
    candidates = []
    seen = {b: (model.derivative(b, False), model.derivative(b, True)) for b in inside}
    for b, (l, r) in seen.items():
        if l[1] <= 0 <= r[1]:
            candidates.append((r[0], b))
    for a, b in zip(inside, inside[1:]):
        if seen[a][1][1] < 0 < seen[b][0][1]:
            c = mp.findroot(right, (a, b), solver="anderson", tol=mp.mpf(10) ** (-40))
            candidates.append((model.fit([c])[0], c))
    lowest, place = min(candidates)
    corner = place in values
    v_hat = model.derivative(place, True)[2]
    print(f"  lowest {mp.nstr(lowest, 12)} at {mp.nstr(place, 12)}, on a value: {corner}")

    def statistic(kind, b, side):
        f, s, v = side
        if kind == 1:
            return 2 * (f - lowest)
        if kind == 2:
            return s * s * v if v > 0 else mp.inf
        return max(mp.mpf(0), s * (b - place))

    for text in LEVELS:
        level = mp.mpf(float(text))
        limit = 2 * mp.erfinv(level) ** 2
        half = mp.sqrt(limit * v_hat)
        if not corner:
            for i, end in enumerate((place - half, place + half)):
                rows.append((case, 0, 0, text, i, 0, end))
        for kind in (1, 2, 3):
            entries = []
            for b in sorted(set(inside + [place])):
                l, r = seen.get(b, (None, None))
                on = b in values
                if b == place:
                    l, r = model.derivative(b, False), model.derivative(b, True)
                minimum = b == place or (on and l[1] <= 0 <= r[1] and kind != 1)
                if on and b != inside[0]:
                    entries.append((b, statistic(kind, b, l) <= limit))
                if on or minimum:
                    entries.append((b, minimum or statistic(kind, b, r) <= limit))
                if on or not minimum:
                    entries.append((b, statistic(kind, b, r) <= limit))

            def cross(a, b, first):
                while b - a > mp.mpf(10) ** (-18):
                    c = (a + b) / 2
                    if (statistic(kind, c, model.derivative(c, True)) <= limit) == first:
                        a = c
                    else:
                        b = c
                return a

            for i, (end, is_open) in enumerate(pieces(entries, limit, cross)):
                rows.append((case, 0, kind, text, i, is_open, last if is_open and i else end))


def jump_sets(model, values, rows, case, changes):
    m = len(values)
    middle = {i: (values[i - 1] + values[i]) / 2 for i in range(1, m)}  # with i values before it
    if changes == 1:
        fits = {(i,): model.fit([middle[i]])[0] for i in range(SIDE, m - SIDE + 1)}
    else:
        fits = {(i, j): model.fit([middle[i], middle[j]])[0]
                for i in range(SIDE, m - 2 * SIDE + 1) for j in range(i + SIDE, m - SIDE + 1)}
    lowest = min(fits.values())
    print(f"  lowest {mp.nstr(lowest, 12)} at {[mp.nstr(middle[i], 12) for i in min(fits, key=fits.get)]}")
    for change in range(changes):
        profile = {}
        for key, f in fits.items():
            profile[key[change]] = min(f, profile.get(key[change], mp.inf))
        for text in LEVELS:
            limit = -2 * mp.log(1 - mp.sqrt(mp.mpf(float(text))))
            yes = {i: 2 * (f - lowest) <= limit for i, f in profile.items()}
            first, last = min(yes), max(yes)
            end = 0
            for i in sorted(yes):
                if yes[i] and not yes.get(i - 1, False):
                    rows.append((case, change, 1, text, end, int(i == first), values[i - 1]))
                    end += 1
                if yes[i] and not yes.get(i + 1, False):
                    rows.append((case, change, 1, text, end, int(i == last), values[i]))
                    end += 1


def main():
    names, data = read("engine_common_break_points_data.csv")
    column = {name: [row[i] for row in data] for i, name in enumerate(names)}
    z = [number(v) for v in column["z"]]
    group = [int(v) for v in column["g"]]
    held = {}
    for case, quantity, _, _, value in read("engine_common_break_points.csv")[1]:
        if case == "7" and quantity in ("5", "6"):
            held[quantity] = number(value)
    values = sorted(set(z))
    rows = []
    for case, law, name, kind, changes, groups in CASES:
        print(f"case {case}: {law}, {kind}, {changes}")
        y = mp.matrix([number(v) for v in column[name]])
        model = Model(z, group, y, law, kind, (held["5"], held["6"]) if groups else None)
        if kind == "slope":
            slope_sets(model, values, rows, case)
        else:
            jump_sets(model, values, rows, case, changes)
    with open(DIR / "engine_common_break_point_interval.csv", "w", newline="\n") as out:
        out.write("case,change,statistic,level,end,open,value\n")
        for row in rows:
            print(" ", *row[:6], mp.nstr(row[6], 12))
            out.write(",".join(str(v) for v in row[:6]) + "," + float(row[6]).hex() + "\n")


if __name__ == "__main__":
    main()
