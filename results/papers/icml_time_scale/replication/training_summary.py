"""Check and report arithmetic on aggregate CRPS tables. Python 3, standard library."""

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = {"Portugal": (27760, 80, 80), "SENSE": (19964, 77, 18)}
FINE, COARSE, CONTROL = "30min_63", "90min_21", "30min_64"


def check(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent summary for {where}")


def read(name, key, size):
    """Retain categorical keys as text and convert all other entries to numbers."""
    fields = ("panel", *key.split())
    data = {panel: {} for panel in PANELS}
    with (HERE / f"training_{name}.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            panel, *index = [row.pop(k) for k in fields]
            numbers = {k: float(v) for k, v in row.items()}
            check(all(map(math.isfinite, numbers.values())), name)
            check(tuple(index) not in data[panel], name)
            for k, v in numbers.items():
                if k.endswith("_lo"):
                    check(v <= numbers[k[:-3] + "_hi"], name)
            data[panel][tuple(index)] = numbers
    check(all(len(rows) == size for rows in data.values()), name)
    return data


def close(values, **calculated):
    for k, v in calculated.items():
        check(math.isclose(v, values[k], abs_tol=1e-8), f"{k} ({v} vs {values[k]})")


def count(n, *values):
    check(all(x.is_integer() and 0 <= x <= n for x in values), "counts")


def gain(reference, alternative):
    return 100 * (1 - alternative / reference)


def interval(row, metric):
    return f"[{row[metric + '_lo']:.2f}, {row[metric + '_hi']:.2f}]"


def matched(panel, scores, pairs, shifts):
    cases, units, groups = PANELS[panel]
    print(f"\n{panel}   {cases:,} unit-days across {units} units in {groups} groups")
    print("Training   Method      CRPS     Bounds across couplings")
    for (training, method), row in scores.items():
        close(row, cases=cases, units=units, groups=groups, seeds=3)
        check(0 < row["lower"] <= row["score"] <= row["upper"], "CRPS bounds")
        if method == "Direct":
            close(row, lower=row["score"], upper=row["score"])
        print(
            f"{training:10} {method:9} {row['score']:6.2f}    "
            f"[{row['lower']:.2f}, {row['upper']:.2f}]"
        )

    print("CRPS reductions relative to Direct (%) and paired 95% intervals")
    for (ref, alt, method), row in pairs.items():
        direct, other = scores[ref, "Direct"]["score"], scores[alt, method]
        g = gain(direct, other["score"])
        reverse = gain(other["score"], direct)
        close(
            row,
            gain_pct=g,
            reverse_gain_pct=reverse,
            gain_floor_pct=gain(direct, other["upper"]),
            gain_ceiling_pct=gain(direct, other["lower"]),
            mae_gain_pct=gain(scores[ref, "Direct"]["mae"], other["mae"]),
        )
        check(row["gain_pct_seed_min"] <= g <= row["gain_pct_seed_max"], "seed range")
        count(units, row["wins"])
        count(groups, row["group_wins"])
        count(row["wins"], row["bounded_wins"])
        count(units - row["wins"], row["bounded_losses"])
        print(f"  {ref} to {alt} {method:9} {g:7.2f} {interval(row, 'gain_pct')}")
        if ref == alt and ref in (COARSE, FINE) and method == "Repeated":
            print(
                f"    28-day interval {interval(row, 'gain_28d_pct')}, "
                f"seed range [{row['gain_pct_seed_min']:.2f}, {row['gain_pct_seed_max']:.2f}], "
                f"MAE reduction {row['mae_gain_pct']:.2f}%"
            )
        if ref == alt == COARSE and method == "Repeated":
            print(
                f"  {ref} Repeated to Direct    {reverse:7.2f} {interval(row, 'reverse_gain_pct')}"
            )

    for (ref, alt), row in shifts.items():
        before, after = [pairs[s, s, "Repeated"] for s in (ref, alt)]
        gaps = [scores[s, "Direct"]["score"] - scores[s, "Repeated"]["score"] for s in (ref, alt)]
        change = scores[alt, "Direct"]["score"] - scores[ref, "Direct"]["score"]
        floor = change - scores[alt, "Repeated"]["upper"] + scores[ref, "Repeated"]["lower"]
        ceiling = change - scores[alt, "Repeated"]["lower"] + scores[ref, "Repeated"]["upper"]
        close(
            row,
            shift_pp=after["gain_pct"] - before["gain_pct"],
            shift_floor_pp=after["gain_floor_pct"] - before["gain_ceiling_pct"],
            shift_ceiling_pp=after["gain_ceiling_pct"] - before["gain_floor_pct"],
            shift_points=gaps[1] - gaps[0],
            shift_points_floor=floor,
            shift_points_ceiling=ceiling,
        )
        # These panels have no ties between the two methods at the unit level.
        switches = row["switches"]
        count(min(after["wins"], units - before["wins"]), switches)
        count(min(before["wins"], units - after["wins"]), row["reverse_switches"])
        close(row, switches=after["wins"] - before["wins"] + row["reverse_switches"])
        count(min(after["group_wins"], groups - before["group_wins"]), row["group_switches"])
        count(switches, row["all_seed_switches"])
        a, b = before["bounded_losses"], after["bounded_wins"]
        check(max(0, a + b - units) <= row["bounded_switches"], "bounded switches")
        count(min(a, b, switches), row["bounded_switches"])
        print(
            f"  {ref} to {alt}    {switches:.0f}/{units} switch from Direct "
            f"to Repeated, {row['bounded_switches']:.0f} under all couplings"
        )
        print(
            f"    Change in score difference {gaps[1] - gaps[0]:.2f} "
            f"{interval(row, 'shift_points')}, bounds [{floor:.2f}, {ceiling:.2f}]"
        )


def factors(panel, rows):
    print("Eleven common blocks   Best factor    Reduction at three vs two and four")
    for (training,), row in rows.items():
        best = min(range(1, 5), key=lambda k: row[f"factor_{k}"])
        g = gain(math.sqrt(row["factor_2"] * row["factor_4"]), row["factor_3"])
        close(row, gain_pct=g)
        units = PANELS[panel][1]
        count(units, row["best_factor_wins"], row["best_three"])
        if best == 3:
            close(row, best_factor_wins=row["best_three"])
        else:
            count(units - row["best_three"], row["best_factor_wins"])
        print(
            f"  {training:10}              {best} ({row['best_factor_wins']:.0f}/{units})"
            f"             {g:6.2f}%"
        )


def exposure(scores, rows, shifts):
    print("Access to training data   Repeated reduction (%) and paired 95% interval")
    gains = {}
    for (arm,), row in rows.items():
        gains[arm] = gain(row["direct"], row["repeated"])
        close(row, gain_pct=gains[arm])
        print(f"  {arm:20}    {gains[arm]:6.2f} {interval(row, 'gain_pct')}")
    for method in ("Direct", "Repeated", "Original"):
        check(
            abs(scores[CONTROL, method]["score"] - rows["disjoint",][method.lower()]) < 0.0001,
            "64-label replication",
        )
    same = gains["full"] - gains["prefix"]
    other = gains["contemporary"] - gains["disjoint"]
    print("Change in reduction (percentage points) and paired 95% interval")
    for name, value in [
        ("full_vs_disjoint", gains["full"] - gains["disjoint"]),
        ("full_vs_prefix", same),
        ("contemporary_vs_disjoint", other),
        ("interaction", same - other),
    ]:
        row = shifts[name,]
        close(row, shift_pp=value)
        print(f"  {name:27} {value:6.2f} {interval(row, 'shift_pp')}")


def main():
    scores = read("summary", "training method", 9)
    pairs = read("pairs", "reference_training alternative_training alternative_method", 10)
    shifts = read("shifts", "reference_training alternative_training", 2)
    by_factor = read("factors", "training", 3)
    arms = read("exposure", "arm", 5)
    contrasts = read("exposure_shifts", "comparison", 4)
    print("Calculations from aggregate scores. Intervals and counts are supplied.")
    for panel in PANELS:
        matched(panel, scores[panel], pairs[panel], shifts[panel])
        factors(panel, by_factor[panel])
        exposure(scores[panel], arms[panel], contrasts[panel])


if __name__ == "__main__":
    main()
