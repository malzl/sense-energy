"""Reproduce the Part I figures and tables locally, without network access."""

import argparse
import subprocess
import sys
from pathlib import Path

import beds
import cohort
import estate
import figures
import linked
import patterns
import pyarrow as pa
import relationships
import seasons
import weather_inventory
from verify import check


def build(archive, *, draw=True):
    pa.set_cpu_count(3)
    pa.set_io_thread_count(3)
    cohort.calculate()
    estate.audit()
    beds.run(archive)
    weather_inventory.extras()
    weather_inventory.observation_audit()
    weather_inventory.forecasts()
    profiles(draw=draw)


def profiles(*, draw=True):
    d, r, y, h, c, m = linked.daily_context()
    linked.calendar(d, r, y, h, c)
    linked.activity(d, r, y, h, c, m)
    relationships.activity(r)
    relationships.summer(d, r, y, h, c, m["temperature_c"])
    patterns.seasonality(d, y, h, c)
    patterns.weather_screen(d, r, y, h, c, m)
    patterns.summer_weather(r)
    seasons.calculate(d, r, y, h, c, m)
    if draw:
        figures.draw()
    check(artwork=draw)


def descriptive_extensions():
    """Run the Part I analyses separately from any electricity forecast tests."""
    for name in [
        "estate_patterns",
        "activity_matched",
        "site_clusters",
        "context_groups",
        "summer_check",
        "lag_observed",
        "lag_collisions",
        "lag_hourly",
        "lag_activity",
        "grid",
        "pollen",
        "air",
        "verify_extensions",
    ]:
        path = Path(__file__).with_name(name + ".py")
        flags = ["--analyse"] if name == "air" else []
        subprocess.run([sys.executable, str(path), *flags], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--new", type=Path, default=Path.home() / "overleaf-inbox/kh03.zip")
    cli.add_argument(
        "--tables-only", action="store_true", help="Keep existing figure files unchanged."
    )
    cli.add_argument(
        "--extensions",
        action="store_true",
        help="Include the descriptive checks with locally archived CAMS data.",
    )
    cli.add_argument(
        "--profiles-only",
        action="store_true",
        help="Re-use completed cohort, estates, beds and weather inventories.",
    )
    args = cli.parse_args()
    if args.profiles_only:
        profiles(draw=not args.tables_only)
    else:
        build(args.new.expanduser(), draw=not args.tables_only)
    if args.extensions:
        descriptive_extensions()
