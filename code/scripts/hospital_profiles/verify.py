"""Check agreement across independent stage-one audits and the rendered figures."""

import json

import numpy as np
import pypdfium2 as pdf
from cohort import OUT
from figures import ATTRIBUTION, TITLE, data


def check(*, artwork=True):
    census = json.loads((OUT / "cohort.json").read_text())
    sel = data("selection")
    assert sel.sites.is_monotonic_decreasing
    assert (
        sel.sites.iloc[-1] == census["sites"] == 77
        and sel.meters.iloc[-1] == census["meters"] == 84
    )
    monthly = data("monthly")
    assert monthly.days.sum() == census["dates"] - census["clock_changes"]
    assert monthly.valid_slots.sum() == census["ordinary_length_valid"]
    assert np.isclose(
        (monthly.complete_day_pct * monthly.days * 77 / 100).sum(),
        census["complete_site_days"],
        atol=0.01,
        rtol=0,
    )
    support = data("support")
    case = support.set_index(["period", "lead_day"])
    one = case.loc["test", 1]
    weather = data("weather_cases")
    matching = weather.merge(
        support,
        left_on=["split", "lead_day"],
        right_on=["period", "lead_day"],
        validate="many_to_one",
    )
    assert len(weather) == len(matching) > 0
    for a, b in [
        ("possible_dates", "eligible_dates"),
        ("possible_half_hours", "eligible_slots"),
        ("possible_site_days", "eligible_site_days"),
    ]:
        np.testing.assert_array_equal(matching[a], matching[b])
    tl = data("beds_issue_timeline")
    assert tl.eligible_site_days.sum() == one.eligible_site_days
    assert tl.scored_half_hours.sum() == one.eligible_slots
    assert data("linkage").complete_pairs.eq(data("linkage").complete_import_days).all()
    visit = data("activity").iloc[0]
    bydate = data("activity_calendar")
    v = bydate[bydate.metric == "Visits"]
    assert v.days.sum() == visit.paired_days
    assert v.loc[v.group != "Holiday", "days"].sum() == visit.excluding_holidays
    assert visit.test_overlap == 0 and visit.unique_in_cohort == 23
    assert data("fortnight_profiles").groupby("date").size().eq(48).all()
    assert (
        data("seasonality").days.sum()
        == data("calendar_summary").query("calendar=='Weekday'").days.sum()
    )
    s = data("seasonal_slopes")
    assert s.min_days.min() >= 30 and s.positive.le(s.sites).all()
    r = data("seasonal_repeat")
    assert r.positive_both.add(r.negative_both).le(r.sites).all()
    for prefix in ["seasonal_profiles", "seasonal_slopes", "weather_associations"]:
        t = data(prefix)
        assert t["median"].between(t.lower, t.upper).all()

    if not artwork:
        print("Cohort, linkage and seasonal tables agree.")
        return

    def compact(z):
        return "".join(z.split())

    with pdf.PdfDocument(OUT / "part1.pdf") as doc:
        assert len(doc) == 4
        for i in range(len(doc)):
            text = compact(doc[i].get_textpage().get_text_range())
            assert "Figure" + str(i + 1) in text
            if i == 0:
                assert compact(TITLE) in text
            if i == 1:
                assert compact(ATTRIBUTION) in text
            with pdf.PdfDocument(OUT / f"figure{i + 1}.pdf") as page:
                assert len(page) == 1 and compact(page[0].get_textpage().get_text_range()) == text
    print("Cohort, linkage and seasonal tables agree. Verified all four figure PDFs.")


if __name__ == "__main__":
    check()
