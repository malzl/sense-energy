"""Rebuild the briefing PDF and its portable Beamer source archive.

Use --redraw in the research environment to regenerate the vector charts.
The source archive builds offline with two pdfLaTeX passes on the included .tex.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIDES = HERE / "hospital_forecasting_deck.tex"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--redraw", action="store_true", help="Redraw charts from study aggregates."
    )
    if parser.parse_args().redraw:
        analysis = HERE.parents[2] / "code/scripts/hospital_forecast/verification_examples.py"
        subprocess.run([sys.executable, analysis], cwd=HERE, check=True)
        subprocess.run(
            [
                sys.executable,
                analysis.with_name("chronos3_verification.py"),
                "--full-context-leads",
                "1",
                "2",
                "3",
                "7",
                "14",
            ],
            cwd=HERE,
            check=True,
        )
        for script in (
            "figures_design.py",
            "figures_forecast_case.py",
            "figures_point_errors.py",
            "figures_peak_timing.py",
            "figures_verification.py",
            "figures_lead_skill.py",
            "figures_large.py",
            "figures_hierarchy.py",
            "figures_warnings.py",
            "figures_paths.py",
            "figures_accuracy.py",
            "figures_benchmark.py",
            "figures_main_inputs.py",
            "figures_inputs.py",
            "figures_groups.py",
            "figures_results.py",
            "figures_spatial.py",
            "figures_mobility.py",
            "figures_gamma.py",
            "figures_scorecard.py",
            "figures_coherent.py",
            "figures_national.py",
            "figures_explain_benchmark.py",
            "figures_explain_hierarchy.py",
            "figures_explain_inputs.py",
            "figures_weather.py",
            "figures_weather_extremes.py",
            "figures_explain_methods.py",
            "figures_story.py",
            "figures_calibration.py",
            "figures_weather_maps.py",
            "figures_covariate_response.py",
            "figures_attribution.py",
            "figures_combination.py",
            "figures_temporal_blend.py",
            "figures_site_factors.py",
            "figures_finetune.py",
            "figures_drivers_literature.py",
            "figures_drivers_rhythm.py",
            "figures_drivers_plant.py",
            "figures_drivers_activity.py",
            "figures_drivers_weather.py",
            "figures_drivers_estate.py",
            "figures_priors.py",
        ):
            subprocess.run([sys.executable, HERE / script], cwd=HERE, check=True)

    source = SLIDES.read_text()
    # Every chart and value file comes from the slide source, so the two lists cannot drift.
    names = re.findall(r"\\fig\{[^}]*\}\{[^}]*\}\{([^}]*)\}", source)
    charts = [HERE / "figures" / f"{n}.pdf" for n in dict.fromkeys(names)]
    values = [
        HERE / n for n in re.findall(r"\\(?:input|InputIfFileExists)\{([^}]*\.tex)\}", source)
    ]
    missing = [str(p.relative_to(HERE)) for p in [*charts, *values] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing slide inputs: " + ", ".join(missing))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        for item in [SLIDES, *values, *charts]:
            target = work / item.relative_to(HERE)
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(item, target)
        for _ in range(2):
            cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", SLIDES.name]
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout[-3500:])
        pdf_name = SLIDES.with_suffix(".pdf").name
        zip_name = "hospital_forecasting_slides_source.zip"
        with zipfile.ZipFile(work / zip_name, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(HERE / "verification_sources.csv", "verification_sources.csv")
            for item in [SLIDES, *values, *charts]:
                relative = item.relative_to(HERE)
                archive.write(work / relative, relative)
        for name in (pdf_name, zip_name):
            (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
