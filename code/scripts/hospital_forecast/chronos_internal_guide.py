"""Generate the source guide for the frozen Chronos-2 hospital forecasts."""

from textwrap import wrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from extended_report import BLUE, GREY, INK, RED, TEAL, end, page
from matplotlib.backends.backend_pdf import PdfPages

from sense_energy.config import study_report_dir

TAG = "https://github.com/amazon-science/chronos-forecasting/blob/v2.3.1/"
SRC = TAG + "src/chronos/"
PAPER = "https://arxiv.org/html/2510.15821v1"
WEIGHTS = "https://huggingface.co/amazon/chronos-2/blob/29ec3766d36d6f73f0696f85560a422f50e8498c/"
QUICKSTART = TAG + "notebooks/chronos-2-quickstart.ipynb"


def source(file, lines):
    return SRC + file + ".py#L" + lines


def section(fig, y, title, body, refs=()):
    fig.text(0.075, y, title, va="top", fontsize=13.2, color=INK, fontweight="bold")
    y -= 0.031
    lines = wrap(body, width=96, break_long_words=False, break_on_hyphens=False)
    for line in lines:
        fig.text(0.075, y, line, va="top", fontsize=10.4, color=INK)
        y -= 0.0186
    y -= 0.004
    for label, url in refs:
        fig.text(0.075, y, label, va="top", fontsize=8.7, color=BLUE, url=url)
        y -= 0.018
    return y - 0.014


def save(pdf, fig, number, y):
    if y < 0.043:
        raise ValueError(f"Page {number} extends past footer ({y:.3f})")
    end(pdf, fig, number)


def scale_page(pdf):
    fig = page(
        "How a meter reading enters Chronos-2", "Model internals  /  NHS electricity forecasting"
    )
    y = section(
        fig,
        0.862,
        "One location and scale per series, per forecast origin",
        "For each channel, the model uses the mean μ and population standard deviation σ of its "
        "non-missing history. It standardises the reading and applies the inverse hyperbolic sine. "
        "Every known future value of that channel uses the same historical μ and σ. At output, "
        "each target uses its own pair to recover meter units.",
        [
            ("Pinned checkpoint configuration", WEIGHTS + "config.json"),
            (
                "Released scaling code · chronos_bolt.py, lines 95–134",
                source("chronos_bolt", "95-L134"),
            ),
        ],
    )
    fig.text(
        0.075,
        y,
        r"$z=\mathrm{asinh}\!\left((x-\mu)/\sigma\right)"
        r"\qquad\quad \widehat{x}_q=\mu+\sigma\,\sinh(\widehat{z}_q)$",
        va="top",
        fontsize=16,
        color=TEAL,
    )
    ax = fig.add_axes([0.14, 0.43, 0.74, 0.19])
    readings = np.linspace(0, 205, 250)
    ax.plot(readings, np.arcsinh((readings - 100) / 20), color=TEAL, lw=2.7)
    marked = np.array([100, 120, 140, 200])
    coords = np.arcsinh((marked - 100) / 20)
    ax.scatter(marked, coords, color=TEAL, s=22, zorder=4)
    for x, val in zip(marked, coords, strict=True):
        ax.annotate(
            f"{val:.2f}",
            (x, val),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
        )
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set(
        xlim=(0, 212),
        ylim=(-2.7, 3.05),
        xlabel="Illustrative half-hour import (kWh)",
        ylabel="Transformed value",
    )
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    y = section(
        fig,
        0.35,
        "What a 10 kWh error costs in transformed space",
        "With μ = 100 kWh and σ = 20 kWh, raising an estimate from 100 to 110 changes z by "
        "0.481. Raising it from 190 to 200 changes z by only 0.103. At a fixed quantile and "
        "error direction, training assigns the second miss about one fifth as much loss. "
        "Around the mean the transform is nearly linear. Far from the mean it compresses both tails. "
        "This algebra illustrates a reason to check error on extremes. It cannot establish the sign "
        "of hospital peak bias.",
    )
    y = section(
        fig,
        y,
        "Boundary cases",
        "The scaler calculates moments in float32, substitutes 0 and 1 for an entirely missing "
        "history and sets exactly zero σ to 0.00001. It uses the arithmetic mean and standard "
        "deviation, so a large observed spike can change the centre and scale of every reading.",
        [("Technical report · equations 1 and 5", PAPER + "#S3")],
    )
    save(pdf, fig, 1, y)


def architecture_page(pdf):
    fig = page("What the transformer can see", "Architecture  /  Checkpoint and release")
    y = section(
        fig,
        0.862,
        "A 24-hour day contains three input patches",
        "The half-hourly benchmark supplies 672 load readings, which form 42 non-overlapping "
        "patches of 16. The model joins 16 relative time coordinates, 16 transformed values and "
        "16 availability indicators into each 48-number input. A residual MLP projects it to "
        "768 dimensions. Entirely missing historical patches are masked as attention keys. A learned "
        "register token sits between the history and future patches. The time coordinates count from "
        "the origin in units of 1/8192. Giving the model hours or bank holidays requires additional "
        "information about the calendar.",
        [
            ("Patch construction · model.py, lines 392–516", source("chronos2/model", "392-L516")),
            (
                "Register and output tokens · model.py, lines 596–635",
                source("chronos2/model", "596-L635"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "Twelve blocks exchange information in time and across channels",
        "In each block, bidirectional time attention connects the patches of one channel and uses "
        "rotary positional embeddings. At each patch position, group attention connects channels "
        "with the same group ID. It omits positional embeddings along the channel axis. A feed-forward "
        "layer follows. The released base model has 12 heads, a 768-dimensional representation, "
        "3,072 feed-forward units and approximately 120 million parameters. Future target values "
        "are masked. Future tokens can still exchange the available calendar and weather information.",
        [
            (
                "Time and group attention · layers.py, lines 339–412",
                source("chronos2/layers", "339-L412"),
            ),
            (
                "Group mask and encoder order · model.py, lines 48–145",
                source("chronos2/model", "48-L145"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "What a group means for a hospital",
        "A single target in each item keeps hospitals independent. Several targets or covariates "
        "within one item share information even when cross_learning=False. Enabling cross_learning "
        "sets every group ID in that inference batch to the same value. Then another hospital can "
        "change a forecast, and batch boundaries affect the answer. A spatial comparison needs "
        "groups fixed by origin and membership, with every input available at the same issue time. "
        "Geography has to enter through the choice of peers or inputs. With a single target, the "
        "preprocessor encodes categorical inputs by smoothed per-item historical target means by "
        "default. Unseen categories receive the item mean. With multiple targets it uses ordinal codes.",
        [
            (
                "Dataset grouping · dataset.py, lines 244–274",
                source("chronos2/dataset", "244-L274"),
            ),
            (
                "Cross-learning switch · pipeline.py, lines 628–646",
                source("chronos2/pipeline", "628-L646"),
            ),
            (
                "Categorical preprocessing · preprocess.py, lines 319–367 and 415",
                source("chronos2/preprocess", "319-L415"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "Reading attention weights",
        "The low-level model can return time and group attention matrices per layer. Its eager "
        "attention path exposes weights when requested. These weights describe mixing inside a "
        "block. Perturbing one as-issued input and reforecasting measures the change in predicted kWh.",
        [
            (
                "Attention computation · layers.py, lines 212–319",
                source("chronos2/layers", "212-L319"),
            )
        ],
    )
    save(pdf, fig, 2, y)


def quantile_page(pdf):
    fig = page(
        "Which forecast distribution is scored?", "Quantile head  /  Probability and calibration"
    )
    y = section(
        fig,
        0.862,
        "Twenty-one learned output levels for every future step",
        "A residual head projects each future patch to 16 × 21 numbers. Each level has its "
        "own output coordinate. Write e = z − predicted z. For level q, pinball loss is "
        "q × max(e, 0) + (1 − q) × max(−e, 0). The released loss doubles this quantity, zeros "
        "missing targets and known future inputs, averages over horizon, sums across levels, "
        "then averages across input rows. The model applies sinh and the target scale to each "
        "output separately. A monotone inverse transform preserves quantiles.",
        [
            ("Training objective · model.py, lines 518–568", source("chronos2/model", "518-L568")),
            (
                "Prediction head and inverse · model.py, lines 727–772",
                source("chronos2/model", "727-L772"),
            ),
        ],
    )
    ax = fig.add_axes([0.20, y - 0.09, 0.67, 0.075])
    native = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
    archive = np.array([0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95])
    for row, levels, colour in [(1, native, TEAL), (0, archive, RED)]:
        ax.hlines(row, 0, 1, color="#dce4e7", lw=1)
        ax.scatter(levels, np.full(len(levels), row), color=colour, s=23, zorder=2)
    ax.set(
        xlim=(-0.012, 1.012),
        ylim=(-0.45, 1.45),
        yticks=[0, 1],
        yticklabels=["Archive", "Checkpoint"],
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xticklabels=["0%", "25%", "50%", "75%", "100%"],
    )
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    y = section(
        fig,
        y - 0.148,
        "The API returns marginal quantiles and a median",
        "predict() emits the entire trained grid. predict_quantiles() selects native columns directly. "
        "Other requested levels are linearly interpolated in original units and values outside the "
        "trained 1–99% range inherit the closest endpoint. The secondary array called mean is the "
        "native median, also used in the dataframe point column. Estimating expected energy under "
        "asymmetry requires integration under a specified distribution. Quantile outputs can cross.",
        [
            (
                "Quantile selection and point output · pipeline.py, lines 790–820",
                source("chronos2/pipeline", "790-L820"),
            ),
            (
                "Interpolation and constant ends · utils.py, lines 89–133",
                source("utils", "89-L133"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "What the published metric represents",
        "The original hospital archive keeps 13 native levels from 5% to 95%. Its CRPS integrates "
        "twice the pinball loss exactly for a piecewise-linear quantile function with constant tails. "
        "This reconstruction puts 5% probability at each endpoint when the adjacent quantiles differ. "
        "Saving 1% and 99% gives both tails another observed model output. Each half-hour still has a "
        "separate marginal distribution. Trust totals and peak timing require a dependence model.",
    )
    y = section(
        fig,
        y,
        "How to interpret an asinh switch",
        "Changing the scaler on frozen weights alters both the input coordinates and the inverse "
        "used on all 21 outputs. That intervention tests sensitivity of this checkpoint. Attributing "
        "an accuracy difference to the pretraining transform itself would require otherwise matched "
        "training runs with and without the transform.",
    )
    save(pdf, fig, 3, y)


def forecast_page(pdf):
    fig = page(
        "Constructing a forecast at its issue time", "Inference  /  Inputs, horizons and grouping"
    )
    y = section(
        fig,
        0.862,
        "Supply the forecast vintage",
        "predict_df() accepts long-form history, an ID, a regular timestamp and one or more targets. "
        "Extra columns in history are covariates. Matching columns supplied in future_df are "
        "known-future inputs. The NumPy/Torch API accepts a batch × variates × time tensor or a "
        "list of items with target, past_covariates and future_covariates. A future covariate needs "
        "its corresponding history for scaling. Batch size counts target and covariate channels. "
        "The quickstart illustrates historical footfall and scheduled promotions on retail data, "
        "and issued load and renewables forecasts for energy prices.",
        [
            ("Official quickstart · univariate, covariate and joint examples", QUICKSTART),
            (
                "Dataframe and verification inputs · pipeline.py, lines 822–965",
                source("chronos2/pipeline", "822-L965"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "A lead day and the model horizon have different clocks",
        "The checkpoint accepts up to 8,192 historical steps and directly produces up to 64 × 16 = "
        "1,024 future steps. At 30 minutes these span about 171 and 21 days respectively. The "
        "hospital study issues at 16:30 London time, using an interval starting at 16:00 as the last "
        "meter value. It predicts the gap plus the full target day and keeps that local day, including "
        "46- and 50-slot clock changes. The fixed-target D1, D2, D3, D7 and D14 comparisons all "
        "fall inside the direct horizon. Requesting more output patches changes the inputs to "
        "bidirectional attention, so taking a prefix of a longer call can change early predictions.",
        [
            (
                "One-pass patch limit · pipeline.py, lines 80–98 and 656–718",
                source("chronos2/pipeline", "656-L718"),
            )
        ],
    )
    y = section(
        fig,
        y,
        "Beyond 1,024 steps the default path becomes recursive",
        "The package warns and continues unless limit_prediction_length=True. For each further "
        "block, it extends copies of the context with the previous block’s 10th through 90th "
        "percentiles in 10-point steps. Available future covariates replace predicted values of "
        "those channels. Each of the nine continuations yields 21 conditional outputs. The code "
        "combines these 189 values per channel and step with weights derived from the spacing of "
        "both quantile grids and returns marginal weighted quantiles. The branches share ranks "
        "over a block. This approximation supplies neither a fitted copula nor sampled trust paths.",
        [
            (
                "Branch construction and weighting · pipeline.py, lines 384–466",
                source("chronos2/pipeline", "384-L466"),
            ),
            (
                "Limits and defaults · pipeline.py, lines 576–610",
                source("chronos2/pipeline", "576-L610"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "Feature engineering under channel-wise normalisation",
        "Subtracting a constant and dividing by a positive constant leaves a nonconstant channel’s "
        "standardised z values invariant up to rounding. Thresholding a temperature path into degree "
        "hours, adding a lag or changing a weather regime alters its shape. A site-estate label "
        "repeated as a constant numeric channel centres to zero. Estate-stratified error estimates or "
        "peer group membership retain that static distinction. A 0/1 holiday flag that first switches "
        "on in the forecast maps to asinh(1/0.00001) = 12.21 after an all-zero context.",
    )
    save(pdf, fig, 4, y)


def training_page(pdf):
    fig = page(
        "Pretraining, adaptation and provenance", "Evidence  /  Original report and released API"
    )
    y = section(
        fig,
        0.862,
        "What the original study trained",
        "The authors used selected real univariate sources plus series generated with seasonal, trend "
        "and irregular components or temporal causal models. They generated multivariate and covariate "
        "training examples synthetically, including instantaneous and lagged associations. They first "
        "trained with a 2,048-step context, then extended training to 8,192 and increased the output "
        "patch budget. The paper compares a 28M model, a synthetic-only model and a shorter-context "
        "base. Those are research ablations. The pinned hospital run loads the released 120M base.",
        [
            ("Original report · training schedule and objective", PAPER + "#S3.SS3"),
            ("Training sources and generators · sections 4.1–4.2", PAPER + "#S4"),
            ("Architecture and pretraining ablations · section 5.4", PAPER + "#S5.SS4"),
        ],
    )
    y = section(
        fig,
        y,
        "What can be said about UK hospitals",
        "Appendix A lists 5,560 London Smart Meter series at half-hourly and daily frequencies and "
        "100,000 Buildings 900K series at hourly and daily frequencies. Electricity is also listed. "
        "The appendix does not identify this NHS panel. Paper wording can describe a frozen checkpoint "
        "evaluated on hospital meters without local fitting. A categorical claim about zero overlap "
        "would require meter-level provenance from the constituent corpora. Appendix B reports other "
        "benchmark metrics and energy and retail tasks. Those tasks address external forecasting "
        "performance and supply no hospital-specific calibration evidence.",
        [
            ("Original report · Appendix A, Table 6, real pretraining sources", PAPER + "#A1.T6"),
            ("Original report · Appendix B, external benchmark results", PAPER + "#A2"),
            ("Official model card at the study revision", WEIGHTS + "README.md"),
        ],
    )
    y = section(
        fig,
        y,
        "What fit() would change",
        "The library trains a copy of the pipeline using full fine-tuning or low-rank adapters "
        "(LoRA). The dataset samples training origins and evaluates the last forecast window of "
        "each validation series. With validation inputs the trainer can select by evaluation loss. "
        "A local adaptation experiment needs training and validation cutoffs that precede the test, "
        "and entirely separate trusts when evaluating transfer. During fitting the dataset slices "
        "known covariates from the same historical series as the targets. An issue-vintage weather "
        "experiment needs properly constructed origin-specific inputs for that step.",
        [
            (
                "Fine-tuning and validation selection · pipeline.py, lines 99–314",
                source("chronos2/pipeline", "99-L314"),
            ),
            (
                "Training and validation origins · dataset.py, lines 182–242",
                source("chronos2/dataset", "182-L242"),
            ),
        ],
    )
    y = section(
        fig,
        y,
        "What embed() returns",
        "The tensor API returns embeddings per variate and the context location and scale. The token "
        "axis contains the history patches, register and one masked forecast patch. A second-stage "
        "model can use embeddings computed at each origin. Its supervised training and calibration "
        "belong before the evaluation period, with out-of-sample residuals for learning corrections.",
        [
            (
                "Embeddings and indexing · pipeline.py, lines 1067–1144",
                source("chronos2/pipeline", "1067-L1144"),
            )
        ],
    )
    save(pdf, fig, 5, y)


def study_page(pdf):
    fig = page(
        "Reading the hospital benchmark", "Study implementation  /  Source map and interpretation"
    )
    y = section(
        fig,
        0.862,
        "Inputs and missingness",
        "design.py line 91 fills gaps from recent readings for up to two intervals, then from the "
        "same interval one week earlier, then by forward fill and finally zero. windows.py line 44 "
        "takes the last 672 completed readings. The normaliser sees those filled values as observed. "
        "The original-read flag still governs outcome scoring and forecast eligibility. A sparse "
        "meter-history sensitivity can pass genuine NaNs and retain the same scoring set. Numeric "
        "covariates include cyclic calendar features, issued temperature and, in the linked panel, "
        "lagged visits and traffic features. Missing activity features receive their historical centre.",
    )
    y = section(
        fig,
        y,
        "Rearrangement and nonnegative import",
        "foundation.py line 80 requests specific levels from the frozen model in GPU bfloat16 "
        "autocast. The distribution writer sorts the requested values across levels and windows.py "
        "line 70 floors negative forecasts at zero. The point-only writer takes the univariate "
        "median and applies the same floor. If heads cross, the rearranged distribution’s median "
        "can differ from the separately saved point median. The archive alone cannot recover the "
        "original crossings. A fair comparison of 13 versus 21 heads should keep the common sorted "
        "grid and the crossing correction explicit.",
    )
    y = section(
        fig,
        y,
        "Calibration and coincident peaks",
        "uncertainty.py line 65 specifies the CRPS reconstruction. copula.py line 71 maps simulated "
        "ranks to each site’s stored grid. With the original archive, high ranks beyond 0.95 yield "
        "the same site-level forecast for a given step. Dependence then determines how often extremes "
        "coincide across a trust. Report marginal CRPS, interval width and separate lower and upper "
        "miss rates by lead and regime. For peaks, assess the magnitude and timing after summing each "
        "joint trajectory. A percentile of summed loads and a sum of site percentiles answer different "
        "questions.",
    )
    y = section(
        fig,
        y,
        "Source versions and scope",
        "The locally cached configuration matched the public model revision "
        "29ec3766d36d6f73f0696f85560a422f50e8498c. All 16 installed Python "
        "source files in the chronos package matched the official v2.3.1 archive byte for byte. "
        "This guide traces the release, its manual, and the original hospital replay. Numerical "
        "examples on page 1 are illustrative. Hospital performance requires evaluation on the "
        "held-out observations.",
        [
            (
                "Official software release · v2.3.1",
                "https://github.com/amazon-science/chronos-forecasting/releases/tag/v2.3.1",
            ),
            ("Original paper · Ansari and colleagues (2025)", PAPER),
            ("Official notebook · data preparation, inference and fine-tuning", QUICKSTART),
        ],
    )
    save(pdf, fig, 6, y)


if __name__ == "__main__":
    export_dir = study_report_dir("hospital_forecast")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    with PdfPages(
        export_dir / "chronos2_source_guide.pdf",
        metadata={"Title": "Inside Chronos-2 for NHS hospital electricity forecasting"},
    ) as pdf:
        for draw in (
            scale_page,
            architecture_page,
            quantile_page,
            forecast_page,
            training_page,
            study_page,
        ):
            draw(pdf)
