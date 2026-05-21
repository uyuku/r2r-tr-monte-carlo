"""
monte_carlo_r2r_turkey.py
=========================
Stochastic Monte Carlo Simulation of Right-to-Repair (R2R) Policy Impact
on CO2-eq Emissions and E-Waste Generation in the Turkish Smartphone Market.

Course   : CEV 313 – Sustainability, Hacettepe University
Authors  : Emre Al, Eren Ügünük, Necdet Ömer BARUT, Boran
Reference: Schomberg et al. (2023); Ozturkcan (2023); Statista (2023)
License  : MIT

Methodology
-----------
Static LCA equations are extended into a stochastic framework via Monte Carlo
simulation (N=2,000 iterations, 10-year horizon). Device lifespans are drawn
from truncated normal distributions, adoption follows a logistic curve, and
repair penalties are applied probabilistically. Outputs include median
trajectories with 95% credible intervals.
"""

# ==============================================================================
# IMPORTS
# ==============================================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ==============================================================================
# SECTION 1 — SIMULATION PARAMETERS
# All values are sourced from peer-reviewed literature or official statistics.
# Modify this block to recalibrate the model for other markets.
# ==============================================================================

# --- Market Scale ---
TOTAL_USERS: int = 80_000_000        # Active smartphone users, Turkey (Statista, 2023)
SIM_YEARS: int   = 10                # Projection horizon (years)

# --- Monte Carlo Settings ---
N_ITERATIONS: int = 2_000            # Number of MC iterations (≥2000 for stable KDE)
N_COHORT: int     = 8_000            # Synthetic cohort size per iteration per year
                                     # (represents fleet lifespan variability)

# --- Lifespan Distributions (Normal, truncated at 0.3 yr minimum) ---
#     Source: Schomberg et al. (2023), calibrated to Turkish market
BASELINE_LIFESPAN_MEAN: float = 2.5  # years — status quo, no R2R
BASELINE_LIFESPAN_STD:  float = 0.5
R2R_LIFESPAN_MEAN:      float = 4.5  # years — post R2R / modular devices
R2R_LIFESPAN_STD:       float = 0.8
LIFESPAN_MIN:           float = 0.3  # hard floor to prevent division by zero

# --- Emission Factors (kg CO2-eq / device) ---
#     Source: Schomberg et al. (2023), cradle-to-grave LCA, mid-range smartphone
BASELINE_EMISSION:       float = 58.0   # conventional device, 2.5-yr lifespan
R2R_BASE_EMISSION:       float = 34.8   # modular device, inherently lower GWP
REPAIR_CO2_PENALTY:      float = 3.5    # battery + screen replacement penalty
REPAIR_YEAR_THRESHOLD:   float = 3.0    # devices surviving beyond this get penalised

# --- Device Mass (kg) ---
BASELINE_MASS:           float = 0.185  # average smartphone mass
REPAIR_MASS_PENALTY:     float = 0.06   # spare-part mass entering waste stream

# --- Sigmoid Adoption Curve ---
# Calibrated analytically so that f(year=1) ≈ 0.10, f(year=10) ≈ 0.90.
# Derivation: solving 1/(1+exp(-k*(t-t0))) = p for two boundary conditions
#   gives t0 = (1+10)/2 = 5.5  and  k = ln(9) / ((10-1)/2) = ln(9)/4.5 ≈ 0.488
SIGMOID_K:  float = np.log(9) / 4.5   # logistic growth rate
SIGMOID_T0: float = 5.5               # inflection point (year at which adoption = 50%)


# ==============================================================================
# SECTION 2 — HELPER / UTILITY FUNCTIONS
# ==============================================================================

def sigmoid_adoption(year: float,
                     k:    float = SIGMOID_K,
                     t0:   float = SIGMOID_T0) -> float:
    """
    Return the R2R market adoption fraction for a given simulation year,
    using a logistic (sigmoid) function.

    The function is analytically calibrated so that:
        sigmoid_adoption(1)  ≈ 0.10  (10% of market on R2R devices)
        sigmoid_adoption(10) ≈ 0.90  (90% of market on R2R devices)

    Parameters
    ----------
    year : float  Simulation year (1-indexed).
    k    : float  Logistic growth rate.
    t0   : float  Inflection midpoint (year at which adoption = 50%).

    Returns
    -------
    float  Adoption fraction in (0, 1).
    """
    return 1.0 / (1.0 + np.exp(-k * (year - t0)))


def sample_lifespans(mean: float,
                     std:  float,
                     n:    int,
                     floor: float = LIFESPAN_MIN) -> np.ndarray:
    """
    Sample device lifespans from a normal distribution truncated at `floor`.

    Using a truncated normal avoids physically impossible negative lifespans
    and prevents division-by-zero in replacement rate calculations.

    Parameters
    ----------
    mean  : float  Mean lifespan (years).
    std   : float  Standard deviation (years).
    n     : int    Number of devices to sample.
    floor : float  Minimum allowable lifespan (years).

    Returns
    -------
    np.ndarray  Array of shape (n,) with sampled lifespans.
    """
    # Draw from standard normal, shift/scale, clip below
    raw = np.random.normal(loc=mean, scale=std, size=n)
    return np.clip(raw, a_min=floor, a_max=None)


def annual_segment_metrics(n_users:          int,
                           lifespans:         np.ndarray,
                           emission_factor:   float,
                           device_mass:       float,
                           co2_penalty:       float = 0.0,
                           mass_penalty:      float = 0.0,
                           repair_threshold:  float = REPAIR_YEAR_THRESHOLD
                           ) -> dict:
    """
    Compute aggregate annual CO2-eq emissions and e-waste for one user segment.

    Approach
    --------
    Each device in the synthetic cohort contributes a replacement event at
    rate (1 / lifespan) per year.  The cohort mean replacement rate is then
    scaled up to the full segment population.  Repair penalties are applied
    to the fraction of the cohort whose sampled lifespan exceeds the threshold.

    Parameters
    ----------
    n_users          : int      Active users in this segment this year.
    lifespans        : ndarray  Sampled lifespans from N_COHORT synthetic devices.
    emission_factor  : float    Base CO2-eq per replacement event (kg).
    device_mass      : float    Base device mass (kg).
    co2_penalty      : float    Additional CO2-eq for repair events (kg).
    mass_penalty     : float    Additional mass for repair component waste (kg).
    repair_threshold : float    Lifespan threshold that triggers repair penalty.

    Returns
    -------
    dict with:
        'co2_Mt'         : float  Annual CO2-eq in megatonnes.
        'ewaste_tonnes'  : float  Annual e-waste in tonnes.
    """
    if n_users == 0:
        return {"co2_Mt": 0.0, "ewaste_tonnes": 0.0}

    # Annual replacement rate per device = 1 / lifespan (fleet average)
    mean_replacement_rate = np.mean(1.0 / lifespans)

    # Number of device replacements across the segment this year
    replacements = n_users * mean_replacement_rate

    # Fraction of cohort that survived beyond repair threshold
    # These devices incur a penalty for battery / screen replacement
    repair_fraction = np.mean(lifespans > repair_threshold)

    # Effective per-device emission including weighted repair penalty
    effective_co2  = emission_factor + repair_fraction * co2_penalty

    # Effective per-device mass including repair component waste
    effective_mass = device_mass + repair_fraction * mass_penalty

    # Aggregate annual totals (convert kg → Mt / kg → tonnes)
    annual_co2_kg    = replacements * effective_co2
    annual_ewaste_kg = replacements * effective_mass

    return {
        "co2_Mt":        annual_co2_kg  / 1e9,   # kg → megatonnes
        "ewaste_tonnes": annual_ewaste_kg / 1e3,  # kg → tonnes
    }


# ==============================================================================
# SECTION 3 — MONTE CARLO ENGINE
# ==============================================================================

def run_simulation() -> tuple:
    """
    Execute the full Monte Carlo simulation for both scenarios across all years.

    Scenario Definitions
    --------------------
    BASELINE : All 80 M users remain on conventional (non-repairable) devices
               for the entire 10-year horizon.  Provides the counterfactual.

    R2R      : Each year, a sigmoid-determined fraction of users transitions
               to modular/repairable devices.  The remaining users stay on
               the baseline.  Totals are the sum of both sub-segments.

    Returns
    -------
    Tuple of two DataFrames (df_baseline, df_r2r), each with columns:
        ['iteration', 'year', 'co2_Mt', 'ewaste_tonnes']
    """
    years = np.arange(1, SIM_YEARS + 1)

    # Pre-compute deterministic adoption fractions (same for every iteration)
    adoption_by_year = {yr: sigmoid_adoption(yr) for yr in years}

    baseline_records = []
    r2r_records      = []

    print(f"\nStarting Monte Carlo simulation: {N_ITERATIONS} iterations x {SIM_YEARS} years")
    print(f"Cohort size per sample: {N_COHORT:,} devices\n")

    for it in range(N_ITERATIONS):

        for yr in years:

            adoption = adoption_by_year[yr]
            r2r_users      = int(TOTAL_USERS * adoption)
            baseline_users = TOTAL_USERS - r2r_users   # still on conventional

            # ---- BASELINE SCENARIO: 100% conventional users ----
            bl_lifespans = sample_lifespans(
                BASELINE_LIFESPAN_MEAN,
                BASELINE_LIFESPAN_STD,
                N_COHORT
            )
            bl_full = annual_segment_metrics(
                n_users        = TOTAL_USERS,
                lifespans      = bl_lifespans,
                emission_factor= BASELINE_EMISSION,
                device_mass    = BASELINE_MASS,
            )

            # ---- R2R SCENARIO: mixed population ----

            # Sub-segment A: users still on conventional devices
            if baseline_users > 0:
                bl_sub_lifespans = sample_lifespans(
                    BASELINE_LIFESPAN_MEAN,
                    BASELINE_LIFESPAN_STD,
                    N_COHORT
                )
                sub_bl = annual_segment_metrics(
                    n_users        = baseline_users,
                    lifespans      = bl_sub_lifespans,
                    emission_factor= BASELINE_EMISSION,
                    device_mass    = BASELINE_MASS,
                )
            else:
                sub_bl = {"co2_Mt": 0.0, "ewaste_tonnes": 0.0}

            # Sub-segment B: users on R2R / modular devices (with repair penalty)
            if r2r_users > 0:
                r2r_lifespans = sample_lifespans(
                    R2R_LIFESPAN_MEAN,
                    R2R_LIFESPAN_STD,
                    N_COHORT
                )
                sub_r2r = annual_segment_metrics(
                    n_users         = r2r_users,
                    lifespans       = r2r_lifespans,
                    emission_factor = R2R_BASE_EMISSION,
                    device_mass     = BASELINE_MASS,
                    co2_penalty     = REPAIR_CO2_PENALTY,
                    mass_penalty    = REPAIR_MASS_PENALTY,
                    repair_threshold= REPAIR_YEAR_THRESHOLD,
                )
            else:
                sub_r2r = {"co2_Mt": 0.0, "ewaste_tonnes": 0.0}

            # Combine R2R scenario sub-segments
            r2r_total_co2    = sub_bl["co2_Mt"]        + sub_r2r["co2_Mt"]
            r2r_total_ewaste = sub_bl["ewaste_tonnes"]  + sub_r2r["ewaste_tonnes"]

            baseline_records.append({
                "iteration":     it,
                "year":          yr,
                "co2_Mt":        bl_full["co2_Mt"],
                "ewaste_tonnes": bl_full["ewaste_tonnes"],
            })
            r2r_records.append({
                "iteration":     it,
                "year":          yr,
                "co2_Mt":        r2r_total_co2,
                "ewaste_tonnes": r2r_total_ewaste,
            })

        # Progress logging every 500 iterations
        if (it + 1) % 500 == 0:
            print(f"  [{it + 1:>5}/{N_ITERATIONS}] iterations complete")

    df_baseline = pd.DataFrame(baseline_records)
    df_r2r      = pd.DataFrame(r2r_records)
    print("\nSimulation complete.\n")
    return df_baseline, df_r2r


# ==============================================================================
# SECTION 4 — POST-PROCESSING: CUMULATIVE E-WASTE DIVERTED
# ==============================================================================

def compute_cumulative_diversion(df_baseline: pd.DataFrame,
                                  df_r2r:      pd.DataFrame) -> pd.DataFrame:
    """
    Compute the cumulative e-waste diverted (tonnes) for each iteration.

    Diversion in year t = baseline_ewaste(t) - r2r_ewaste(t)
    Cumulative diversion = sum of annual diversions from year 1 to t.

    Parameters
    ----------
    df_baseline : DataFrame  Baseline scenario results.
    df_r2r      : DataFrame  R2R scenario results.

    Returns
    -------
    DataFrame with columns ['iteration', 'year', 'cumulative_diverted_tonnes'].
    """
    # Merge on iteration + year to align records
    merged = pd.merge(
        df_baseline[["iteration", "year", "ewaste_tonnes"]],
        df_r2r[["iteration", "year", "ewaste_tonnes"]],
        on=["iteration", "year"],
        suffixes=("_bl", "_r2r")
    )
    # Annual diversion
    merged["annual_diverted"] = merged["ewaste_tonnes_bl"] - merged["ewaste_tonnes_r2r"]
    # Cumulative sum within each iteration
    merged = merged.sort_values(["iteration", "year"])
    merged["cumulative_diverted"] = merged.groupby("iteration")["annual_diverted"].cumsum()

    return merged[["iteration", "year", "cumulative_diverted"]]


def summarise_by_year(df: pd.DataFrame,
                      value_col: str,
                      quantiles: tuple = (0.025, 0.5, 0.975)) -> pd.DataFrame:
    """
    Aggregate MC output by year using specified quantiles.

    Parameters
    ----------
    df         : DataFrame  Must contain 'year' and `value_col`.
    value_col  : str        Column to aggregate.
    quantiles  : tuple      Lower, median, upper quantiles.

    Returns
    -------
    DataFrame with columns ['year', 'q025', 'median', 'q975'].
    """
    summary = (
        df.groupby("year")[value_col]
        .quantile(list(quantiles))
        .unstack()
        .reset_index()
    )
    summary.columns = ["year", "q025", "median", "q975"]
    return summary


# ==============================================================================
# SECTION 5 — VISUALISATION
# ==============================================================================

# --- Global style settings (academic / publication quality) ---
try:
    plt.style.use("seaborn-v0_8-whitegrid")   # matplotlib >= 3.6
except OSError:
    plt.style.use("seaborn-whitegrid")         # matplotlib < 3.6

PALETTE = {
    "baseline": "#D62728",   # red  — conventional / status quo
    "r2r":      "#1F77B4",   # blue — R2R / modular scenario
    "divert":   "#2CA02C",   # green — diverted e-waste
}

FONT_TITLE  = {"fontsize": 13, "fontweight": "bold", "pad": 10}
FONT_LABEL  = {"fontsize": 11}
FONT_LEGEND = {"fontsize": 10}


def plot_cumulative_ewaste(df_cumulative: pd.DataFrame,
                           adoption_curve: dict,
                           save_path: str = "fig1_cumulative_ewaste_diverted.png") -> None:
    """
    Figure 1 — Cumulative E-Waste Diverted over the 10-Year Horizon.

    Displays the median trajectory with a shaded 95% credible interval
    (2.5th–97.5th percentile across MC iterations). A secondary axis shows
    the R2R market adoption fraction for context.

    Parameters
    ----------
    df_cumulative : DataFrame  Output of compute_cumulative_diversion().
    adoption_curve: dict       {year: adoption_fraction} mapping.
    save_path     : str        File path for the saved figure.
    """
    # Aggregate cumulative diversion statistics
    summary = summarise_by_year(df_cumulative, "cumulative_diverted")

    # Convert tonnes → kilotonnes for cleaner axis labels
    for col in ["q025", "median", "q975"]:
        summary[col] = summary[col] / 1e3   # tonnes → kilotonnes

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # --- Primary axis: cumulative e-waste diverted ---
    ax1.fill_between(
        summary["year"],
        summary["q025"],
        summary["q975"],
        alpha=0.20,
        color=PALETTE["divert"],
        label="95% Credible Interval"
    )
    ax1.plot(
        summary["year"],
        summary["median"],
        color=PALETTE["divert"],
        linewidth=2.5,
        marker="o",
        markersize=6,
        zorder=5,
        label="Median Cumulative Diversion"
    )

    # Annotate final year value
    final_row = summary[summary["year"] == SIM_YEARS].iloc[0]
    ax1.annotate(
        f"{final_row['median']:,.1f} kt\n(median, yr {SIM_YEARS})",
        xy=(SIM_YEARS, final_row["median"]),
        xytext=(SIM_YEARS - 1.8, final_row["median"] * 0.88),
        arrowprops=dict(arrowstyle="->", color="grey", lw=1.2),
        fontsize=9.5, color="grey"
    )

    ax1.set_xlabel("Simulation Year", **FONT_LABEL)
    ax1.set_ylabel("Cumulative E-Waste Diverted (kilotonnes)", **FONT_LABEL)
    ax1.set_xlim(1, SIM_YEARS)
    ax1.set_xticks(range(1, SIM_YEARS + 1))
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # --- Secondary axis: adoption fraction ---
    ax2 = ax1.twinx()
    years = list(adoption_curve.keys())
    fracs = [adoption_curve[yr] * 100 for yr in years]   # → percentage
    ax2.plot(
        years, fracs,
        color="grey",
        linewidth=1.5,
        linestyle="--",
        alpha=0.7,
        label="R2R Market Adoption (%)"
    )
    ax2.set_ylabel("R2R Market Adoption (%)", fontsize=10, color="grey")
    ax2.tick_params(axis="y", labelcolor="grey")
    ax2.set_ylim(0, 105)

    # Combined legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    patch_adopt = mpatches.Patch(color="grey", alpha=0.7, label="R2R Market Adoption (%)")
    ax1.legend(
        handles1 + [patch_adopt],
        labels1  + ["R2R Market Adoption (%)"],
        loc="upper left",
        **FONT_LEGEND
    )

    ax1.set_title(
        "Figure 1 — Cumulative E-Waste Diverted from Informal Disposal\n"
        "Under R2R Policy Transition (Turkey, 10-Year Monte Carlo Projection)",
        **FONT_TITLE
    )

    # Source footnote
    fig.text(
        0.01, -0.01,
        "Sources: Schomberg et al. (2023); Statista (2023). "
        f"N = {N_ITERATIONS:,} MC iterations. Shaded region = 95% CI.",
        fontsize=8, color="dimgrey", style="italic"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {save_path}")
    plt.close()


def plot_co2_distributions(df_baseline: pd.DataFrame,
                            df_r2r:      pd.DataFrame,
                            focus_years: tuple = (1, 5, 10),
                            save_path:   str = "fig2_co2_emission_distributions.png"
                            ) -> None:
    """
    Figure 2 — KDE Distributions of Annual CO2-eq Emissions (Baseline vs R2R).

    Shows how the stochastic spread of annual emissions evolves across three
    representative years (1, 5, 10), illustrating the progressive divergence
    between scenarios as R2R adoption grows.

    Parameters
    ----------
    df_baseline : DataFrame  Baseline scenario results.
    df_r2r      : DataFrame  R2R scenario results.
    focus_years : tuple      Years to plot (should be subset of 1..SIM_YEARS).
    save_path   : str        Output file path.
    """
    n_panels = len(focus_years)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), sharey=False)
    if n_panels == 1:
        axes = [axes]

    for ax, yr in zip(axes, focus_years):

        bl_data = df_baseline.loc[df_baseline["year"] == yr, "co2_Mt"].values
        r2r_data = df_r2r.loc[df_r2r["year"]      == yr, "co2_Mt"].values

        # KDE plots
        sns.kdeplot(
            bl_data, ax=ax,
            color=PALETTE["baseline"],
            fill=True, alpha=0.35,
            linewidth=2.0,
            label="Baseline (No R2R)"
        )
        sns.kdeplot(
            r2r_data, ax=ax,
            color=PALETTE["r2r"],
            fill=True, alpha=0.35,
            linewidth=2.0,
            label="R2R Scenario"
        )

        # Vertical lines for medians
        bl_med  = np.median(bl_data)
        r2r_med = np.median(r2r_data)
        ax.axvline(bl_med,  color=PALETTE["baseline"], linestyle="--",
                   linewidth=1.4, alpha=0.9)
        ax.axvline(r2r_med, color=PALETTE["r2r"],      linestyle="--",
                   linewidth=1.4, alpha=0.9)

        # Reduction annotation
        pct_reduction = (bl_med - r2r_med) / bl_med * 100
        ax.annotate(
            f"Median reduction\n{pct_reduction:.1f}%",
            xy=((bl_med + r2r_med) / 2, ax.get_ylim()[1] * 0.6),
            fontsize=8.5, ha="center", color="dimgrey",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgrey", alpha=0.8)
        )

        adoption_pct = sigmoid_adoption(yr) * 100
        ax.set_title(
            f"Year {yr}\n(R2R Adoption ≈ {adoption_pct:.0f}%)",
            fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Annual CO\u2082-eq Emissions (Mt CO\u2082-eq)", **FONT_LABEL)
        ax.set_ylabel("Density" if yr == focus_years[0] else "", **FONT_LABEL)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

        if yr == focus_years[-1]:
            ax.legend(**FONT_LEGEND)

    fig.suptitle(
        "Figure 2 — Monte Carlo Distribution of Annual CO\u2082-eq Emissions:\n"
        "Baseline vs. R2R Transition Scenario (Turkey, Selected Years)",
        fontsize=12, fontweight="bold", y=1.02
    )

    fig.text(
        0.01, -0.04,
        "Sources: Schomberg et al. (2023); Statista (2023). "
        f"N = {N_ITERATIONS:,} MC iterations. Dashed lines indicate medians.",
        fontsize=8, color="dimgrey", style="italic"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  Saved: {save_path}")
    plt.close()


# ==============================================================================
# SECTION 6 — SUMMARY STATISTICS TABLE
# ==============================================================================

def print_summary_table(df_baseline: pd.DataFrame,
                         df_r2r:      pd.DataFrame) -> None:
    """
    Print a year-by-year summary table of key statistics to stdout.
    Useful for verifying model output and populating LaTeX tables.
    """
    print("=" * 80)
    print(f"{'SUMMARY TABLE':^80}")
    print(f"{'Annual CO2-eq [Mt] and E-Waste [kt] — Median (2.5th–97.5th percentile)':^80}")
    print("=" * 80)
    header = (f"{'Year':>4}  {'Adopt%':>7}  "
              f"{'BL CO2 (Mt)':>14}  {'R2R CO2 (Mt)':>14}  "
              f"{'BL EW (kt)':>12}  {'R2R EW (kt)':>12}  {'Reduction%':>10}")
    print(header)
    print("-" * 80)

    for yr in range(1, SIM_YEARS + 1):
        adopt = sigmoid_adoption(yr) * 100
        bl_co2  = df_baseline.loc[df_baseline["year"] == yr, "co2_Mt"]
        r2r_co2 = df_r2r.loc[df_r2r["year"]           == yr, "co2_Mt"]
        bl_ew   = df_baseline.loc[df_baseline["year"] == yr, "ewaste_tonnes"] / 1e3
        r2r_ew  = df_r2r.loc[df_r2r["year"]           == yr, "ewaste_tonnes"] / 1e3

        bl_co2_med  = np.median(bl_co2);   bl_co2_lo  = np.percentile(bl_co2, 2.5)
        r2r_co2_med = np.median(r2r_co2);  r2r_co2_hi = np.percentile(r2r_co2, 97.5)
        reduction   = (bl_co2_med - r2r_co2_med) / bl_co2_med * 100

        row = (f"{yr:>4}  {adopt:>6.0f}%  "
               f"{bl_co2_med:>7.4f} Mt     "
               f"{r2r_co2_med:>7.4f} Mt     "
               f"{np.median(bl_ew):>7.2f} kt   "
               f"{np.median(r2r_ew):>7.2f} kt   "
               f"{reduction:>8.1f}%")
        print(row)

    print("=" * 80)


# ==============================================================================
# SECTION 7 — MAIN ENTRY POINT
# ==============================================================================

def main() -> None:
    """
    Orchestrate the full simulation pipeline:
        1. Run Monte Carlo simulation
        2. Compute cumulative e-waste diversion
        3. Generate and save both publication figures
        4. Print summary statistics table
    """
    # Step 1: Run simulation
    df_baseline, df_r2r = run_simulation()

    # Step 2: Compute cumulative e-waste diverted per iteration
    print("Computing cumulative e-waste diversion statistics...")
    df_cumulative = compute_cumulative_diversion(df_baseline, df_r2r)

    # Step 3: Build adoption curve dict for plot annotation
    adoption_curve = {yr: sigmoid_adoption(yr) for yr in range(1, SIM_YEARS + 1)}

    # Step 4: Generate Figure 1 — Cumulative E-Waste Diverted
    print("\nGenerating figures...")
    plot_cumulative_ewaste(
        df_cumulative,
        adoption_curve,
        save_path="/home/claude/fig1_cumulative_ewaste_diverted.png"
    )

    # Step 5: Generate Figure 2 — CO2 Emission Distributions
    plot_co2_distributions(
        df_baseline,
        df_r2r,
        focus_years=(1, 5, 10),
        save_path="/home/claude/fig2_co2_emission_distributions.png"
    )

    # Step 6: Print summary table
    print_summary_table(df_baseline, df_r2r)

    # Step 7: Final key numbers for the report
    final_cum = df_cumulative[df_cumulative["year"] == SIM_YEARS]["cumulative_diverted"]
    print(f"\nKEY OUTPUTS (Year 10):")
    print(f"  Cumulative e-waste diverted — Median : {np.median(final_cum)/1e3:>8.2f} kilotonnes")
    print(f"  Cumulative e-waste diverted — 95% CI : "
          f"[{np.percentile(final_cum, 2.5)/1e3:.2f}, "
          f"{np.percentile(final_cum, 97.5)/1e3:.2f}] kilotonnes")

    bl_yr10  = df_baseline[df_baseline["year"] == SIM_YEARS]["co2_Mt"]
    r2r_yr10 = df_r2r[df_r2r["year"]           == SIM_YEARS]["co2_Mt"]
    print(f"  Baseline CO2 Year 10 — Median        : {np.median(bl_yr10):.4f} Mt CO2-eq")
    print(f"  R2R CO2 Year 10 — Median             : {np.median(r2r_yr10):.4f} Mt CO2-eq")
    print(f"  CO2 reduction Year 10                : "
          f"{(np.median(bl_yr10)-np.median(r2r_yr10))/np.median(bl_yr10)*100:.1f}%\n")


if __name__ == "__main__":
    main()
