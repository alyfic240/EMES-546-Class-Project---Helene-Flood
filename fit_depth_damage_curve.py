"""
Fit depth damage curve for flood depths based on NC &SC NFIP claims dataset
"""

from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

CSV_PATH = Path("/Users/aficca/Downloads/NFIP_redacted_claims_NC_SC.csv")
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEPTH_MIN_FT = 0.0
FIT_DEPTH_MAX_FT = 8.0
PLOT_DEPTH_MAX_FT = 20.0
MIN_PROPERTY_VALUE = 1_000.0
DAMAGE_RATIO_MAX = 1.0
MIN_BIN_N = 30 

#building types
BUILDING_TYPES = {
    "Single family": {1, 11},
    "Other residential": {2, 3, 4, 12, 13, 14, 15, 16, 17},
    "Non-residential": {6, 18, 19},
}
TYPE_COLORS = {
    "Single family": "#1f77b4",
    "Other residential": "#ff7f0e",
    "Non-residential": "#2ca02c",
}

def logistic(h: np.ndarray, L: float, k: float, h0: float) -> np.ndarray:
    return L / (1.0 + np.exp(-k * (h - h0)))

def map_building_type(occupancy: float | int | None) -> str:
    if pd.isna(occupancy):
        return "Other / unknown"
    code = int(occupancy)
    for name, codes in BUILDING_TYPES.items():
        if code in codes:
            return name
    return "Other / unknown"

def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    out = pd.DataFrame(
        {
            "waterDepth": df["waterDepth"],
            "buildingDamageAmount": df["buildingDamageAmount"],
            "buildingPropertyValue": df["buildingPropertyValue"],
            "occupancyType": df["occupancyType"],
        }
    )
    out["damage_ratio"] = (
        out["buildingDamageAmount"] / out["buildingPropertyValue"]
    )
    out["building_type"] = out["occupancyType"].map(map_building_type)

    mask = (
        out["waterDepth"].notna()
        & out["buildingDamageAmount"].notna()
        & out["buildingPropertyValue"].notna()
        & (out["buildingPropertyValue"] >= MIN_PROPERTY_VALUE)
        & (out["buildingDamageAmount"] >= 0)
        & (out["waterDepth"] >= DEPTH_MIN_FT)
        & (out["waterDepth"] <= PLOT_DEPTH_MAX_FT)
        & (out["damage_ratio"] >= 0)
        & (out["damage_ratio"] <= DAMAGE_RATIO_MAX)
    )
    clean = out.loc[mask].copy()
    clean["depth_ft_int"] = np.floor(clean["waterDepth"] + 1e-9).astype(int)
    return clean


def binned_means(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("depth_ft_int", as_index=False)
        .agg(
            n=("damage_ratio", "size"),
            mean_damage_ratio=("damage_ratio", "mean"),
        )
        .sort_values("depth_ft_int")
    )

def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    label: str = "fit",
) -> tuple[np.ndarray, dict] | tuple[None, None]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 4:
        return None, None

    p0 = (max(float(np.max(y)), 0.1), 0.5, float(np.median(x)))
    bounds = ([0.05, 0.01, -2.0], [1.0, 8.0, FIT_DEPTH_MAX_FT + 2])
    sigma = None if weights is None else 1.0 / np.sqrt(np.maximum(weights, 1))

    try:
        popt, pcov = curve_fit(
            logistic,
            x,
            y,
            p0=p0,
            bounds=bounds,
            sigma=sigma,
            absolute_sigma=False,
            maxfev=20000,
        )
    except RuntimeError:
        return None, None

    perr = np.sqrt(np.diag(pcov))
    yhat = logistic(x, *popt)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    params = {
        "building_type": label,
        "L": float(popt[0]),
        "k": float(popt[1]),
        "h0": float(popt[2]),
        "L_se": float(perr[0]),
        "k_se": float(perr[1]),
        "h0_se": float(perr[2]),
        "r2": float(r2),
        "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "n_claims": None,
        "n_bins": int(len(x)),
        "equation": "damage_ratio = L / (1 + exp(-k * (depth_ft - h0)))",
        "metric": "buildingDamageAmount / buildingPropertyValue",
    }
    return popt, params


def fit_group(df: pd.DataFrame, label: str) -> tuple[np.ndarray, dict, pd.DataFrame] | None:
    bins = binned_means(df)
    bins_fit = bins[
        (bins["depth_ft_int"] <= FIT_DEPTH_MAX_FT) & (bins["n"] >= MIN_BIN_N)
    ].copy()
    if len(bins_fit) < 4:
        return None

    popt, params = fit_logistic(
        bins_fit["depth_ft_int"].to_numpy(),
        bins_fit["mean_damage_ratio"].to_numpy(),
        weights=bins_fit["n"].to_numpy(),
        label=label,
    )
    if popt is None:
        return None
    params["n_claims"] = int(len(df))
    return popt, params, bins


def make_simple_plot(fits: dict[str, tuple[np.ndarray, dict]]) -> None:
    depth_grid = np.linspace(DEPTH_MIN_FT, PLOT_DEPTH_MAX_FT, 400)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name, (popt, params) in fits.items():
        ax.plot(
            depth_grid,
            logistic(depth_grid, *popt),
            color=TYPE_COLORS.get(name, "0.3"),
            lw=2.5,
            label=name,
        )

    ax.set_xlim(DEPTH_MIN_FT, PLOT_DEPTH_MAX_FT)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Water depth above lowest floor (ft)")
    ax.set_ylabel("Building damage ratio")
    ax.set_title("NFIP NC/SC depth–damage curves by building type")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Building type", loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "depth_damage_curve.png", dpi=200)
    plt.close(fig)


def main() -> None:
    print(f"Reading {CSV_PATH}")
    clean = load_and_clean(CSV_PATH)
    print(f"Usable claims: {len(clean):,}")
    print(clean["building_type"].value_counts())

    fits: dict[str, tuple[np.ndarray, dict]] = {}
    all_bins = []
    all_params = []
    pred_frames = []

    # Fit each major building type
    for name in BUILDING_TYPES:
        subset = clean[clean["building_type"] == name]
        result = fit_group(subset, name)
        if result is None:
            print(f"Skipping {name}: not enough data")
            continue
        popt, params, bins = result
        fits[name] = (popt, params)
        all_params.append(params)
        bins = bins.copy()
        bins["building_type"] = name
        all_bins.append(bins)

        preds = pd.DataFrame(
            {"depth_ft": np.arange(0, PLOT_DEPTH_MAX_FT + 0.5, 0.5)}
        )
        preds["building_type"] = name
        preds["fitted_damage_ratio"] = logistic(preds["depth_ft"], *popt)
        pred_frames.append(preds)
        print(
            f"{name}: n={params['n_claims']:,}  "
            f"L={params['L']:.3f}, k={params['k']:.3f}, h0={params['h0']:.2f}, "
            f"R²={params['r2']:.3f}"
        )

    if not fits:
        raise RuntimeError("No building-type curves could be fitted.")

    make_simple_plot(fits)

    clean.to_csv(OUT_DIR / "cleaned_claims_for_fit.csv", index=False)
    pd.concat(all_bins, ignore_index=True).to_csv(
        OUT_DIR / "binned_depth_damage.csv", index=False
    )
    pd.concat(pred_frames, ignore_index=True).to_csv(
        OUT_DIR / "fitted_curve_predictions.csv", index=False
    )
    pd.DataFrame(all_params).to_csv(OUT_DIR / "fit_parameters.csv", index=False)

    print(f"\nWrote simplified plot to {OUT_DIR / 'depth_damage_curve.png'}")


if __name__ == "__main__":
    main()
