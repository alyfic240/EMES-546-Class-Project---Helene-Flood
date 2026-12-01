"""
Projected inundation map excluding destroyed structures
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

ROOT = Path("/Users/aficca/Downloads/nfip_depth_damage_curve")
OUT = ROOT / "outputs_inverted_inundation"
INV = OUT / "value_lost_with_projected_inundation_ft.csv"
MAP_CRS = "EPSG:2264"


def main() -> None:
    df = pd.read_csv(INV, low_memory=False)
    df["lon"] = pd.to_numeric(df.get("x_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["x"], errors="coerce")
    )
    df["lat"] = pd.to_numeric(df.get("y_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["y"], errors="coerce")
    )

    gdf = gpd.GeoDataFrame(
        df.dropna(subset=["lon", "lat"]).copy(),
        geometry=gpd.points_from_xy(
            df.dropna(subset=["lon", "lat"]).lon,
            df.dropna(subset=["lon", "lat"]).lat,
        ),
        crs="EPSG:4326",
    ).to_crs(MAP_CRS)

    xs = gdf.geometry.x.to_numpy()
    ys = gdf.geometry.y.to_numpy()
    pad = 30000
    xlim = (np.percentile(xs, 1) - pad, np.percentile(xs, 99) + pad)
    ylim = (np.percentile(ys, 5) - pad, np.percentile(ys, 99) + pad)

    no_dmg = gdf["damage_ratio"].fillna(0) <= 0
    # Damaged with projected depth; EXCLUDE 20 ft cap (Destroyed)
    has_depth = (
        gdf["projected_inundation_ft"].notna()
        & (gdf["projected_inundation_ft"] < 20)
        & (~no_dmg)
    )
    excl_20 = gdf["projected_inundation_ft"].notna() & (gdf["projected_inundation_ft"] >= 20)

    depth = gdf.loc[has_depth, "projected_inundation_ft"].astype(float).clip(lower=0)
    vmax = float(np.nanpercentile(depth, 98)) if len(depth) else 1.5
    vmax = max(vmax, 1.5)
    print(
        "n plotted on blue gradient",
        int(has_depth.sum()),
        "excluded 20ft",
        int(excl_20.sum()),
        "vmax",
        vmax,
    )

    fig, ax = plt.subplots(figsize=(10.5, 9))
    ax.scatter(
        gdf.loc[no_dmg].geometry.x,
        gdf.loc[no_dmg].geometry.y,
        s=3,
        c="#bdbdbd",
        alpha=0.35,
        linewidths=0,
        zorder=2,
        label="No damage (ratio=0)",
    )
    if excl_20.any():
        ax.scatter(
            gdf.loc[excl_20].geometry.x,
            gdf.loc[excl_20].geometry.y,
            s=4,
            c="#7f7f7f",
            alpha=0.4,
            linewidths=0,
            zorder=2,
            label="Excluded (capped 20 ft)",
        )
    sc = ax.scatter(
        gdf.loc[has_depth].geometry.x,
        gdf.loc[has_depth].geometry.y,
        c=depth,
        s=6,
        cmap="Blues",
        norm=Normalize(vmin=0, vmax=vmax),
        alpha=0.9,
        linewidths=0,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(f"Projected inundation (ft)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92, markerscale=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (EPSG:2264 ft)")
    ax.set_ylabel("Northing (EPSG:2264 ft)")
    ax.set_title(
        "Projected inundation levels\n"
    )
    ax.grid(True, alpha=0.25)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)
    fig.tight_layout()
    out = OUT / "map_projected_inundation_blue_gradient_excl20ft_no_basemap.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
