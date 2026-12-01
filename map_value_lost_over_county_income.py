
"""
County median household income underlay with property financial-loss on top.

"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path("/Users/aficca/Downloads/nfip_depth_damage_curve")
OUT = ROOT / "outputs_value_lost_county_map"
SES = ROOT / "outputs_socioeconomic_income"
VALUE_LOST = Path("/Users/aficca/Downloads/value_lost.csv")
COUNTY_SHP = SES / "data" / "counties" / "cb_2023_us_county_500k.shp"
MAP_CRS = "EPSG:2264"

NC_COUNTIES = {
    "Ashe": "009",
    "Avery": "011",
    "Buncombe": "021",
    "Burke": "023",
    "Caldwell": "027",
    "Catawba": "035",
    "Cherokee": "039",
    "Clay": "043",
    "Cleveland": "045",
    "Graham": "075",
    "Haywood": "087",
    "Henderson": "089",
    "Jackson": "099",
    "Macon": "113",
    "Madison": "115",
    "McDowell": "111",
    "Mitchell": "121",
    "Polk": "149",
    "Rutherford": "161",
    "Swain": "173",
    "Transylvania": "175",
    "Watauga": "189",
    "Wilkes": "193",
    "Yancey": "199",
}
SC_COUNTIES = {
    "Abbeville": "001",
    "Anderson": "007",
    "Cherokee": "021",
    "Chester": "023",
    "Edgefield": "037",
    "Greenville": "045",
    "Greenwood": "047",
    "Laurens": "059",
    "McCormick": "065",
    "Newberry": "071",
    "Oconee": "073",
    "Pickens": "077",
    "Saluda": "081",
    "Spartanburg": "083",
    "Union": "087",
}


def study_geoids() -> set[str]:
    return {f"37{v}" for v in NC_COUNTIES.values()} | {f"45{v}" for v in SC_COUNTIES.values()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(VALUE_LOST, low_memory=False)
    df["lon"] = pd.to_numeric(df.get("x_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["x"], errors="coerce")
    )
    df["lat"] = pd.to_numeric(df.get("y_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["y"], errors="coerce")
    )
    df["value_lost"] = pd.to_numeric(df["value_lost"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["lon", "lat"]).copy()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(MAP_CRS)

    county_inc = pd.read_csv(
        SES / "county_median_hh_income.csv",
        dtype={"geoid": str, "statefp": str, "countyfp": str},
    )
    counties = gpd.read_file(COUNTY_SHP)
    counties["GEOID"] = counties["GEOID"].astype(str)
    study = counties[counties["GEOID"].isin(study_geoids())].copy()
    study = study.merge(
        county_inc.rename(columns={"geoid": "GEOID"}),
        on="GEOID",
        how="left",
    ).to_crs(MAP_CRS)

    minx, miny, maxx, maxy = study.total_bounds
    pad = 20000
    xlim = (minx - pad, maxx + pad)
    ylim = (miny - pad, maxy + pad)

    # Same red financial-loss styling as map_value_lost_county_outlines.py
    loss = gdf["value_lost"].to_numpy(dtype=float)
    positive = loss[loss > 0]
    vmax = float(np.nanpercentile(positive, 98)) if len(positive) else 1.0
    vmax = max(vmax, 1.0)
    zero = gdf["value_lost"] <= 0
    pos = ~zero
    print(f"n={len(gdf)} counties={len(study)} vmax={vmax:,.0f}")

    fig, ax = plt.subplots(figsize=(11, 9))

    # Darker orange county income underlay (darker = lower income; no white end)
    dark_orange = LinearSegmentedColormap.from_list(
        "dark_orange_income",
        ["#7f2704", "#a63603", "#e6550d", "#fd8d3c", "#fdae6b"],
    )
    study_plot = study.dropna(subset=["median_hh_income"])
    study_plot.plot(
        ax=ax,
        column="median_hh_income",
        cmap=dark_orange,
        linewidth=0.7,
        edgecolor="black",
        legend=False,
        zorder=1,
        alpha=0.95,
    )

    ax.scatter(
        gdf.loc[zero].geometry.x,
        gdf.loc[zero].geometry.y,
        s=3,
        c="#d9d9d9",
        alpha=0.35,
        linewidths=0,
        zorder=2,
        label="No financial loss ($0)",
    )
    sc = ax.scatter(
        gdf.loc[pos].geometry.x,
        gdf.loc[pos].geometry.y,
        c=gdf.loc[pos, "value_lost"].clip(upper=vmax),
        s=6,
        cmap="Reds",
        norm=Normalize(vmin=0, vmax=vmax),
        alpha=0.85,
        linewidths=0,
        zorder=3,
    )

    # Stack both legends on the right: smaller income (top), loss (bottom)
    cax_income = fig.add_axes([0.88, 0.58, 0.016, 0.22])
    sm_income = plt.cm.ScalarMappable(
        cmap=dark_orange,
        norm=Normalize(
            vmin=float(study_plot["median_hh_income"].min()),
            vmax=float(study_plot["median_hh_income"].max()),
        ),
    )
    sm_income.set_array([])
    cbar_i = fig.colorbar(sm_income, cax=cax_income)
    cbar_i.set_label("County median HH income\n(darker orange = lower)", fontsize=7)
    cbar_i.ax.tick_params(labelsize=6.5)

    cax_loss = fig.add_axes([0.88, 0.22, 0.016, 0.26])
    cbar_l = fig.colorbar(sc, cax=cax_loss)
    cbar_l.set_label("Financial loss ($)", fontsize=8)
    cbar_l.ax.tick_params(labelsize=7)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (EPSG:2264 ft)")
    ax.set_ylabel("Northing (EPSG:2264 ft)")
    ax.set_title("Estimated financial loss over county income — Helene")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92, markerscale=2)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.1)

    fig.subplots_adjust(right=0.84)
    out = OUT / "map_value_lost_red_over_county_income.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
