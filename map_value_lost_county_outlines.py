"""
Map with all properties colored by financial loss
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

ROOT = Path("/Users/aficca/Downloads/nfip_depth_damage_curve")
OUT = ROOT / "outputs_value_lost_county_map"
VALUE_LOST = Path("/Users/aficca/Downloads/value_lost.csv")
COUNTY_SHP = (
    ROOT
    / "outputs_socioeconomic_income"
    / "data"
    / "counties"
    / "cb_2023_us_county_500k.shp"
)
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
    geoids = {f"37{fips}" for fips in NC_COUNTIES.values()}
    geoids |= {f"45{fips}" for fips in SC_COUNTIES.values()}
    return geoids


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

    counties = gpd.read_file(COUNTY_SHP)
    counties["GEOID"] = counties["GEOID"].astype(str)
    study = counties[counties["GEOID"].isin(study_geoids())].to_crs(MAP_CRS)

    # Frame to study counties
    minx, miny, maxx, maxy = study.total_bounds
    pad = 20000
    xlim = (minx - pad, maxx + pad)
    ylim = (miny - pad, maxy + pad)

    # Red scale: clip extreme outliers so gradient shows typical loss severity
    loss = gdf["value_lost"].to_numpy(dtype=float)
    positive = loss[loss > 0]
    vmax = float(np.nanpercentile(positive, 98)) if len(positive) else 1.0
    vmax = max(vmax, 1.0)
    print(f"n properties={len(gdf)}  n counties={len(study)}  vmax(98th)={vmax:,.0f}")

    zero = gdf["value_lost"] <= 0
    pos = ~zero

    fig, ax = plt.subplots(figsize=(11, 9))
    study.plot(
        ax=ax,
        facecolor="white",
        edgecolor="black",
        linewidth=0.7,
        zorder=1,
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
    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(f"Financial loss ($)")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (EPSG:2264 ft)")
    ax.set_ylabel("Northing (EPSG:2264 ft)")
    ax.set_title("Estimated financial loss - Helene")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92, markerscale=2)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.1)

    fig.tight_layout()
    out = OUT / "map_value_lost_red_county_outlines.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
