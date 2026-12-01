"""
Projected inundation maps with Helene river mapping
"""

from __future__ import annotations

from pathlib import Path
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from shapely.geometry import box

warnings.filterwarnings("ignore")

ROOT = Path("/Users/aficca/Downloads/nfip_depth_damage_curve")
OUT = ROOT / "outputs_inverted_inundation"
INV = OUT / "value_lost_with_projected_inundation_ft.csv"
HELENE_GDB = Path("/Users/aficca/Downloads/HeleneEstimatedFloodInundation_Jan2025.gdb")
HELENE_LAYER = "HeleneEstimatedFloodInundation_Jan2025"
MAP_CRS = "EPSG:2264"


def load_structures() -> gpd.GeoDataFrame:
    df = pd.read_csv(INV, low_memory=False)
    df["lon"] = pd.to_numeric(df.get("x_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["x"], errors="coerce")
    )
    df["lat"] = pd.to_numeric(df.get("y_nsi"), errors="coerce").fillna(
        pd.to_numeric(df["y"], errors="coerce")
    )
    return gpd.GeoDataFrame(
        df.dropna(subset=["lon", "lat"]).copy(),
        geometry=gpd.points_from_xy(
            df.dropna(subset=["lon", "lat"]).lon,
            df.dropna(subset=["lon", "lat"]).lat,
        ),
        crs="EPSG:4326",
    ).to_crs(MAP_CRS)


def load_corridors() -> gpd.GeoDataFrame:
    corridors = gpd.read_file(HELENE_GDB, layer=HELENE_LAYER)
    if corridors.crs is None:
        corridors = corridors.set_crs(MAP_CRS)
    else:
        corridors = corridors.to_crs(MAP_CRS)
    corridors = corridors[~corridors.geometry.isna() & ~corridors.geometry.is_empty].copy()
    corridors["geometry"] = corridors.geometry.buffer(0)
    return corridors


def inventory_extent(gdf: gpd.GeoDataFrame):
    xs = gdf.geometry.x.to_numpy()
    ys = gdf.geometry.y.to_numpy()
    pad = 30000
    xlim = (float(np.percentile(xs, 1) - pad), float(np.percentile(xs, 99) + pad))
    ylim = (float(np.percentile(ys, 5) - pad), float(np.percentile(ys, 99) + pad))
    return xlim, ylim


def helene_zoom_extent(corridors: gpd.GeoDataFrame):
    c = corridors.geometry.centroid
    cx = np.array([p.x for p in c])
    cy = np.array([p.y for p in c])
    pad = 25000
    xlim = (float(np.percentile(cx, 2) - pad), float(np.percentile(cx, 98) + pad))
    ylim = (float(np.percentile(cy, 5) - pad), float(np.percentile(cy, 98) + pad))
    return xlim, ylim


def corridors_in_view(corridors: gpd.GeoDataFrame, xlim, ylim) -> gpd.GeoDataFrame:
    extent = box(xlim[0], ylim[0], xlim[1], ylim[1])
    return corridors[corridors.intersects(extent)].copy()


def plot_depth_0_8(
    gdf: gpd.GeoDataFrame,
    corridors_clip: gpd.GeoDataFrame,
    xlim,
    ylim,
    corridor_style: str,
    out_path: Path,
    title_suffix: str = "",
) -> None:
    no_depth = gdf["projected_inundation_ft"].isna()
    has_depth = ~no_depth

    fig, ax = plt.subplots(figsize=(10.5, 9))
    if corridor_style == "light":
        corridors_clip.plot(
            ax=ax,
            facecolor="#9ecae1",
            edgecolor="#6baed6",
            linewidth=0.2,
            alpha=0.65,
            zorder=1,
        )
        legend_patch = Patch(
            facecolor="#9ecae1",
            edgecolor="#6baed6",
            alpha=0.65,
            label="Helene floodplain (riverine corridors)",
        )
    else:
        corridors_clip.plot(
            ax=ax,
            facecolor="black",
            edgecolor="black",
            linewidth=0.25,
            alpha=0.9,
            zorder=1,
        )
        legend_patch = Patch(
            facecolor="black",
            edgecolor="black",
            alpha=0.9,
            label="Helene floodplain (riverine corridors)",
        )

    ax.scatter(
        gdf.loc[no_depth].geometry.x,
        gdf.loc[no_depth].geometry.y,
        s=2,
        c="0.8",
        alpha=0.2,
        linewidths=0,
        zorder=2,
    )
    sc = ax.scatter(
        gdf.loc[has_depth].geometry.x,
        gdf.loc[has_depth].geometry.y,
        c=gdf.loc[has_depth, "projected_inundation_ft"].clip(lower=0, upper=8),
        s=7,
        cmap="Blues",
        vmin=0,
        vmax=8,
        alpha=0.9,
        linewidths=0,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Projected inundation (ft; negatives shown as 0 on map)")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (EPSG:2264 ft)")
    ax.set_ylabel("Northing (EPSG:2264 ft)")
    ax.set_title(
        f"Projected inundation from inverted DDC{title_suffix}\n"
        r"$D(h)=0.328/(1+e^{-0.304(h-1.14)})$"
    )
    ax.grid(True, alpha=0.25)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)
    ax.legend(handles=[legend_patch], loc="lower right", framealpha=0.92, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print("Wrote", out_path)


def plot_blue_excl20_zoomed(
    gdf: gpd.GeoDataFrame,
    corridors_clip: gpd.GeoDataFrame,
    xlim,
    ylim,
    out_path: Path,
) -> None:
    no_dmg = gdf["damage_ratio"].fillna(0) <= 0
    has_depth = (
        gdf["projected_inundation_ft"].notna()
        & (gdf["projected_inundation_ft"] < 20)
        & (~no_dmg)
    )
    excl_20 = gdf["projected_inundation_ft"].notna() & (gdf["projected_inundation_ft"] >= 20)
    depth = gdf.loc[has_depth, "projected_inundation_ft"].astype(float).clip(lower=0)
    vmax = float(np.nanpercentile(depth, 98)) if len(depth) else 1.5
    vmax = max(vmax, 1.5)

    fig, ax = plt.subplots(figsize=(10.5, 9))
    corridors_clip.plot(
        ax=ax,
        facecolor="black",
        edgecolor="black",
        linewidth=0.25,
        alpha=0.9,
        zorder=1,
    )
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

    handles, _ = ax.get_legend_handles_labels()
    handles.append(
        Patch(
            facecolor="black",
            edgecolor="black",
            alpha=0.9,
            label="Helene floodplain (riverine corridors)",
        )
    )
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.92, markerscale=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (EPSG:2264 ft)")
    ax.set_ylabel("Northing (EPSG:2264 ft)")
    ax.set_title(
        "Projected inundation level with River System"
    )
    ax.grid(True, alpha=0.25)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print("Wrote", out_path)


def main() -> None:
    gdf = load_structures()
    corridors = load_corridors()

    xlim, ylim = inventory_extent(gdf)
    clip = corridors_in_view(corridors, xlim, ylim)
    plot_depth_0_8(
        gdf,
        clip,
        xlim,
        ylim,
        "light",
        OUT / "map_projected_inundation_with_helene_corridors_behind.png",
    )
    plot_depth_0_8(
        gdf,
        clip,
        xlim,
        ylim,
        "black",
        OUT / "map_projected_inundation_with_helene_corridors_black.png",
    )

    zxlim, zylim = helene_zoom_extent(corridors)
    zclip = corridors_in_view(corridors, zxlim, zylim)
    plot_depth_0_8(
        gdf,
        zclip,
        zxlim,
        zylim,
        "black",
        OUT / "map_projected_inundation_zoomed_helene_corridors_black.png",
        title_suffix=" (zoomed)",
    )
    plot_blue_excl20_zoomed(
        gdf,
        zclip,
        zxlim,
        zylim,
        OUT / "map_projected_inundation_blue_excl20ft_zoomed_helene_corridors_black.png",
    )


if __name__ == "__main__":
    main()
