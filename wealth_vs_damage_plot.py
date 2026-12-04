import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "/proj/characklab/projects/mzolotor/ENVR_546/final/plots/buildings_with_tract.csv",
    dtype={"GEOID": str},  # keep leading zeros in GEOIDs
)

# Aggregate by GEOID
agg = (
    df.groupby("GEOID")
      .agg(
          mean_prop_value=("val_struct", "mean"),
          mean_frac_lost=("fraction_lost", "mean"),
          n_obs=("GEOID", "size"),   # count of rows per GEOID
      )
      .reset_index()
)

# Cap x-axis outliers: anything above CAP is plotted at CAP and labeled "$1M+"
CAP = 1_000_000
x = agg["mean_prop_value"].clip(upper=CAP)
is_capped = agg["mean_prop_value"] > CAP
print(f"{is_capped.sum()} GEOID(s) above ${CAP:,} plotted at the cap")

# Scale dot size by count (adjust the multiplier to taste)
SIZE_MAX = 300
sizes = agg["n_obs"] / agg["n_obs"].max() * SIZE_MAX

fig, ax = plt.subplots(figsize=(8, 6))

# Regular points
sc = ax.scatter(
    x[~is_capped],
    agg.loc[~is_capped, "mean_frac_lost"],
    s=sizes[~is_capped],
    alpha=0.6,
    edgecolor="k",
    linewidth=0.5,
)

# Capped points, in a different color so it's clear they were moved
if is_capped.any():
    ax.scatter(
        x[is_capped],
        agg.loc[is_capped, "mean_frac_lost"],
        s=sizes[is_capped],
        alpha=0.8,
        color="orange",
        edgecolor="k",
        linewidth=0.5,
    )

# X tick labels in $K, with the last one as "$1M+"
ticks = np.arange(0, CAP + 1, 200_000)
ax.set_xticks(ticks)
ax.set_xticklabels([f"${t / 1e3:.0f}K" for t in ticks[:-1]] + ["$1M+"])
ax.set_xlim(-20_000, CAP + 40_000)

ax.set_xlabel("Mean property value")
ax.set_ylabel("Mean fraction lost")
ax.set_title("Property value vs. fraction lost by census")

# Legend showing what the dot sizes mean
handles, labels = sc.legend_elements(
    prop="sizes", num=4, alpha=0.6,
    func=lambda s: s / SIZE_MAX * agg["n_obs"].max(),
)
ax.legend(handles, labels, title="# observations", loc="best")

plt.tight_layout()
fig.savefig(
    "/proj/characklab/projects/mzolotor/ENVR_546/final/plots/geoid_scatter.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)
