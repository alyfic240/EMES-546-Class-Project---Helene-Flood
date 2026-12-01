import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/aficca/Downloads/llm_output_clean.csv")
vals = df["flood_level_m"].dropna()
counts = vals.value_counts().sort_index()

mean_depths = (
    df.loc[
        df["classification"].isin(["Affected", "Minor", "Major"])
        & df["flood_level_m"].notna()
    ]
    .groupby("classification")["flood_level_m"]
    .mean()
    .reindex(["Affected", "Minor", "Major"])
)
print(mean_depths)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
ax = axes.ravel()

# 1) Histogram (continuous-style bins), stacked by damage classification
classes = ["Affected", "Minor", "Major", "Destroyed"]
colors = {
    "Affected": "#4daf4a",
    "Minor": "#377eb8",
    "Major": "#ff7f00",
    "Destroyed": "#e41a1c",
}
bins = 30
for cls in classes:
    subset = df.loc[
        (df["classification"] == cls) & df["flood_level_m"].notna(),
        "flood_level_m",
    ]
    ax[0].hist(
        subset,
        bins=bins,
        label=cls,
        color=colors[cls],
        edgecolor="black",
        stacked=True,
    )
ax[0].set_title("Histogram (30 bins)")
ax[0].set_xlabel("flood_level_m")
ax[0].legend(fontsize=8)

# 2) Bar chart of unique depths, stacked by damage classification
classes = ["Affected", "Minor", "Major", "Destroyed"]
colors = {
    "Affected": "#4daf4a",
    "Minor": "#377eb8",
    "Major": "#ff7f00",
    "Destroyed": "#e41a1c",
}
ct = (
    df.dropna(subset=["flood_level_m"])
      .loc[df["classification"].isin(classes)]
      .groupby(["flood_level_m", "classification"])
      .size()
      .unstack(fill_value=0)
      .reindex(columns=classes, fill_value=0)
      .sort_index()
)
bottom = np.zeros(len(ct))
x = np.arange(len(ct))
for cls in classes:
    ax[1].bar(x, ct[cls].values, bottom=bottom, label=cls,
              color=colors[cls], edgecolor="black")
    bottom += ct[cls].values
ax[1].set_xticks(x)
ax[1].set_xticklabels(ct.index.astype(str), rotation=90, fontsize=6)
ax[1].set_title("Count per unique depth (by classification)")
ax[1].legend(fontsize=8)

for a in ax:
    a.grid(True, alpha=0.3)

plt.suptitle("flood_level_m distribution views", y=1.01)
plt.tight_layout()
plt.show()