import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- CONFIG ----------------
CSV_PATH = r"C:\Users\brace\Downloads\NBA_2024\NBA_2024_Shots.csv"
OUTPUT_DIR = Path("team_zone_maps")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
X_LIM = (-30, 30)
Y_LIM = (0, 70)
GRID_X = 12
GRID_Y = 20
GAMMA = 0.2  # extreme exaggeration for tiny deviations
SCALE = 10.0  # amplify deviations to max sensitivity

# ---------------- LOAD DATA ----------------
df = pd.read_csv(CSV_PATH)
shot_col = next((c for c in ["SHOT_MADE_FLAG","SHOT_MADE","FGM","MADE"] if c in df.columns), None)
team_col = next((c for c in ["TEAM_NAME","TEAM"] if c in df.columns), None)
loc_x_col = next((c for c in ["LOC_X"] if c in df.columns), None)
loc_y_col = next((c for c in ["LOC_Y"] if c in df.columns), None)

if shot_col is None or loc_x_col is None or loc_y_col is None:
    raise ValueError("CSV must have shot made, LOC_X, LOC_Y columns.")

df_std = pd.DataFrame()
df_std["SHOT_MADE"] = df[shot_col].apply(lambda v: 1 if str(v).strip().lower() in ['1','made','true','yes'] else 0)
df_std["TEAM"] = df[team_col] if team_col else "UNKNOWN"
df_std["X"] = pd.to_numeric(df[loc_x_col], errors='coerce')
df_std["Y"] = pd.to_numeric(df[loc_y_col], errors='coerce')
df_std = df_std.dropna(subset=["X","Y"])

league_avg = df_std["SHOT_MADE"].mean()
print(f"League average shooting: {league_avg:.3f}")

# ---------------- PER-TEAM ZONE MAP ----------------
teams = df_std["TEAM"].unique()
for team in teams:
    tdf = df_std[df_std["TEAM"] == team]
    if tdf.empty:
        continue

    # Divide court into zones
    x_bins = np.linspace(X_LIM[0], X_LIM[1], GRID_X+1)
    y_bins = np.linspace(Y_LIM[0], Y_LIM[1], GRID_Y+1)

    counts, _, _ = np.histogram2d(tdf["X"], tdf["Y"], bins=[x_bins, y_bins])
    makes, _, _ = np.histogram2d(tdf[tdf["SHOT_MADE"]==1]["X"], tdf[tdf["SHOT_MADE"]==1]["Y"], bins=[x_bins, y_bins])

    zone_pct = np.zeros_like(counts, dtype=float)
    mask = counts > 0
    zone_pct[mask] = makes[mask] / counts[mask]

    # ---------------- DEVIATION AND FREQUENCY ----------------
    zone_dev = zone_pct - league_avg
    norm_dev = np.sign(zone_dev) * (np.abs(zone_dev)**GAMMA)

    freq_factor = np.zeros_like(counts)
    if counts.max() > 0:
        freq_factor = counts / counts.max()
    adj_dev = norm_dev.T * freq_factor.T
    adj_dev_scaled = np.clip(adj_dev * SCALE, -1, 1)

    # ---------------- COLORS ----------------
    colors = np.ones((GRID_Y, GRID_X, 3))  # white base
    no_shots_mask = counts.T == 0
    colors[no_shots_mask] = 1.0

    # Red/green deviations
    red_mask = (adj_dev_scaled < 0) & (~no_shots_mask)
    colors[red_mask, 0] = 1.0
    colors[red_mask, 1] = 1.0 - np.abs(adj_dev_scaled[red_mask])
    colors[red_mask, 2] = 1.0 - np.abs(adj_dev_scaled[red_mask])

    green_mask = (adj_dev_scaled > 0) & (~no_shots_mask)
    colors[green_mask, 0] = 1.0 - np.abs(adj_dev_scaled[green_mask])
    colors[green_mask, 1] = 1.0
    colors[green_mask, 2] = 1.0 - np.abs(adj_dev_scaled[green_mask])

    # ---------------- PLOT ----------------
    fig, ax = plt.subplots(figsize=(6, 8))
    for i in range(GRID_X):
        for j in range(GRID_Y):
            lw = 0.5
            # Highlight best zone
            if (i, j) == np.unravel_index(np.argmax(zone_pct - league_avg), zone_pct.T.shape):
                lw = 3.0
            rect = plt.Rectangle(
                (x_bins[i], y_bins[j]),
                x_bins[i + 1] - x_bins[i],
                y_bins[j + 1] - y_bins[j],
                color=colors[j, i],
                linewidth=lw,
                edgecolor=None  # Remove black border
            )
            ax.add_patch(rect)

    ax.set_xlim(X_LIM)
    ax.set_ylim(Y_LIM)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("LOC_X (ft)")
    ax.set_ylabel("LOC_Y (ft)")
    ax.set_title(f"{team} Shooting Performance by Zone")

    # Remove axes spines (optional, cleans up outer rectangle)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---------------- SUMMARY ----------------
    team_avg = tdf["SHOT_MADE"].mean()
    dev_pct = team_avg - league_avg
    best_zone_idx = np.unravel_index(np.argmax(zone_pct - league_avg), zone_pct.shape)
    best_x_range = (x_bins[best_zone_idx[0]], x_bins[best_zone_idx[0]+1])
    best_y_range = (y_bins[best_zone_idx[1]], y_bins[best_zone_idx[1]+1])
    best_pct = zone_pct[best_zone_idx]

    summary = (
        f"{team} is shooting {team_avg:.1%}, which is "
        f"{'above' if dev_pct>0 else 'below'} league average ({league_avg:.1%}). "
        f"Their strongest area is X: {best_x_range[0]:.1f}-{best_x_range[1]:.1f} ft, "
        f"Y: {best_y_range[0]:.1f}-{best_y_range[1]:.1f} ft ({best_pct:.1%} shooting)."
    )
    fig.text(0.5, 0.02, summary, ha='center', va='bottom', fontsize=10, wrap=True)

    out_file = OUTPUT_DIR / f"{team}_zone_map.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)

print(f"Saved all team zone maps to {OUTPUT_DIR}")















