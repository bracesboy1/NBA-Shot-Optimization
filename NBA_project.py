import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# -------------------------------------------------------------------
# Helper to match column names flexibly
# -------------------------------------------------------------------
def find_col(df, candidates):
    cols = df.columns
    for c in candidates:
        for col in cols:
            if col.lower() == c.lower():
                return col
    for c in candidates:
        for col in cols:
            if c.lower() in col.lower():
                return col
    return None

# -------------------------------------------------------------------
# Load CSV file
# -------------------------------------------------------------------
csv_path = r"C:\Users\brace\Downloads\NBA_2024\NBA_2024_Shots.csv"
df = pd.read_csv(csv_path)

# Keep original column names for debugging
original_cols = df.columns.tolist()

# -------------------------------------------------------------------
# Identify key columns
# -------------------------------------------------------------------
shot_made_col = find_col(df, ["SHOT_MADE_FLAG", "SHOT_MADE", "FGM", "MADE"])
player_col = find_col(df, ["PLAYER_NAME", "PLAYER"])
team_col = find_col(df, ["TEAM_NAME", "TEAM"])
shot_type_col = find_col(df, ["SHOT_TYPE"])
action_type_col = find_col(df, ["ACTION_TYPE"])
loc_x_col = find_col(df, ["LOC_X"])
loc_y_col = find_col(df, ["LOC_Y"])
shot_distance_col = find_col(df, ["SHOT_DISTANCE"])
game_date_col = find_col(df, ["GAME_DATE"])

# -------------------------------------------------------------------
# Standardize columns
# -------------------------------------------------------------------
df_std = df.copy()

# Shot made flag
if shot_made_col:
    df_std["SHOT_MADE_FLAG"] = df_std[shot_made_col].replace({True: 1, False: 0}).astype(int)
else:
    df_std["SHOT_MADE_FLAG"] = 0

# Player and team
df_std["PLAYER_NAME"] = df_std[player_col] if player_col else "UNKNOWN"
df_std["TEAM"] = df_std[team_col] if team_col else "UNKNOWN"

# Shot type and action type
df_std["SHOT_TYPE"] = df_std[shot_type_col] if shot_type_col else "UNKNOWN"
df_std["ACTION_TYPE"] = df_std[action_type_col] if action_type_col else "UNKNOWN"

# Location data
df_std["LOC_X"] = df_std[loc_x_col] if loc_x_col else np.nan
df_std["LOC_Y"] = df_std[loc_y_col] if loc_y_col else np.nan

# Shot distance
if shot_distance_col:
    df_std["SHOT_DISTANCE"] = pd.to_numeric(df_std[shot_distance_col], errors="coerce")
else:
    df_std["SHOT_DISTANCE"] = np.sqrt(df_std["LOC_X"]**2 + df_std["LOC_Y"]**2)

# Point value inference
def infer_points(row):
    st = str(row["SHOT_TYPE"]).lower()
    d = row["SHOT_DISTANCE"]
    if "3" in st or "three" in st:
        return 3
    if pd.notna(d) and d >= 23.5:
        return 3
    return 2

df_std["POINTS"] = df_std.apply(infer_points, axis=1)

# Game date
if game_date_col:
    df_std["GAME_DATE"] = pd.to_datetime(df_std[game_date_col], errors="coerce")
else:
    df_std["GAME_DATE"] = pd.NaT

df_std["GAME_MONTH"] = df_std["GAME_DATE"].dt.to_period("M").astype(str)

# -------------------------------------------------------------------
# Prepare output directory
# -------------------------------------------------------------------
output_dir = Path("team_summaries")
output_dir.mkdir(exist_ok=True)

# -------------------------------------------------------------------
# Analyze teams
# -------------------------------------------------------------------
teams = df_std["TEAM"].unique().tolist()
overall_summary = []

for team in teams:
    tdf = df_std[df_std["TEAM"] == team].copy()

    attempts = len(tdf)
    makes = tdf["SHOT_MADE_FLAG"].sum()
    overall_make_rate = makes / attempts if attempts > 0 else np.nan
    overall_ep = tdf["POINTS"].mean() * tdf["SHOT_MADE_FLAG"].mean()

    # Shot-type summary
    st_summary = (
        tdf.groupby("SHOT_TYPE")
        .agg(attempts=("SHOT_MADE_FLAG", "count"),
             makes=("SHOT_MADE_FLAG", "sum"),
             make_rate=("SHOT_MADE_FLAG", "mean"),
             avg_points=("POINTS", "mean"))
        .reset_index()
    )
    st_summary["expected_points"] = st_summary["make_rate"] * st_summary["avg_points"]

    # Action-type summary
    at_summary = (
        tdf.groupby("ACTION_TYPE")
        .agg(attempts=("SHOT_MADE_FLAG", "count"),
             makes=("SHOT_MADE_FLAG", "sum"),
             make_rate=("SHOT_MADE_FLAG", "mean"),
             avg_points=("POINTS", "mean"))
        .reset_index()
    )
    at_summary["expected_points"] = at_summary["make_rate"] * at_summary["avg_points"]

    # Player summary
    player_summary = (
        tdf.groupby("PLAYER_NAME")
        .agg(attempts=("SHOT_MADE_FLAG", "count"),
             makes=("SHOT_MADE_FLAG", "sum"),
             make_rate=("SHOT_MADE_FLAG", "mean"),
             avg_points=("POINTS", "mean"))
        .reset_index()
    )
    player_summary["expected_points"] = (
        player_summary["make_rate"] * player_summary["avg_points"]
    )

    # Shot-type x action-type combo
    combo = (
        tdf.groupby(["SHOT_TYPE", "ACTION_TYPE"])
        .agg(attempts=("SHOT_MADE_FLAG", "count"),
             makes=("SHOT_MADE_FLAG", "sum"),
             make_rate=("SHOT_MADE_FLAG", "mean"),
             avg_points=("POINTS", "mean"))
        .reset_index()
    )
    combo["expected_points"] = combo["make_rate"] * combo["avg_points"]

    # Save workbook
    outfile = output_dir / f"team_summary_{team.replace('/', '_')}.xlsx"
    with pd.ExcelWriter(outfile, engine="openpyxl") as writer:
        st_summary.to_excel(writer, sheet_name="shot_type_summary", index=False)
        at_summary.to_excel(writer, sheet_name="action_type_summary", index=False)
        player_summary.to_excel(writer, sheet_name="player_summary", index=False)
        combo.to_excel(writer, sheet_name="shot_action_combo", index=False)

    overall_summary.append({
        "team": team,
        "attempts": attempts,
        "makes": makes,
        "make_rate": overall_make_rate,
        "expected_points": overall_ep
    })

# -------------------------------------------------------------------
# Save overall summary
# -------------------------------------------------------------------
overall_df = pd.DataFrame(overall_summary)
overall_df.to_csv("overall_shot_summary.csv", index=False)

# -------------------------------------------------------------------
# Plot shot locations per team (and keep compatibility top team image)
# -------------------------------------------------------------------
plots_dir = output_dir / "plots"
plots_dir.mkdir(exist_ok=True)

# Fixed plot ranges to keep images uniform
X_LIM = (-30, 30)  # left/right range in feet (30 ft to either side)
Y_LIM = (0, 80)     # always show Y out to 100 ft
BINS = 40

# Compute global density (histogram) across all points to get a common vmax for color scaling
valid_coords = df_std[["LOC_X", "LOC_Y"]].dropna()
if not valid_coords.empty:
    H, xedges, yedges = np.histogram2d(
        valid_coords["LOC_X"], valid_coords["LOC_Y"],
        bins=(BINS, BINS), range=[X_LIM, Y_LIM]
    )
    global_max = float(H.max()) if H.max() >= 1 else 1.0
else:
    global_max = 1.0


def sanitize_name(s):
    s = str(s) if s is not None else "UNKNOWN"
    s = s.strip()
    if s == "":
        s = "UNKNOWN"
    # allow alnum, space, dash, underscore; replace other chars with underscore
    safe = "".join(ch if (ch.isalnum() or ch in (" ", "-", "_")) else "_" for ch in s)
    return safe.replace(" ", "_")

# tick settings
y_ticks = np.arange(Y_LIM[0], Y_LIM[1] + 1, 20)
x_ticks = np.linspace(X_LIM[0], X_LIM[1], 5)

# iterate teams in order of attempts (most attempts first)
for _, row in overall_df.sort_values("attempts", ascending=False).iterrows():
    team = row["team"]

    safe = sanitize_name(team)

    tdf_plot = df_std[df_std["TEAM"] == team].copy()
    # make sure location columns are numeric
    tdf_plot["LOC_X"] = pd.to_numeric(tdf_plot["LOC_X"], errors="coerce")
    tdf_plot["LOC_Y"] = pd.to_numeric(tdf_plot["LOC_Y"], errors="coerce")

    if tdf_plot.shape[0] == 0:
        print(f"Skipping {team}: no records")
        continue
    if tdf_plot["LOC_X"].notna().sum() == 0 or tdf_plot["LOC_Y"].notna().sum() == 0:
        print(f"Skipping {team}: no location data")
        continue

    plt.figure(figsize=(6, 8))
    # use LogNorm to better separate high/low densities and a perceptually-uniform cmap
    hb = plt.hexbin(
        tdf_plot["LOC_X"], tdf_plot["LOC_Y"],
        gridsize=BINS, mincnt=1, cmap="viridis",
        extent=(X_LIM[0], X_LIM[1], Y_LIM[0], Y_LIM[1]),
        reduce_C_function=np.sum,
        norm=mcolors.LogNorm(vmin=1, vmax=max(1.0, global_max))
    )
    cb = plt.colorbar(hb, shrink=0.3)
    cb.set_label("Shot count (log scale)")

    plt.title(f"Shot Locations for {team}")
    plt.xlabel("LOC_X (ft)")
    plt.ylabel("LOC_Y (ft)")
    plt.xlim(X_LIM)
    plt.ylim(Y_LIM)


    plt.yticks(y_ticks, [f"{int(t)} ft." for t in y_ticks])
    plt.xticks(x_ticks, [f"{int(x)} ft." for x in x_ticks])

    plt.gca().set_aspect('equal', adjustable='box')

    outpath = plots_dir / f"team_shot_locations_{safe}.png"
    plt.savefig(outpath, dpi=300)
    plt.close()

# Also write a top-team image for backward compatibility (if possible)
if not overall_df.empty:
    top_team = overall_df.sort_values("attempts", ascending=False).iloc[0]["team"]
    safe_top = sanitize_name(top_team)
    tdf_top = df_std[df_std["TEAM"] == top_team].copy()
    tdf_top["LOC_X"] = pd.to_numeric(tdf_top["LOC_X"], errors="coerce")
    tdf_top["LOC_Y"] = pd.to_numeric(tdf_top["LOC_Y"], errors="coerce")
    if tdf_top["LOC_X"].notna().sum() > 0 and tdf_top["LOC_Y"].notna().sum() > 0:
        plt.figure(figsize=(7, 7))
        hb = plt.hexbin(
            tdf_top["LOC_X"], tdf_top["LOC_Y"],
            gridsize=BINS, mincnt=1, cmap="viridis",
            extent=(X_LIM[0], X_LIM[1], Y_LIM[0], Y_LIM[1]),
            reduce_C_function=np.sum,
            norm=mcolors.LogNorm(vmin=1, vmax=max(1.0, global_max))
        )
        cb = plt.colorbar(hb, shrink=0.7)
        cb.set_label("Shot count (log scale)")

        plt.title(f"Shot Locations for {top_team}")
        plt.xlabel("LOC_X (ft)")
        plt.ylabel("LOC_Y (ft)")
        plt.xlim(X_LIM)
        plt.ylim(Y_LIM)
        plt.yticks(y_ticks, [f"{int(t)} ft." for t in y_ticks])
        plt.xticks(x_ticks, [f"{int(x)} ft." for x in x_ticks])
        plt.gca().set_aspect('equal', adjustable='box')
        plt.savefig("top_team_shot_locations.png", dpi=300)
        plt.close()
    else:
        print(f"Top team {top_team} has no location data; skipping top_team_shot_locations.png")

print("Analysis complete. Files generated:")
print(" - overall_shot_summary.csv")
print(f" - {output_dir}/<team>.xlsx")
print(f" - {plots_dir}/team_shot_locations_<team>.png")
print(" - top_team_shot_locations.png (if generated)")
