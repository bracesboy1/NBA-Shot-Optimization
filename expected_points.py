import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
SHOTS_CSV = r"C:\Users\brace\Downloads\NBA_2024\NBA_2024_Shots.csv"
BOX_CSV = r"C:\Users\brace\Downloads\NBA_2024\NBA_2024_Box.csv"
OUTPUT_DIR = Path("expected_points_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- LOAD CSVs ----------------
df_shots = pd.read_csv(SHOTS_CSV)
df_box = pd.read_csv(BOX_CSV)

# ---------------- FIX GAME_ID ----------------
df_box['GAME_ID'] = df_box['GAME_ID'].astype(str).str.lstrip('0')
df_shots['GAME_ID'] = df_shots['GAME_ID'].astype(str)

df_shots['PLAYER_ID'] = df_shots['PLAYER_ID'].astype(int)
df_box['PLAYER_ID'] = df_box['PLAYER_ID'].astype(int)
df_shots['TEAM_ID'] = df_shots['TEAM_ID'].astype(int)
df_box['TEAM_ID'] = df_box['TEAM_ID'].astype(int)

# ---------------- PARSE MINUTES ----------------
def parse_minutes(min_str):
    if pd.isna(min_str):
        return np.nan
    try:
        parts = str(min_str).split(':')
        minutes = float(parts[0])
        seconds = float(parts[1]) if len(parts) > 1 else 0
        return minutes + seconds/60
    except Exception:
        return np.nan

if 'MIN' in df_box.columns:
    df_box['MIN'] = df_box['MIN'].apply(parse_minutes)

# ---------------- MERGE ----------------
df_merged = df_shots.merge(
    df_box,
    on=['GAME_ID','PLAYER_ID','TEAM_ID'],
    how='left',
    suffixes=('_shot','_box')
)

# ---------------- TARGET & POINTS ----------------
df_merged['SHOT_MADE_FLAG'] = df_merged['SHOT_MADE'].apply(
    lambda v: 1 if str(v).strip().upper() in ['TRUE','1','MADE'] else 0
)
df_merged['POINTS'] = df_merged['SHOT_TYPE'].apply(
    lambda s: 3 if '3PT' in str(s).upper() else 2
)

# ---------------- FEATURES ----------------
features = ['LOC_X','LOC_Y','SHOT_DISTANCE']
box_features = ['MIN','FGM','FGA','FG_PCT','FG3M','FG3A','FG3_PCT',
                'FTM','FTA','FT_PCT','OREB','DREB','REB','AST','STL','BLK','TO','PF','PTS','PLUS_MINUS']
box_features = [f for f in box_features if f in df_merged.columns]
features += box_features
df_model = df_merged.dropna(subset=features+['SHOT_MADE_FLAG'])

X = df_model[features]
y = df_model['SHOT_MADE_FLAG']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test, points_train, points_test = train_test_split(
    X_scaled, y, df_model['POINTS'].values, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss'
)
model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
prob_make = model.predict_proba(X_scaled)[:,1]
df_model['P_make'] = prob_make
df_model['EP'] = df_model['P_make'] * df_model['POINTS']

auc = roc_auc_score(y, prob_make)
brier = brier_score_loss(y, prob_make)
print(f"ROC-AUC: {auc:.3f}, Brier Score: {brier:.3f}")

# ---------------- SAVE SHOT-LEVEL EP ----------------
output_file = OUTPUT_DIR / "nba_shots_with_EP.csv"
df_model.to_csv(output_file, index=False)
print(f"Saved shot-level expected points to {output_file}")

# ---------------- ENSURE PLAYER_NAME ----------------
if 'PLAYER_NAME_shot' in df_model.columns:
    df_model['PLAYER_NAME'] = df_model['PLAYER_NAME_shot']
elif 'PLAYER_NAME_box' in df_model.columns:
    df_model['PLAYER_NAME'] = df_model['PLAYER_NAME_box']
else:
    df_model['PLAYER_NAME'] = "UNKNOWN"

# ---------------- ASSIGN POSITION ----------------
# Use POSITION_GROUP from shots table if available
if 'POSITION_GROUP' in df_model.columns:
    df_model['POSITION_GROUP'] = df_model['POSITION_GROUP'].fillna('UNKNOWN')
else:
    df_model['POSITION_GROUP'] = 'UNKNOWN'

# ---------------- LEAGUE BIN EP ----------------
df_model['x_bin'] = pd.cut(df_model['LOC_X'], bins=12, labels=False, include_lowest=True)
df_model['y_bin'] = pd.cut(df_model['LOC_Y'], bins=20, labels=False, include_lowest=True)

league_ep_per_bin = df_model.groupby(['x_bin','y_bin'])['EP'].mean().reset_index()
league_ep_per_bin = league_ep_per_bin.rename(columns={'EP':'EP_league_bin'})
df_model = df_model.merge(league_ep_per_bin, on=['x_bin','y_bin'], how='left')

df_model['EPAA'] = df_model['EP'] - df_model['EP_league_bin']

# ---------------- PER-PLAYER SUMMARY ----------------
player_summary = df_model.groupby(
    ['TEAM_ID','TEAM_NAME','PLAYER_ID','PLAYER_NAME','POSITION_GROUP']
).agg(
    total_shots=('EP','count'),
    avg_EP=('EP','mean'),
    total_EP=('EP','sum'),
    avg_EPAA=('EPAA','mean'),
    total_EPAA=('EPAA','sum')
).reset_index()

# Optional filter for low-volume players
min_shots = 50
player_summary_filtered = player_summary[player_summary['total_shots'] >= min_shots]

# ---------------- TOP 5 PER POSITION ----------------
positions = ['G','F','C']  # or 'Guard', 'Forward', 'Center' depending on your data
for pos in positions:
    pos_players = player_summary_filtered[player_summary_filtered['POSITION_GROUP'].str.upper().str.startswith(pos)]
    top5 = pos_players.sort_values(by='avg_EPAA', ascending=False).head(5)
    print(f"\nTop 5 {pos} by average EP Above League Average per shot:")
    print(top5[['TEAM_NAME','PLAYER_NAME','POSITION_GROUP','avg_EPAA','total_shots','total_EPAA']])

# ---------------- SAVE PLAYER SUMMARY ----------------
player_output_file = OUTPUT_DIR / "player_EP_and_EPAA_summary.csv"
player_summary_filtered.to_csv(player_output_file, index=False)
print(f"\nSaved per-player EP and EPAA performance to {player_output_file}")





