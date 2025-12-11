# pip install python-chess pandas tqdm xgboost scikit-learn
import pandas as pd
import chess
import chess.engine
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import numpy as np

# -----------------------
# CONFIG
# -----------------------
DATA_CSV =  "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\lichess_games_cleaned.csv" 
ENGINE_PATH = "D:\\stockfish\\stockfish-windows-x86-64-avx2.exe"  # path to stockfish
ENGINE_DEPTH = 8         # depth for feature extraction
OUTPUT_CSV = "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\features_stockfish.csv"

# -----------------------
# Load data
# -----------------------
df = pd.read_csv(DATA_CSV)
print("Loaded games:", len(df))

# Map results for ML (XGBoost: 0,1,2)
result_map = {-1: 0, 0: 1, 1: 2}
def map_result(res):
    if res == "1-0": return 1
    elif res == "0-1": return -1
    else: return 0
df['target'] = df['Result'].apply(map_result)
df['target_mapped'] = df['target'].map(result_map)

# -----------------------
# Feature Extraction
# -----------------------
engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
features = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
    try:
        board = chess.Board()
        moves = row['Moves'].split()
        cp_list = []
        prev_cp = 0

        for move_san in moves:
            if move_san.endswith('.'):
                continue
            if move_san in ("1-0","0-1","1/2-1/2","*"):
                continue
            try:
                move = board.parse_san(move_san)
            except:
                continue
            board.push(move)

            # Evaluate each move
            info = engine.analyse(board, chess.engine.Limit(depth=ENGINE_DEPTH))
            score = info['score'].white()
            if score.is_mate():
                cp = 100000 if score.mate() > 0 else -100000
            else:
                cp = score.score()
            cp_list.append(cp)
            prev_cp = cp

        if len(cp_list) == 0:
            continue

        # Aggregate features
        features.append({
            'WhiteElo': row['WhiteElo'],
            'BlackElo': row['BlackElo'],
            'number_moves': row['number_moves'],
            'cp_avg': np.mean(cp_list),
            'cp_max': np.max(cp_list),
            'cp_min': np.min(cp_list),
            'cp_std': np.std(cp_list),
            'blunders': sum([1 for i in range(1,len(cp_list)) if cp_list[i]-cp_list[i-1] < -150]),
            'target': row['target_mapped']
        })

    except Exception as e:
        print("Error in game", idx, e)
        continue

engine.quit()

features_df = pd.DataFrame(features)
features_df.to_csv("features_full_game.csv", index=False)
print("Saved features CSV")

# -----------------------
# Train XGBoost
# -----------------------
X = features_df[['WhiteElo','BlackElo','number_moves','cp_avg','cp_max','cp_min','cp_std','blunders']].fillna(0)
y = features_df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=3,
    eval_metric='mlogloss',
    n_estimators=300,
    max_depth=6,
    learning_rate=0.10
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Example prediction
example = X_test.iloc[0:1]
pred_class = model.predict(example)[0]
inverse_map = {0: -1, 1: 0, 2: 1}
print("Example prediction (White perspective):", inverse_map[pred_class])