# pip install python-chess pandas tqdm xgboost scikit-learn joblib
import pandas as pd
import chess
import chess.engine
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import numpy as np
import joblib

# -----------------------
# CONFIG
# -----------------------
DATA_CSV = "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\lichess_games_cleaned.csv"
ENGINE_PATH = "D:\\stockfish\\stockfish-windows-x86-64-avx2.exe"
ENGINE_DEPTH = 12
MOVES_PER_SEGMENT = 5
OUTPUT_CSV = "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\position_features.csv"
MODEL_PATH = "position_evaluator.json"

# -----------------------
# Position Feature Extraction (NO STOCKFISH HERE!)
# -----------------------
def extract_rich_position_features(board):
    """
    Extract comprehensive position features that a chess player would consider.
    NO ENGINE EVALUATION - pure positional analysis.
    """
    piece_values = {
        chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000
    }
    
    # === MATERIAL ===
    white_material = sum(len(board.pieces(pt, chess.WHITE)) * val 
                        for pt, val in piece_values.items())
    black_material = sum(len(board.pieces(pt, chess.BLACK)) * val 
                        for pt, val in piece_values.items())
    material_balance = white_material - black_material
    
    # === PIECE COUNTS ===
    white_queens = len(board.pieces(chess.QUEEN, chess.WHITE))
    black_queens = len(board.pieces(chess.QUEEN, chess.BLACK))
    white_rooks = len(board.pieces(chess.ROOK, chess.WHITE))
    black_rooks = len(board.pieces(chess.ROOK, chess.BLACK))
    white_bishops = len(board.pieces(chess.BISHOP, chess.WHITE))
    black_bishops = len(board.pieces(chess.BISHOP, chess.BLACK))
    white_knights = len(board.pieces(chess.KNIGHT, chess.WHITE))
    black_knights = len(board.pieces(chess.KNIGHT, chess.BLACK))
    white_pawns = len(board.pieces(chess.PAWN, chess.WHITE))
    black_pawns = len(board.pieces(chess.PAWN, chess.BLACK))
    
    # === CENTER CONTROL ===
    center = [chess.D4, chess.D5, chess.E4, chess.E5]
    extended_center = [chess.C3, chess.C4, chess.C5, chess.C6,
                       chess.D3, chess.D4, chess.D5, chess.D6,
                       chess.E3, chess.E4, chess.E5, chess.E6,
                       chess.F3, chess.F4, chess.F5, chess.F6]
    
    white_center_control = sum(len(board.attackers(chess.WHITE, sq)) for sq in center)
    black_center_control = sum(len(board.attackers(chess.BLACK, sq)) for sq in center)
    
    white_ext_center = sum(len(board.attackers(chess.WHITE, sq)) for sq in extended_center)
    black_ext_center = sum(len(board.attackers(chess.BLACK, sq)) for sq in extended_center)
    
    # Pieces IN center
    white_pieces_in_center = sum(1 for sq in center if board.piece_at(sq) and board.piece_at(sq).color == chess.WHITE)
    black_pieces_in_center = sum(1 for sq in center if board.piece_at(sq) and board.piece_at(sq).color == chess.BLACK)
    
    # === KING SAFETY ===
    white_king_sq = board.king(chess.WHITE)
    black_king_sq = board.king(chess.BLACK)
    
    # King position
    white_king_file = chess.square_file(white_king_sq)
    white_king_rank = chess.square_rank(white_king_sq)
    black_king_file = chess.square_file(black_king_sq)
    black_king_rank = chess.square_rank(black_king_sq)
    
    # King centralization (good in endgame, bad in opening/middlegame)
    white_king_center_dist = abs(white_king_file - 3.5) + abs(white_king_rank - 3.5)
    black_king_center_dist = abs(black_king_file - 3.5) + abs(black_king_rank - 3.5)
    
    # Pawn shield (pawns near king)
    white_pawn_shield = 0
    black_pawn_shield = 0
    for df in [-1, 0, 1]:
        for dr in [1, -1]:
            try:
                sq = chess.square(white_king_file + df, white_king_rank + dr)
                if board.piece_at(sq) == chess.Piece(chess.PAWN, chess.WHITE):
                    white_pawn_shield += 1
            except:
                pass
            try:
                sq = chess.square(black_king_file + df, black_king_rank + dr)
                if board.piece_at(sq) == chess.Piece(chess.PAWN, chess.BLACK):
                    black_pawn_shield += 1
            except:
                pass
    
    # Attackers near king
    white_king_attackers = sum(len(board.attackers(chess.BLACK, sq)) 
                              for sq in [white_king_sq] + list(board.attacks(white_king_sq)))
    black_king_attackers = sum(len(board.attackers(chess.WHITE, sq))
                              for sq in [black_king_sq] + list(board.attacks(black_king_sq)))
    
    # === PAWN STRUCTURE ===
    white_pawn_sqs = board.pieces(chess.PAWN, chess.WHITE)
    black_pawn_sqs = board.pieces(chess.PAWN, chess.BLACK)
    
    # Doubled pawns
    white_doubled = sum(1 for f in range(8) if sum(1 for sq in white_pawn_sqs if chess.square_file(sq) == f) > 1)
    black_doubled = sum(1 for f in range(8) if sum(1 for sq in black_pawn_sqs if chess.square_file(sq) == f) > 1)
    
    # Isolated pawns (no friendly pawns on adjacent files)
    white_isolated = sum(1 for sq in white_pawn_sqs 
                        if not any(chess.square_file(s) in [chess.square_file(sq)-1, chess.square_file(sq)+1] 
                                  for s in white_pawn_sqs if s != sq))
    black_isolated = sum(1 for sq in black_pawn_sqs
                        if not any(chess.square_file(s) in [chess.square_file(sq)-1, chess.square_file(sq)+1]
                                  for s in black_pawn_sqs if s != sq))
    
    # Passed pawns (advanced estimate)
    white_passed = sum(1 for sq in white_pawn_sqs if chess.square_rank(sq) >= 5)
    black_passed = sum(1 for sq in black_pawn_sqs if chess.square_rank(sq) <= 2)
    
    # Backward pawns (on lower rank than neighbors)
    white_backward = sum(1 for sq in white_pawn_sqs
                        if chess.square_rank(sq) < 6 and
                        all(chess.square_rank(s) > chess.square_rank(sq) 
                            for s in white_pawn_sqs 
                            if abs(chess.square_file(s) - chess.square_file(sq)) == 1))
    black_backward = sum(1 for sq in black_pawn_sqs
                        if chess.square_rank(sq) > 1 and
                        all(chess.square_rank(s) < chess.square_rank(sq)
                            for s in black_pawn_sqs
                            if abs(chess.square_file(s) - chess.square_file(sq)) == 1))
    
    # === MOBILITY ===
    white_mobility = len(list(board.legal_moves)) if board.turn == chess.WHITE else 0
    black_mobility = len(list(board.legal_moves)) if board.turn == chess.BLACK else 0
    
    # Mobility for opponent
    board.turn = not board.turn
    if board.turn == chess.WHITE:
        white_mobility = len(list(board.legal_moves))
    else:
        black_mobility = len(list(board.legal_moves))
    board.turn = not board.turn
    
    # === PIECE ACTIVITY ===
    # Knights on rim
    white_knights_rim = sum(1 for sq in board.pieces(chess.KNIGHT, chess.WHITE)
                           if chess.square_file(sq) in [0, 7] or chess.square_rank(sq) in [0, 7])
    black_knights_rim = sum(1 for sq in board.pieces(chess.KNIGHT, chess.BLACK)
                           if chess.square_file(sq) in [0, 7] or chess.square_rank(sq) in [0, 7])
    
    # Rooks on open files
    white_rooks_open = 0
    black_rooks_open = 0
    for sq in board.pieces(chess.ROOK, chess.WHITE):
        file = chess.square_file(sq)
        if not any(chess.square_file(p) == file for p in white_pawn_sqs):
            white_rooks_open += 1
    for sq in board.pieces(chess.ROOK, chess.BLACK):
        file = chess.square_file(sq)
        if not any(chess.square_file(p) == file for p in black_pawn_sqs):
            black_rooks_open += 1
    
    # === DEVELOPMENT (Opening phase) ===
    # Pieces developed from starting squares
    starting_minors_white = [chess.B1, chess.C1, chess.F1, chess.G1]
    starting_minors_black = [chess.B8, chess.C8, chess.F8, chess.G8]
    
    white_developed = sum(1 for sq in starting_minors_white if board.piece_at(sq) is None)
    black_developed = sum(1 for sq in starting_minors_black if board.piece_at(sq) is None)
    
    # === GAME STATE ===
    is_check = 1 if board.is_check() else 0
    num_pieces = len(board.piece_map())
    
    return {
        # Material
        'material_balance': material_balance,
        'queen_diff': white_queens - black_queens,
        'rook_diff': white_rooks - black_rooks,
        'bishop_diff': white_bishops - black_bishops,
        'knight_diff': white_knights - black_knights,
        'pawn_diff': white_pawns - black_pawns,
        
        # Center control
        'center_control': white_center_control - black_center_control,
        'extended_center_control': white_ext_center - black_ext_center,
        'pieces_in_center': white_pieces_in_center - black_pieces_in_center,
        
        # King safety
        'white_king_file': white_king_file,
        'white_king_rank': white_king_rank,
        'black_king_file': black_king_file,
        'black_king_rank': black_king_rank,
        'king_center_dist_diff': black_king_center_dist - white_king_center_dist,
        'pawn_shield_diff': white_pawn_shield - black_pawn_shield,
        'king_attackers_diff': black_king_attackers - white_king_attackers,
        
        # Pawn structure
        'doubled_pawns_diff': black_doubled - white_doubled,
        'isolated_pawns_diff': black_isolated - white_isolated,
        'passed_pawns_diff': white_passed - black_passed,
        'backward_pawns_diff': black_backward - white_backward,
        
        # Mobility & Activity
        'mobility_diff': white_mobility - black_mobility,
        'knights_rim_diff': black_knights_rim - white_knights_rim,
        'rooks_open_files_diff': white_rooks_open - black_rooks_open,
        'development_diff': white_developed - black_developed,
        
        # Game state
        'is_check': is_check,
        'num_pieces': num_pieces,
        'whose_turn': 1 if board.turn == chess.WHITE else 0,
    }

def cp_to_win_probability(cp):
    """Convert CP to win probability (for ground truth labels)"""
    if cp > 10000:
        return 1.0
    elif cp < -10000:
        return 0.0
    return 1 / (1 + 10 ** (-cp / 400))

# -----------------------
# Load Data
# -----------------------
df = pd.read_csv(DATA_CSV)
print(f"Loaded games: {len(df)}")

def map_result(res):
    if res == "1-0": return 1.0
    elif res == "0-1": return 0.0
    else: return 0.5

df['actual_result'] = df['Result'].apply(map_result)
print(f"Using all {len(df)} games")

# -----------------------
# Create Training Dataset
# -----------------------
print("\n" + "="*50)
print("PHASE 1: Creating Position Dataset")
print("="*50)

engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
positions = []

for idx, row in tqdm(df.iterrows(), min(len(df), 5000 ), max(len(df), 5000),   total=max(len(df), 5000), desc="Analyzing positions"):
    try:
        board = chess.Board()
        moves_str = row['Moves'].split()
        
        move_list = []
        for move_san in moves_str:
            if move_san.endswith('.') or move_san in ("1-0", "0-1", "1/2-1/2", "*"):
                continue
            try:
                move = board.parse_san(move_san)
                move_list.append(move)
                board.push(move)
            except:
                continue
        
        if len(move_list) < 10:
            continue
        
        # Sample positions throughout the game
        board = chess.Board()
        for move_num in range(MOVES_PER_SEGMENT, len(move_list) + 1, MOVES_PER_SEGMENT):
            temp_board = chess.Board()
            for move in move_list[:move_num]:
                temp_board.push(move)
            
            # Get Stockfish evaluation (GROUND TRUTH LABEL)
            try:
                info = engine.analyse(temp_board, chess.engine.Limit(depth=ENGINE_DEPTH))
                score = info['score'].white()
                
                if score.is_mate():
                    cp = 10000 if score.mate() > 0 else -10000
                else:
                    cp = min(max(score.score(), -2000), 2000)
                
                win_prob = cp_to_win_probability(cp)
                
            except Exception:
                continue
            
            # Extract position features (NO STOCKFISH!)
            pos_features = extract_rich_position_features(temp_board)
            
            # Game context
            game_phase = 0 if move_num <= 10 else (1 if pos_features['num_pieces'] >= 25 else 2)
            
            positions.append({
                'game_id': idx,
                'move_number': move_num,
                'game_progress': move_num / len(move_list),
                'white_elo': row['WhiteElo'],
                'black_elo': row['BlackElo'],
                'elo_diff': row['WhiteElo'] - row['BlackElo'],
                **pos_features,
                'game_phase': game_phase,
                # LABELS (what we predict)
                'target_win_prob': win_prob,  # From Stockfish
                'target_result': row['actual_result']  # Actual game outcome
            })
            
    except Exception as e:
        continue

engine.quit()

positions_df = pd.DataFrame(positions)
positions_df.to_csv(OUTPUT_CSV, index=False)

print(f"\nCreated {len(positions_df)} position samples from {positions_df['game_id'].nunique()} games")
print(f"Avg positions per game: {len(positions_df) / positions_df['game_id'].nunique():.1f}")

# -----------------------
# Train Model (NO STOCKFISH FEATURES!)
# -----------------------
print("\n" + "="*50)
print("PHASE 2: Training Position Evaluator")
print("="*50)

# CRITICAL: Only use features that can be calculated WITHOUT an engine
feature_cols = [
    # Context
    'game_progress', 'white_elo', 'black_elo', 'elo_diff',
    
    # Material
    'material_balance', 'queen_diff', 'rook_diff', 'bishop_diff', 'knight_diff', 'pawn_diff',
    
    # Center
    'center_control', 'extended_center_control', 'pieces_in_center',
    
    # King safety
    'white_king_file', 'white_king_rank', 'black_king_file', 'black_king_rank',
    'king_center_dist_diff', 'pawn_shield_diff', 'king_attackers_diff',
    
    # Pawn structure
    'doubled_pawns_diff', 'isolated_pawns_diff', 'passed_pawns_diff', 'backward_pawns_diff',
    
    # Activity
    'mobility_diff', 'knights_rim_diff', 'rooks_open_files_diff', 'development_diff',
    
    # State
    'is_check', 'num_pieces', 'whose_turn', 'game_phase'
]

X = positions_df[feature_cols].fillna(0)
y = positions_df['target_win_prob']  # Predict win probability

# Split by games
unique_games = positions_df['game_id'].unique()
train_games, test_games = train_test_split(unique_games, test_size=0.2, random_state=42)

train_mask = positions_df['game_id'].isin(train_games)
test_mask = positions_df['game_id'].isin(test_games)

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Train
model = xgb.XGBRegressor(
    n_estimators=600,
    max_depth=8,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.5,
    random_state=42
)

print("Training model...")
model.fit(X_train, y_train, verbose=False)

# Evaluate
y_pred = np.clip(model.predict(X_test), 0, 1)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"\nPerformance:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Pred range: [{y_pred.min():.3f}, {y_pred.max():.3f}]")
print(f"Pred mean: {y_pred.mean():.3f} | True mean: {y_test.mean():.3f}")

# Classification accuracy
y_pred_class = np.where(y_pred > 0.6, 1.0, np.where(y_pred < 0.4, 0.0, 0.5))
y_test_class = np.where(y_test > 0.6, 1.0, np.where(y_test < 0.4, 0.0, 0.5))
correct = (y_pred_class == y_test_class).sum()
print(f"\nAccuracy: {correct / len(y_test):.2%}")

# Feature importance
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Features:")
print(importance_df.head(15).to_string(index=False))

model.save_model(MODEL_PATH)
joblib.dump(feature_cols, "position_features.pkl")

print(f"\nModel saved to {MODEL_PATH}")

# -----------------------
# Test on Real Game
# -----------------------
print("\n" + "="*50)
print("LIVE POSITION EVALUATION (No Stockfish!)")
print("="*50)

test_game_id = test_games[5]
game_positions = positions_df[positions_df['game_id'] == test_game_id].sort_values('move_number')

print(f"\nGame {test_game_id}")
print(f"White: {game_positions.iloc[0]['white_elo']:.0f} ELO")
print(f"Black: {game_positions.iloc[0]['black_elo']:.0f} ELO")
print(f"Actual Result: {['Black Won', 'Draw', 'White Won'][int(game_positions.iloc[0]['target_result']*2)]}\n")

print(f"{'Move':<6} {'Predicted':<12} {'Stockfish':<12} {'Diff':<10} {'White%':<10} {'Black%':<10}")
print("-"*70)

for _, pos in game_positions.iterrows():
    pred = np.clip(model.predict(X.loc[pos.name].values.reshape(1, -1))[0], 0, 1)
    true = pos['target_win_prob']
    diff = abs(pred - true)
    
    white_pct = max(0, (pred - 0.5) * 2)
    black_pct = max(0, (0.5 - pred) * 2)
    
    print(f"{pos['move_number']:<6.0f} {pred:<12.3f} {true:<12.3f} {diff:<10.3f} "
          f"{white_pct:<10.1%} {black_pct:<10.1%}")

print("\n" + "="*50)
print("SUCCESS! Model evaluates positions WITHOUT Stockfish!")
print("="*50)