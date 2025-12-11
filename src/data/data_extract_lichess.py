import zstandard as zstd
import chess.pgn
import pandas as pd
import io
from pathlib import Path

def extract_pgn_zst(zst_file_path, output_excel_path, max_games=None):
    """
    Extract PGN data from .pgn.zst file and convert to Excel
    
    Args:
        zst_file_path: Path to the .pgn.zst file
        output_excel_path: Path for the output Excel file
        max_games: Maximum number of games to process (None for all)
    """
    
    print(f"Reading compressed file: {zst_file_path}")
    
    # Decompress the .zst file
    dctx = zstd.ZstdDecompressor()
    
    games_data = []
    
    with open(zst_file_path, 'rb') as compressed_file:
        with dctx.stream_reader(compressed_file) as reader:
            text_stream = io.TextIOWrapper(reader, encoding='utf-8')
            
            game_count = 0
            while True:
                game = chess.pgn.read_game(text_stream)
                
                if game is None:
                    break
                
                # Extract game information
                headers = game.headers
                
                game_info = {
                    'Event': headers.get('Event', ''),
                    'Site': headers.get('Site', ''),
                    'Date': headers.get('Date', ''),
                    'Round': headers.get('Round', ''),
                    'White': headers.get('White', ''),
                    'Black': headers.get('Black', ''),
                    'Result': headers.get('Result', ''),
                    'WhiteElo': headers.get('WhiteElo', ''),
                    'BlackElo': headers.get('BlackElo', ''),
                    'TimeControl': headers.get('TimeControl', ''),
                    'ECO': headers.get('ECO', ''),
                    'Opening': headers.get('Opening', ''),
                    'Termination': headers.get('Termination', ''),
                    'Moves': game.mainline_moves().__str__()
                }
                
                games_data.append(game_info)
                game_count += 1
                
                if game_count % 1000 == 0:
                    print(f"Processed {game_count} games...")
                
                if max_games and game_count >= max_games:
                    print(f"Reached maximum of {max_games} games")
                    break
    
    print(f"Total games processed: {game_count}")
    
    # Create DataFrame and export to Excel
    df = pd.DataFrame(games_data)
    
    print(f"Saving to Excel: {output_excel_path}")
    df.to_excel(output_excel_path, index=False, engine='openpyxl')
    
    print(f"Successfully created Excel file with {len(df)} games!")
    return df

# Example usage
if __name__ == "__main__":
    # Adjust these paths to your files
    zst_file = "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\lichess_db_standard_rated_2017-02.pgn.zst"
    excel_file = "C:\\Users\\mohamed\\OneDrive\\Bureau\\ChessProject-main\\data\\lichess_db_standard_rated_2017-02.xlsx"

    
    # Your input file
     # Your output file
    
    # Process first 10000 games (remove max_games parameter to process all)
    df = extract_pgn_zst(zst_file, excel_file, max_games=150000)
    
    # Display basic statistics
    print("\nDataset Statistics:")
    print(f"Total games: {len(df)}")
    print(f"\nColumns: {', '.join(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())