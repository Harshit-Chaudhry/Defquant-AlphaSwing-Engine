# main.py

import sys
import os
import pandas as pd

# Ensure src folder is in the Python path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.scoring.scorer import ScoringModel

def main():
    input_path = "src/data/raw_gainers.csv"     # Input data inside src/data
    output_path = "src/data/scored_stocks.csv"  # Output inside same

    try:
        df = pd.read_csv(input_path)
        model = ScoringModel(df)
        scored_df = model.score()

        # Save results
        scored_df.to_csv(output_path, index=False)
        print(f"[INFO] Scored data saved to: {output_path}")
        print(scored_df[['symbol', 'coName', 'final_score']].head(10))

    except FileNotFoundError:
        print(f"[ERROR] File not found: {input_path}")
    except KeyError as e:
        print(f"[ERROR] Missing expected column: {e}")
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")

if __name__ == "__main__":
    main()
