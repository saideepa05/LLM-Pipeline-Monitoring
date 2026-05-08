import pandas as pd
from pipeline import InventoryPipeline
from evaluator import Evaluator
from logger import MonitorLogger
import os

def main():
    # 1. Initialize
    pipeline = InventoryPipeline()
    evaluator = Evaluator()
    logger = MonitorLogger()

    # 2. Load dataset
    dataset_path = "dataset/validation_set.csv"
    if not os.path.exists(dataset_path):
        print("Dataset not found!")
        return
    
    df_val = pd.read_csv(dataset_path)
    print(f"Running offline evaluation on {len(df_val)} queries...")

    # 3. Run evaluation
    results = evaluator.evaluate_offline(df_val, pipeline)

    # 4. Log results
    for record in results:
        logger.log_request(record)
    
    print("Evaluation completed and logs updated.")

if __name__ == "__main__":
    main()
