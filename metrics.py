import pandas as pd
import json
import os

class MetricsManager:
    def __init__(self, log_path="logs/llm_logs.json"):
        self.log_path = log_path

    def load_logs(self):
        """Loads and converts logs to a DataFrame."""
        if not os.path.exists(self.log_path):
            return pd.DataFrame()
        
        with open(self.log_path, 'r') as f:
            data = json.load(f)
            return pd.DataFrame(data)

    def get_performance_metrics(self, df):
        """Calculates latency-related metrics."""
        if df.empty:
            return {}
        
        return {
            "avg_latency": df['total_latency'].mean(),
            "p95_latency": df['total_latency'].quantile(0.95),
            "max_latency": df['total_latency'].max(),
            "avg_retrieval_latency": df['retrieval_latency'].mean(),
            "avg_generation_latency": df['generation_latency'].mean()
        }

    def get_reliability_metrics(self, df):
        """Calculates success and error rates."""
        if df.empty:
            return {}
        
        counts = df['status'].value_counts()
        success_rate = counts.get('success', 0) / len(df)
        
        return {
            "success_rate": success_rate,
            "total_requests": len(df),
            "failures": counts.get('failure', 0)
        }

    def get_quality_metrics(self, df):
        """Calculates feedback and quality scores."""
        if df.empty:
            return {}
        
        # Assume 'feedback' is either 1 (Thumbs up) or 0 (Thumbs down)
        # Note: We'll map feedback in the app.
        feedback_df = df.dropna(subset=['feedback'])
        if feedback_df.empty:
            return {"avg_feedback": 0.0, "total_feedback": 0}
            
        return {
            "avg_feedback": feedback_df['feedback'].mean(),
            "total_feedback": len(feedback_df)
        }

if __name__ == "__main__":
    manager = MetricsManager()
    df = manager.load_logs()
    print(manager.get_performance_metrics(df))
