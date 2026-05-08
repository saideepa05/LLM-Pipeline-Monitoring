import json
import os
from datetime import datetime

LOG_FILE = "logs/llm_logs.json"

class MonitorLogger:
    def __init__(self, log_path=LOG_FILE):
        self.log_path = log_path
        # Ensure log directory exists
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        # Ensure log file exists with an empty list
        if not os.path.exists(self.log_path):
            with open(self.log_path, 'w') as f:
                json.dump([], f)

    def log_request(self, record):
        """Appends a new record to the JSON logs."""
        try:
            with open(self.log_path, 'r+') as f:
                data = json.load(f)
                data.append(record)
                f.seek(0)
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Logging error: {e}")

    def update_feedback(self, request_id, feedback):
        """Updates a specific record with user feedback (e.g., 'thumbs up')."""
        try:
            with open(self.log_path, 'r+') as f:
                data = json.load(f)
                for record in data:
                    if record['request_id'] == request_id:
                        record['feedback'] = feedback
                        break
                f.seek(0)
                json.dump(data, f, indent=4)
                f.truncate()
        except Exception as e:
            print(f"Feedback update error: {e}")

    def get_logs(self):
        """Retrieves all logs."""
        try:
            with open(self.log_path, 'r') as f:
                return json.load(f)
        except:
            return []
