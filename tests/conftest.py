import os

os.environ.setdefault("CLAIMSENSE_OFFLINE", "1")   # tests never call a paid or rate-limited API
os.environ.setdefault("CLAIMSENSE_DEVICE", "cpu")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
