from tenacity import retry, stop_after_attempt, wait_exponential
from core.config import settings
import json
from pathlib import Path
from typing import List, Dict

def save_json(results: List[Dict], filepath: Path):
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=str)