from datasets import load_dataset
import pandas as pd
import json
import random
from typing import List, Dict, Any, Union, Literal
from dataclasses import dataclass
from pathlib import Path
from core.config import settings

@dataclass
class MCQItem:
    """Data class for MCQ items."""
    id: int
    question: str
    support_text: str
    gold_correct: str
    gold_distractors: List[str]
   
    @property
    def gold_options(self) -> List[str]:
        """Get all gold options including correct answer."""
        return [self.gold_correct] + self.gold_distractors

class SciQDataLoader:
    """Loader for SciQ dataset with sampling."""
   
    def __init__(self, split: str = "test"):
        self.split = split
        self.dataset = None
        self.loaded_items = []
   
    def load(self) -> List[MCQItem]:
        """Load and transform SciQ dataset."""
        print(f"Loading SciQ dataset ({self.split} split)...")
        dataset = load_dataset("allenai/sciq", split=self.split)
       
        items = []
        for idx, item in enumerate(dataset):
            mcq_item = MCQItem(
                id=idx,
                question=item['question'],
                support_text=item['support'],
                gold_correct=item['correct_answer'],
                gold_distractors=[
                    item['distractor1'],
                    item['distractor2'],
                    item['distractor3']
                ]
            )
            items.append(mcq_item)
       
        self.loaded_items = items
        print(f"Loaded {len(items)} items")
        return items
   
    def sample_items(self, items: List[MCQItem] = None) -> List[MCQItem]:
        """Sample items based on configuration."""
        if items is None:
            items = self.loaded_items
       
        sample_size = settings.sample_size
        method = settings.sampling_method
        seed = settings.random_seed
       
        if sample_size == "all":
            return items
       
        if method == "random":
            if seed:
                random.seed(seed)
            return random.sample(items, min(sample_size, len(items)))
        else:  # sequential
            return items[:sample_size]
   
    def save_to_disk(self, items: List[MCQItem], filename: str = "sciq_transformed.json"):
        """Save transformed data to disk."""
        filepath = settings.data_dir / filename
       
        data = []
        for item in items:
            data.append({
                'id': item.id,
                'question': item.question,
                'support_text': item.support_text,
                'gold_correct': item.gold_correct,
                'gold_distractors': item.gold_distractors
            })
       
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
       
        print(f"Data saved to {filepath}")
        return filepath
   
    def load_from_disk(self, filename: str = "sciq_transformed.json") -> List[MCQItem]:
        """Load data from disk."""
        filepath = settings.data_dir / filename
       
        with open(filepath, 'r') as f:
            data = json.load(f)
       
        items = []
        for item_data in data:
            mcq_item = MCQItem(
                id=item_data['id'],
                question=item_data['question'],
                support_text=item_data['support_text'],
                gold_correct=item_data['gold_correct'],
                gold_distractors=item_data['gold_distractors']
            )
            items.append(mcq_item)
       
        print(f"Loaded {len(items)} items from {filepath}")
        return items