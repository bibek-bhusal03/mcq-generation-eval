import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any

class QuestionSimilarityCalculator:
    """Calculate similarity between generated and gold questions."""
    
    def batch_calculate(self, batch_generated_questions: List[str], batch_gold_questions: List[str], batch_embeddings: List[List[float]]) -> List[float]:
        results = []
        offset = 0
        for _ in batch_generated_questions:
            gen_emb = np.array(batch_embeddings[offset])
            gold_emb = np.array(batch_embeddings[offset + 1])
            sim = cosine_similarity([gen_emb], [gold_emb])[0][0]
            results.append(float(sim))
            offset += 2
        return results