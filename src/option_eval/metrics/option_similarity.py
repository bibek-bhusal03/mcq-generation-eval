import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Any

class OptionSimilarityCalculator:
    """Calculate similarity between generated and gold options."""
    
    def batch_calculate(self, batch_generated_options: List[List[str]], batch_gold_options: List[List[str]], batch_embeddings: List[List[float]]) -> List[Dict[str, Any]]:
        results = []
        offset = 0
        for gen_options, gold_options in zip(batch_generated_options, batch_gold_options):
            num_options = len(gen_options)
            gen_embeddings = np.array(batch_embeddings[offset:offset + num_options])
            gold_embeddings = np.array(batch_embeddings[offset + num_options:offset + 2*num_options])
            offset += 2 * num_options
            """
            cosine_similarity function here returns matrix in following format:
                           Gold 0   Gold 1   Gold 2
            Gen 0           0.9      0.8      0.1
            Gen 2           0.2      0.7      0.6
            Gen 1           0.85     0.2      0.3           
            """
            similarity_matrix = cosine_similarity(gen_embeddings, gold_embeddings)

            """
            linear_sum_assignment minimizes the total cost of assignment but we want to maximize 
            total similarity hency the -similarity_matrix argument
            """
            row_ind, col_ind = linear_sum_assignment(-similarity_matrix)
            matched_similarities = similarity_matrix[row_ind, col_ind]
            
            results.append({
                'average_similarity': float(np.mean(matched_similarities)),
                'min_similarity': float(np.min(matched_similarities)),
                'max_similarity': float(np.max(matched_similarities)),
                'std_similarity': float(np.std(matched_similarities)),
            })
        return results