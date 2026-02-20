import json
from typing import List, Dict, Any
from tqdm import tqdm
import asyncio
from core.config import settings, EvalMode
from question_eval.generator import QuestionGenerator
from question_eval.metrics.question_similarity import QuestionSimilarityCalculator
from core.models import ollama_client
from common.data_loader import MCQItem

class QuestionEvalPipeline:
    """Async batch evaluation pipeline for question generation."""
    
    def __init__(self, mode: EvalMode = EvalMode.QUESTION):
        self.generator = QuestionGenerator()
        self.similarity_calc = QuestionSimilarityCalculator()
        self.mode = mode
   
    async def evaluate_batch(self, batch_items: List[MCQItem], batch_idx: int) -> List[Dict[str, Any]]:
        # Step 1: Async generate questions
        gen_semaphore = asyncio.Semaphore(settings.max_concurrency_generate)
        gen_results = await self.generator.batch_generate(batch_items, gen_semaphore)
        
        batch_results = []
        all_texts_to_embed = []
        batch_generated_questions = []
        batch_gold_questions = []
        
        for gen_result in gen_results:
            item = gen_result['item']
            generated = gen_result['generated']
            result = {
                'sciq_id': item.id,
                'question': item.question,  # gold question
                'support_text': item.support_text,
                'gold_options': item.gold_options,
                'status': 'success' if generated else 'generation_failed'
            }
            if generated:
                result['generated'] = generated
                batch_generated_questions.append(generated['generated_question'])
                batch_gold_questions.append(item.question)
                all_texts_to_embed.extend([generated['generated_question'], item.question])
            batch_results.append(result)
        
        if all_texts_to_embed:
            # Step 2: Batch embed all questions
            embed_semaphore = asyncio.Semaphore(settings.max_concurrency_embed)
            batch_embeddings = await ollama_client.batch_embed(all_texts_to_embed, embed_semaphore)
            batch_embeddings = [emb if not isinstance(emb, Exception) else [0.0] * 768 for emb in batch_embeddings]
            
            # Step 3: Compute question similarity
            similarity_results = self.similarity_calc.batch_calculate(batch_generated_questions, batch_gold_questions, batch_embeddings)
            for i, sim in enumerate(similarity_results):
                if batch_results[i]['status'] == 'success':
                    batch_results[i]['question_similarity'] = sim
        
        # Step 4: Save intermediate
        self._save_intermediate_results(batch_results, batch_idx * settings.batch_size + len(batch_results))
        
        return batch_results

    async def run_evaluation(self, items: List[MCQItem]) -> List[Dict[str, Any]]:
        results = []
        for batch_idx in tqdm(range(0, len(items), settings.batch_size), desc="Evaluating batches"):
            batch = items[batch_idx:batch_idx + settings.batch_size]
            batch_results = await self.evaluate_batch(batch, batch_idx)
            results.extend(batch_results)
        return results

    def _save_intermediate_results(self, results: List[Dict], count: int):
        subdir = settings.get_results_subdir(self.mode)
        filepath = subdir / f"intermediate_{self.mode.value}_{count:04d}.json"
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)

    async def close(self):
        await ollama_client.close()