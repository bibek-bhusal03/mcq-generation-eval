import json
from typing import List, Dict, Any
from tqdm import tqdm
import asyncio
from core.config import settings, EvalMode
from option_eval.generator import OptionGenerator
from option_eval.metrics.option_similarity import OptionSimilarityCalculator
from core.models import ollama_client
from option_eval.prompts_option import get_faithfulness_judge_prompt
from core.utils import retry, stop_after_attempt, wait_exponential
from common.data_loader import MCQItem
from sklearn.metrics.pairwise import cosine_similarity
import re
import numpy as np

class OptionEvalPipeline:
    """Async batch evaluation pipeline for option generation."""
    
    def __init__(self, mode: EvalMode = EvalMode.OPTION):
        self.generator = OptionGenerator()
        self.similarity_calc = OptionSimilarityCalculator()
        self.mode = mode
   
    async def evaluate_batch(self, batch_items: List[MCQItem], batch_idx: int) -> List[Dict[str, Any]]:
        # Step 1: Async generate MCQs
        gen_semaphore = asyncio.Semaphore(settings.max_concurrency_generate)
        gen_results = await self.generator.batch_generate(batch_items, gen_semaphore)
        
        batch_results = []
        all_texts_to_embed = []
        batch_generated_options = []
        batch_gold_options = []
        
        for gen_result in gen_results:
            item = gen_result['item']
            generated = gen_result['generated']
            result = {
                'sciq_id': item.id,
                'question': item.question,
                'support_text': item.support_text,
                'gold_correct': item.gold_correct,
                'gold_distractors': item.gold_distractors,
                'status': 'success' if generated else 'generation_failed'
            }
            if generated:
                result['generated'] = generated
                batch_generated_options.append(generated['all_options'])
                batch_gold_options.append(item.gold_options)
                all_texts_to_embed.extend(generated['all_options'] + item.gold_options)
            batch_results.append(result)
        
        if all_texts_to_embed:
            # Step 2: Batch embed all options
            embed_semaphore = asyncio.Semaphore(settings.max_concurrency_embed)
            batch_embeddings = await ollama_client.batch_embed(all_texts_to_embed, embed_semaphore)
            batch_embeddings = [emb if not isinstance(emb, Exception) else [0.0] * 768 for emb in batch_embeddings]
            
            # Step 3: Compute option similarity
            similarity_results = self.similarity_calc.batch_calculate(batch_generated_options, batch_gold_options, batch_embeddings)
            for i, sim_result in enumerate(similarity_results):
                if batch_results[i]['status'] == 'success':
                    batch_results[i]['option_similarity'] = sim_result
        
            # Step 4: Compute answer correctness (embedding-based)
            correctness_embeds = []
            for result in batch_results:
                if result['status'] == 'success':
                    correctness_embeds.extend([result['generated']['correct_answer'], result['gold_correct']])

            if correctness_embeds:
                correctness_embeds_list = await ollama_client.batch_embed(correctness_embeds, embed_semaphore)
                correctness_embeds_list = [emb if not isinstance(emb, Exception) else [0.0] * 768 for emb in correctness_embeds_list]
                offset = 0
                for i in range(len(batch_results)):
                    if batch_results[i]['status'] == 'success':
                        gen_emb = np.array(correctness_embeds_list[offset])
                        gold_emb = np.array(correctness_embeds_list[offset + 1])
                        sim = cosine_similarity([gen_emb], [gold_emb])[0][0]
                        score = self._map_sim_to_score(sim)
                        batch_results[i]['answer_correctness'] = {'score': score, 'normalized': score / 5.0}
                        offset += 2
        
        # Step 5: Async judge faithfulness (LLM)
        judge_semaphore = asyncio.Semaphore(settings.max_concurrency_judge)
        judge_tasks = [self.judge_faithfulness(result) if result['status'] == 'success' else asyncio.sleep(0, result=None) for result in batch_results]
        
        async def bounded_judge(task, sem):
            async with sem:
                return await task
        
        judged = await asyncio.gather(*[bounded_judge(task, judge_semaphore) for task in judge_tasks], return_exceptions=True)
        judged = [j if not isinstance(j, Exception) else {'faithfulness_scores': [1, 1, 1, 1]} for j in judged]
        
        for i, judge_result in enumerate(judged):
            if judge_result:
                faithfulness_scores = judge_result['faithfulness_scores']
                avg_faith = sum(faithfulness_scores) / len(faithfulness_scores)
                batch_results[i]['faithfulness'] = {
                    'average_score': avg_faith,
                    'average_normalized': avg_faith / 5.0,
                    'per_option': [{'score': s} for s in faithfulness_scores]
                }
        
        # Step 6: Save intermediate
        self._save_intermediate_results(batch_results, batch_idx * settings.batch_size + len(batch_results))
        
        return batch_results

    def _map_sim_to_score(self, sim: float) -> int:
        if sim >= 0.92:
            return 5
        elif sim >= 0.88:
            return 4
        elif sim >= 0.82:
            return 3
        elif sim >= 0.75:
            return 2
        else:
            return 1

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def judge_faithfulness(self, result: Dict[str, Any]) -> Dict[str, Any]:
        prompt = get_faithfulness_judge_prompt(
            result['support_text'],
            result['generated']['all_options']
        )
        response_text = await ollama_client.generate(
            settings.ollama_judge_model,
            prompt,
            temperature=0.0,
            max_tokens=96
        )
        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        return {'faithfulness_scores': [1, 1, 1, 1]}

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