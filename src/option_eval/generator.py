import json
import re
from typing import Dict, Any, Optional, List
from core.utils import retry, stop_after_attempt, wait_exponential
from core.models import ollama_client
from option_eval.prompts_option import get_mcq_generation_prompt
from core.config import settings
import asyncio

class OptionGenerator:
    """Generate MCQ options using LLM."""
    
    def __init__(self):
        self.prompt_template = get_mcq_generation_prompt

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate(self, question: str, support_text: str) -> Optional[Dict[str, Any]]:
        try:
            prompt = self.prompt_template(question, support_text)
            response_text = await ollama_client.generate(
                settings.ollama_generator_model,
                prompt,
                temperature=0.0,
                max_tokens=96
            )
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                if 'correct_answer' in result and 'distractors' in result and len(result['distractors']) == 3:
                    all_options = [result['correct_answer']] + result['distractors']
                    return {
                        'correct_answer': result['correct_answer'],
                        'distractors': result['distractors'],
                        'all_options': all_options
                    }
            return None
        except Exception as e:
            print(f"Generation failed: {e}")
            return None

    async def batch_generate(self, items: List, semaphore: asyncio.Semaphore) -> List[Dict[str, Any]]:
        async def generate_one(item):
            async with semaphore:
                generated = await self.generate(item.question, item.support_text)
                return {'item': item, 'generated': generated}

        tasks = [generate_one(item) for item in items]
        return await asyncio.gather(*tasks)