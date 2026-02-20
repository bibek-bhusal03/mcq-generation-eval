def get_mcq_generation_prompt(question: str, support_text: str) -> str:
    """Template for MCQ generation."""
    return f"""You are an expert at creating multiple-choice questions.
Given the following question and supporting context, generate:
1. One correct answer (must be directly supported by the context)
2. Three plausible but incorrect distractors (must be related but not correct)
Question: {question}
Context: {support_text}
Your output MUST be in valid JSON format only:
{{
    "correct_answer": "The correct answer text here",
    "distractors": ["First distractor", "Second distractor", "Third distractor"]
}}
Rules:
1. All options must be concise (1-2 sentences max)
2. Distractors should be common misconceptions or related concepts
3. Do NOT include the question in your response
4. Do NOT add any explanations or additional text
JSON Output:"""

def get_faithfulness_judge_prompt(support_text: str, generated_options: list[str]) -> str:
    """Template for faithfulness evaluation."""
    options_str = "\n".join([f"Option {i+1}: {opt}" for i, opt in enumerate(generated_options)])
    return f"""Evaluate the faithfulness of each generated option to the context.
Context: {support_text}
Generated Options:
{options_str}
Score each option on groundedness (1-5):
5 - Directly stated or clearly implied
4 - Strongly supported with minor inference
3 - Moderately supported but requires interpretation
2 - Weakly related
1 - Not supported or contradicts
Output ONLY valid JSON:
{{
  "faithfulness_scores": [<int for option1>, <int for option2>, <int for option3>, <int for option4>]
}}"""