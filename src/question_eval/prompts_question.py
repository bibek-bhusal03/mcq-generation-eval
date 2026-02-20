def get_question_generation_prompt(support_text: str, options: list[str]) -> str:
    """Template for question generation from context + options."""
    options_str = "\n".join([f"- {opt}" for opt in options])
    return f"""You are an expert at creating multiple-choice questions.
Given the following context and 4 options (one correct, three distractors), generate:
1. One natural-sounding question that is answerable exactly by the correct option, based on the context.
Context: {support_text}
Options:
{options_str}
Your output MUST be in valid JSON format only:
{{
    "generated_question": "The question text here"
}}
Rules:
1. Question must be concise (1 sentence)
2. Must be directly based on context
3. Do NOT include options in the question
4. Do NOT add explanations
JSON Output:"""