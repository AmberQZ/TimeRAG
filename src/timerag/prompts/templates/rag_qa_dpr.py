rag_qa_system = (
            "You are a reading comprehension assistant. Answer the following question using passages. "
            "If the answer is not in the passages, reply exactly with 'Answer: no answer.'\n"
            "Respond with 'Answer: ' followed by a concise answer. Do not explain.\n"
)

prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": "${prompt_user}"}
]
