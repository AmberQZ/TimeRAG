rag_qa_system = (
    "You are an advanced reading comprehension assistant. For each question, try to answer directly. "
    "Only output with 'Answer: ' and give a single concise, definitive answer. Do Not include any explanations."
    "If you do not know the answer, reply with 'Answer: no answer.' \n\n"
)

prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": "${prompt_user}"}
]
