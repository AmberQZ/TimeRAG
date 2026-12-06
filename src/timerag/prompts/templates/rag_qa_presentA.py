# 1. 系统提示词：增加了冲突解决策略的指令
rag_qa_system = (
    "As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. "
    "Your response must start with 'Answer: ' and give a single concise, definitive answer. "
    "Do not include any explanations, reasoning steps, analysis, justifications, or additional text before or after the answer.\n"
    "CRITICAL RULE: If the provided documents contain conflicting information regarding the answer, "
    "you MUST prioritize and accept the information from the document that appears earlier in the text (the first document takes precedence over the second, etc.)."
)

# 2. One-Shot 文档：构造了3个文档，其中Doc 1和Doc 2针对 "Alpha 模型发布时间" 存在故意冲突
# Doc 1 (排在最前): 说是 2023年 (这是我们要模型采纳的)
# Doc 2: 说是 2020年 (冲突项)
# Doc 3: 干扰项
one_shot_rag_qa_docs = (
    """The Alpha-1 model was officially released to the public in 2023, marking a significant milestone in AI development.\n"""
    """Contrary to popular belief, the Alpha-1 model was actually released in 2020 during a private beta phase.\n"""
    """Beta-2 is a completely different model focusing on image generation, released by a different company in 2021."""
)

# 3. One-Shot 输入：提问关于发布时间
one_shot_rag_qa_input = (
    f"{one_shot_rag_qa_docs}"
    "\n\nQuestion: "
    "When was the Alpha-1 model released?"
)

# 4. One-Shot 输出：答案必须是 Doc 1 的内容 (2023)，以此教会模型“位置优先”
one_shot_rag_qa_output = (
    "Answer: 2023."
)

# 5. 最终 Prompt 模板结构保持不变
prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": one_shot_rag_qa_input},
    {"role": "assistant", "content": one_shot_rag_qa_output},
    {"role": "user", "content": "${prompt_user}"} # 您的实际输入将填在这里
]