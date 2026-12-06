import os
from typing import List
import json
import argparse
import logging
from src.timerag.utils.config_utils import BaseConfig
from src.timerag import TimeRAG
from tqdm import tqdm
import tiktoken
import re

ENCODER = None

def encode_string_by_tiktoken(content: str, model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.encoding_for_model(model_name)
    tokens = ENCODER.encode(content)
    return tokens

def decode_tokens_by_tiktoken(tokens: list[int], model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.encoding_for_model(model_name)
    content = ENCODER.decode(tokens)
    return content

def chunking_by_token_size(
    content: str, overlap_token_size=0, max_token_size=1200, tiktoken_model="gpt-4o"
):
    # 先按句子分割
    # 支持中英文句号、问号、感叹号
    sentence_end_pattern = r'(?<=[。！？.!?])\s*'
    sentences = [s.strip() for s in re.split(sentence_end_pattern, content) if s.strip()]
    results = []
    current_chunk = ""
    current_tokens = []
    chunk_index = 0
    for sentence in tqdm(sentences, desc="Chunking sentences"):
        # 保证句子结尾有标点
        if not re.match(r'.*[。！？.!?]$', sentence):
            sentence += '.'
        sentence_tokens = encode_string_by_tiktoken(sentence, model_name=tiktoken_model)
        # 如果当前chunk加上这个句子会超长，则先保存当前chunk
        if current_tokens and len(current_tokens) + len(sentence_tokens) > max_token_size:
            chunk_content = decode_tokens_by_tiktoken(current_tokens, model_name=tiktoken_model)
            results.append( chunk_content.strip())
            chunk_index += 1
            # overlap: 保留最后 overlap_token_size 个 token
            if overlap_token_size > 0:
                current_tokens = current_tokens[-overlap_token_size:]
                # 重新解码为文本
                current_chunk = decode_tokens_by_tiktoken(current_tokens, model_name=tiktoken_model)
            else:
                current_tokens = []
                current_chunk = ""
        current_tokens += sentence_tokens
        current_chunk += sentence
    # 最后一个chunk
    if current_tokens:
        chunk_content = decode_tokens_by_tiktoken(current_tokens, model_name=tiktoken_model)
        results.append(chunk_content.strip())
    return results


def read_contexts_from_json(json_path):
    """
    读取指定json文件，返回所有context字段组成的列表。
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # 支持dict或list两种结构
    if isinstance(data, dict):
        items = data.values()
    else:
        items = data
    contexts = [item['context'] for item in items if 'context' in item]
    return contexts



def main():

    for dataset in ["TimeQA"]:
        

        save_dir = f"Baseline_output/{dataset}"
        config = BaseConfig(
                save_dir = save_dir,
                llm_name = 'Llama-3.1-8B-Instruct',  # Any OpenAI model name
                embedding_model_name = 'facebook/contriever',  # Hugging Face model ID or local model path
                llm_base_url="http://localhost:28000/v1", #vllm
                rerank_dspy_file_path=f"src/TimeRAG/prompts/dspy_prompts/filter_Instruct.json",
                retrieval_top_k=50,
                linking_top_k=20,  #确定四元组的个数
                max_qa_steps=3,
                qa_top_k=5,
            )


        logging.basicConfig(level=logging.INFO)

        TimeRAG = TimeRAG(global_config=config)


        questions = []
        ans = []

        json_path = f"dataset/time_situated_qa/{dataset}/Question.json"
        list_ans=[]
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # data= data[:10]
            for item in data:
                questions.append(item['question'])
                ans.append(item['answer'])
                list_ans.append([item['answer']])
        
        
        result = TimeRAG.rag_qa(queries=questions, gold_docs=None, gold_answers=list_ans)

        if len(result) == 2:
            overall_retrieval_result, overall_old_retrieval_result = result
            print("overall_retrieval_result:", overall_retrieval_result)
            print("overall_old_retrieval_result:", overall_old_retrieval_result)
        elif len(result) == 6:
            queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_old_retrieval_result, overall_qa_results = result
            print("overall_retrieval_result===============:\n", overall_retrieval_result)
            print("overall_old_retrieval_result===============:\n", overall_old_retrieval_result)
            print("overall_qa_results===============:\n", overall_qa_results)
            def extract_after_answer(text: str) -> str:
                if not isinstance(text, str):
                    return ""
                if "Answer:" in text:
                    try:
                        return text.split("Answer:", 1)[1].strip()
                    except Exception:
                        return text.strip()
                return text.strip()
            def extract_after_think(text):
                marker = "</think>"
                idx = text.find(marker)
                if idx == -1:
                    return text.strip()
                return text[idx + len(marker):].strip()
            targets_joined = []
            for t in ans:
                if isinstance(t, list):
                    targets_joined.append("|".join(map(str, t)))
                else:
                    targets_joined.append(str(t))
            pairs = []
            outputs = [extract_after_answer(extract_after_think(x)) for x in all_response_message]
            for out, ans_str in zip(outputs, targets_joined):
                pairs.append({"output": out, "answer": ans_str})
                print("\n汇总结果 (百分比形式):")


            llm_name = config.llm_name if hasattr(config, 'llm_name') else TimeRAG.global_config.llm_name
            results_dir = os.path.join(save_dir, 'results')
            os.makedirs(results_dir, exist_ok=True)
            results_path = os.path.join(results_dir, f'{llm_name}_512_results.json')
            results_to_save = {
                'overall_retrieval_result': overall_retrieval_result,
                'overall_old_retrieval_result': overall_old_retrieval_result,
                'overall_qa_results': overall_qa_results
            }
            def convert(o):
                if hasattr(o, 'tolist'):
                    return o.tolist()
                if hasattr(o, 'item'):
                    return o.item()
                return o
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(results_to_save, f, ensure_ascii=False, indent=2, default=convert)
            print(f'Results saved to {results_path}')
        elif len(result) == 3:
            queries_solutions, all_response_message, all_metadata = result
            print("queries_solutions:", queries_solutions)
            print("all_response_message:", all_response_message)
            print("all_metadata:", all_metadata)
        else:
            print("Unexpected return value:", result)
  

if __name__ == "__main__":
    main()
