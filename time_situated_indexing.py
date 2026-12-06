import os
from pydoc import doc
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
    content: str, overlap_token_size=0, max_token_size=512, tiktoken_model="gpt-4o"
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

    for dataset in ["TempReason", "TimeQA", "ComplexTR"]:
        print(f"\n===== Running for dataset: {dataset} =====")
        json_path = f"dataset/time_situated_qa/{dataset}/Corpus.json"
        contexts = read_contexts_from_json(json_path)
        chunk_results = []
        for doc in contexts:
            doc_chunks = chunking_by_token_size(doc, max_token_size=512)
            chunk_results.extend(doc_chunks)
    
        save_dir = f"Baseline_output/{dataset}"
        config = BaseConfig(
                save_dir = save_dir,
                llm_name = 'Llama-3.1-8B-Instruct',  # Any OpenAI model name
                embedding_model_name = 'facebook/contriever',  # Hugging Face model ID or local model path
                llm_base_url="http://localhost:28000/v1", #vllm
                retrieval_top_k=100,
                graph_type="facts_and_sim_passage_node_unidirectional",
                embedding_batch_size=32,
                corpus_len=len(chunk_results)
                # openie_mode='offline',
            )


        logging.basicConfig(level=logging.INFO)

        TimeRAG = TimeRAG(global_config=config)

        # Run indexing
        TimeRAG.index(docs=chunk_results)
        print(f"Indexing completed for dataset: {dataset}")


if __name__ == "__main__":
    main()
