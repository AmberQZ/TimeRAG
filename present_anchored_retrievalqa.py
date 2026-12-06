import os
from typing import List
import json
import argparse
import logging
from src.timerag.utils.config_utils import BaseConfig
from timerag import TimeRAG
from tqdm import tqdm
from collections import defaultdict
import tiktoken
import re


def main():

    for dataset in ["hoh"]:
        
        save_dir = f"Baseline_output/{dataset}"
        config = BaseConfig(
                save_dir = save_dir,
                llm_name = 'Llama-3.1-8B-Instruct',  # Any OpenAI model name
                embedding_model_name = 'facebook/contriever',  # Hugging Face model ID or local model path
                llm_base_url="http://localhost:28000/v1", #vllm
                retrieval_top_k=50,
                linking_top_k=20,  #确定四元组的个数
                max_qa_steps=3,
                qa_top_k=3,
            )


        logging.basicConfig(level=logging.INFO)

        hipporag = TimeRAG(global_config=config)


        input_path = f"dataset/present_anchored_qa/{dataset}/Questions.jsonl"

        queries = []
        answers = []
        evidences = []
        old_evidences = []

        with open(input_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                # if idx >= 3:
                #     break
                item = json.loads(line)
                queries.append(item.get("question", ""))
                # answers和evidences都用列表包裹，便于后续兼容多答案/多证据
                answers.append([item.get("answer", "")])
                evidences.append(item.get("evidence", ""))
                old_evidences.append(item.get("old_text", ""))


        result = hipporag.rag_qa(queries=queries, gold_docs=evidences, old_docs=old_evidences, gold_answers=answers)

        if len(result) == 2:
            overall_retrieval_result, overall_old_retrieval_result = result

            print("overall_retrieval_result:", overall_retrieval_result)
            print("overall_old_retrieval_result:", overall_old_retrieval_result)
        
        elif len(result) == 6:
            queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_old_retrieval_result, overall_qa_results = result

            print("overall_retrieval_result===============:\n", overall_retrieval_result)
            print("overall_old_retrieval_result===============:\n", overall_old_retrieval_result)
            print("overall_qa_results===============:\n", overall_qa_results)
    # =================accuracy evaluation=======Begin==========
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
                  return text.strip()  # 没有</think>就返回原文
              return text[idx + len(marker):].strip()
            

            targets_joined = []
            for t in answers:
                if isinstance(t, list):
                    targets_joined.append("|".join(map(str, t)))
                else:
                    targets_joined.append(str(t))

            pairs = []
            outputs = [extract_after_answer(extract_after_think(x)) for x in all_response_message]
            for out, ans_str in zip(outputs, targets_joined):
                pairs.append({"output": out, "answer": ans_str})

            # 保存结果到指定路径
            
            llm_name = config.llm_name if hasattr(config, 'llm_name') else hipporag.global_config.llm_name
            results_dir = os.path.join(save_dir, 'results')
            os.makedirs(results_dir, exist_ok=True)
            results_path = os.path.join(results_dir, f'{llm_name}_results.json')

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
