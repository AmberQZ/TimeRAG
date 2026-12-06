import os
from pydoc import doc
from typing import List
import json
import argparse
import logging
import time
from src.timerag.utils.config_utils import BaseConfig
from src.timerag import TimeRAG
from tqdm import tqdm
import tiktoken
import re
from collections import defaultdict

def main():

    for dataset in ["hoh"]:
      
        input_path = f"dataset/present_anchored_qa/{dataset}/Corpus.jsonl"
        by_timestamp = defaultdict(list)
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                ts = item["last_modified_time"]
                evidence = item["evidence"]
                by_timestamp[ts].append(evidence)

        # 2. 按时间戳排序
        sorted_timestamps = sorted(by_timestamp.keys())
        
        save_dir = f"Baseline_output/{dataset}"
        config = BaseConfig(
                save_dir = save_dir,
                llm_name = 'Llama-3.1-8B-Instruct',  # Any OpenAI model name
                embedding_model_name = 'facebook/contriever',  # Hugging Face model ID or local model path
                llm_base_url="http://localhost:28000/v1", #vllm
                retrieval_top_k=100,
                graph_type="facts_and_sim_passage_node_unidirectional",
                embedding_batch_size=32,
                # openie_mode='offline',
            )

        logging.basicConfig(level=logging.INFO)
        TimeRAG = TimeRAG(global_config=config)    
        print(f"Sorted timestamps: {sorted_timestamps}")
        
        total_start_time = time.time()
        batch_times = []
        all_token_stats = []
        
        for idx, ts in enumerate(sorted_timestamps):
            docs = by_timestamp[ts]
            print(f"Indexing {len(docs)} docs for timestamp {ts} (batch {idx+1}/{len(sorted_timestamps)})")
            
            batch_start_time = time.time()
            token_stats = TimeRAG.index(docs=docs, doc_timestamp=ts)
            batch_end_time = time.time()
            
            batch_duration = batch_end_time - batch_start_time
            batch_times.append(batch_duration)
            if token_stats is not None:
                all_token_stats.append(token_stats)
            print(f"  ✓ Batch {idx+1} completed in {batch_duration:.2f} seconds")
        
        total_end_time = time.time()
        total_duration = total_end_time - total_start_time
        
        print("\n" + "="*60)
        print(f"全部时间戳批次 index 完成！")
        print(f"总耗时: {total_duration:.2f} 秒 ({total_duration/60:.2f} 分钟)")
        print(f"平均每批次: {sum(batch_times)/len(batch_times):.2f} 秒")
        print(f"最快批次: {min(batch_times):.2f} 秒")
        print(f"最慢批次: {max(batch_times):.2f} 秒")
        
        # 汇总token统计
        info_data = {
            "dataset": dataset,
            "total_batches": len(sorted_timestamps),
            "time_statistics": {
                "total_duration_seconds": round(total_duration, 2),
                "total_duration_minutes": round(total_duration / 60, 2),
                "average_per_batch_seconds": round(sum(batch_times) / len(batch_times), 2),
                "fastest_batch_seconds": round(min(batch_times), 2),
                "slowest_batch_seconds": round(max(batch_times), 2),
                "batch_times": [round(t, 2) for t in batch_times]
            }
        }
        
        if all_token_stats:
            total_prompt_tokens = sum(s['prompt_tokens'] for s in all_token_stats)
            total_completion_tokens = sum(s['completion_tokens'] for s in all_token_stats)
            total_tokens = sum(s['total_tokens'] for s in all_token_stats)
            total_cache_hits = sum(s['num_cache_hit'] for s in all_token_stats)
            total_chunks = sum(s['num_chunks'] for s in all_token_stats)
            
            info_data["token_statistics"] = {
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "cache_hits": total_cache_hits,
                "total_chunks": total_chunks,
                "average_tokens_per_chunk": round(total_tokens / total_chunks, 1) if total_chunks > 0 else 0,
                "batch_token_stats": all_token_stats
            }
            
            print("\n" + "="*60)
            print(f"总Token使用统计:")
            print(f"  总Prompt tokens: {total_prompt_tokens:,}")
            print(f"  总Completion tokens: {total_completion_tokens:,}")
            print(f"  总Token数: {total_tokens:,}")
            print(f"  缓存命中: {total_cache_hits}/{total_chunks}")
            print(f"  平均每个chunk: {total_tokens/total_chunks:.1f} tokens")
            print("="*60)
        
        # 保存统计信息到文件
        os.makedirs(save_dir, exist_ok=True)
        info_path = os.path.join(save_dir, "info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info_data, f, indent=2, ensure_ascii=False)
        print(f"\n统计信息已保存到: {info_path}")
        
        print("="*60 + "\n")




if __name__ == "__main__":
    main()
