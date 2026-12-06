import json
import re
from dataclasses import dataclass
from typing import Dict, Any, List, TypedDict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from ..prompts import PromptTemplateManager
from ..utils.logging_utils import get_logger
from ..utils.llm_utils import filter_invalid_quadruples, fix_broken_generated_json, filter_invalid_quadruples
from ..utils.misc_utils import QuadRawOutput, QuadRawOutput, NerRawOutput
from ..llm.openai_gpt import CacheOpenAI

logger = get_logger(__name__)


class ChunkInfo(TypedDict):
    num_tokens: int
    content: str
    chunk_order: List[Tuple]
    full_doc_ids: List[str]


@dataclass
class LLMInput:
    chunk_id: str
    input_message: List[Dict]



class OpenIE:
    def __init__(self, llm_model: CacheOpenAI):
        # Init prompt template manager
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        self.llm_model = llm_model

    def quadruples_extraction(self, chunk_key: str, passage: str, timestamp: str) -> QuadRawOutput:

        def _extract_quadruples_from_response(real_response):
            """Extract list assigned to key 'quadruples' from model text output.

            Strategy:
            1. Regex to find the smallest JSON object containing "quadruples": [...]
            2. Try json.loads substring.
            3. If json fails (e.g. minor trailing commas / unclosed), apply simple fixes:
               - replace JSON literals null/true/false to Python equivalents then ast.literal_eval
               - as last resort return []
            Safe against NameError on 'null' from eval.
            """
            pattern = r'\{[^{}]*"quadruples"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                return []
            block = match.group()
            # First attempt: strict JSON
            try:
                return json.loads(block)["quadruples"]
            except Exception:
                pass
            # Light repair: common JSON literals handled, trailing commas fixed by existing helper if needed
            repaired = block.replace('null', 'None').replace('true', 'True').replace('false', 'False')
            try:
                import ast
                return ast.literal_eval(repaired)["quadruples"]
            except Exception as e:
                logger.warning(f"Quadruples parse failure: {e}")
                return []  

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='quadruples',
            passage=passage,
        )

        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            # print(f'real_response: {real_response}')
            extracted_quadruples = _extract_quadruples_from_response(real_response)
            # print(f'extracted_quadruples(raw): {extracted_quadruples}')
            quadruples = filter_invalid_quadruples(quadruples=extracted_quadruples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update({'error': str(e)})
            return QuadRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                timestamp=timestamp,
                metadata=metadata,
                quadruples=[]
            )

        # Success
        return QuadRawOutput(
            chunk_id=chunk_key,
            timestamp=timestamp,
            response=raw_response,
            metadata=metadata,
            quadruples=quadruples
        )



    def openie(self, chunk_key: str, passage: str, timestamp: str) -> Dict[str, Any]:
        quadruple_output = self.quadruples_extraction(chunk_key=chunk_key, passage=passage, timestamp=timestamp)
        return {"quadruples": quadruple_output}

    def batch_openie(self, chunks: Dict[str, Any], doc_timestamp: str):
        """
        Conduct batch OpenIE synchronously using multi-threading which includes NER and quadruple extraction.

        Args:
            chunks (Dict[str, ChunkInfo]): chunks to be incorporated into graph. Each key is a hashed chunk 
            and the corresponding value is the chunk info to insert.

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, QuadRawOutput]]:
                - A dict with keys as the chunk ids and values as the NER result instances.
                - A dict with keys as the chunk ids and values as the triple extraction result instances.
        """

        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        quadruple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        with ThreadPoolExecutor() as executor:
            # Create quadruple extraction futures for each chunk
            re_futures = {
                executor.submit(self.quadruples_extraction, chunk_key, passage, doc_timestamp): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            # Collect quadruple extraction results with progress bar
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting quadruples")
            for future in pbar:
                result = future.result()
                quadruple_results_list.append(result)
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        quadruple_results_dict = {res.chunk_id: res for res in quadruple_results_list}
        
        token_stats = {
            'prompt_tokens': total_prompt_tokens,
            'completion_tokens': total_completion_tokens,
            'total_tokens': total_prompt_tokens + total_completion_tokens,
            'num_cache_hit': num_cache_hit,
            'num_chunks': len(chunks)
        }

        return quadruple_results_dict, token_stats
