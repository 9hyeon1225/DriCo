"""
modules.py (MODIFIED)
=====================
원본의 OpenAI GPT API 호출을 HuggingFace 로컬 모델로 교체.

변경 사항:
  1. openai API 의존성 제거 (import는 남겨두되 실제 호출 안 함)
  2. HF 모델(tokenizer, model)을 글로벌로 로드
  3. Module.query() → HF model.generate() 사용
  4. parse_response() → HF 출력 형식에 맞게 단순화
  5. embedding 관련 기능 → sentence-transformers fallback 또는 비활성화
  6. 토큰 카운트 → HF tokenizer 사용
"""

from rich import print as rprint
import time
from typing import Union
from .utils import convert_messages_to_prompt, retry_with_exponential_backoff
import pandas as pd
import os
import numpy as np
from scipy import spatial
import sys

# =========================================================
# HuggingFace imports (GPT 대체)
# =========================================================
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


_use_agent_engines = False

def enable_agent_engines():
    global _use_agent_engines
    _use_agent_engines = True

def _get_engine_for_agent(agent_name):
    try:
        from algorithm_integration import get_agent_engine
        return get_agent_engine(agent_name.lower())
    except Exception:
        return None

cwd = os.getcwd()

# OpenAI key 파일이 있으면 읽되, 없어도 에러 안 남
gpt4_key_file = os.path.join(cwd, "openai_key.txt")
openai_key = ""
if os.path.exists(gpt4_key_file):
    with open(gpt4_key_file, "r") as f:
        context = f.read()
    openai_key = context.split("\n")[0]


# =========================================================
# global statistics (원본 그대로)
# =========================================================
statistics_dict = {
    "total_timestamp": [],
    "total_order_finished": [],
    "total_score": 0,
    "total_action_list": [[], []],
    "content": [],
}

turn_statistics_dict = {
    "timestamp": 0,
    "order_list": [],
    "actions": [],
    "map": "",
    "statistical_data": {
        "score": 0,
        "communication": [
            {"call": 0, "turn": [], "token": []},
            {"call": 0, "turn": [], "token": []},
        ],
        "error": [
            {
                "format_error": {"error_num": 0, "error_message": []},
                "validator_error": {"error_num": 0, "error_message": []},
            },
            {
                "format_error": {"error_num": 0, "error_message": []},
                "validator_error": {"error_num": 0, "error_message": []},
            },
        ],
        "error_correction": [
            {
                "format_correction": {"correction_num": 0, "correction_tokens": []},
                "validator_correction": {
                    "correction_num": 0,
                    "reflection_obtain": [],
                    "correction_tokens": [],
                },
            },
            {
                "format_correction": {"correction_num": 0, "correction_tokens": []},
                "validator_correction": {
                    "correction_num": 0,
                    "reflection_obtain": [],
                    "correction_tokens": [],
                },
            },
        ],
    },
    "content": {
        "observation": [[], []],
        "reflection": [[], []],
        "content": [[], []],
        "action_list": [[], []],
        "original_log": "",
    },
}


# =========================================================
# HuggingFace 모델 글로벌 변수
# =========================================================
tokenizer = None
model = None
_hf_device = "cuda" if torch.cuda.is_available() else "cpu"

# 토큰 사용량 추적
TOTAL_PROMPT_TOKENS = 0
TOTAL_GEN_TOKENS = 0


def register_hf_model(tok, mdl):
    """
    외부에서 이미 로드한 tokenizer/model을 등록.
    main.py에서 load_model() 후 호출.
    """
    global tokenizer, model
    tokenizer = tok
    model = mdl
    print(f"[modules.py] HF model registered: {type(mdl).__name__}")


def load_hf_model(model_name: str):
    """
    HuggingFace 모델을 직접 로드.
    main.py에서 register_hf_model() 대신 이 함수를 호출해도 됨.
    """
    global tokenizer, model, _hf_device
    print(f"[modules.py] Loading HF model: {model_name} on {_hf_device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if _hf_device == "cuda" else torch.float32,
    ).to(_hf_device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()
    print(f"[modules.py] HF model loaded: {model_name}")


def hf_generate(prompt: str, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
    """
    HuggingFace 모델로 텍스트 생성.
    OpenAI API의 chat.completions.create()를 대체.
    """
    global TOTAL_PROMPT_TOKENS, TOTAL_GEN_TOKENS

    if model is None or tokenizer is None:
        raise RuntimeError(
            "[modules.py] HF model not loaded! "
            "Call load_hf_model() or register_hf_model() first."
        )

    inputs = tokenizer(prompt, return_tensors="pt").to(_hf_device)
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        if temperature <= 0.01:
            # greedy decoding
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

    gen_ids = outputs[0][prompt_len:]
    TOTAL_PROMPT_TOKENS += prompt_len
    TOTAL_GEN_TOKENS += int(gen_ids.shape[0])

    generated = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return generated


def hf_chat_generate(messages: list, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
    """
    OpenAI chat format [{"role": ..., "content": ...}] 형태의 메시지를
    HuggingFace 모델에 맞는 프롬프트로 변환 후 생성.
    
    모델이 chat_template을 지원하면 사용, 아니면 단순 concatenation.
    """
    if tokenizer is None:
        raise RuntimeError("[modules.py] HF model not loaded!")

    # chat_template 지원 여부 확인
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # fallback: 단순 concatenation
            prompt = _messages_to_plain_prompt(messages)
    else:
        prompt = _messages_to_plain_prompt(messages)

    return hf_generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)


def _messages_to_plain_prompt(messages: list) -> str:
    """
    chat_template이 없을 때 fallback 프롬프트 변환.
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            parts.append(f"[System]\n{content}\n")
        elif role == "user":
            parts.append(f"[User]\n{content}\n")
        elif role == "assistant":
            parts.append(f"[Assistant]\n{content}\n")
    parts.append("[Assistant]\n")
    return "\n".join(parts)


# =========================================================
# Token limit table (참고용, HF에서는 context length로 대체)
# =========================================================
TOKEN_LIMIT_TABLE = {
    "text-davinci-003": 4080,
    "gpt-3.5-turbo": 4096,
    "gpt-3.5-turbo-0301": 4096,
    "gpt-3.5-turbo-16k": 16384,
    "gpt-4": 8192,
    "gpt-4-0314": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-32k-0314": 32768,
    "llama3:70b-instruct-fp16": 4096,
    # HF 모델은 모델 config에서 자동 결정
}

sys.path.append(os.getcwd())
EMBEDDING_MODEL = "text-embedding-3-small"


class Module(object):
    """
    LLM 통신 모듈.
    원본: OpenAI API 호출
    수정: HuggingFace 로컬 모델 호출
    """

    def __init__(
        self,
        role_messages,
        model="Qwen/Qwen2.5-7B-Instruct",
        model_dirname="~/",
        local_server_api="http://localhost:8000/v1",
        retrival_method="recent_k",
        K=3,
    ):
        self.model = model
        self.model_dirname = model_dirname
        self.local_server_api = local_server_api
        self.retrival_method = retrival_method
        self.K = K

        # HF 모델이면 chat_model=True (chat template 사용)
        self.chat_model = True
        self.instruction_head_list = role_messages
        self.dialog_history_list = []
        self.dialog_history_list_storage = []
        self.current_user_message = None
        self.cache_list = None
        self.experience = []
        self.embedding = None
        self.current_timestep = None
        self.agent_name = None

    def load_embedding(self):
        """원본 유지: CSV 기반 embedding 로드."""
        df = pd.read_csv(os.getcwd() + "/data/embedding_" + self.name.lower() + ".csv")
        df["embedding"] = df.embedding.apply(eval).apply(np.array)
        self.embedding = df

    def add_msgs_to_instruction_head(self, messages: Union[list, dict]):
        if isinstance(messages, list):
            self.instruction_head_list += messages
        elif isinstance(messages, dict):
            self.instruction_head_list += [messages]

    def add_msg_to_dialog_history(self, message: dict):
        self.dialog_history_list.append(message)

    def get_cache(self) -> list:
        if self.retrival_method == "recent_k":
            if self.K > 0:
                return self.dialog_history_list[-self.K :]
            else:
                return []
        else:
            return None

    def query_messages(self, rethink) -> list:
        """원본과 동일: system + user 메시지 구성."""
        system_message = [
            {
                "role": "system",
                "content": (
                    "You are an intelligent agent planner, you need to generate "
                    "output and plan in the specified format according to the "
                    "game rules and environmental status."
                ),
            }
        ]
        query = system_message + [
            {
                "role": "user",
                "content": (
                    self.instruction_head_list[0]["content"]
                    + "<input>\n"
                    + self.current_user_message["content"]
                ),
            }
        ]
        return query

    def query(
        self,
        key=None,
        proxy=None,
        stop=None,
        temperature=0.7,
        debug_mode="Y",
        trace=True,
        rethink=False,
        map="",
    ):
        """
        핵심 수정 부분: OpenAI API → HuggingFace 로컬 모델.
        
        원본 시그니처를 그대로 유지하여 호출하는 쪽 코드 수정 불필요.
        key, proxy 파라미터는 호환성을 위해 남겨두되 사용하지 않음.
        """
        rec = self.K
        messages = self.query_messages(rethink)
        self.cache_list = self.get_cache()

        if trace == False and not rethink:
            messages[len(messages) - 1]["content"] += (
                " Based on the failure explanation and scene description, "
                "analyze and plan again."
            )

        self.K = rec

        # =============================================
        # HuggingFace 로컬 모델로 생성
        # =============================================
        get_response = False
        retry_count = 0
        rs = ""

        while not get_response:
            if retry_count > 3:
                rprint("[red][ERROR][/red]: HF generation failed for over 3 times!")
                self.current_user_message["content"] = self.current_user_message[
                    "content"
                ][:-40]
                return "", 0
            try:
                # human 모드: 원본 web UI 로직 유지
                if "human" in self.model:
                    from .web_util import output_to_port
                    if messages[-1]["content"].find("Suppose you are a Chef") != -1:
                        receiver = "agent0"
                    elif messages[-1]["content"].find("Suppose you are a Assistant") != -1:
                        receiver = "agent1"
                    else:
                        raise ValueError("Invalid role")
                    input_part = messages[-1]["content"].find("<input>\n") + len("<input>\n")
                    human_message = messages[-1]["content"][input_part:]
                    recipe = None
                    if receiver == "agent0":
                        recipe_start = messages[-1]["content"].find(
                            "<Recipe need to know>:\n"
                        ) + len("<Recipe need to know>:\n")
                        recipe_end = messages[-1]["content"].find("**Skill**")
                        recipe = messages[-1]["content"][recipe_start:recipe_end]
                    error = None
                    error_start = human_message.find(
                        "DO NOT COMMUNICATE WITH YOUR TEAMMATE :\n"
                    )
                    if error_start != -1:
                        error = human_message[
                            error_start + len("DO NOT COMMUNICATE WITH YOUR TEAMMATE :\n"):
                        ]
                        human_message = human_message[
                            :human_message.find("Below are the failed and analysis history")
                        ]
                    response = output_to_port(
                        receiver, human_message, map=map, recipe=recipe, error=error
                    )
                    rs = self._parse_human_response(response)

                # ===== HuggingFace 로컬 모델 (핵심 변경) =====
                else:
                    rs = hf_chat_generate(
                        messages=messages,
                        max_new_tokens=512,
                        temperature=temperature,
                    )

                # else:
                #     if _use_agent_engines and self.agent_name:
                #         engine = _get_engine_for_agent(self.agent_name)
                #         if engine is not None:
                #             rs = engine.chat_generate(messages=messages,
                #                 max_new_tokens=512, temperature=temperature)
                #         else:
                #             rs = hf_chat_generate(messages=messages,
                #                 max_new_tokens=512, temperature=temperature)
                #     else:
                #         rs = hf_chat_generate(messages=messages,
                #             max_new_tokens=512, temperature=temperature)

                get_response = True

            except Exception as e:
                retry_count += 1
                rprint(f"[red][HF ERROR][/red]: {e}")
                time.sleep(1)

        # 토큰 카운트 (HF tokenizer 사용)
        token_count = 0
        if tokenizer is not None:
            tokens = tokenizer.encode(rs)
            token_count = len(tokens)

        return rs, token_count

    def _parse_human_response(self, response):
        """human 모드용 응답 파싱 (원본 parse_response에서 분리)."""
        response_template = (
            "{role} analysis: [NOTHING]\n{role} plan: {plan}\n{role} say: {say}"
        )
        if response["agent"] == "agent1":
            role = "Assistant"
        elif response["agent"] == "agent0":
            role = "Chef"
        else:
            raise ValueError("Return invalid agent info!")
        response_template = response_template.replace("{role}", role)
        response_template = response_template.replace("{plan}", response["plan"])
        response_template = response_template.replace(
            "{say}", response["say"] if response["say"] != "" else "[NOTHING]"
        )
        return response_template

    def parse_response(self, response):
        """
        호환성을 위해 남겨둠.
        HF 모델 사용 시에는 query()에서 직접 문자열을 반환하므로
        이 함수는 외부에서 직접 호출할 때만 사용.
        """
        if isinstance(response, str):
            return response
        # 기존 GPT 응답 형식 호환
        try:
            if hasattr(response, 'choices'):
                return response.choices[0].message.content
            elif isinstance(response, dict):
                if "choices" in response:
                    return response["choices"][0]["message"]["content"]
                elif "content" in response:
                    return response["content"][0]["text"]
        except (IndexError, KeyError, AttributeError):
            pass
        return str(response)

    def restrict_dialogue(self):
        """토큰 길이 제한 (HF 모델은 model.config.max_position_embeddings 사용)."""
        if model is not None and hasattr(model, 'config'):
            limit = getattr(model.config, 'max_position_embeddings', 4096)
        else:
            limit = 4096
        print(f"Current token limit: {limit}")
        while len(self.cache_list) > 4 and self.prompt_token_length >= limit:
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            print(f"Update token: {self.prompt_token_length}")

    def reset(self):
        self.dialog_history_list = []

    def get_top_k_similar_example(self, key, k=4):
        """
        유사 예제 검색.
        원본: OpenAI embedding API 사용
        수정: sentence-transformers 또는 간단한 TF-IDF fallback
        """
        if k == 0:
            return ""

        prompt_begin_chef = (
            "Here are few examples to teach you the usage of your skills, "
            "but these are just some examples, you need to flexibly apply "
            "your skills according to the specific environment.\n"
            "You should make plan for yourself in 'Chef plan', and make "
            "plan for assistant by saying to him.\n"
        )
        prompt_begin_assistant = (
            "Here are few examples to teach you the usage of your skills, "
            "but these are just some examples, you need to flexibly apply "
            "your skills according to the specific environment.\n"
            "If you do not know what to do, just ask chef to make a plan for you.\n"
        )

        input_text = self.current_user_message["content"]

        # === HF 기반 embedding 또는 TF-IDF fallback ===
        input_embedding = _compute_embedding(input_text)

        if self.embedding is None:
            self.load_embedding()

        self.embedding["similarities"] = self.embedding.embedding.apply(
            lambda x: 1 - spatial.distance.cosine(x, input_embedding)
        )
        top_k_strings = self.embedding.sort_values(
            "similarities", ascending=False
        ).head(k)["text"]

        result = ""
        for t in top_k_strings:
            if t[0] == "\n":
                t = t[1:]
            result += f"<example>\n{t}\n</example>\n\n"

        if hasattr(self, 'name') and self.name == "Chef":
            result = prompt_begin_chef + result
        elif hasattr(self, 'name') and self.name == "Assistant":
            result = prompt_begin_assistant + result

        return result


# =========================================================
# Embedding 유틸 (OpenAI API → 로컬 대체)
# =========================================================
_sentence_model = None

def _get_sentence_model():
    """sentence-transformers 로드 (lazy loading)."""
    global _sentence_model
    if _sentence_model is not None:
        return _sentence_model
    try:
        from sentence_transformers import SentenceTransformer
        _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[modules.py] Loaded sentence-transformers: all-MiniLM-L6-v2")
        return _sentence_model
    except ImportError:
        print("[modules.py] sentence-transformers not installed. Using TF-IDF fallback.")
        return None


def _compute_embedding(text: str) -> np.ndarray:
    """
    텍스트 임베딩 계산.
    sentence-transformers가 있으면 사용, 없으면 간단한 해시 기반 fallback.
    """
    sm = _get_sentence_model()
    if sm is not None:
        return sm.encode(text)
    else:
        # 간단한 fallback: 단어 해시 기반 pseudo-embedding
        words = text.lower().split()
        vec = np.zeros(384)
        for w in words:
            h = hash(w) % 384
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def if_two_sentence_similar_meaning(key, proxy, sentence1, sentence2):
    """
    원본: OpenAI embedding으로 유사도 비교
    수정: 로컬 embedding으로 대체
    """
    if sentence1 == "":
        sentence1 = " "
    if sentence2 == "":
        sentence2 = " "

    emb1 = _compute_embedding(sentence1)
    emb2 = _compute_embedding(sentence2)

    score = 1 - spatial.distance.cosine(emb1, emb2)
    return score > 0.9
