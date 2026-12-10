"""UroTriage Voice — NLU wrapper + validation layer.

Rule-based parsing is the default and always available. An optional LLM
(DeepSeek direct API, or an OpenAI-compatible LiteLLM proxy) may only
FILL GAPS the rules could not parse: its output is validated against the
allowed range, and a confident rule-based value always wins. Scoring
and emergency decisions NEVER use LLM output — see state_machine.py,
which calls engine.* for those.

No Vertex / Google endpoint is ever called.
"""
import os
import re
import json
import httpx
from typing import Optional

DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")

LITELLM_BASE_URL = os.environ.get("LITELLM_BASE_URL")
LITELLM_MODEL = os.environ.get("LITELLM_MODEL", "deepseek-v4.1-flash")
LITELLM_MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY")

_NO_WORDS_KO = ("아니오", "아니요", "아니", "싫어", "그만", "안 할래요", "안 해요")
_YES_WORDS_KO = ("네", "예", "맞아", "계속", "좋아요")
_NO_WORDS_EN = (r"\bno\b", r"\bnope\b", r"not really", r"i don't", r"i do not")
_YES_WORDS_EN = (r"\byes\b", r"\byeah\b", r"\byep\b", r"\bsure\b", r"\bcorrect\b")


def parse_yes_no(text: str) -> Optional[bool]:
    """Bilingual yes/no. No-words are checked first. Word boundaries for EN."""
    if any(w in text for w in _NO_WORDS_KO):
        return False
    if any(re.search(w, text, re.IGNORECASE) for w in _NO_WORDS_EN):
        return False
    if any(w in text for w in _YES_WORDS_KO):
        return True
    if any(re.search(w, text, re.IGNORECASE) for w in _YES_WORDS_EN):
        return True
    if re.search(r"응(?!급)", text):
        return True
    return None


_NUMERALS = {
    "ko": (
        ("하나", 1), ("둘", 2), ("셋", 3), ("세", 3), ("넷", 4),
        ("다섯", 5), ("여섯", 6),
        ("영", 0), ("일", 1), ("이", 2), ("삼", 3), ("사", 4),
        ("오", 5), ("육", 6),
    ),
    "en": (
        ("zero", 0), ("one", 1), ("two", 2), ("three", 3),
        ("four", 4), ("five", 5), ("six", 6),
    )
}
_NUMERAL_RE_KO = re.compile(
    r"(?<![가-힣0-9])(" + "|".join(w for w, _ in _NUMERALS["ko"]) + r")(?![가-힣0-9])"
)
_NUMERAL_RE_EN = re.compile(
    r"\b(" + "|".join(w for w, _ in _NUMERALS["en"]) + r")\b", re.IGNORECASE
)
_NUMERAL_MAP = {lang: dict(pairs) for lang, pairs in _NUMERALS.items()}


def parse_int_in_range(text: str, lo: int, hi: int) -> Optional[int]:
    """Arabic digits, standalone Korean/English numerals, or phrases.
    Out-of-range or ambiguous input returns None (never guessed)."""
    m = re.search(r"\d+", text)
    if m:
        num = int(m.group(0))
        return num if lo <= num <= hi else None
    m_ko = _NUMERAL_RE_KO.search(text)
    if m_ko:
        num = _NUMERAL_MAP["ko"][m_ko.group(1)]
        return num if lo <= num <= hi else None
    m_en = _NUMERAL_RE_EN.search(text)
    if m_en:
        num = _NUMERAL_MAP["en"][m_en.group(1).lower()]
        return num if lo <= num <= hi else None
    phrase_map = {
        "전혀 없음": 0, "거의 없음": 1, "없음": 0, "전혀": 0,
        "가끔": 1, "가끔씩": 2,
    }
    for phrase, val in phrase_map.items():
        if phrase in text:
            return val if lo <= val <= hi else None
    return None


def map_symptoms(text: str) -> set:
    symptom_map = {
        "weak_stream": ["약한 줄기", "줄기가 약", "weak stream", "slow stream"],
        "residual": ["잔뇨", "남은 느낌", "not emptying", "still feel", "leftover"],
        "nocturia": ["밤에", "야간뇨", "자다 깨", "wake up at night", "night", "nocturia"],
        "frequency": ["자주", "빈뇨", "often", "frequent", "frequently"],
        "urgency": ["갑자기", "참기 힘든", "절박", "sudden urge", "can't hold", "hard to hold", "urgency"],
        "dysuria": ["따갑", "아파요 소변 볼 때", "배뇨통", "burning", "pain when urinating", "painful urination", "stings"],
        "flank_pain": ["옆구리", "flank", "side pain"],
        "hematuria": ["피가", "혈뇨", "빨간 소변", "blood in urine", "hematuria", "bloody urine", "red urine"],
        "stone_history": ["결석 있었", "결석", "kidney stone", "had a stone", "stone before"],
        "erectile_difficulty": ["발기", "erection", "erectile"],
        "fever": ["열", "발열", "오한", "fever", "chills"],
        "intermittency": ["끊겨", "끊기", "stops and starts", "interrupted stream"],
        "straining": ["힘줘야", "힘을 줘야", "have to push", "strain to"],
    }
    found = set()
    for symptom, keywords in symptom_map.items():
        if any(k in text.lower() for k in keywords):
            found.add(symptom)
    return found


def llm_available() -> bool:
    return bool(DEEPSEEK_API_KEY or (LITELLM_BASE_URL and LITELLM_MASTER_KEY))

def detect_language_switch(text: str) -> Optional[str]:
    """Detects requests to switch language. Returns 'ko', 'en', or None."""
    t = text.lower()
    if any(k in t for k in ("한국어로", "한국말로", "한국어로 바꿔", "한국어로 해줘",
                             "switch to korean", "speak korean", "in korean")):
        return "ko"
    if any(k in t for k in ("영어로", "영어로 바꿔", "switch to english",
                             "speak english", "in english", "english please")):
        return "en"
    return None


class LLMClient:
    def __init__(self):
        self.last_llm_error = None

    # -- optional LLM providers (failure-tolerant) --
    def _call_deepseek(self, prompt: str) -> Optional[str]:
        if not DEEPSEEK_API_KEY:
            return None
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.post(
                    f"{DEEPSEEK_BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
                    json={
                        "model": DEEPSEEK_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        except (httpx.RequestError, httpx.HTTPStatusError, KeyError, IndexError) as e:
            self.last_llm_error = str(e)
            return None

    def _call_litellm(self, prompt: str) -> Optional[str]:
        if not LITELLM_BASE_URL or not LITELLM_MASTER_KEY:
            return None
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.post(
                    LITELLM_BASE_URL.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {LITELLM_MASTER_KEY}"},
                    json={
                        "model": LITELLM_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        except (httpx.RequestError, httpx.HTTPStatusError, KeyError, IndexError) as e:
            self.last_llm_error = str(e)
            return None

    def _llm_parse(self, text: str, context: str) -> dict:
        """Ask the LLM for a strict-JSON mapping. {} when unavailable."""
        prompt = (
            f'The user utterance (in English or Korean) is "{text}". In the context of '
            f'"{context}", return a JSON object with keys "yes_no" '
            f'(true/false/null), "number" (integer/null), and "symptoms" '
            f'(list of strings/null). Reply with JSON only.'
        )
        raw = self._call_deepseek(prompt) or self._call_litellm(prompt)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError) as e:
            self.last_llm_error = f"LLM output parsing failed: {e}"
            return {}

    # -- validation layer: rules win, LLM only fills gaps --
    def validate_mapping(self, text: str, llm_result: dict,
                         lo: Optional[int] = None,
                         hi: Optional[int] = None) -> dict:
        rule_yes_no = parse_yes_no(text)
        rule_number = (parse_int_in_range(text, lo, hi)
                       if lo is not None and hi is not None else None)
        rule_symptoms = map_symptoms(text)

        llm_number = llm_result.get("number")
        if llm_number is not None:
            if not isinstance(llm_number, int) or isinstance(llm_number, bool):
                llm_number = None
            elif lo is not None and hi is not None and not (lo <= llm_number <= hi):
                llm_number = None

        validated = {
            "yes_no": llm_result.get("yes_no"),
            "number": llm_number,
            "symptoms": llm_result.get("symptoms") or [],
        }
        if rule_yes_no is not None:
            validated["yes_no"] = rule_yes_no
        if rule_number is not None:
            validated["number"] = rule_number
        if rule_symptoms:
            validated["symptoms"] = list(
                set(validated["symptoms"]) | rule_symptoms)
        return validated

    def query(self, text: str, context: str,
              lo: Optional[int] = None, hi: Optional[int] = None) -> dict:
        """Full mapping: rule-based first, LLM only for what rules miss."""
        self.last_llm_error = None
        llm_result = self._llm_parse(text, context) if llm_available() else {}
        return self.validate_mapping(text, llm_result, lo, hi)

    def parse_number(self, text: str, lo: int, hi: int) -> Optional[int]:
        """Scale-answer parsing: rule value wins; LLM fills gaps only."""
        rule = parse_int_in_range(text, lo, hi)
        if rule is not None:
            return rule
        if not llm_available():
            return None
        mapped = self.query(text, f"{lo}부터 {hi}까지 숫자 답변", lo, hi)
        return mapped.get("number")
