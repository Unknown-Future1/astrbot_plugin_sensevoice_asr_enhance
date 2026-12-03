# coding: utf-8
"""基于音素的热词疑似检测（vendored from HaujetZhao/asr-hotword, MIT）。

只做检测：scan() 返回带位置的候选，不修改文本。
"""

import re
import threading
import time
from typing import Dict, List, NamedTuple, Set, Tuple

from . import logger
from .algo_calc import fuzzy_substring_search_constrained
from .algo_phoneme import Phoneme, get_phoneme_info
from .rag_fast_batch import FastRAG


class MatchResult(NamedTuple):
    start: int
    end: int
    score: float
    hotword: str


class PhonemeCorrector:
    """拼音音素检测器：FastRAG 粗筛 + 加权编辑距离精筛。"""

    def __init__(self, similar_threshold: float = 0.75):
        self.similar_threshold = similar_threshold
        self.hotwords: Dict[str, List[List[Phoneme]]] = {}
        self.blacklists: Dict[str, Set[str]] = {}
        self.literals: Dict[str, str] = {}
        self.fast_rag = FastRAG(threshold=max(0.5, self.similar_threshold - 0.25))
        self._lock = threading.Lock()

    def update_hotwords(self, hotword_text: str) -> int:
        """更新热词库（线程安全）；返回生效词条数。"""
        started = time.time()
        lines = [
            line.strip()
            for line in hotword_text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

        new_hotwords: Dict[str, List[List[Phoneme]]] = {}
        new_blacklists: Dict[str, Set[str]] = {}
        new_literals: Dict[str, str] = {}
        for line in lines:
            hotword_part, _, blacklist_part = line.partition("~~~")
            parts = [p.strip() for p in hotword_part.split("|") if p.strip()]
            if not parts:
                continue
            target = parts[0]
            # 手机号 / 邮箱类目标不需要
            if "@" in target or target.replace(" ", "").isdigit():
                continue

            phoneme_lists = []
            for index, part in enumerate(parts):
                # 含英文/数字的“别名”只走字面匹配；目标词本身允许带英文（栓Q、yyds）
                if index > 0 and any(ch.isascii() and ch.isalnum() for ch in part):
                    continue
                phons = get_phoneme_info(part)
                if phons:
                    phoneme_lists.append(phons)
            # 别名里带英文/数字的（520、3Q、yyds）走字面匹配
            if any("\u4e00" <= ch <= "\u9fff" for ch in target):
                for part in parts[1:]:
                    if part and any(ch.isascii() and ch.isalnum() for ch in part):
                        new_literals[part.lower()] = target
            if not phoneme_lists:
                continue

            new_hotwords[target] = phoneme_lists
            new_blacklists[target] = {
                p.strip() for p in blacklist_part.split("|") if p.strip()
            }

        with self._lock:
            self.hotwords = new_hotwords
            self.blacklists = new_blacklists
            self.literals = new_literals
            self.fast_rag = FastRAG(threshold=max(0.5, self.similar_threshold - 0.25))
            self.fast_rag.add_hotwords(new_hotwords)

        logger.debug(
            "热词已更新：%d 条，耗时 %.3fs", len(new_hotwords), time.time() - started
        )
        return len(new_hotwords)

    def _find_matches(
        self, text: str, fast_results: List, input_processed: List[Tuple]
    ) -> List[MatchResult]:
        """在 FastRAG 预测位置附近做精筛，返回候选。"""
        candidates: List[MatchResult] = []

        # 同一热词可能出现多次，按位置去重（距离 < 5 个音素视为同一处）
        seen_targets: Dict[str, List[int]] = {}
        for hw, _score, approx_end_idx in fast_results:
            positions = seen_targets.setdefault(hw, [])
            if not any(abs(approx_end_idx - p) < 5 for p in positions):
                positions.append(approx_end_idx)

        search_threshold = self.similar_threshold - 0.1
        for hw, approx_end_indices in seen_targets.items():
            for approx_end_idx in approx_end_indices:
                for hw_phonemes in self.hotwords[hw]:
                    hw_compare = [p.info[:5] for p in hw_phonemes]

                    # 只在预测结束位置附近搜索：热词长度 + 左右各 5 个音素缓冲
                    window_size = len(hw_compare) + 20
                    window_start = max(0, approx_end_idx - window_size)
                    window_end = min(len(input_processed), approx_end_idx + 20)
                    local_input = input_processed[window_start:window_end]

                    for score, start_idx, end_idx in fuzzy_substring_search_constrained(
                        hw_compare, local_input, threshold=search_threshold
                    ):
                        global_start = window_start + start_idx
                        global_end = window_start + end_idx
                        char_start = input_processed[global_start][5]
                        char_end = input_processed[global_end - 1][6]
                        origin_val = text[char_start:char_end]

                        # 数字/邮箱不参与
                        if "@" in origin_val or any(
                            ch.isdigit() for ch in origin_val
                        ):
                            continue
                        # 部分截断（助理工程 vs 助理工程师）不是错字
                        if origin_val != hw and (
                            hw.startswith(origin_val)
                            or origin_val.startswith(hw)
                            or hw.endswith(origin_val)
                            or origin_val.endswith(hw)
                        ):
                            continue
                        if score < self.similar_threshold:
                            continue

                        candidates.append(
                            MatchResult(char_start, char_end, score, hw)
                        )
        return candidates

    _UNIT_AFTER = set("元块角毛分克斤两米个只条件号年月日点时秒折倍度岁人次份张楼层期%‰")
    _UNIT_BEFORE = set("¥$￥#第号")

    def _scan_literals(self, text: str) -> List[MatchResult]:
        """字面匹配英文/数字写法（520、3Q），带数字/英文边界规则。"""
        if not self.literals or not text:
            return []
        low = text.lower()
        out: List[MatchResult] = []
        for form, target in self.literals.items():
            if len(form) < 2:
                continue
            start = low.find(form)
            while start >= 0:
                end = start + len(form)
                if self._literal_edge_ok(text, start, end, form):
                    out.append(MatchResult(start, end, 1.0, target))
                start = low.find(form, start + 1)
        return out

    @classmethod
    def _literal_edge_ok(cls, text: str, start: int, end: int, form: str) -> bool:
        prev = text[start - 1] if start > 0 else ""
        nxt = text[end] if end < len(text) else ""
        # 英文/数字两端不能紧挨别的英文数字（3Q 不从 13Q 认，520 不从 1520 认）
        if prev.isascii() and prev.isalnum():
            return False
        if nxt.isascii() and nxt.isalnum():
            return False
        # 数字写法不能是价钱/数量/日期（250 克、480 元、第 520 期）
        if form.isdigit():
            if nxt in cls._UNIT_AFTER or prev in cls._UNIT_BEFORE:
                return False
        # 邮箱附近不认
        if "@" in text[max(0, start - 3) : end + 3]:
            return False
        return True

    @staticmethod
    def _tokenize_semantic_words(text: str) -> List[Tuple[str, int, int]]:
        """提取语义词（CJK 字符 / 英文单词 / 数字）的位置。"""
        pattern = re.compile(r"[\u4e00-\u9fa5]|[a-zA-Z]+|[0-9]+")
        return [(m.group(), m.start(), m.end()) for m in pattern.finditer(text)]

    def _is_blacklisted(
        self, text: str, m: MatchResult, tokens: List[Tuple[str, int, int]], window: int
    ) -> bool:
        """检查命中是否被黑名单拦截。"""
        hw_blacklist = self.blacklists.get(m.hotword, set())
        if not hw_blacklist:
            return False

        matched_indices = [
            idx
            for idx, (_val, start, end) in enumerate(tokens)
            if not (end <= m.start or start >= m.end)
        ]
        if matched_indices:
            first, last = min(matched_indices), max(matched_indices)
            win_start = tokens[max(0, first - window)][1]
            win_end = tokens[min(len(tokens), last + 1 + window) - 1][2]
        else:
            win_start = max(0, m.start - window)
            win_end = min(len(text), m.end + window)

        context = text[win_start:win_end].lower()
        return any(word.lower() in context for word in hw_blacklist)

    def scan(self, text: str, blacklist_window: int = 5) -> List[dict]:
        """只检测、不改文本；返回带位置的候选。"""
        if not text or not self.hotwords:
            return []
        input_phonemes = get_phoneme_info(text)
        if not input_phonemes:
            return []

        with self._lock:
            fast_results = self.fast_rag.search(input_phonemes, top_k=0)
            input_processed = [p.info for p in input_phonemes]
            candidates = self._find_matches(text, fast_results, input_processed)
            candidates += self._scan_literals(text)

        tokens = self._tokenize_semantic_words(text)
        # 已经是正确写法的长词，其覆盖范围内不再报子串误报
        correct_spans = [
            (m.start, m.end) for m in candidates if text[m.start : m.end] == m.hotword
        ]
        candidates.sort(key=lambda m: (m.score, m.end - m.start), reverse=True)

        out: List[dict] = []
        occupied: List[Tuple[int, int]] = []
        for m in candidates:
            origin = text[m.start : m.end]
            if origin == m.hotword:
                continue
            if any(start <= m.start and m.end <= end for start, end in correct_spans):
                continue
            if any(not (m.end <= s or m.start >= e) for s, e in occupied):
                continue
            occupied.append((m.start, m.end))
            out.append(
                {
                    "start": m.start,
                    "end": m.end,
                    "origin": origin,
                    "target": m.hotword,
                    "score": round(float(m.score), 4),
                    "blacklisted": self._is_blacklisted(text, m, tokens, blacklist_window),
                }
            )
        out.sort(key=lambda item: item["start"])
        return out
