"""词表疑似提示：基于音素匹配，只提示不替换。

策略完全来自 asr-hotword（音素 + FastRAG + 加权编辑距离 + 黑名单），
本模块只负责：
  · 加载/热更新词表文件
  · 取 scan() 候选并做行内提示
  · 单句/单条上限
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("asr-enhance-lexicon")

DEFAULT_HEADER = """# 词表：每行一个，格式
#   目标词 | 别名1 | 别名2 ~~~ 黑名单1 | 黑名单2
# 例：
#   余生 | 与生 ~~~ 俱来
#   绷不住 | 蹦不住
# 说明：只做「疑似」提示，不会自动改字；目标词全为数字或含 @ 会被忽略。
"""

SENT_END = "。！？!?；;…\n"


class Lexicon:
    def __init__(
        self,
        path: Path | None = None,
        threshold: float = 0.85,
        max_hints: int = 3,
        per_sentence: int = 1,
    ) -> None:
        self.path = Path(path) if path else None
        self.threshold = float(threshold)
        self.max_hints = int(max_hints)
        self.per_sentence = int(per_sentence)
        self._corrector = None
        self._mtime = 0.0
        self.available = False
        self.count = 0
        self._load()

    # ---------------- 加载 ----------------
    def _read_text(self) -> str:
        if not self.path:
            return ""
        try:
            if self.path.is_file():
                return self.path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("[ASR+] 读取词表失败: %s", exc)
        return ""

    def _load(self) -> None:
        text = self._read_text()
        if not text.strip():
            self.available = False
            return
        try:
            from .hotword import PhonemeCorrector
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ASR+] 词表模块不可用（缺 pypinyin/rapidfuzz？）: %s", exc)
            self.available = False
            return
        corrector = PhonemeCorrector(similar_threshold=self.threshold)
        count = corrector.update_hotwords(text)
        self._corrector = corrector
        self.available = count > 0
        self.count = count
        self._mtime = self.path.stat().st_mtime if self.path and self.path.is_file() else 0.0
        logger.info("[ASR+] 词表已加载：%d 条", count)

    def reload_if_changed(self) -> None:
        if not self.path:
            return
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime != self._mtime:
            self._load()

    # ---------------- 应用 ----------------
    def apply(self, text: str) -> tuple[str, list[dict]]:
        """返回 (加了提示的文本, 实际输出的提示列表)。"""
        if not self.available or not text:
            return text, []
        self.reload_if_changed()
        try:
            hits = [h for h in self._corrector.scan(text) if not h["blacklisted"]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ASR+] 词表匹配失败: %s", exc)
            return text, []

        if not hits:
            return text, []

        # 单句上限
        sentence_of = self._sentence_indices(text)
        per_sentence: dict[int, int] = {}
        chosen: list[dict] = []
        for hit in sorted(hits, key=lambda h: (h["score"], h["end"] - h["start"]), reverse=True):
            idx = sentence_of.get(hit["start"], 0)
            if self.per_sentence > 0 and per_sentence.get(idx, 0) >= self.per_sentence:
                logger.debug(
                    "[ASR+] 词表疑似：%s → %s（%.2f）被单句上限忽略",
                    hit["origin"], hit["target"], hit["score"],
                )
                continue
            if self.max_hints > 0 and len(chosen) >= self.max_hints:
                logger.debug(
                    "[ASR+] 词表疑似：%s → %s（%.2f）被单条上限忽略",
                    hit["origin"], hit["target"], hit["score"],
                )
                continue
            per_sentence[idx] = per_sentence.get(idx, 0) + 1
            chosen.append(hit)

        # 从后往前插入，避免位置偏移
        out = text
        for hit in sorted(chosen, key=lambda h: h["start"], reverse=True):
            out = out[: hit["end"]] + f"（疑：{hit['target']}）" + out[hit["end"]:]

        for hit in chosen:
            logger.info(
                "[ASR+] 词表疑似：%s → %s（%.2f）",
                hit["origin"], hit["target"], hit["score"],
            )
        return out, chosen

    @staticmethod
    def _sentence_indices(text: str) -> dict[int, int]:
        """字符位置 → 句序号。"""
        mapping: dict[int, int] = {}
        idx = 0
        for pos, ch in enumerate(text):
            mapping[pos] = idx
            if ch in SENT_END:
                idx += 1
        return mapping
