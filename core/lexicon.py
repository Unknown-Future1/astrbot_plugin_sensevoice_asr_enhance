"""词表疑似提示：基于音素匹配，只提示不替换。

策略完全来自 asr-hotword（音素 + FastRAG + 加权编辑距离 + 黑名单），
本模块只负责：
  · 加载/热更新词表文件
  · 取 scan() 候选并做行内提示
  · 单句/单条上限
"""

from __future__ import annotations

from pathlib import Path

from astrbot.api import logger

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
        show_reading: bool = True,
    ) -> None:
        self.path = Path(path) if path else None
        self.threshold = float(threshold)
        self.max_hints = int(max_hints)
        self.per_sentence = int(per_sentence)
        self.show_reading = bool(show_reading)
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
                return self.path.read_text(encoding="utf-8-sig")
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
            out = (
                out[: hit["end"]]
                + self._hint(hit["origin"], hit["target"])
                + out[hit["end"] :]
            )

        for hit in chosen:
            logger.info(
                "[ASR+] 词表疑似：%s → %s（%.2f）",
                hit["origin"], hit["target"], hit["score"],
            )
        return out, chosen

    def _hint(self, origin: str, target: str) -> str:
        """行内提示：能拿到拼音时写成「本金（běn jīn，疑：本鲸 běn jīng）」。"""
        if not self.show_reading:
            return f"（疑：{target}）"
        py_o, py_t = self._reading(origin), self._reading(target)
        if py_o and py_t:
            if py_o == py_t:
                return f"（{py_o}，疑：{target}）"
            return f"（{py_o}，疑：{target} {py_t}）"
        return f"（疑：{target}）"

    @staticmethod
    def _reading(word: str) -> str:
        """全汉字才注音；含英文/数字的不注音。"""
        if not word or not all("\u4e00" <= ch <= "\u9fff" for ch in word):
            return ""
        try:
            from pypinyin import Style, lazy_pinyin

            return " ".join(lazy_pinyin(word, style=Style.TONE))
        except Exception:  # noqa: BLE001
            return ""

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

def merge_seed_entries(seed: Path, target: Path, sig_path: Path) -> int:
    """把 seed 中目标词不在 target 里的条目追加到 target。

    用 seed 的 hash 做标记：seed 未变化时直接返回，避免每次启动都扫描。
    返回追加的条数。
    """
    import hashlib

    try:
        seed_text = seed.read_text(encoding="utf-8-sig")
    except OSError:
        return 0
    digest = hashlib.md5(seed_text.encode("utf-8")).hexdigest()
    try:
        if sig_path.is_file() and sig_path.read_text(encoding="utf-8").strip() == digest:
            return 0
    except OSError:
        pass

    def targets(text: str) -> set[str]:
        out: set[str] = set()
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            target_word = line.split("~~~", 1)[0].split("|", 1)[0].strip()
            if target_word:
                out.add(target_word)
        return out

    try:
        target_text = target.read_text(encoding="utf-8-sig")
    except OSError:
        return 0

    existing = targets(target_text)
    missing = [
        line.strip()
        for line in seed_text.splitlines()
        if line.strip()
        and not line.strip().startswith("#")
        and line.split("~~~", 1)[0].split("|", 1)[0].strip() not in existing
    ]
    if missing:
        target.write_text(
            target_text.rstrip() + "\n" + "\n".join(missing) + "\n",
            encoding="utf-8",
        )
    try:
        sig_path.write_text(digest, encoding="utf-8")
    except OSError:
        pass
    return len(missing)
