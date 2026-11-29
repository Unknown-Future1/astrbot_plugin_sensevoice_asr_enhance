# coding: utf-8
"""
音素处理算法

提供文本到音素序列的转换功能。
"""

import unicodedata
from typing import List, Tuple, Literal
from dataclasses import dataclass
from pypinyin import pinyin, Style


@dataclass(frozen=True)
class Phoneme:
    """
    带语言属性的音素

    Attributes:
        value: 音素值（如 'b', 'ing', 'python', '4'）
        lang: 语言类型 ('zh'=中文, 'en'=英文, 'num'=数字, 'other'=其他)
        is_word_start: 是否是字边界起始位置（声母/零声母）
        is_word_end: 是否是字边界结束位置（声调）
        char_start: 该音素在原文本中的起始索引
        char_end: 该音素在原文本中的结束索引
    """
    value: str
    lang: Literal['zh', 'en', 'num', 'other']
    is_word_start: bool = False
    is_word_end: bool = False
    char_start: int = 0
    char_end: int = 0

    @property
    def is_tone(self) -> bool:
        """是否是声调"""
        return self.value.isdigit()

    @property
    def info(self) -> Tuple[str, str, bool, bool, bool, int, int]:
        """返回包含所有属性的七元组 (值, 语言, 起始标, 结束标, 是否声调, 字始, 字终)"""
        return (self.value, self.lang, self.is_word_start, self.is_word_end, self.is_tone, self.char_start, self.char_end)

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"Phoneme({self.value}, {self.lang}, start={self.is_word_start}, end={self.is_word_end})"











def get_phoneme_info(text: str, ascii_split_char: bool = True) -> List[Phoneme]:
    """
    获取带位置和语言属性的音素序列（高层编排）
    """
    phoneme_seq: List[Phoneme] = []
    pos = 0
    while pos < len(text):
        char = text[pos]

        # 1. 判定类型
        if '\u4e00' <= char <= '\u9fff':
            # 处理中文片段
            pos = _process_zh(text, pos, phoneme_seq)
        elif 'a' <= char.lower() <= 'z' or '0' <= char <= '9':
            # 处理英文/数字片段 (严格判定 ASCII 字母和数字)
            pos = _process_en_num(text, pos, phoneme_seq, ascii_split_char)
        else:
            cat = unicodedata.category(char)
            if cat.startswith('L'):
                # 非中文、非 ASCII 的字母（希腊字母等）保留为独立音素
                phoneme_seq.append(Phoneme(
                    char.lower(), 'other',
                    is_word_start=True, is_word_end=True,
                    char_start=pos, char_end=pos + 1
                ))
            # 标点 (P*)、分隔符 (Z*)、数学/杂项符号 (Sm, So) 等跳过
            pos += 1
            
    return phoneme_seq


def _process_zh(text: str, pos: int, seq: List[Phoneme]) -> int:
    """处理连续的中文片段，并返回扫描后的新位置"""
    zh_start = pos
    scan_pos = pos + 1
    while scan_pos < len(text) and '\u4e00' <= text[scan_pos] <= '\u9fff':
        scan_pos += 1
    zh_end = scan_pos
    fragment = text[zh_start:zh_end]
    
    try:
        py_initials = pinyin(fragment, style=Style.INITIALS, strict=False, errors='ignore')
        py_finals = pinyin(fragment, style=Style.FINALS, strict=False, errors='ignore')
        py_tones = pinyin(fragment, style=Style.TONE3, neutral_tone_with_five=True, errors='ignore')

        min_len = min(len(fragment), len(py_initials), len(py_finals), len(py_tones))
        for i in range(min_len):
            idx = zh_start + i
            init, fin, tone = py_initials[i][0], py_finals[i][0], py_tones[i][0]
            
            items = []
            if init:
                items.append(Phoneme(init, 'zh', is_word_start=True, char_start=idx, char_end=idx+1))
            if fin:
                items.append(Phoneme(fin, 'zh', is_word_start=not init, char_start=idx, char_end=idx+1))
            if tone and tone[-1].isdigit():
                items.append(Phoneme(tone[-1], 'zh', is_word_end=True, char_start=idx, char_end=idx+1))
                
            if not items:
                items.append(Phoneme(fragment[i], 'zh', is_word_start=True, is_word_end=True, char_start=idx, char_end=idx+1))
            seq.extend(items)
    except Exception:
        # 降级处理
        for i, c in enumerate(fragment):
            seq.append(Phoneme(c, 'zh', is_word_start=True, is_word_end=True, char_start=zh_start+i, char_end=zh_start+i+1))
            
    return zh_end


def _process_en_num(text: str, pos: int, seq: List[Phoneme], split_char: bool) -> int:
    """处理英文/数字片段，支持驼峰和数字边界拆分"""
    start_pos = pos
    while pos < len(text):
        char = text[pos]
        low_char = char.lower()
        if not ('a' <= low_char <= 'z' or '0' <= char <= '9'): break
        
        # 处理逻辑拆分边界 (驼峰 aA, 字母数字 a1, 数字字母 1a)
        if pos > start_pos:
            prev = text[pos-1]
            if (prev.islower() and char.isupper()) or \
               (prev.isalpha() and char.isdigit()) or \
               (prev.isdigit() and char.isalpha()):
                break
        pos += 1
    
    end_pos = pos
    token = text[start_pos:end_pos].lower()
    if token.isdigit():
        return end_pos  # 数字不参与纠错
    lang = 'en'

    if split_char:
        for i, c in enumerate(token):
            seq.append(Phoneme(c, lang, is_word_start=(i==0), is_word_end=(i==len(token)-1), 
                               char_start=start_pos+i, char_end=start_pos+i+1))
    else:
        seq.append(Phoneme(token, lang, is_word_start=True, is_word_end=True, 
                           char_start=start_pos, char_end=end_pos))
    return end_pos
