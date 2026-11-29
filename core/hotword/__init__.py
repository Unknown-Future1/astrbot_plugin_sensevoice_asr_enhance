# coding: utf-8
"""音素级热词疑似检测（vendored from HaujetZhao/asr-hotword, MIT）。"""

from astrbot.api import logger


from .hot_phoneme import PhonemeCorrector

__all__ = ["PhonemeCorrector"]
