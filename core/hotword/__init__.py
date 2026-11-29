# coding: utf-8
"""音素级热词疑似检测（vendored from HaujetZhao/asr-hotword, MIT）。"""

import logging

logger = logging.getLogger("asr-enhance-hotword")


from .hot_phoneme import PhonemeCorrector

__all__ = ["PhonemeCorrector"]
