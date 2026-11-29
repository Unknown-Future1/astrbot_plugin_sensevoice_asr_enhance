# 更新日志

本文件记录 Sensevoice ASR语音转写增强 的版本变化。
AstrBot 插件面板会读取本文件作为「更新日志」。

---

## v0.5.1 — 2026-11-29

### 修复

- **日志记录器改为 `from astrbot.api import logger`**：`core/lexicon.py`、`core/hotword/__init__.py` 不再使用 Python 内置 `logging`，符合插件市场上架规则

> 仅日志接入方式变化，功能与 0.5.0 相同。

---

## v0.5.0 — 2026-11-29

### 新增

- **词表纠错提示**（默认开启）
  - 基于音素匹配检测疑似同音词，只提示不替换，例如「与生（疑：余生）」
  - 内置 **478 条**默认词表：网络用语、平台品牌、技术术语、职场法律、游戏动漫等
  - 支持别名 `目标词 | 别名` 与黑名单 `目标词 ~~~ 保护词`
  - 词表位置：`data/plugin_data/astrbot_plugin_sensevoice_asr_enhance/lexicon/hotwords.txt`
  - 可配置阈值、单条/单句提示上限（`0` = 不限制）
- 新增 `core/hotword/`：音素 + FastRAG + 加权编辑距离

### 修复

- 面板里的词表设置现在会同步到 provider，修改后真正生效
- 词表匹配会跳过「正确词内部的子串」（如「公积金」里的「积金」）

### 文档

- README 增加词表格式、文件位置与配置说明
- metadata 增加分类 `语音` 与短描述

---

## v0.4.0 — 2026-11-29

### 修复

- **关闭 VAD 后所有语音被误判「没有人声」**：VAD 关闭或模型缺失时不再按人声占比跳过，
  判型改为「未启用 VAD，原样识别」
- **provider 热重载报「适配器已注册」**：`asr_enhance_stt` 改为幂等注册，
  面板点「重载」不再加载失败
- **关闭 SenseVoice 后仍会转写**：provider 现在读取 `enable_sensevoice`，关闭时返回空并跳过模型加载

### 变更

- 移除「在转写文本里标注声音事件」开关：事件标注跟随「启用声音事件判断」
- 移除「转写文本带情绪前缀」开关：情绪前缀跟随「启用 SenseVoice 识别」（SenseVoice 原生输出）
- 设置项由 18 项精简为 **16 项**

### 文档

- README 新增「它为什么看起来臃肿」定位说明，补充设置步骤截图（云端链接）
- 更新启用声音事件判断的描述：说明确定的写「（笑声 5.2s）」，低置信度写「（疑似掌声 5.0s）」

---

## v0.3.0 — 2026-11-28

### 新增

- **语音来源标记**：转写文本前自动加「（语音 7.2s）」，让模型知道这是语音而不是打字
  - 配置 `voice_prefix`，支持 `{seconds}` 占位符，留空可关闭
- **音频指纹（可选）**：`voice_fingerprint=true` 时标记与日志带 6 位 md5，便于排查
  - 注意：指纹只标识音频内容，不对应 QQ 消息 ID
- **固定推理线程池**：`core/executor.py`，2 个工作线程，任务排队执行
- **旧临时目录自动清理**：启动时删除 3 天前的 stt / quote / work 目录

### 改进

- **VAD 复用**：不再每次调用都重建检测器，改为复用 + `reset()`，容量不足时才扩容
  - 修复 60 秒以上音频的 circular buffer 溢出告警
- **并发安全**：VAD 与 SenseVoice 加锁，修复多线程同时识别报错
  - 修复 `NULL input supplied for input` / `vector too long`
- **工作目录唯一化**：`hash + uuid`，同一音频并发不再互相覆盖文件
- **插件瘦身**：`silero_vad.onnx` 与 YAMNet 类别表移入组件包 `vad/` 与 `yamnet/`
  - 插件本体 0.96 MB → **0.33 MB**
- **元数据补全**：`tags`（语音/语音转写/ASR/本地识别/ONNX/SenseVoice）、`astrbot_version`、`support_platforms`
- **引用语音命令修复**：`/asr_enhance_check` 在 AstrBot 预处理替换 Record 后，改用 `get_msg` 回取原始音频

### 移除

- 删除 GTCRN 降噪分支与模型（实测降噪后识别反而更容易出错）
- 移除「在转写文本里标注声音事件」「转写文本带情绪前缀」两个开关：
  - 声音事件标注跟随「启用声音事件判断」
  - 情绪前缀是 SenseVoice 原生能力，固定开启
- 删除未使用的 `core/transcribe.py`、`paths.py` 冗余解析函数、无用导入
- 删除组件包里的 `pymss`（需要 PyTorch，当前插件不使用）

### 修复

- `max_seconds` 配置此前未生效（本轮未改，列入下版计划）
- 分离后识别为空时，自动退回原始音频再识别
- 面板 schema 的 JSON 语法错误（尾逗号）

---

## v0.2.0 — 2026-11-27

### 新增

- **STT Provider 模式**：注册 `asr_enhance_stt` / `asr-enhance-local` 并自动设为默认
  - 语音转写作为「用户消息」进入对话上下文，由大模型决定怎么回
- **SenseVoice 本地识别**：中英日韩粤，int8 ONNX，纯 CPU
- **VAD 人声检测**：人声占比 <2% 直接返回「没有人声」，不瞎编文字
- **YAMNet 声音事件**：笑声/掌声/咳嗽/叹气等社交事件
  - 按句子时间戳内联标注：「你们在说什么啊（笑声 3.2s）」
  - 置信度 <0.35 加「疑似」前缀
- **UVR 人声分离**：人声与音乐混合时自动分离
  - 独立子进程执行，10 秒分块 + 内存不足二分重试
- **低质量兜底**：`quality_threshold` 低于阈值时先尝试分离抢救，仍不行返回方言/失真提示
- **静音提示**：`silent_reply` 可配置
- **情绪前缀**：`with_emotion`，识别出情绪时加「（开心）」
- **ffmpeg 自愈**：自动复制到插件数据目录，副本丢失时重建
- **线程自适应**：`num_threads=0` 按 CPU 核心数取 2~6

### 说明

- 组件包 `ASR_Enhance_Scripts` v1.0.0 同步发布（SenseVoice / YAMNet / UVR / ffmpeg / VAD）
