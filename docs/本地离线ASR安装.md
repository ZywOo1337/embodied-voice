# 本地离线 ASR 环境与全量合成语音验收

本机已安装并实际调用 Vosk；8 个 WAV 均经过声学识别。音频全部来自 Windows `System.Speech` 的 `Microsoft Huihui Desktop` 合成语音，真人录音数量为 0。本轮不使用麦克风、不播放音频、不连接机器人、不拟合参数。这是输入、转写、连接和评分链路的机制验收，不能用来证明真人语音效果、语义任务成功率或优于论文。

## 已准备的本机环境

| 项目 | 实际值 |
| --- | --- |
| 独立 Python | 项目 `.venv-asr/Scripts/python.exe`，Python 3.12.14 |
| ASR 包 | `vosk==0.3.45` |
| 模型 | `models/vosk-model-small-cn-0.22` |
| 模型压缩包大小 | 43,898,754 字节 |
| 本地计算的压缩包 SHA256 | `3af8b0e7e0f835ae9d414ce5df580237a3cfb08d586c9fbbb0f7ff29ad5b14ba` |
| 资产记录 | [local_asr_manifest.json](../models/local_asr_manifest.json) |
| FunASR | 可选接口；本次 ASR 环境未安装、没有权重验收，不计入结果 |

模型来自 [Vosk 官方下载地址](https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip)，[官方模型列表](https://alphacephei.com/vosk/models) 将该中文小模型标为 Apache 2.0。上述 SHA256 是下载后本地计算值，并非发布者签名。官方列表中的公开数据集成绩不等于本项目成绩。

本项目适配器要求 16 kHz、16 bit、单声道 PCM WAV，与 [Vosk 官方音频示例要求](https://alphacephei.com/vosk/install) 一致；不符合时明确报错，不静默转换。Vosk 子进程只加载已有本地模型并解码显式 WAV，没有下载步骤或云识别调用。本轮没有进行操作系统断网验收。本次成功运行的 Windows/Python 组合也不代表 ROS Noetic 机器人上的 Python/CPU 组合已通过验收。

## 安装与运行

本机无需重复安装。另一个尚未准备环境的项目副本，可以在项目根目录使用兼容的 Python 执行：

```powershell
python tools/prepare_local_asr.py
```

该准备脚本会联网安装固定版本 Vosk、从官方地址下载模型、检查压缩包路径并记录本地摘要。它和后续的本地识别是两个步骤。准备脚本会写入 `models/local_asr_manifest.json`；已有验收工程不要为重复测试重新运行安装或替换资产。

本轮全量验收由 [run_speech_smoke.py](../tools/run_speech_smoke.py) 执行。默认语料目录是 `corpora/tts_smoke_20261026`，默认在 `outputs` 下新建五个结果文件；这些路径现在已有本次证据。重跑必须使用新目录，例如：

```powershell
.\.venv-asr\Scripts\python.exe tools/run_speech_smoke.py --corpus-dir corpora/tts_smoke_repeat_01 --output-dir outputs/tts_smoke_repeat_01
```

还可以指定 `--manifest`、`--model-dir` 和 `--asr-python`。脚本使用清单的全部记录，不筛选识别较好的句子。输入清单及每条来源必须声明为 `synthetic`；语料目录或任一目标结果文件已存在时拒绝运行，不覆盖、不追加旧结果。运行中失败可能留下部分新证据，应保留检查并换新路径重跑。

识别通过 `transcribe-corpus` 的公开 ASR 任务白名单执行；不会将参考文本、私人标注或目标传给识别器。每条识别错误会独立写入 JSONL，后续记录继续执行。不存在依赖或模型时记录错误，不返回演示文本。当前 Vosk 适配器每条音频都启动一个进程并加载模型，因此报告中的批次耗时包含冷启动，不能当作实时交互延迟。

## 参考文本和语料划分的含义

原始 [合成音频清单](../data/speech_fixtures.synthetic/manifest.json) 保留了精确 TTS 输入。导入语料时使用 `source=synthetic`、`speaker_id=sapi_huihui`、`session_id=local_tts_20261026`；各短句使用独立 `syntheticphrase_sXX` 分组，`target` 和 `reference_slots` 留空。

为让现有评分 API 对已知的脚本参考计算字符编辑距离，使用 `annotation_status=verified` 和 `annotator_id=synthetic_script_reference`。此处的核验仅指脚本输入声明，**不是独立人工听写，也没有人工听音复核**。参考文本只用于后验 ASR 评分。所有片段作为独立输入测试，修正语句没有额外对话上下文。

语料中的 `split=calibration` 仅用于本次机制验收和选取批处理任务。本次没有用这些录音校准概率、拟合模型、选择参数或更新语法；它不构成独立真人测试集。

## 本次保存的完整证据

| 文件 | 用途 |
| --- | --- |
| [语料清单](../corpora/tts_smoke_20261026/manifest.jsonl) | 8 条导入记录、来源声明、音频摘要和分组 |
| [原始批量转写](../outputs/asr_batch.synthetic.jsonl) | 每条实际 Vosk 输出及提供者、模型、音频摘要；无编造置信度 |
| [连接后的转写](../outputs/asr_attached.synthetic.jsonl) | 按 recording_id 和音频摘要验证连接 |
| [ASR 评分](../outputs/asr_evaluation.synthetic.json) | 全量字符和注册关键词编辑距离、排除项、来源分组 |
| [语料检查](../outputs/corpus_lint.synthetic.json) | 哈希、格式、分组泄漏和标注声明一致性检查 |
| [有限语法路由](../outputs/asr_grounding_smoke.synthetic.json) | 实际转写、完整候选集及 execute/ask/defer 决策记录 |

8/8 条 ASR 返回非空文本，识别运行错误 0 条；语料检查通过，问题列表为空。按 NFKC、转小写、去空白和 Unicode 标点的统一规则，参考文本共 93 字符、编辑 5 次，CER 为 **5.38%**。注册位置词有 9 个参考词元、编辑 3 次；注册否定词有 3 个参考词元、编辑 0 次。这些是词面编辑指标，不是语义槽位正确率。

| 记录 | 字符编辑数 | 有限语法结果 | 策略路由与观察到的限制 |
| --- | ---: | --- | --- |
| tts_s01 | 0 | 接受 | execute；机器人视角蓝色棋子到右上角 |
| tts_s02 | 0 | 接受 | execute；机器人视角蓝色棋子到左下角 |
| tts_s03 | 2 | unknown | defer；“左区/原位”识别为“锁区/原味” |
| tts_s04 | 0 | unknown | defer；只有保持不动约束，未提供注册的移动目标 |
| tts_s05 | 1 | unknown | defer；“第三列”识别为“第三点”，且未指定对象 |
| tts_s06 | 2 | unknown | defer；“右边”识别为“有敢”；现有语法要求改口后给出完整指令 |
| tts_s07 | 0 | unknown | defer；独立片段没有指定对象 |
| tts_s08 | 0 | unknown | defer；Vosk 输出无逗号，移动和保留约束落在同一子句，现有语法拒绝 |

有限语法接受 2/8 条、unknown 6/8 条；策略路由为 execute 2、ask 0、defer 6、reobserve 0。`choose` 接收 `ground_text` 返回的全部候选，没有用私人目标挑选候选，也没有执行任何动作。**这些计数不是语义正确率、问答成功率或机器人成功率。** 后续修改语法或模型时应使用新路径另跑一轮，保留本次失败记录。

真人说话人、真实噪声、真机麦克风、视角标定、多人改口、动作 ACK 和完成核验仍未测试。论文对比需要另行建立来源可核验、分组隔离的真人语料和真机任务评测；本次八句合成语音不支持优于近期论文的结论。
