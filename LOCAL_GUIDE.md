# 可靠具身语音交互：本地原型

版本0.2，更新至2026-10-27。目标是研究具身任务中的语义歧义、主动澄清与执行核验；棋盘与规则分拣用于验证方法。已连通KUAVO上下位机，启动底层并完成站立，真实观测更新已核验；交互任务仍使用符号执行器，尚未执行棋子抓放。最新记录见[真机联调进展](docs/真机联调进展20261027.md)。

**目前已有公开真人语料ASR基准、合成语音和符号实验；尚无自采真人任务交互、真实问答校准、物理动作验收或优于近期论文的结论。** 总览见 [本地交付报告](outputs/local_status.html)。

## 直接使用

在本目录打开PowerShell：

```powershell
.\run.ps1 serve
```

打开 http://127.0.0.1:8765/，可以输入完整中文指令、选择澄清回答、录音或上传WAV、查看场景状态并下载轨迹。网页使用完整问法比较策略；学习模型单独在命令行和研究对照中启用。只有点击“开始录音”才申请麦克风权限，最长20秒，自动输出16kHz单声道PCM16bit WAV。语音指令和回答先显示预览，确认后才提交。新指令替换当前待澄清任务，旧语音预览随之失效。

2026-10-27录音功能、录音器测试与32条合成加噪评估见[本地扩展记录](docs/本地进展20261027.md)。随后已实际采用ModelScope发布的AISHELL-1热词定向测试子集：235条、20说话人、22.65分钟，轻量Vosk基准CER为23.41%（892/3811），解码错误0条。来源、固定版本及校验见[获取核验](docs/公开数据集获取核验.md)，完整转写与逐人统计见[公开ASR报告](outputs/public_aishell_hotwords235_20261027/report.html)。它不是随机抽样或AISHELL-1全量成绩，预训练重叠未知；未提供热词或用参考答案调参。

下午补录已准备[三人共120条任务卡](docs/下午补录与真机验收清单.md)，先录自己的40条可用于开发。VSCode直连后按[接续说明](VSCode接续说明.md)确认执行端与真实工程，先只读再逐步联调。

上下位机的公钥登录、真实协议与动作边界见[真机接通状态](docs/真机接通状态20261027.md)。现已增加无动作协议审阅入口：

```powershell
.\run.ps1 robot-dry-run --scene board --text "按机器人视角把蓝色棋子放到右上角"
```

该入口使用本地样例场景，生成真实四项协议草稿，保留棋子来源和物理反馈未绑定标记，不发送指令。两台机器Python3.8的编码兼容已实际核对。原控制程序会忽略棋子编号，10秒客户端超时短于标称15.6秒固定执行等待，启动/退出也会发动作；不能直接运行它做连通性测试。现场底层已启动并站稳，原棋盘控制程序仍未启动。

现场两棋子实拍中，原YOLO模型未检出棋子；同场景颜色候选与目视格子相符，但因靠近格线仍保持未知。绿色网格及详情见[视觉校准](docs/棋盘视觉校准.md)。语音、视觉候选及暂停决策已用TTS合成WAV联调，见[无动作闭环](docs/视觉语音无动作闭环.md)；还需独立真人语音和已标定的物理任务验证。

公开数据已下载，重新获取/评分应使用新目录：

```powershell
python tools/prepare_public_aishell.py --output-dir data/public_aishell_hotwords_235.reproduce
python tools/evaluate_public_asr.py --prepared data/public_aishell_hotwords_235.reproduce --output-dir outputs/public_aishell.reproduce
```

持续ASR工作进程只接公开WAV任务，模型加载一次；私有参考在进程退出后评分。主CER把技术失败按空转写计入分母，另存完成解码子集成绩，避免删除失败造成乐观结果。

```powershell
.\run.ps1 demo
.\run.ps1 interact --scene board --text "把蓝色棋子放到右上角" --answer 2
.\run.ps1 interact --scene sorting --text "把蓝色物体都放左区，黄色保持原位"
.\run.ps1 transcribe --wav data/speech_fixtures.synthetic/s01.wav
.\run.ps1 interact --scene board --wav data/speech_fixtures.synthetic/s01.wav
.\run.ps1 check
```

核心只需Python3.11以上；run.ps1优先使用本机现有Codex Python。离线ASR已在独立的.venv-asr安装vosk0.3.45，中文small-cn-0.22模型已下载到models。离开本机重新安装时运行 `python tools/prepare_local_asr.py`，见 [ASR安装与实际验收](docs/本地离线ASR安装.md)。FunASR是可选后端，未安装权重；使用时显式加 `--backend funasr --model-dir 路径`。

中文解析是有限规则语法，不能作为开放语言理解模型。相对方位未说明视角时保留机器人/面对面用户两种解释；左区、右区是注册世界区域。缺对象、缺目标、未支持否定或改口需要完整新指令。Vosk中文分词空格只做机械合并，原始识别文本保留，不纠正识别错词。

## 第二版方法与复现

第二版分开处理理想语义潜在收益、实际回答识别概率和交互成本。六维公开语义特征不读取私有目标、实际回答、通道噪声或问答时长。标签实际由固定解析器前后任务契约相对独立目标的plan_loss差生成，保留负、零、正值。

同一理想答案分区的所有问法一起保留，再逐个积分实际回答通道。并列扩大和训练边际范围之外的完整扫描／暂缓都会记录实际计算量；partition-limit不是严格问题计算预算。边界内依然可能错排，不保证不劣完整扫描。

```powershell
# 数据已经生成；若要重建，必须指定另一个新目录，避免覆盖冻结文件
.\run.ps1 make-research-data --output-dir data/research_v2.reproduce
.\run.ps1 train-gain-v2
.\run.ps1 demo --semantic-gain-model artifacts/gain_model.v2.synthetic.json --output outputs/demo.v2.reproduce.json
.\run.ps1 evaluate --semantic-gain-model artifacts/gain_model.v2.synthetic.json --output outputs/evaluation.v2.reproduce.json
.\run.ps1 evaluate --cases data/research_v2.synthetic/cases.frozen_test.synthetic.jsonl --semantic-gain-model artifacts/gain_model.v2.synthetic.json --repeats 10 --output outputs/evaluation.frozen_v2.reproduce.json
```

当前3600条标签分为2400训练、600校准、600冻结测试，命令尊重预定划分，不重新随机混合。整场景包隔离，各集仍共享结构模式，因此不是未见语言结构或开放任务泛化。600测试标签来自2个场景包及其重复标注，不能当作600独立观测。默认正则和种子固定，测试结果没有用于回调参数。

报告包含直接最高候选、固定复述、理想回答规划消融、完整通道积分、学习语义分组筛选，以及精确潜在收益分组筛选对照。它们是本地工程对照，不是论文完整复现。精确潜在收益用于检验有限候选下是否有必要用学习模块。

**保留的退化：** 冻结44个符号场景在6秒声明问答预算、每场景10次回放时，学习分组成功407/440，完整比较415/440；前者错误执行21次，后者19次。此实验没有证明学习筛选整体更好或更快。细节见 [第二版结果解读](docs/第二版实验结果解读.md) 和 [冻结报告](outputs/evaluation.frozen_v2.synthetic.html)。符号回放的回答矩阵和问答时间均为声明的合成值，未测物理运动。

## 语音与真实数据准备

8条Windows TTS合成WAV已经全部通过实际Vosk解码，CER为5/93=5.38%，其中仍有位置词错误。有限规则仅接受2条，另外6条暂缓；原始失败未过滤。这个结果仅用于接口验收，不能推断真人、噪声或任务成功率。合成语音的verified参考来自精确TTS脚本，不是人工听写。见outputs/asr_evaluation.synthetic.json与asr_grounding_smoke.synthetic.json。

已经生成16条真人采集任务卡，位于data/collection_plan.p001.s001/private/采集任务卡.md；尚未录制。采集后按独立听写和目标核验导入，不直接把任务卡提示句当成正确转写。ASR任务采用公开字段白名单，参考与目标只在评分阶段读取。

```powershell
.\run.ps1 collection-plan --output data/collection_plan.p002.s001 --speaker-id p002 --session-id s001
.\run.ps1 import-recording --wav 你的录音.wav --corpus-dir corpora/human --metadata 导入属性.json
.\run.ps1 lint-corpus --corpus-dir corpora/human --isolate-speakers
.\run.ps1 transcribe-corpus --corpus-dir corpora/human --output outputs/human_asr.new.jsonl
.\run.ps1 score-corpus --corpus-dir corpora/human --transcripts outputs/human_asr.new.jsonl --attached outputs/human_attached.new.jsonl --output outputs/human_score.new.json
```

录音和标注导入、批量ASR及评分输出拒绝覆盖。来源human/synthetic必须显式声明，声明不自动证明真实性。按同源录音、说话人、会话分组，派生加噪版本不得跨split。详细格式见 [录音采集与标注](docs/录音采集与标注.md)。

回答通道计数拟合仍可用 `fit-channel`，只接受train/calibration，拒绝test。当前8条TTS冒烟没有用于拟合回答通道。真实回答通道需要对应问题、独立真实回答语义与实际ASR结果；不能拿初始任务句的CER直接代替回答通道概率。

## 原版本与研究依据

gain.py、原72条占位样例、3条正零负契约样例、gain_model.synthetic.json及evaluation_learned.synthetic.*均保留。原单问题短名单会误删更好的分拣问法，见outputs/gain_failure_diagnosis.synthetic.json；新版本没有覆盖旧失败。使用旧版训练命令仍为train-gain，build-labels仍可复算原3条标签。

- [语义收益模型第二版](docs/收益模型第二版.md)
- [合成反事实语料V2](docs/合成反事实语料V2.md)
- [创新边界与近期论文更新](docs/创新与论文对照更新.md)
- [真机工程导出](docs/真机工程导出.md)
- [实施状态](实施状态.md)

创新主张目前是可检验的研究假设。近期工作已经覆盖VoI、联合grounding、按原因澄清和多轮语音交互，不能把这些通用能力重新称为首创。必须在共同数据、输入、预算和独立真值下比较，才有依据说明优于某个明确对照。

真实机器人接入待获取reason.py、vision.py、control.py及消息定义后进行。export-contract只输出抽象任务契约，明确UNBOUND，不代表培训TCP协议已经实现。

## 追加：有界通道剪枝

在观察上述v2失败后，另实现了基于完美信息Bayes风险下界的分支剪枝。该实现不依赖潜在MAP收益排序：只有可证明不能改善当前决策的问题才跳过实际通道积分，保持与同一有限模型完整扫描的一步选择一致。信息单调性和分支剪枝属于已有方法，不主张新理论。

```powershell
.\run.ps1 evaluate --cases data/research_v2.synthetic/cases.frozen_test.synthetic.jsonl --policies consequence bounded --repeats 10 --output outputs/evaluation.bounded.new.json
```

已完成1320对诊断轨迹，决策和最终状态全部相同；6秒仍为415/440成功。实际通道积分2663→983，但另外计算2143次完美信息界，总积分3126，本次累计耗时更长。此处复用了已经观察过的44场景，属于诊断回归，不是新独立测试，更不是优于论文的成绩。见 [有界通道筛选](docs/有界通道筛选.md)、outputs/bounded_comparison.synthetic.json。
