"""Build an evidence index from saved results, without running or changing them."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    audio = read("asr_evaluation.synthetic.json")
    gain = read("gain_training.v2.synthetic.json")
    builtin = read("evaluation.v2.synthetic.json")
    frozen = read("evaluation.frozen_v2.synthetic.json")
    ui = read("demo_ui.verification.json")
    verification = read("verification.v2.json")
    bounded = read("bounded_comparison.synthetic.json")
    bounded6 = next(row for row in bounded["summary"] if row["budget_seconds"] == 6)
    noise_path = OUT / "noise_benchmark_20261027.synthetic/evaluation.json"
    noise = json.loads(noise_path.read_text(encoding="utf-8")) if noise_path.exists() else None
    public_path = OUT / "public_aishell_hotwords235_20261027/evaluation.json"
    public = json.loads(public_path.read_text(encoding="utf-8")) if public_path.exists() else None
    robot_path = ROOT / "robot_snapshots/20261027/lower_environment.firstread.json"
    robot = json.loads(robot_path.read_text(encoding="utf-8")) if robot_path.exists() else None
    compatibility_path = OUT / "robot_protocol_compatibility.20261027.json"
    compatibility = json.loads(compatibility_path.read_text(encoding="utf-8")) if compatibility_path.exists() else None
    robot_text = ""
    if robot and compatibility:
        missing = [name for name, registered in robot.get("required_chess_services_registered", {}).items()
                   if not registered]
        robot_text = ("上下位机SSH已实际连通，真实培训源码已读取；两台Python3.8各完成9组行列和9种响应的标准库编码往返。"
                      "新增robot-dry-run协议草稿入口，交互执行仍为本地符号场景，尚未执行棋子抓放。"
                      "首次只读快照时底层未启动，8887未监听，未注册服务：" + "、".join(missing) + "。"
                      "下位机忽略棋子编号，task_done没有实物反馈；10秒客户端超时与标称15.6秒固定等待不匹配。")
        standing_path = OUT / "robot_standing_observation.firstcheck.20261027.json"
        if standing_path.exists():
            standing = json.loads(standing_path.read_text(encoding="utf-8")).get("observation") or {}
            if standing.get("launch_status", {}).get("message") == "launched" and standing.get("hardware_is_ready") == 1:
                robot_text += "随后已按现场确认启动底层和站立；实测运行态、硬件就绪及WBC/MPC/传感器消息更新。"
        if (ROOT / "robot_snapshots/20261027/upper_camera_frame.firstread/scene_review.json").exists():
            robot_text += "上位机/dev/video18已成功静态取像；首次视角部分棋盘出框，后来摆放图已能看到完整棋盘。"
        detector_path = ROOT / "robot_snapshots/20261027/upper_detector_smoke.firstread/detection.json"
        if detector_path.exists():
            detector = json.loads(detector_path.read_text(encoding="utf-8"))
            robot_text += (f"已有视觉模型在保存图片上单次检测得到{detector['detection_count']}个框；"
                           "这是未完成标定下的冒烟结果，空检测不能解释为棋盘全空，未产生可靠九格状态。")
        color_path = OUT / "board_color_smoke.20261027/report.json"
        if color_path.exists():
            color = json.loads(color_path.read_text(encoding="utf-8"))
            matches = [d for d in color["projection"]["detections"] if d["cell"]]
            robot_text += (f"用户放置蓝黄两块的新图中，颜色分量方法得到{len(matches)}个候选，"
                           "但均接近格线，未确认为可靠状态；目测透视网格及物理映射尚未验证。")
        if (OUT / "vision_voice_guard.wav.synthetic.20261027.json").exists():
            robot_text += ("已用一条TTS合成WAV实际解码，并结合真实单帧视觉候选解析语义；"
                           "场景与物理坐标未确认，决策保持重新观察和暂缓，不是真人语音或真机任务成绩。")
    labels = {"top1": "直接最高候选", "fixed": "固定复述", "ideal_channel": "理想回答规划消融",
              "consequence": "完整问法通道积分", "semantic_gain": "学习语义分组筛选", "semantic_exact": "精确潜在收益分组筛选"}
    rows = [row for row in frozen["summary"] if row["budget_seconds"] == 6]
    table = ["| 工程对照 | 可执行任务 | 成功 | 错误执行 | 未执行 |", "|---|---:|---:|---:|---:|"]
    cells = []
    for row in rows:
        values = [labels[row["policy"]], row["actionable_count"], row["actionable_success_count"],
                  row["actionable_wrong_execution_count"], row["actionable_defer_count"]]
        table.append("| " + " | ".join(map(str, values)) + " |")
        cells.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
    reference = audio["overall"]["reference_characters"]
    edits = audio["overall"]["edits"]
    cer = audio["overall"]["cer"]
    tests = verification["tests_passed"]
    learned = next(row for row in rows if row["policy"] == "semantic_gain")
    full = next(row for row in rows if row["policy"] == "consequence")
    factual = f"冻结符号集在6秒声明问答预算下，学习分组筛选成功{learned['actionable_success_count']}/{learned['actionable_count']}，完整比较成功{full['actionable_success_count']}/{full['actionable_count']}。这次运行未显示学习筛选优于完整比较。"
    scope = "合成音频验收与合成符号机制验证。没有真人录音评估、物理棋子抓放验收或完整论文复现；不能据此声称优于近期论文。"
    if public:
        scope = "已完成公开真人语料ASR基准、合成音频及符号机制验证。尚无自采真人任务交互、物理棋子抓放验收或完整论文复现；不能据此声称优于近期论文。"
    markdown = ["# 本地阶段交付与证据索引", "", "更新至2026-10-27；版本0.2。", "", scope, "",
        "已完成本地中文Vosk识别、文字/WAV网页交互、澄清后符号执行、录音采集及独立标注流程、第二版收益模型和可复算实验。", "",
        f"- 自动化测试：{tests}项通过；网页另检查文字澄清、分拣保持约束、实际ASR上传及手机布局，结果{ui['passed']}。",
        f"- 8条合成音频全部实际解码，字符错误{edits}/{reference}，CER {cer:.2%}。这是一个TTS声音的小样本，非真人识别率。",
        "- 3600条符号损失标签：2400训练、600校准、600冻结测试；整场景包隔离，结构模式共享。",
        f"- 潜在收益测试MAE {gain['held_out']['mean_absolute_error']:.4f}，MSE {gain['held_out']['mean_squared_error']:.4f}；标签并非独立真人数据。",
        f"- 内置回放{len(builtin['episodes'])}次；44个冻结场景的回放{len(frozen['episodes'])}次，重复采样不是独立场景或说话人。", "",
        "## 保留的结果与失败", "", factual, "", *table, "",
        "模型只按公开语义分区筛选，保留同分区的所有问法，再比较实际回答通道。域内误排序仍可能排除更好的分区；边界检查只覆盖训练特征的边际范围。并列扩展或full-scan回退都记录实际计算量，不宣称严格单问题预算或已证明加速。", "",
        "实际ASR存在‘左区→锁区’等错误；有限语法对缺对象、改口、缺标点等也有局限。逐条原始结果未过滤，见语音报告。", "",
        "## 追加的有界剪枝诊断", "",
        f"在同一有限符号模型中，以完美语义回答的Bayes风险作为实际通道风险下界进行剪枝。追加{bounded['matched_pairs']}对轨迹比较，决策、回答与最终状态全部一致；6秒成功仍为{bounded6['bounded_success_count']}/440。实际通道积分从{bounded6['full_actual_channel_integrations']}降为{bounded6['bounded_actual_channel_integrations']}，但另有{bounded6['bounded_perfect_channel_integrations']}次理想界计算，总积分{bounded6['bounded_total_risk_integrations']}，本次未加速。", "",
        "此策略在看过v2失败后加入，复用44个场景只作诊断回归，不能称新的独立冻结测试或优于论文。信息单调性与分支剪枝是已有方法，不主张新理论。", "",
        "## 使用与后续", "", "运行 `./run.ps1 serve` 后打开 http://127.0.0.1:8765/。该服务只执行符号任务；也可按README运行CLI。", "",
        "已准备三人共120条任务补录计划，每人20条初始指令、20条澄清回答；P01/P02开发校准，P03冻结。仍未采集自录任务音频。下午真机接入准备见docs/VSCode真机接入准备.md。", "",
        "文件索引：README.md、docs/第二版实验结果解读.md、docs/创新与论文对照更新.md、docs/录音采集与标注.md、docs/本地离线ASR安装.md。", ""]
    if noise:
        markdown.extend(["", "## 2026-10-27本地扩展", "", "已增加点击后浏览器录音、语音指令/回答预览与人工确认、过期结果拒绝；12项录音器测试及fake media浏览器检查通过，未启用真实麦克风。", "",
                         "32条合成加噪测试CER：" + "，".join(f"{key} {value['cer']:.2%}" for key, value in noise["conditions"].items()) + "。它们只来自8条TTS原句，不能当作32名真人。", "",
                         "公开数据获取与基准见下方独立章节；通用语音成绩和任务/物理成绩分别报告。"])
    if public:
        result = public["scores"]["overall_failure_as_empty"]
        public_text = f"AISHELL-1热词定向子集235条、20位说话人，CER {result['cer']:.2%}（{result['edits']}/{result['reference_characters']}），解码错误{public['scores']['decode_errors']}。不是随机抽样或全量AISHELL-1成绩，预训练重叠未知。"
        markdown.extend(["", "## 公开真人语音基准", "", public_text, "", "未给识别器提供热词或参考答案，测试后未调参。参考逐字稿来自提供方并与固定CSV核对；没有机器人目标或任务完成率。", "", "报告：public_aishell_hotwords235_20261027/report.html。补录：docs/下午补录与真机验收清单.md。"])
    if robot_text:
        markdown.extend(["", "## 真机接入：SSH与协议已验证，物理联调待完成", "", robot_text, "",
                         "来源：robot_snapshots/20261027/lower_environment.firstread.json、outputs/robot_protocol_compatibility.20261027.json。状态对应采集时刻，启动底层后需重新核对。",
                         "入口：.\\run.ps1 robot-dry-run --scene board --text \"按机器人视角把蓝色棋子放到右上角\"。草稿不绑定物理棋子、标定或发送器。",
                         "详见docs/真机接通状态20261027.md及docs/真实协议无动作联调.md。"])
    (OUT / "local_status.md").write_text("\n".join(markdown), encoding="utf-8")
    links = [("交互演示", "http://127.0.0.1:8765/"), ("冻结场景对照报告", "evaluation.frozen_v2.synthetic.html"),
             ("有界剪枝诊断", "evaluation.bounded_diagnostic.synthetic.html"),
             ("内置案例对照报告", "evaluation.v2.synthetic.html"), ("ASR逐条评分JSON", "asr_evaluation.synthetic.json"),
             ("全文说明", "local_status.md"), ("项目使用说明", "../README.md")]
    if public:
        links.insert(1, ("公开真人语音基准", "public_aishell_hotwords235_20261027/report.html"))
    if robot_text:
        links.extend([("真机接通状态", "../docs/真机接通状态20261027.md"),
                      ("真实协议草稿", "robot_dry_run.real_protocol.json"),
                      ("两端编码核验", "robot_protocol_compatibility.20261027.json")])
        if (ROOT / "docs/棋盘物理标定准备.md").exists():
            links.append(("棋盘物理标定准备", "../docs/棋盘物理标定准备.md"))
        if (OUT / "vision_voice_guard.wav.synthetic.20261027.json").exists():
            links.append(("语音与视觉无动作联调", "vision_voice_guard.wav.synthetic.20261027.json"))
        if (ROOT / "robot_snapshots/20261027/upper_camera_frame.firstread/original.png").exists():
            links.append(("真机相机原图", "../robot_snapshots/20261027/upper_camera_frame.firstread/original.png"))
        if (ROOT / "robot_snapshots/20261027/upper_detector_smoke.firstread/detection.json").exists():
            links.append(("当前视觉冒烟结果", "../robot_snapshots/20261027/upper_detector_smoke.firstread/detection.json"))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>本地阶段交付 · 可靠具身语音交互</title><style>
body{{font:16px/1.8 'Microsoft YaHei',sans-serif;color:#183b39;background:#f4f6f3;max-width:1100px;margin:40px auto;padding:0 24px}}h1{{line-height:1.4}}.scope{{border-left:4px solid #bc7c35;padding:16px;background:#fff3df}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}}.stat{{background:white;border:1px solid #d3dfda;border-radius:8px;padding:16px}}.stat b{{display:block;font-size:26px}}small{{color:#546d66}}table{{border-collapse:collapse;background:white;width:100%}}th,td{{padding:12px;border:1px solid #d3dfda;text-align:left}}th{{background:#e6eeea}}a{{color:#155f59}}nav{{display:flex;gap:12px;flex-wrap:wrap}}nav a{{background:white;border:1px solid #c6d7ce;padding:8px 14px;border-radius:7px}}li{{margin:8px 0}}@media(max-width:680px){{.stats{{grid-template-columns:1fr 1fr}}table{{font-size:12px}}td,th{{padding:7px}}}}</style>
<small>UPDATED 2026-10-27 / VERSION 0.2 / LOCAL EVIDENCE</small><h1>可靠具身语音交互：本地阶段已完成什么</h1><p class="scope">{scope}</p>
<nav>{''.join(f'<a href="{url}">{label}</a>' for label,url in links)}</nav>
<div class="stats"><div class="stat"><b>{tests}</b>通过的自动化测试</div><div class="stat"><b>8 条</b>实际解码的合成音频</div><div class="stat"><b>3600 条</b>可复算符号损失标签</div><div class="stat"><b>{len(builtin['episodes'])+len(frozen['episodes'])+2*bounded['matched_pairs']}</b>本版合成符号回放</div></div>
<p>已具备中文离线识别、文字/WAV交互、歧义澄清、符号执行与结果核验。棋盘与分拣用于验证同一套任务表示和决策流程；最终目标是面向具身任务的可靠语音交互。</p>
<h2>结果包含失败，才有下一步研究依据</h2><p>{factual}</p><p>下面使用44个冻结场景，每个重复10次，预算为案例声明的6秒问答时间。各项是工程对照，未作为论文完整复现。</p>
<table><tr><th>工程对照</th><th>可执行任务</th><th>成功</th><th>错误执行</th><th>未执行</th></tr>{''.join(cells)}</table>
<p>潜在收益测试 MAE {gain['held_out']['mean_absolute_error']:.4f}；ASR字符错误 {edits}/{reference}，CER {cer:.2%}。位置词仍有错误，详细失败保存在逐条JSON与说明文档中。没有把合成结果当作真人性能。</p>
<h2>追加诊断：保持全扫描决策的有界剪枝</h2><p>{bounded['matched_pairs']}对诊断轨迹的决策与最终状态全部一致。6秒实际通道积分从{bounded6['full_actual_channel_integrations']}降为{bounded6['bounded_actual_channel_integrations']}，但新增{bounded6['bounded_perfect_channel_integrations']}次完美通道界计算，总积分{bounded6['bounded_total_risk_integrations']}，未证明整体加速。这是在看过失败后复用原场景的诊断回归；有限模型等价不代表物理安全或论文优势。</p>
<h2>本地已备好，等待真实证据</h2><ul><li>16条真人录音任务卡、WAV导入、公开识别任务与私有参考标注隔离、CER/关键位置与否定词评分。</li><li>新版潜在收益只使用公开语义特征，同一语义分区的所有问法继续比较回答通道；分布边界回退和实际评估量有审计。</li><li>精确潜在收益的简单对照用于检验学习模块是否必要；仍需实际总时延及同条件真实任务评估。</li><li>KUAVO代码导出工具已就绪。获取机器人上的真实工程后，接动作、相机与完成反馈，再录验收视频。</li></ul>
<p><small>页面不加载远程资源。UI验收含实际Vosk解码的合成WAV；未启动麦克风。完整原始记录与旧版失败均已保留。</small></p></html>"""
    if noise:
        update = "<h2>2026-10-27：录音、语音回答与噪声测试</h2><p>页面已支持点击后录音，生成16kHz WAV；语音指令和澄清回答均先预览、确认再提交。12项录音器测试及fake media浏览器验收通过，未启用真实麦克风。</p><p>32条合成加噪测试CER：" + "；".join(f"{escape(key)} {value['cer']:.2%}" for key,value in noise["conditions"].items()) + "。原始8条TTS及其派生不是独立真人样本。</p><p><a href='noise_benchmark_20261027.synthetic/report.html'>完整噪声报告</a> · <a href='../docs/公开数据集测试计划.md'>公开数据集测试计划</a>。公开真人语料结果在独立基准中记录。</p>"
        html = html.replace("<h2>本地已备好，等待真实证据</h2>", update + "<h2>本地已备好，等待真实证据</h2>")
    if public:
        html = html.replace("<h2>结果包含失败，才有下一步研究依据</h2>", "<h2>公开真人语音基准已完成</h2><p>" + escape(public_text) + "</p><p>全部235条均纳入评分，未提供热词或参考答案；该指标衡量通用语音识别，不是具身任务成功率。</p><h2>结果包含失败，才有下一步研究依据</h2>")
    if robot_text:
        html = html.replace("<div class=\"stats\">", "<h2>真机接入：已站立，棋子抓放待验收</h2><p>" + escape(robot_text) +
                            "</p><p>下一步核对底层启动、相机观测、物料与棋盘标定，并接入独立动作后验证。状态对应只读采集时刻。</p><div class=\"stats\">", 1)
        html = html.replace("KUAVO代码导出工具已就绪。获取机器人上的真实工程后，接动作、相机与完成反馈，再录验收视频。",
                            "KUAVO真实源码已读取，协议草稿及两端编码已核验；物理来源、标定与完成反馈待绑定，再做单次技能验收。")
    (OUT / "local_status.html").write_text(html, encoding="utf-8")
    print(OUT / "local_status.html")


if __name__ == "__main__":
    main()
