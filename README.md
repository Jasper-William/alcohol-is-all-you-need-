<div align="center">

# 🍺 Alcohol Is All You Need

## 大喝理论

**让你的大脑从焦虑中通过酒精得到充分的休息**

*The Distiller Architecture for Human Anxiety Translation
Under a Defective Short-Horizon Objective*

Josiah C. Calloway, yara_yu & Jiachen Jiang

Calloway Institute for Artificial Intelligence and Human Studies, Shanghai

[![Paper](https://img.shields.io/badge/paper-IEEE%20format-blue)](paper/Alcohol_Is_All_You_Need_IEEE.pdf)
[![Word](https://img.shields.io/badge/Word-editable-2b579a)](paper/Alcohol_Is_All_You_Need_IEEE.docx)
[![Data](https://img.shields.io/badge/data-100%25%20synthetic-green)](data/)
[![Reproducible](https://img.shields.io/badge/reproducible-seed%2020261222-orange)](code/analysis.py)
[![Peer reviewed](https://img.shields.io/badge/peer%20reviewed-absolutely%20not-red)](#-先说清楚)

**[📄 读论文](paper/Alcohol_Is_All_You_Need_IEEE.pdf) · [📝 Word 版](paper/Alcohol_Is_All_You_Need_IEEE.docx) · [📊 全部图表](figures/) · [💻 复现代码](code/analysis.py)**

</div>

---

> 2017 年，我们教会了机器如何集中注意力。
> 2026 年，我们开始研究：人类如何停止集中注意力。

Transformer 用 Attention 把 Query 和 Key 匹配起来。
**Distiller（蒸馏器）** 用 Alcohol 把 Questions 和 Knowledge 匹配起来，
然后把 Vulnerability 缩放掉——输出一句 socially acceptable 的：

> **"I'm fine."**

本仓库是一篇完整的讽刺论文：IEEE 双栏排版、14 页、11 张图、10 张表、
26 篇参考文献，以及一整套认真到离谱的计量经济学——只为证明一件
周五晚上人人都懂、周一早上人人后悔的事。

![Distiller 架构](figures/fig1_distiller.png)

*图：Distiller 架构。注意那条红色旁路——客观问题绕过酒精模块，
直达次晨。评估指标只看周五晚上的投诉量，所以它永远看不见这条线。
这，就是全文。*

## 🎯 一句话结论

> **酒精不解决焦虑，它只是把焦虑的账单推迟到明早，并加收利息。**
> 真正有效的，是把焦虑的来源一个个关掉：经理、房租、AI 新闻。
> 全部关掉之后，酒精模块自动下线——因为没什么需要屏蔽了。

## 📈 核心发现（模拟数据，认真估计）

我们生成了 **2,400 名模拟打工人 × 12 周 = 28,800 个 worker-weeks**，
然后用正经的计量工具对他们进行了无情的审问：

| 问题 | 答案 | 解读 |
|---|---|---|
| 周五晚上，α↑ 焦虑↓？ | **−14.69 分** | 屏蔽有效，今晚先睡个好觉（并没有） |
| 客观问题变少了吗？ | **+1.25**（真实效应 = 0） | 房租没少，经理还在，纯属选择偏差 |
| 次晨焦虑呢？ | **+8.83 分** | 账单到付，含睡眠利息 |
| 功能状态呢？ | **−8.51 分** | 大脑重启失败 |
| 说 "I'm fine" 的几率 | **OR = 8.53** | 解码器训练得很好 |
| 临时性无所谓（indifference） | **OR = 10.97** | "Whatever." |
| 焦虑念头侵入次数 | **IRR = 1.414** | 手机没震，你也觉得它震了 |
| 周一崩溃风险 | **OR = 1.67** | 离散时间风险模型实锤 |

![视野反转](figures/fig5_horizon.png)

*图：视野反转。阴影区是常规评估窗口——在窗口内，Distiller 大获全胜；
窗口一关，它输得明明白白。结构性干预（绿线）在任何窗口都赢。*

## 🧪 消融实验：谁才是真正的解药？

同一批模拟打工人，九种平行宇宙，公共随机数配对比较：

| 平行宇宙 | 周五晚焦虑 | 次晨焦虑 | 评价 |
|---|---:|---:|---|
| Distiller (Base) | 43.8 | 53.3 | 今晚快乐，明早还债 |
| Distiller (Big) | 50.3 | 60.8 | 更大的危机 + 同样的屏蔽 = 更惨 |
| w/o Alcohol | 48.3 | 51.2 | 晚上难受一点，早上好受一点 |
| w/o Manager | 36.7 | 45.1 | 关掉经理，立竿见影 |
| w/o Rent pressure | 38.3 | 47.0 | 房东是稳定的损失函数 |
| w/o AI News | 41.5 | 50.8 | 不看新闻，岁月静好 |
| + Paid Leave | 41.8 | 51.0 | 带薪休假，好东西 |
| + Financial Security | 34.6 | 42.9 | 钱能解决大部分焦虑，实锤 |
| **+ All Structural** | **22.6** | **24.5** | **α 自动归零，酒精模块失业** |

![消融实验](figures/fig9_ablation.png)

## 🧠 架构速览

- **Q = Questions**（存在性问题矩阵："我还有价值吗？"）
- **K = Knowledge**（现实知识："房租周一到期。"）
- **V = Vulnerability**（脆弱性，被 $(1-\alpha)$ 缩放）
- **八个焦虑头**：职业 / 财务 / AI 替代 / 关系 / 社会比较 /
  存在主义危机 / 衰老 / **周一**
- **位置编码**：7 天工作周期 × 30 天房租周期叠加，
  周日晚上是全周最低谷，模型不需要学习这一点，
  日历和租约会替它记住
- **优化器 ADAM** = *Adaptive Denial of Adult Misery*
  （成人苦难自适应否认）
- **训练语料**：WMT 2026 — *Workplace Misery Translation*
  （"我们在优化团队结构" → "有人要被裁了"）

## 🔬 模型全家桶

别被标题骗了，统计部分是认真的：

- OLS + 工人聚类稳健标准误、堆叠视野交互模型、工人固定效应
- 二元 Logistic（"I'm fine" 解码器，AUC 已报告）
- 比例优势有序 Logistic（临时性无所谓，0–4 分）
- Poisson / 负二项 NB2 / 零膨胀 Poisson 计数模型
  （NB2 以 36,352 点 AIC 优势碾压 Poisson——
  焦虑念头是过度离散的，这很合理）
- 离散时间风险模型（周一崩溃，22,817 条 person-period，968 个事件）
- 睡眠中介分析（聚类 bootstrap 置信区间）
- 九组配对反事实消融（公共随机数）
- 人类翻译基准（每方向 3,600 对模拟句对）
- 企业声明句法解析（1,800 条；"everyone" 到底指谁，
  模型准确率只有 17.9%——因为原句也没打算说清）

## 🚀 复现

```bash
python3 code/analysis.py     # 重新生成数据、图表、表格、全部数字
cd paper && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

只需要 NumPy / SciPy / pandas / Matplotlib 和一个带 `IEEEtran.cls`
的 TeX 发行版。种子 `20261222`，跑出来的数字和论文逐字一致——
因为正文里的每个统计量都是从生成宏里插入的，想造假都没机会。

## 📁 仓库结构

```
paper/     论文 PDF、Word 版、LaTeX 源码、生成的表格与数字宏
figures/   11 张图（PDF + PNG）：架构、多头酒精、热力图、消融……
code/      analysis.py（全流程复现）· make_word.py（Word 版生成）
data/      28,800 条模拟面板 + results.json + 各结果 CSV
outline.md 最初的大纲——一切的源头
```

## ⚠️ 先说清楚

这是一篇**讽刺论文**，请勿当真，至少不要当医学建议：

- Calloway Institute 是虚构的，作者的白天工作是帮公司招
  造自动化的人——这是全文最后一层隐藏层，它没有被模拟。
- **全部数据均为合成数据**，由论文附录 A 的数据生成过程产生。
  没有招募真人，没有给任何人倒酒。
- α ∈ [0, 1] 是虚构的"屏蔽系数"，不是乙醇剂量。
- 论文是 **IEEE 格式排版**，不是 IEEE 发表，未经同行评审——
  评审们大概还在周一的会上。
- 引言中的真实统计（Gallup、WHO、WHO/ILO、AI 暴露研究）
  来自所引文献；第六节的每个估计量都是模拟数据上的算术，
  故意如此，这样每个估计量都能对照已知真相检查。

## 📚 引用

如果你想在自己的 PPT 里引用大喝理论，我们深感荣幸：

```bibtex
@misc{calloway2026alcohol,
  title  = {Alcohol Is All You Need: The Distiller Architecture for
            Human Anxiety Translation Under a Defective
            Short-Horizon Objective},
  author = {Calloway, Josiah C. and yara_yu and Jiang, Jiachen},
  year   = {2026},
  note   = {Satirical paper (大喝理论). Synthetic data only;
            not peer reviewed.},
  url    = {https://github.com/Jasper-William/alcohol-is-all-you-need-}
}
```

## 🙏 致谢

感谢雇主们持续提供训练数据，感谢房东们提供稳定的损失函数，
感谢 AI 社区让我们的焦虑保持 state of the art。

*未来工作：与本文不同，未来工作被邀请在周一之前到场。*
