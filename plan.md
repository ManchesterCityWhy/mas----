# 最优税收设计作业执行计划

## 0. 选题

我选择的组队课题是：**最优税收设计**。

本计划根据 `组队课题.pdf` 中的通用提交要求、评分说明，以及第 15-19 页 TaxAI 课题内容制定。目标不是只跑通一个 baseline，而是完成一份可复现、有创新、有经济学解释、报告和 demo 都完整的研究型作业。

## 1. PDF 中明确的通用提交要求

最终提交内容需要压缩打包，压缩包命名为：`学号+姓名`。

截止时间：

- 本学期要毕业的同学：6 月 19 日 18:00。
- 本学期不毕业的同学：7 月 1 日 18:00。

需要提交三类内容：

1. **研究性报告 PDF**
   - 中英文均可。
   - 页数无强制要求，但建议不少于 3 页。
   - 内容包括但不限于：研究方案、训练过程与参数、核心代码、实验结果分析、有趣现象和启发、必要配图、参考文献引用。
   - LaTeX 版采用 ICML 2022 模板。
   - Word 版无固定模板，但总体要求双栏、单倍行距；英文 Times New Roman，中文宋体；总标题三号，章节标题四号，正文五号。

2. **完整代码和模型**
   - 代码需要完整、可复现。
   - 需要解释代码思路。
   - 训练好的策略网络模型文件需要一并提交。

3. **demo 展示**
   - 需要完整录屏。
   - 展示如何启动算法、如何加载/运行模型、最终结果和关键图表。

评分说明：

- 实验报告占 60%。
- 代码和 demo 展示占 40%。
- 实验结果接近或超过给定基线、实验完整进行并合理分析、代码完整提交、过程符合学术诚信标准，可以获得大量基础分。
- 鼓励学术训练和创新探索，不只看模型绝对性能。

## 2. TaxAI 课题的明确要求

课题名称：**最优税收设计**。

课题目标：

- 求解一个具有大量家户和政府的经济体的均衡状态。
- 寻找最优税制。

资料来源：

- GitHub: `https://github.com/jidiai/TaxAI`
- ArXiv: `https://arxiv.org/abs/2309.16307`
- MARL/HARL 参考: `https://github.com/PKU-MARL/HARL`

家户智能体：

- 观测空间：低维表示，包括个人财富水平、收入水平，以及经济体平均资本、平均收入、平均劳动时间。
- 动作空间：消费量、工作时长。
- 奖励函数：CRRA 消费正效用 + Frisch/Fisch 劳动负效用。

政府智能体：

- 观测空间：低维表示，包括经济体平均资本、平均收入、平均劳动时间等公共信息，不包括家户私有信息。
- 动作空间：税率。
- 奖励函数：可选择多项混合，包括福利、平等、效率、产出。

综合目标：

- 同时求解家户和政府的最优策略。
- 家户和政府是异构智能体。
- 家户之间是同构智能体。

算法设计要求，21 分：

- 可以直接使用原代码库提供的 MAPPO、MADDPG 等算法进行实验。
- 也可以使用 HARL，将 TaxAI 环境部署到 HARL 并训练、评估。
- 也可以使用其他 MARL codebase 或自行编写训练评估框架。

提出创新要求，14 分：

- 可改进 TaxAI 环境机制，例如引入更丰富的冲击类型，加入财政、货币等经济部门，或增加政府观测维度。
- 可设计新算法，重点处理两个问题：
  - 大规模 household 问题。
  - 政府和家户形成的异构智能体 / Stackelberg 博弈问题。
- 需要分析改进原因或设计方案，分析范围不限于理论、网络结构、实现技巧。
- 需要对比训练曲线。
- 需要保存不同算法的模型，并测试比较最终策略效果。
- 结果图包括但不限于学习曲线、最终策略的行为比较。

## 3. 满分导向的研究问题

报告主线：

**在一个异质性家户经济体中，政府如何在信息受限条件下选择税制，使社会福利、平等、效率和产出之间达到可解释的最优权衡？**

需要回答的问题：

1. 最优税率和税制形状是什么？
2. 税收如何影响 GDP、社会福利、财富 Gini、收入 Gini？
3. 公平和效率之间是否存在可观测 trade-off？
4. 家户的劳动、消费、储蓄行为是否会随税制变化而分层？
5. 政府只观察宏观均值是否足够？加入分布统计量是否能改善政策？
6. MARL 策略是否优于固定税率、随机税率或 rule-based baseline？
7. 政府-家户 Stackelberg 结构在训练方法中如何体现？

## 4. 实验设计

### 4.1 Baseline

最终执行范围如下。PPO/BMFAC 保留为候选扩展，但本次最终报告只纳入已实际训练、已评估并保存模型的策略，避免把未完成长训写成实验结论。

1. **Free market / rule-based policy**
   - 使用 TaxAI 官方 `rule_based`。
   - 作为最基础对照组。

2. **MADDPG**
   - 使用 TaxAI 官方 MADDPG 代码。
   - 作为主要 MARL 学习基线，并保存策略网络模型。

3. **固定税制与动态响应税制**
   - 使用 low-tax growth、balanced tax、redistributive tax、Gini responsive tax 作为税制机制对照。
   - 用于解释公平、效率、福利和稳定性之间的权衡。

4. **未纳入最终结论的候选算法**
   - PPO/IPPO 与 BMFAC 是后续算力允许时的扩展方向。
   - 当前报告明确说明未把 PPO/BMFAC 作为最终结果表结论。

### 4.2 创新方案 A：政府观测增强

动机：

- PDF 明确提示：理论上政府需要观测完整分布才能知道最优税率。
- 原环境只给政府低维公共统计量，可能无法充分响应贫富差距。

实现：

- 在政府观测中增加分布统计特征：
  - 财富 Gini。
  - 收入 Gini。
  - Top 10% 财富份额。
  - Bottom 50% 财富份额。
  - Top 10% 收入均值。
  - Bottom 50% 收入均值。
- 保持家户私有信息不直接暴露，只提供聚合分布统计，符合政府现实可观测信息。

预期分析：

- 观测增强后，政府税率应更能响应不平等变化。
- 如果 GDP 有下降但 welfare/Gini 改善，需要用公平-效率权衡解释。

### 4.3 创新方案 B：政策偏好对照

动机：

- 政府奖励可混合福利、平等、效率、产出。
- 单一 reward 不能说明最优税收设计中的政策偏好差异。

实现：

政府目标写成：

```text
R_g = alpha * Welfare - beta * Inequality + gamma * GDP_growth + delta * Revenue_or_Stability
```

最终不声称完成端到端 reward weight scan 训练，而是用同一评估口径比较三类政策偏好：

1. GDP 优先。
2. 平等优先。
3. 福利和平等平衡。

结果图：

- 权重组合对 GDP、Gini、welfare 的影响。
- 公平-效率散点图或 Pareto frontier。

### 4.4 可选创新方案 C：冲击鲁棒性

如果时间允许，加入简单生产率冲击或收入冲击：

- 正常阶段训练。
- 测试阶段注入冲击。
- 比较不同政策在冲击后的 GDP、welfare、Gini 恢复路径。

此项作为加分项，不应影响 baseline 和核心创新 A/B 的完成。

## 5. 评价指标

宏观指标：

- Average social welfare。
- Per capita GDP。
- GDP growth rate。
- Wealth Gini。
- Income Gini。
- Mean tax per household。
- Mean post-tax income。
- Mean wealth。
- Episode years / survival length。

微观行为指标：

- 按财富分位数统计消费。
- 按财富分位数统计劳动供给。
- 按财富分位数统计储蓄比例。
- 按财富分位数统计总税负。

可复现指标：

- 随机种子。
- 家户数量。
- 训练 epoch。
- 每个 epoch 的环境步数。
- 学习率、batch size、hidden size、gamma、tau。
- 硬件和 Python 环境。

## 6. 必备图表

报告至少包含以下图表：

1. TaxAI 环境结构图：政府、家户、企业/技术、金融中介之间的信息流、税收流、劳动/消费/储蓄决策流。
2. 训练曲线：baseline 与改进方法的 government reward / social welfare。
3. 最终指标对比表：Years、Social Welfare、Per Capita GDP、Wealth Gini、Income Gini。
4. 税率轨迹：收入税、财富税、公共支出比例随时间变化。
5. 公平-效率图：GDP 或 welfare 对比 Gini。
6. 家户分组行为图：富裕组、中产组、低财富组的消费、劳动、储蓄、税负。
7. 消融实验图：原始政府观测 vs 观测增强。
8. Demo 截图或流程图：启动训练、加载模型、生成图表的关键步骤。

## 7. 报告结构

建议标题：

**基于多智能体强化学习的最优税收设计：TaxAI 环境下的公平-效率权衡研究**

建议章节：

1. Introduction
   - 最优税收设计问题。
   - TaxAI 和 MARL 的适配性。
   - 本文贡献：复现 baseline、提出政府观测增强/政策偏好对照、解释公平-效率权衡。

2. Environment and Economic Model
   - 家户、政府、观测、动作、奖励。
   - CRRA 效用和劳动负效用。
   - 政府目标：福利、平等、效率、产出。

3. Method
   - Rule-based / MADDPG baseline。
   - 政府观测增强。
   - 政策偏好对照。
   - Stackelberg 训练视角。

4. Experimental Setup
   - 代码来源与改动。
   - 依赖环境。
   - 家户数量、训练轮数、随机种子、超参数。
   - 评价指标。

5. Results
   - 学习曲线。
   - 最终指标表。
   - 税率轨迹。
   - 公平-效率图。
   - 家户分组行为。

6. Economic Analysis
   - 税率与劳动/消费/储蓄之间的机制。
   - 高税和低税的 trade-off。
   - 政府观测增强为什么改善或未改善表现。

7. Ablation and Robustness
   - 原始观测 vs 增强观测。
   - 不同 reward 权重。
   - 可选：冲击鲁棒性。

8. Conclusion
   - 最优税制发现。
   - MARL 方法的优势和局限。
   - 未来方向。

9. Appendix / Reproducibility
   - 运行命令。
   - 代码结构。
   - 模型文件路径。
   - 超参数表。
   - 参考文献。

## 8. 最终提交目录

```text
学号+姓名/
  report/
    taxai_optimal_tax_report.pdf
    figures/
    icml2022.sty
  README.md
  requirements-repro.txt
  scripts/
    run_fast_baselines.sh
    run_enhanced_maddpg.sh
    evaluate_all.sh
    make_figures.sh
    build_report.sh
    create_demo_video.sh
    build_submission_package.sh
  taxai_ext/
    env_extensions.py
    policies.py
    evaluation.py
    evaluate_maddpg_model.py
    plotting.py
    train_enhanced_maddpg.py
  external/TaxAI/
  models/
    rule_based/
    original_maddpg/
    enhanced_maddpg/
  demo/
    demo_recording_script.md
    demo_recording.mp4
  reproducibility/
    environment.txt
    commands.txt
    taxai_version.txt
```

## 9. Demo 录屏脚本

录屏必须展示：

1. 打开 README，说明任务目标和代码结构。
2. 激活 Python 环境。
3. 运行最小 demo：`python run_a_game.py` 或等价评估脚本。
4. 启动一次 baseline 训练或加载已训练模型。
5. 运行 `evaluate_all.sh`，生成最终指标表。
6. 运行 `make_figures.sh`，生成学习曲线、税率轨迹、公平-效率图。
7. 打开报告中的关键图表，解释：
   - 哪个方法最好。
   - 为什么改进方法有效。
   - 公平和效率如何权衡。
8. 展示模型文件和结果文件确实存在。

## 10. 三轮独立检查标准

### 第一轮：要求一致性检查

检查者角色：作业要求审查 agent。

检查内容：

- 是否覆盖 PDF 的三类提交物。
- 报告格式是否满足要求。
- 是否写明训练过程、参数、核心代码、实验结果分析、有趣现象、参考文献。
- 是否保存完整代码和模型。
- Demo 是否能展示启动算法和最终结果。
- 是否明确覆盖 TaxAI 课题的算法设计 21 分和创新 14 分。

### 第二轮：技术可复现性检查

检查者角色：代码和实验审查 agent。

检查内容：

- 从空环境按 README 能否安装依赖。
- 所有脚本能否运行。
- 随机种子、家户数量、训练 epoch、超参数是否固定。
- 结果文件、模型文件、图表是否由脚本生成。
- 代码是否说明来自 TaxAI/HARL 的部分和本作业改动部分。
- 是否避免绝对路径、临时路径、手动操作依赖。

### 第三轮：报告与满分质量检查

检查者角色：学术质量审查 agent。

检查内容：

- 经济学问题是否清晰。
- 实验设计是否能支撑结论。
- 图表是否可读、标注完整、单位清楚。
- 是否包含 baseline 对比、消融实验和最终策略行为比较。
- 是否解释大规模 household、异构智能体、Stackelberg 博弈。
- 是否有参考文献并符合学术诚信。
- 是否存在未解释的异常结果或夸大结论。

## 11. 当前执行状态

- 已完成：PDF 要求提取。
- 已完成：确认选题为最优税收设计。
- 已完成：拉取 TaxAI 官方仓库到 `external/TaxAI`。
- 已完成：安装隔离 Python 环境并验证 TaxAI 可运行。
- 已完成：构建增强观测、固定/动态税制、评估、绘图和 demo 脚本。
- 已完成：运行 rule-based、MADDPG、增强 MADDPG 与固定/动态税制评估。
- 已完成：生成结果 CSV、报告图表、ICML 2022 样式报告 PDF、demo 脚本/视频和提交包草稿。
- 已完成：进行多轮本地检查和独立 agent 检查，并修复模板、图表、报告措辞和打包风险。
- 已完成：新增 `scripts/finalize_submission.sh`，用于写入真实姓名/学号、重建报告和生成真实命名的提交包。
- 已完成：新增 `scripts/verify_submission.sh`，用于最终提交前自动检查 PDF、zip、demo、模型、结果、复现文件和身份信息。
- 已完成：新增 `scripts/make_submission_manifest.sh`，用于生成关键文件哈希、报告/demo 元数据和模型清单。
- 已完成：真实姓名和学号已写入报告；最终压缩包命名为 `2400013183+陈誉健.zip`。
