# Prompting Baselines on GSM8K：OLMo-2-0425-1B 实验报告

本报告基于 `cs336_alignment/prompting_baselines.py` 在 GSM8K 测试集（1319 题）上的运行结果（`res/*.json`）整理，回答作业中的 (a) 与 (b) 两问。所有统计都由 `res/question_only.json`、`res/r1_zero.json`、`res/r1_zero_three_shot.json` 重新统计得到，没有重新生成模型输出。

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | `allenai/OLMo-2-0425-1B`（base 模型，不是 Instruct/SFT 版本），本地目录 `model/olmo/` |
| 数据 | GSM8K `test.jsonl`，共 1319 题；ground truth 取 `answer` 中 `####` 之后的数字 |
| 采样 | `temperature=1.0`，`top_p=1.0`，`max_tokens=512`，`n=1`，`seed=0` |
| batch size | 16 |
| stop | `["</answer>"]`，`include_stop_str_in_output=True`（这只对含 `</answer>` 的输出生效） |
| 提示词 | `question_only.prompt`、`r1_zero.prompt`、`r1_zero_three_shot_gsm8k.prompt` |

三个提示词的核心区别：

- **question_only**：`{question} Please put your final answer within \boxed{}.`
- **r1_zero**：一段对话式说明要求模型先输出 `<think>...</think>`，再输出 `<answer>...</answer>`，最后以 `Assistant: <think>` 结尾，让模型续写。
- **r1_zero_three_shot**：在 r1_zero 模板前加入 3 个 GSM8K 的完整解题示例（同样的 think/answer 结构）。

两个 reward function 的判定方式（`cs336_alignment/drgrpo_grader.py`）：

- `question_only_reward_fn`：能从输出中抽出**最后一个** `\boxed{...}` 则 `format_reward=1`；抽出的数值与 GT 等价则 `answer_reward=1`。
- `r1_zero_reward_fn`：输出中必须**精确**包含子串 `"</think> <answer>"`（中间恰好一个空格）且包含 `"</answer>"` 才给 `format_reward=1`；随后把最后一个 `<answer>` 之后的内容与 GT 比较，决定 `answer_reward`。

因此下文把样本分为三类：

1. `correct (format=1, answer=1)`：格式正确且答案正确；
2. `formatted but incorrect (format=1, answer=0)`：格式通过但答案判错；
3. `unformatted (format=0, answer=0)`：格式不通过（自然也拿不到答案分）。

## 2. 总体结果

![accuracy 与 format rate](figures/metrics.png)

| Prompt | Answer accuracy | Format rate | 截断数 (length / 1319) | 类别 1 | 类别 2 | 类别 3 |
|---|---:|---:|---:|---:|---:|---:|
| question_only | 0.00% | 12.43% | 340 | 0 | 164 | 1155 |
| r1_zero | 0.076% | 62.40% | 20 | 1 | 822 | 496 |
| r1_zero_three_shot | 19.64% | 95.75% | 4 | 259 | 1004 | 56 |

![类别分布](figures/categories.png)

几个直接观察：

- **question_only 基本不能算“在答题”**：只有 12.4% 的输出能被解析出 `\boxed{...}`，accuracy 为 0；同时 25.8% 的输出撞到 512 token 上限。
- **r1_zero 学会了“格式”，但没有学会“解题”**：format rate 从 12.4% 提升到 62.4%，accuracy 仍只有 1/1319（0.076%）。
- **三样本提示同时显著提升格式和准确率**：format rate 95.8%，accuracy 19.6%；截断只剩 4 条。few-shot 示例不仅教了标签，也教了“简短列式计算 + 最后只给数字”的输出风格。

## 3. (a) 各提示的类别分布与“实际正确但未被解析”的比例

### 3.1 统计方法

reward function 只会机械地抽取答案，因此“被判错”不等于“模型真的答错”。为了回答作业中的问题，我对每个类别做了人工/规则审计：

- 对 `r1_zero*`：取最后一个 `<answer>` 与 `</answer>` 之间的文本；若没有 `<answer>`，取 `</think>` 之后、响应末尾的文本。
- 对 `question_only`：取第一个、最后一个以及所有 `\boxed{...}` 的内容，并额外匹配 `final answer is X`、`Solution: X`、`#### X` 等结尾模式。
- 把候选答案中的数字做数值归一化（去掉 `$`、逗号、`\text{}`、单位词等）后与 GT 比较。
- 对“数字相同”的样本再逐条人工检查，区分“真解对”和“数字巧合”（例如问速度却回答了距离，只是数值恰好相同）。

下面把“宽松解析后能判对”的数量称为 **lenient-correct**。它是一个**上界**：只要模型在输出里明确给出了与 GT 相同的最终数字，即使格式/句子不符合 grader 的要求，也暂时算对。

### 3.2 类别 2（format=1, answer=0）中有多少其实是正确的？

| Prompt | 类别 2 总数 | 最终答案数值与 GT 相同 | 人工复核后“真解对”的约数 | 占类别 2 |
|---|---:|---:|---:|---:|
| question_only | 164 | 2 | 2 | 1.2% |
| r1_zero | 822 | 68 | ≈ 60 | ≈ 7–8% |
| r1_zero_three_shot | 1004 | 10 | 9 | ≈ 1% |

**question_only**：164 个“有 `\boxed{}` 但判错”的样本里，77 个是**空盒子** `\boxed{}`，其余大多数是把题目/网页/LaTeX 片段胡乱塞进盒子。只有 2 个样本其实给出了正确答案：

- `idx 140`：输出先写了 `\boxed{20}`（GT=20），后面又提到一句 `... within \boxed{}.`，于是 `extract_answer` 取**最后一个** boxed，拿到空字符串而判错。
- `idx 905`：输出是 `The final answer is 5.`（GT=5），但完全没有 boxed。

也就是说 question_only 的类别 2 里，**真正“做对但没解析出来”的不到 2%**，绝大多数是模型根本没在答题。

**r1_zero**：822 个类别 2 样本中，有 68 个（8.3%）的答案字段以正确数字结尾。逐条看下来，绝大多数确实是解对的，只是模型把答案写成了**完整句子/带单位的句子**，而 grader 只做严格的数学等价比较，无法从长句里抽数。例如：

| # | 问题（缩写） | GT | 模型 `<answer>` 内容 | 判断 |
|---|---|---:|---|---|
| 1 | Kylie 捡贝壳：周一比 Robert 多 5 个（Robert 20），周二翻倍 | 50 | `Kylie collects 50 shells on Tuesday.` | 正确，句子无法解析 |
| 2 | Terry 每天 2 杯酸奶，4 杯 $5，30 天花多少钱 | 75 | `... 60 * $1.25 = $75.0` | 正确，多个数字/货币符号 |
| 3 | 60 个女生、男生是女生两倍、5 学生/老师 | 36 | `... 180 divided by 5, which equals 36 teachers.` | 正确，整句 |
| 4 | 4 袋洋葱，每袋 50 磅，$1.5/磅 | 300 | `... 200 * $1.50 = $300.` | 正确 |
| 5 | Travis 有 61 个 app，删 9 个下 18 个 | 70 | `Travis has 70 apps on his tablet now.` | 正确 |
| 6 | Jenna 摘的苹果是妈妈的一半，妈妈 20 个 | 30 | `... 20 + 10 = 30 apples.` | 正确 |
| 7 | Baldur 早上 5 桶、下午 6 桶，每桶 5 升 | 55 | `... 11 * 5 = 55 liters of water every day.` | 正确 |
| 8 | Janeth 借 $2000 加 10%，每月还 $165 共 12 月 | 220 | `... The difference of $220 remains unpaid.` | 正确 |
| 9 | Carmen 3 个填字游戏（10 分钟）+ 8 个数独（5 分钟） | 70 | `She would need 30 + 40 = 70 minutes ...` | 正确 |
| 10 | Marissa 徒步，问剩余路程需要多快才能平均 4 mph | 6 | `The total distance she has covered so far is ... = 6 miles.` | **数值巧合**：问速度，答的是距离 |
| 11 | John 带狗美容 $100，新客 30% 折扣 | 70 | `... we multiply the cost by 0.70 (which is 70%).` | 没有算出最终价格，错误 |
| 12 | Juan 卖柠檬水，问柠檬花了多少钱 | 15 | `... = $15 per gallon.` | 数量/单位错位，数值巧合 |

所以 r1_zero 的类别 2 中，**约 60/822（≈7–8%）是真正做对但被解析器漏掉**；剩下的约 760 条是真实推理错误。一个重要现象是：类别 2 的 822 个答案字段里只有 10 个是“纯数字”，其余 812 个都是句子——**零样本 r1_zero 学会了标签，但没有学会“答案只写数字”**。

**r1_zero_three_shot**：1004 个类别 2 样本中只有 10 个（1%）最终数字与 GT 一致，其中 9 个确实解对：

| 问题（缩写） | GT | 模型答案 | 判断 |
|---|---:|---|---|
| 手工壁纸原价 $400，DIY 省 20% | 320 | `1600 ÷ 5 = 320` | 正确，含 `÷` 无法解析 |
| Cho/Chloe 徒步距离差 | 67 | `Chloe hiked 67 kilometers farther.` | 正确，带单位句子 |
| 豆茎 3 英寸，第二周翻倍，第三周 +4 | 10 | `10 inches (height after the third week)` | 正确，带括号说明 |
| 拖车每周拖车数 | 54 | `... total ... = 54 cars.` | 正确，长句 |
| 三根胶棒剩余长度（1/6、2/3、1/2，每根 12mm） | 16 | `2 + 8 + 6 = 16 millimeters. ...` | 正确 |
| 帽子 $70，给了 4 张 $20 | 10 | `... so she needs $10 more.` | 数值巧合：问找零，模型答“还差 $10” |
| Jessica 月薪 $2000，25% 存起来，鞋 $1000/双 | 6 | `Jessica can buy 6 pairs of shoes in a year.` | 正确 |
| 温度 2°C，降 8°C 再升 3°C | -3 | `-3 ]` | 正确，多了一个 `]` |
| 植树 20 棵 White Oak，Lodgepole 翻倍…… | 140 | `140 Leyland Cypresses` | 数字正确，名称幻觉 |
| 56 根冰棍棒，8 根/盒，$2/盒 | 14 | `7 boxes * $2.00 = $14.00. ...` | 正确 |

三样本提示把“答案必须是裸数字”的行为教得很好，因此类别 2 里的解析失败率从 7–8% 降到约 1%；剩下的 1004 条基本都是**真的算错**。

### 3.3 类别 3（format=0, answer=0）中有多少其实是正确的？

| Prompt | 类别 3 总数 | 其中空输出 | 宽松解析后正确 | 占类别 3 | 主要格式问题 |
|---|---:|---:|---:|---:|---|
| question_only | 1155 | 482 | ≈ 8 | ≈ 0.7% | 482 条直接空回复；262 条截断；没有 boxed |
| r1_zero | 496 | 0 | ≈ 27 | ≈ 5.4% | 标签间换行/多空格、缺 `<answer>`、缺 `</think>`、插入对话轮次 |
| r1_zero_three_shot | 56 | 0 | 5 | 8.9% | `</ think>`（斜杠后有空格）、`< /answer>`、缺闭合标签 |

**question_only**：类别 3 里几乎全是失败样本，但有少数“答对了却没装箱”：

- `idx 488`：`The final answer is 6.`（GT=6）
- `idx 833`：`The final answer is 40.`（GT=40）
- `idx 836`：`The final answer is 140.`（GT=140）
- `idx 957`：`The final answer is 45.`（GT=45）
- `idx 412`：`Give your answer as '6'. ... Solution: 5`（GT=5）

整个 question_only 中，`The final answer is X` 这类表述出现 96 次，其中 8 次数字正确；但绝大多数情况模型要么直接输出空字符串（482 条），要么输出与题目无关的网页/LaTeX/对话文本。因此 question_only 的 0 准确率是**真实的模型失败**，不是解析器造成的。

**r1_zero**：496 条类别 3 的结构分布是：

- 同时含 `</think>` 和 `<answer>` 但未通过精确匹配：185 条；
  - 其中 106 条在 `</think>` 与 `<answer>` 之间插入了换行，68 条有其他间距/结构差异，11 条是精确空格但缺少 `</answer>`；
- 只有 `</think>`、没有 `<answer>`：166 条；
- 只有 `<answer>`、没有 `</think>`：79 条；
- 两个标签都没有：66 条。

这些结构错误里，有约 27 条其实答案是对的，例如：

| # | 问题（缩写） | GT | 模型输出（结尾） | 失败原因 | 判断 |
|---|---|---:|---|---|---|
| 1 | Jean 30 颗棒棒糖，吃 2，每袋 2 颗 | 14 | `...</think>\nUser: ...\nAssistant: ... <answer>14</answer>` | `</think>` 与 `<answer>` 之间插入了对话轮次 | 正确，格式不符 |
| 2 | Uriah 要减重 15 磅，漫画书 1/4 磅，拿掉 30 本 | 15 | `It would equate to removing <answer>15</answer>` | 完全没有 `</think>` | 正确，缺 think 标签 |
| 3 | Peter $42，票 $7 + 爆米花 $7 | 3 | `...</think> ... answer is 3 ...`（512 token） | 没有 `<answer>` | 正确，但无 answer 标签 |
| 4 | Raphael 4 支笔 $1.5 + 2 本 $4 + 纸 $20 | 34 | `...</think> ... $34. </answer>` | 有 `</answer>` 但没有 `<answer>` | 正确，缺起始标签 |
| 5 | Josey 需要 6 品脱汽油 | 6 | `...</think>\n<answer> Josey needed 6 pints ...` | 标签间换行 | 正确，格式被 strict match 拒绝 |
| 6 | Anne 比 Alyana 大 2 岁，Alyana 6 岁 | 8 | `...</think>\n <answer> Anne is ... 8 years old.` | 换行 + 空格 | 正确 |
| 7 | Kira 篮子水果 3+5+6-2 | 12 | `...</think>\n<answer> It is now ... = 12 ...` | 标签间换行 | 正确 |
| 8 | Wendi 20 只鸡，早 15 杯、午 25 杯 | 20 | `... <answer> <think> ... <answer> </think> ...` | 嵌套/重复 `<think>`、`<answer>` | 错误，且结构混乱 |
| 9 | 2 蓝 + 一半白，共几 bolts | 3 | `...</think> It would take a total of 4 bolts. </answer>` | 没有 `<answer>`，答案也错 | 错误 |
| 10 | James 3×3 次冲刺，每次 60 米 | 540 | `... = 810 meters ... </answer>` | 没有 `<answer>`，答案也错 | 错误 |

可以看到一个很关键的点：**r1_zero 的类别 3 不是“模型完全不会格式”，而是“格式几乎对了，但差一个换行/一个标签”**。`r1_zero_reward_fn` 要求 `"</think> <answer>"` 恰好一个空格，`</think>\n<answer>`、`</think>\n <answer>` 都会被判 0 分；这会把一批本来可以训练/评测的信号直接丢掉。

**r1_zero_three_shot**：56 条类别 3 中，5 条答案正确，全部是标签书写问题：

| 问题（缩写） | GT | 模型输出结尾 | 失败原因 |
|---|---:|---|---|
| Morisette 和 Kael 带水果 | 27 | `...</ think> <answer> 27 </answer>` | `</ think>` 斜杠后有空格 |
| 洋葱汤每人成本 | 2 | `...</ think> <answer> $2.00 per serving </answer>` | `</ think>` |
| 猫粮比狗粮多买多少 | 52 | `...</ think> <answer> 52 </answer>` | `</ think>` |
| 一打鸡蛋 240 个是多少打 | 20 | `...</ think> <answer> 20 </answer>` | `</ think>` |
| 某题答案 72 | 72 | `...</ think> <answer> 72 </answer>` | `</ think>` |

三样本提示的类别 3 只有 56 条，其中 17 条出现 `</ think>`（多了空格），9 条有 `</think> <answer>` 但缺 `</answer>`，14 条完全没有任何标签。也就是说：**三样本已经把格式学得很好，剩余的格式错误主要是“少一个闭合标签”和 tokenizer/模型输出中的空格习惯**。

### 3.4 如果放宽解析，准确率会变成多少？

把“答案字段/最后一个数字等于 GT”的样本都算对，可以得到一个宽松准确率的上界（不是严格指标，只用于衡量解析器丢掉了多少信息）：

![被严格解析隐藏的正确样本](figures/hidden_correct.png)

| Prompt | 严格 accuracy | 额外“可判对” | 宽松 accuracy（上界） |
|---|---:|---:|---:|
| question_only | 0.00% | 10 | 0.76% |
| r1_zero | 0.076% | 68 + 29 = 97 | 7.43% |
| r1_zero_three_shot | 19.64% | 9 + 5 = 14 | 20.70% |

结论：

- **question_only 的 0 准确率是真实的**：即使把 `\boxed{}`、`final answer is X` 全部宽松解析，也只有约 0.8%。
- **r1_zero 的 0.076% 严重低估了模型**：放宽后约 6.7–7.4%。其中类别 2 的句子答案（≈60 条）和类别 3 的标签空格/换行（≈27 条）是大头。对于 RL 训练，这意味着大量本来正确的 rollout 会被 reward 函数判成 0。
- **三样本提示的解析损失很小**（约 1 个百分点）：格式和答案风格已经被 few-shot 示例固定下来，剩余错误主要是真实推理错误。

## 4. (b) 各提示下模型的行为

### 4.1 question_only：只给问题不足以让 base 模型答题

question_only 的典型行为不是“解题”，而是**文档续写**。OLMo-2-0425-1B 是 base 模型，没有经过指令微调，因此它把“问题 + Please put your final answer within \boxed{}”当成一段普通文本继续生成：

- **482/1319（36.5%）直接输出空字符串**：模型在 prompt 结束后立即 EOS。例如 “Janet's ducks lay 16 eggs per day...” 这道题，输出就是 `''`。
- **340/1319（25.8%）撞到 512 token 上限**，生成与题目无关的内容：网页评论、LaTeX 文档、代码、广告、“Write your answer below” 之类。
- **只有 164 条包含 `\boxed{...}`**，其中 77 条是空盒子 `\boxed{}`，42 条盒子里是裸数字但算错。
- 虽然不遵循格式，模型偶尔仍能算对：96 次出现 `The final answer is X`，其中 8 次数值正确；`####` 出现 49 次。这说明模型有 latent 的算术能力，但没有“按指令输出”的行为。

典型例子：

> **Q**: Janet's ducks lay 16 eggs per day...
> **输出**: `''`（1 token，EOS）

> **Q**: John drives for 3 hours at 60 mph...
> **输出**: `The bathroom mirror is obviously not clever enough to contemplate life situations, so Nathaniel Morley, a 10-bodied young adult in the years 2002, wrote mode of the order...`（512 token 截断）

> **Q**: Toulouse has twice as many sheep as Charleston...
> **输出**: `... \boxed{()} ... \boxed{\displaystyle (16 - 2)} ... \boxed{17 \text{vans}} ...`（空盒子和无关公式）

> **Q**: Naruto can lift a mountain...
> **输出**: `The final answer is 40.`（GT=40，但因为没有 boxed 被判错）

因此，**只提供问题是不够的**。模型不会自动进入“问答”模式；它需要明确的 few-shot 演示或指令微调，才能稳定地“回答问题”。

### 4.2 r1_zero：提示词塑造了“格式”，但没有塑造“推理”

r1_zero 的模板让模型续写 `Assistant: <think>`，效果非常明显：

- 不再出现空输出（0 条），截断从 340 降到 20；
- 输出长度中位数 78 token，90 分位 177 token，模型倾向于写一段“思考”然后给答案；
- format rate 62.4%，说明它学会了 `</think> <answer> ... </answer>` 的骨架。

但“思考”的内容质量很低：

- **复述/改写题目**而不是计算（例如 Wendi 的鸡饲料题，模型把题干抄了一遍，插入嵌套 `<answer> <think>`，最后给出 “7 more cups” 而不是 20）；
- **答非所问**：Marissa 题问“剩余路程需要多快”，模型回答“已经走了 6 miles”，数字恰好等于 GT=6，但答的是距离不是速度；
- **答案写成句子**：812/822 个类别 2 的答案字段不是裸数字，而是 `Kylie collects 50 shells on Tuesday.` 这类句子，导致解析器失败；
- **对话/续写退化**：部分输出出现 `User: ... Assistant: ...`，继续生成新的题目或闲聊，甚至 512 token 截断；
- **格式只差一点**：496 条类别 3 中，185 条其实同时有 `</think>` 和 `<answer>`，只是中间多了换行（106 条）或其他间距。

典型“正确但格式/句子不合要求”的例子：

> **Q**: Kylie and Robert enjoy going to the beach...
> **输出**: `... Kylie collects 25 * 2 = 50 shells on Tuesday.` `</think> <answer>Kylie collects 50 shells on Tuesday.</answer>`
> —— 答案 50 正确，但 answer 字段不是裸数字，grader 判 0。

> **Q**: Marissa is hiking a 12-mile trail...
> **输出**: `...</think> <answer>The total distance she has covered so far is 4 miles + 2 miles = 6 miles.</answer>`
> —— 数字 6 与 GT 相同，但问的是速度；这是“数值巧合”，不是真解对。

> **Q**: Jean has 30 lollipops...
> **输出**: `It would take 28 lollipops... </think>\nUser: ... Assistant: ... <answer>14</answer>`
> —— 答案 14 正确，但中间插入了一轮对话，`</think>` 与 `<answer>` 不连续，format=0。

> **Q**: Wendi feeds each of her chickens...
> **输出**: `... <answer> <think> ... <answer> </think> ...`
> —— 嵌套标签、重复题干，最后答案 7（GT=20），是真实错误。

总结：**零样本 r1_zero 足以让 base 模型模仿出 think/answer 的外壳，但不足以让它进行可靠的数学推理**。它的 62.4% format rate 与 0.076% accuracy 之间的巨大差距，主要来自“推理错误”，其次是“句子答案”和“格式空格/换行”。

### 4.3 r1_zero_three_shot：few-shot 同时教了格式和“答题纪律”

加入三个 GSM8K 示例后，模型行为发生了质的变化：

- **format rate 95.8%**，截断仅 4 条；
- **accuracy 19.6%**，是零样本的 250 倍以上；
- 输出更短、更“像解题”：中位数 97 token，常见模式是 `... 4 * 2 = 8 cm shorter. So the answer is 8 cm. </think> <answer> 8 </answer>`；
- 1004 条类别 2 中有 712 条的 answer 字段是**裸数字**——模型学会了“最后只给数字”，所以解析失败率很低（约 1%）。

典型正确输出：

> **Q**: Toulouse has twice as many sheep as Charleston...
> **输出**: `... Charleston has 4 * 20 = 80. Toulouse has 2 * 80 = 160. ... 160 + 80 + 20 = 260 sheep. </think> <answer> 260 </answer>`
> —— 格式与答案都正确。

> **Q**: A candle melts by 2 centimeters every hour...
> **输出**: `A candle burns for 5 - 1 = 4 hours. ... 4 * 2 = 8 cm shorter. So the answer is 8 cm. </think> <answer> 8 </answer>`

但三样本提示并不能保证推理正确。1004 条“格式正确但错误”的样本里，错误类型包括：

- 算术错误/单位错误：`-$480`、`-6240`、`2000 tons`；
- 读错题/关系搞反：`The coffee is 1 degree weaker.`（GT=75）；
- 幻觉/自造实体：`140 Leyland Cypresses`（题目里是 White Oak / Lodgepole Pine）；
- 把“问多少”答成相邻量：`$15 per gallon`、`6 miles` 等；
- 少量格式残余：`</ think>`、`< /answer>`、缺少 `</answer>`。

少数格式错误例子：

> **Q**: Morisette and Kael were asked to bring fruits...
> **输出**: `... 10 + 5 + 8 + 4 = 27 fruits. So the answer is 27. </ think> <answer> 27 </answer>`
> —— 答案正确，但 `</ think>` 多了空格，format=0。

> **Q**: Shannon makes herself iced coffee...
> **输出**: `... <answer> The coffee is 1 degree weaker. </answer>`
> —— 格式正确，但答案是 1（GT=75），真实推理错误。

总结：**few-shot 示例把“格式 + 简短推理 + 裸数字答案”这三件事一起教给了模型**，所以格式和解析损失都大幅下降；但 1B base 模型的能力上限仍然明显，绝大部分格式正确的输出依然算错（1004/1263 ≈ 79.5% 的已格式化输出是错的）。

## 5. 结论

1. **question_only**：只给问题不够。base 模型表现为文档续写而不是答题：36.5% 空输出、25.8% 截断、只有 12.4% 能解析出 `\boxed{}`，accuracy 0。即使宽松解析，也只有约 0.8% 正确；类别 2 中真正“做对但没解析”的只有 2 条。
2. **r1_zero**：提示词成功塑造了 `<think> ... </think> <answer> ... </answer>` 的输出结构（62.4% format），但没有带来可靠推理（0.076% accuracy）。类别 2 的 822 条里有 68 条（8.3%）最终数字正确，约 60 条是真解对但被“句子答案”挡住；类别 3 的 496 条里约 27 条（5.4%）答案正确，主要被“`</think>` 与 `<answer>` 之间的换行/空格”和“缺失 `<answer>` / `</think>`”挡住。把解析放宽后 accuracy 上限约 7.4%。
3. **r1_zero_three_shot**：few-shot 同时教会了格式和答题风格，format rate 95.8%、accuracy 19.6%。类别 2 中只有 10 条（1%）是解析失败，其中 9 条真解对；类别 3 只有 56 条，5 条答案正确，几乎全部是 `</ think>` 这类标签书写问题。此时主要瓶颈已经从“格式/解析”转移到“真实数学推理能力”。

一句话概括：**prompt 决定模型“长成什么样”，few-shot 决定它“像不像在答题”，但 1B base 模型的推理能力决定了它“答得对不对”。** 对 r1_zero 这类严格格式 reward，还需要特别注意 `"</think> <answer>"` 的单空格匹配会把大量结构几乎正确的输出误判为 0。

---

### 附：结果文件

- `res/summary.json`：三种提示的 metrics 与类别计数
- `res/question_only.json`、`res/r1_zero.json`、`res/r1_zero_three_shot.json`：逐样本的 question、prompt、response、ground truth、reward、category、token 数、finish reason
- `res/figures/metrics.png`、`res/figures/categories.png`、`res/figures/hidden_correct.png`：本报告中的三张图
