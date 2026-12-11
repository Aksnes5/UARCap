# 代表性真实案例（8 个）

> 说明：本文件中的英文检索字幕、重排序分数、检索相似度、最终生成字幕和 CIDEr 分数**全部来自真实数据原文**，未做改写或编造。中文部分是对英文内容的解释与**假设性分析**，不是人工认证标签。  
> 评分口径：`test2690`，官方 pycocoevalcap per-sample CIDEr（×1）。`Δ = VideoUFO − MSR-VTT`。`RR` = 原论文细粒度 ROUGE 重排序分数；`SIM` = 检索相似度原始值（MSR-VTT 约为 ×100 余弦尺度，VideoUFO 为 0–1 余弦，**不可跨库直接比较绝对值**）。  
> 关键帧：`keyframes/<video_id>_f*.jpg`（按视频时长 10%/35%/60%/85% 顺序解码抽取）。

---

## 案例 1：video9141 —— VideoUFO 明显更差（Δ k5 = −3.2275）

**视频内容与官方字幕**：视频中一名男子在介绍/展示一个能爬墙的机器人（keyframe 显示机械装置与 History 频道台标）。官方字幕节选：
- "a clip showing a robot that is able to climb trees"
- "a man describing what a robot can do such as climbing up a pole"
- "a man is talking about a robot"
- "a mechanical robot that is climbing up a vertical surface"
- "a robot gecko is climbing a wall"

**MSR-VTT 检索文字（Top-5，k=5 实际送入模型的证据）**
1. `a singer cries on the voice`（RR 0.330472, SIM 21.203211）
2. `a scene from the tv show the voice`（RR 0.303485, SIM 22.448498）
3. `a clip from the tv show the voice`（RR 0.303485, SIM 20.958117）
4. `a clip from the televison show the voice`（RR 0.293583, SIM 20.393108）
5. `the robot playing musing`（RR 0.259850, SIM 20.090618）

中文解释：MSR-VTT 的前四条证据其实都来自选秀节目《The Voice》的误检索，只有第 5 条出现了 "robot" 一词。也就是说，**MSR-VTT 的证据大部分是噪声，但包含了一个关键的 "robot" 词**。

**VideoUFO 检索文字（Top-5）**
1. `A person is working on a computer and using a music production software.`（RR 0.297090, SIM 0.155762）
2. `A person is working on a computer with multiple monitors displaying medical images.`（RR 0.251181, SIM 0.154907）
3. `A robotic arm is being controlled by a computer in a laboratory.`（RR 0.245466, SIM 0.158203）
4. `A computer screen with a picture of a dolphin and two guns.`（RR 0.228030, SIM 0.162476）
5. `A series of screens showing different types of data.`（RR 0.226269, SIM 0.165161）

中文解释：VideoUFO 的证据围绕"电脑、机械臂、实验室、屏幕"展开，其中 "robotic arm" 把语义从"会爬墙的机器人"带向了"实验室机械臂"。

**两者最终生成字幕**
- MSR-VTT：`a man is talking about a robot`
- VideoUFO：`a robotic arm is being controlled by a computer in a laboratory`

**实际评分**
- k=5：MSR-VTT CIDEr = **3.2275**；VideoUFO = **0.000003**；Δ = **−3.2275**
- k=7：同样的最终字幕与分数（Δ = −3.2275）
- 补充 k=7 证据：MSR-VTT 第 6/7 条为 `this is a clip from the tv show the voice`、`a robot is dismissed by a human`；VideoUFO 第 6/7 条为 `A picture of a tv screen with different types of headphones on it.`、`The user is working on a computer screen with a music production software, ...`。

**可能原因（假设）**：MSR-VTT 的噪声证据中仍保留了 "robot" 这个与官方字幕高度一致的关键词，模型最终选择了官方风格的短句；VideoUFO 的证据更"具体"（robotic arm、laboratory），但这些具体化与视频真实内容不符，模型忠实吸收了错误的具体化，导致与官方参考几乎零重合。这是一个**"错误但语义相似/更具体的证据"干扰生成**的典型例子。

---

## 案例 2：video9422 —— VideoUFO 明显更差（Δ k5 = −1.9716）

**视频内容与官方字幕**：视频为 Barack Obama 在讲台前发表演讲（keyframe 显示 Obama 与 C-SPAN 直播画面）。官方字幕节选：
- "barack obama gives a speech"
- "president obama is speaking at a podium"
- "obama gives a speech about change to a crowd"
- "president obama addresses the nation"

**MSR-VTT 检索文字（Top-5）**
1. `president obama gives a speech`（RR 0.543294, SIM 24.510715）
2. `president obama is talking on dias`（RR 0.461439, SIM 24.827803）
3. `president obama is talking about some issues`（RR 0.458763, SIM 24.442877）
4. `president obama is talking about the iran deal`（RR 0.434878, SIM 26.032051）
5. `a newscaster is talking about obama`（RR 0.432167, SIM 24.361076）

中文解释：五条证据全部围绕 Obama 演讲，主体和动作都与官方字幕一致。

**VideoUFO 检索文字（Top-5）**
1. `The speaker is giving a speech at a graduation ceremony.`（RR 0.331657, SIM 0.224243）
2. `A picture of president barack obama giving a speech.`（RR 0.327538, SIM 0.223999）
3. `A computer screen showing a thank you page.`（RR 0.283503, SIM 0.229980）
4. `The president of russia, vladimir putin, is giving a speech at a conference.`（RR 0.269538, SIM 0.224121）
5. `Mark zuckerberg, the founder of facebook, is giving a speech at an event.`（RR 0.258521, SIM 0.229004）

中文解释：只有第 2 条明确是 Obama；其余是"某人演讲"的场景描述，甚至混入 Putin、Zuckerberg。主体被泛化/替换。

**两者最终生成字幕**
- MSR-VTT：`president obama is giving a speech`
- VideoUFO：`the president of the united states is giving a speech`

**实际评分**
- k=5：MSR-VTT = **2.6331**；VideoUFO = **0.6615**；Δ = **−1.9716**
- k=7：Δ = −1.9716
- 补充 k=7 证据：VideoUFO 第 6/7 条为 `The prime minister of israel, benjamin netanyahu, is giving a speech at an event.`、`The speaker is giving a speech at a graduation ceremony and the audience is applauding.`

**可能原因（假设）**：VideoUFO 证据把"Obama 演讲"泛化成"各种人在各种场合演讲"，模型最终输出了正确的泛化描述（总统演讲），但丢掉了官方参考中反复出现的 "obama" 一词，n-gram/CIDEr 重合显著下降。这不是"事实错误"，而是**主体具体性丢失 + 证据风格泛化**造成的评分损失。

---

## 案例 3：video7711 —— VideoUFO 明显更差（Δ k5 = −1.9030）

**视频内容与官方字幕**：视频为室内排球比赛（keyframe 显示奥运五环背景、双方球员）。官方字幕节选：
- "a group of people play volleyball"
- "people are playing volleyball"
- "two teams are playing volleyball"
- "players play volleyball for the olympics"

**MSR-VTT 检索文字（Top-5）**
1. `a woman plays volleyball`（RR 0.452431, SIM 32.758018）
2. `a player is playing volleyball`（RR 0.423836, SIM 33.367153）
3. `people playing volleyball`（RR 0.415555, SIM 31.660679）
4. `women play volleyball`（RR 0.405710, SIM 33.101227）
5. `women are playing volleyball`（RR 0.388836, SIM 32.040215）

中文解释：证据全是"人打排球"的简短主动句，与官方字幕风格高度一致。

**VideoUFO 检索文字（Top-5）**
1. `A television screen showing a volleyball game.`（RR 0.512457, SIM 0.323975）
2. `A tv screen showing a volleyball game on a court.`（RR 0.424396, SIM 0.322266）
3. `A video of a volleyball game on a tv screen.`（RR 0.408852, SIM 0.330811）
4. `A picture of a volleyball game with the words sports power subscribe.`（RR 0.360368, SIM 0.323975）
5. `An advertisement for a volleyball game between thailand and korea.`（RR 0.359717, SIM 0.324219）

中文解释：VideoUFO 检索到的是"电视屏幕/图片/广告里的排球比赛"，而不是"人在打排球"。主体从"球员"变成了"屏幕/图片"。

**两者最终生成字幕**
- MSR-VTT：`people are playing volleyball`
- VideoUFO：`a volleyball game is being played`

**实际评分**
- k=5：MSR-VTT = **3.0763**；VideoUFO = **1.1733**；Δ = **−1.9030**
- k=7：Δ = −1.9030
- 补充 k=7 证据：VideoUFO 第 6/7 条为更长的 `A volleyball game is being played on a court with two teams competing against each other.` 及其改写。

**可能原因（假设）**：VideoUFO 证据语法上仍然"相关"（volleyball game），但把主动的"人打球"改写成了被动的"比赛被进行/电视上播放"。模型输出也随之变成被动、泛化的句子，与官方主动句式的词面重合下降。这是**字幕风格/描述视角差异**导致评分下降的典型例子。

---

## 案例 4：video7361 —— VideoUFO 明显更好（Δ k5 = +1.8894）

**视频内容与官方字幕**：视频中一名红发女子在户外与骆驼互动、抚摸并亲吻骆驼（keyframe 确认）。官方字幕节选：
- "a camel caretaker is showing her camel to the camera"
- "a female petting a camel"
- "a woman is petting a camel"
- "a woman with red hair is kissing a camel"

**MSR-VTT 检索文字（Top-5）**
1. `a kangaroo is playing with humans`（RR 0.287764, SIM 24.920645）
2. `a women is scratching the animal`（RR 0.264212, SIM 24.291119）
3. `a video of an animals with unusual animal companions`（RR 0.236552, SIM 25.420437）
4. `a little girl with blonde hair petting a llama`（RR 0.217968, SIM 25.832380）
5. `people are at a petting zoo and are petting llamas`（RR 0.203150, SIM 24.485580）

中文解释：MSR-VTT 把骆驼误认成袋鼠、羊驼，证据里一次都没有出现 "camel"。

**VideoUFO 检索文字（Top-5）**
1. `A camel on a green background.`（RR 0.404179, SIM 0.271973）
2. `A woman in a blue shirt petting a camel.`（RR 0.377217, SIM 0.282715）
3. `A cartoon camel on a green background.`（RR 0.365843, SIM 0.275879）
4. `A screen shot of a camel on a blue background.`（RR 0.356435, SIM 0.278564）
5. `A picture of a camel with a caption on it.`（RR 0.351585, SIM 0.284912）

中文解释：VideoUFO 证据虽然夹杂"绿色背景/卡通/截图"等噪声，但每条都出现了关键词 "camel"，第 2 条还给出了 "woman ... petting a camel"。

**两者最终生成字幕**
- MSR-VTT：`a woman is petting a llama`
- VideoUFO：`a woman is petting a camel`

**实际评分**
- k=5：MSR-VTT = **0.3840**；VideoUFO = **2.2734**；Δ = **+1.8894**
- k=7：VideoUFO 仍为 2.2734，MSR-VTT 升至 2.1393，Δ 收窄到 +0.1341
- 补充 k=7 证据：MSR-VTT 第 6/7 条为 `a few strange animal relationships are shown in the video`、`the desert animal is a miniature of the camel very cute`（第 7 条才出现 camel）；VideoUFO 第 6/7 条仍为骆驼图片描述。

**可能原因（假设）**：这是 VideoUFO 的**正例**：它补上了 MSR-VTT 缺失的关键主体词 "camel"。即使证据风格是图片描述，模型仍抓取到了正确主体，最终字幕与官方高度一致。k=7 时 MSR-VTT 也补到了 camel，差距消失——说明**关键词是否进入 Top-k 比证据整体风格更关键**。

---

## 案例 5：video7846 —— VideoUFO 明显更好（Δ k5 = +1.9076）

**视频内容与官方字幕**：视频为一名男子在测力装置前快速出拳击打沙袋（keyframe 显示 "Punch time = 0.12 sec." 字样）。官方字幕节选：
- "a boxer punches a bag"
- "a man is punching a punching bag"
- "man punches a training bag in slow motion while being timed"
- "professional fighters punching a punching bag and timing the impact"

**MSR-VTT 检索文字（Top-5）**
1. `a man is punching`（RR 0.354651, SIM 25.144140）
2. `a man punching a robot`（RR 0.294162, SIM 25.639994）
3. `a man punches another man`（RR 0.282142, SIM 24.397718）
4. `a person is boxing another`（RR 0.281731, SIM 24.121243）
5. `a man punches a dummy`（RR 0.278680, SIM 23.573219）

中文解释：MSR-VTT 证据抓住了"出拳"，但宾语错成 robot / another man / dummy，没有 "punching bag"。

**VideoUFO 检索文字（Top-5）**
1. `A human heart with a blue background.`（RR 0.339556, SIM 0.252686）
2. `A person is punching the air with a fist.`（RR 0.253020, SIM 0.253174）
3. `A tv advertisement for a blood pressure monitor.`（RR 0.250844, SIM 0.250488）
4. `An advertisement for the iphone 12 pro max in vietnamese.`（RR 0.232534, SIM 0.252197）
5. `An advertisement for the huawei p30 pro with four thumbs up.`（RR 0.229230, SIM 0.257080）

中文解释：VideoUFO 的 Top-5 **大多是与视频无关的广告/图片**，只有第 2 条提到 "punching the air with a fist"。从检索文字看，这组证据比 MSR-VTT 更差。

**两者最终生成字幕**
- MSR-VTT：`a man is punching another man in a boxing ring`
- VideoUFO：`a man is punching a punching bag`

**实际评分**
- k=5：MSR-VTT = **0.7900**；VideoUFO = **2.6976**；Δ = **+1.9076**
- k=7：Δ = **+2.6103**（VideoUFO 仍为 2.6976，MSR-VTT 降到 0.0873）
- 补充 k=7 证据：VideoUFO 第 6/7 条为 `A web page with the words watch from chrome developers.`、`A picture of a boxing glove with money in it.`；MSR-VTT 第 6/7 条为 `a person is punching people`、`a man is punching another man in the face`。

**可能原因（假设）**：这是一个**不能用"检索文字更好"解释的正例**。VideoUFO 的检索文字明显更差，但最终字幕却准确命中了 "punching bag"。最合理的解释是：最终字幕主要由模型自身的视频表征 + 解码先验决定，检索证据只是弱条件；MSR-VTT 的 "another man / robot" 证据反而把模型引向了错误的宾语。**这提醒我们：检索文字的自动词面指标与最终 CIDEr 之间不是简单单调关系。**

---

## 案例 6：video9145 —— VideoUFO 明显更好（Δ k5 = +2.6637）

**视频内容与官方字幕**：视频中一名男子用纸折出一把"纸剑"（keyframe 显示双手折纸）。官方字幕节选：
- "a man is demonstrating how to make a sword out of paper"
- "a man is making a paper sword"
- "a person folds a piece of paper into a sword"
- "someone is showing off how to make a paper sword"

**MSR-VTT 检索文字（Top-5）**
1. `a person folds paper together`（RR 0.562962, SIM 32.534363）
2. `a person folds a plane paper`（RR 0.506725, SIM 31.907223）
3. `a person folds a piece of paper`（RR 0.480544, SIM 32.230511）
4. `a person folds paper into an airplane`（RR 0.466126, SIM 32.103271）
5. `somebody folds a piece of paper`（RR 0.465499, SIM 31.270002）

中文解释：MSR-VTT 证据只到"折纸"，具体物体偏向"纸飞机"。

**VideoUFO 检索文字（Top-5）**
1. `A person making a flower out of paper.`（RR 0.410774, SIM 0.312012）
2. `A person is making a flower out of paper.`（RR 0.378882, SIM 0.317871）
3. `A person is folding a piece of paper into a flower shape.`（RR 0.330370, SIM 0.323242）
4. `A person making a flower out of a piece of paper.`（RR 0.327957, SIM 0.318359）
5. `A person is making origami flowers on a piece of paper.`（RR 0.327957, SIM 0.312256）

中文解释：VideoUFO 证据也把具体物体猜成"纸花"，但都包含 "paper" 和"制作/折叠"的动作。

**两者最终生成字幕**
- MSR-VTT：`a person is folding paper`
- VideoUFO：`a man is showing how to make a paper sword`

**实际评分**
- k=5：MSR-VTT = **0.6352**；VideoUFO = **3.2989**；Δ = **+2.6637**
- k=7：Δ = **+2.5525**
- 补充 k=7 证据：两个库的第 6/7 条仍然是"折纸花/折纸形状"的描述，没有出现 sword。

**可能原因（假设）**：两个库的检索证据都**没有**出现 "sword"，但 VideoUFO 的 "paper + making/folding" 更接近"制作纸制品"的动作框架，模型结合视频视觉信息补全出了 "paper sword"；MSR-VTT 的 "paper airplane" 语境则把模型锚定在"折纸"本身。这是**部分词语相关 + 模型视觉补全**的正例，也说明检索证据的作用可能是"提供动作/材料框架"而非直接给出答案。

---

## 案例 7：video7011 —— 两者接近（Δ k5 = 0.0000）

**视频内容与官方字幕**：彩色动画，粉色颜料桶角色在教颜色（keyframe 显示 "PINK" 与卡通颜料桶）。官方字幕节选：
- "a commercial for paint"
- "a purple paint can is moving around"
- "paint buckets teach children the colors"
- "different animated paint buckets dance while their shades are shown"

**MSR-VTT 检索文字（Top-5）**
1. `a purple cartoon character is speaking`（RR 0.341812, SIM 19.172791）
2. `a purple cartoon is talking`（RR 0.341506, SIM 19.259741）
3. `a strange and colorful cartoon`（RR 0.301003, SIM 19.849449）
4. `a purple paint can walking around`（RR 0.262617, SIM 20.204849）
5. `purple paint can holds a purple umbrella`（RR 0.235790, SIM 19.086020）

**VideoUFO 检索文字（Top-5）**
1. `A cartoon character in a yellow and blue outfit.`（RR 0.392483, SIM 0.210693）
2. `A person pouring a drink into a blue bucket.`（RR 0.325873, SIM 0.219604）
3. `A person wearing yellow gloves holding a blue bucket.`（RR 0.317593, SIM 0.208130）
4. `A cartoon character standing in front of a large yellow and blue robot.`（RR 0.313097, SIM 0.204346）
5. `A person is painting a yellow bucket with a paintbrush.`（RR 0.295719, SIM 0.206299）

**两者最终生成字幕**
- MSR-VTT：`an advertisement for a can of paint`
- VideoUFO：`an advertisement for a can of paint`

**实际评分**
- k=5：两者均为 **0.6251**；Δ = **0.0000**（最终字幕逐字相同）
- k=7：MSR-VTT = 0.7065；VideoUFO = 0.0902；Δ = **−0.6164**
- 补充 k=7 证据：VideoUFO 第 6/7 条为 `A cartoon character with purple glasses and a bottle of alcohol.`、`A person in purple gloves holding a paint brush.`；MSR-VTT 第 6/7 条为 `in a cartoon television show a purple character is speaking`、`a brown horse is playing with a pink bucket`。

**可能原因（假设）**：k=5 时两个库的证据差异很大（MSR-VTT 紫色卡通/颜料桶 vs VideoUFO 黄色/蓝色桶），但模型都收敛到同一句"颜料广告"，说明证据在此样本中不是决定因素。k=7 时 VideoUFO 的额外证据（紫色眼镜、酒瓶）引入了错误细节，最终字幕变成 "an advertisement for the word purple"，与官方"paint"主题偏离，Δ 转为负值。

---

## 案例 8：video7012 —— 两者接近（Δ k5 = 0.0000）

**视频内容与官方字幕**：一名戴眼镜、穿棕色西装的男子坐在办公室里对着镜头谈论心理健康/心理障碍（keyframe 确认）。官方字幕节选：
- "a man seated in a chair discusses mental health disorders"
- "a man sitting in black chair discusses mental health and psychology"
- "a man in a brown blazer discussing mental health"
- "a man with a blue shirt and glasses is talking"

**MSR-VTT 检索文字（Top-5）**
1. `clips from a talk show`（RR 0.286427, SIM 26.654926）
2. `people speak on a talk show`（RR 0.286261, SIM 26.244905）
3. `a tv show review and explanation`（RR 0.282061, SIM 26.029160）
4. `spanish hosts talk on show`（RR 0.211406, SIM 26.277416）
5. `previews for upcoming television shows on a website`（RR 0.196593, SIM 26.480478）

**VideoUFO 检索文字（Top-5）**
1. `A green background with a red arrow pointing to youtube.`（RR 0.329112, SIM 0.274658）
2. `A podcast with a blue background and a speech bubble.`（RR 0.308341, SIM 0.280273）
3. `A black screen with a red heart on it.`（RR 0.294419, SIM 0.277588）
4. `A green background with a thank you for watching sign.`（RR 0.294258, SIM 0.277588）
5. `A red background with the words token economics course info.`（RR 0.291712, SIM 0.273193）

中文解释：两个库都没有检索到"心理健康/心理学"（MSR-VTT 的 GT 词召回为 0，VideoUFO 仅 0.029），证据分别是"脱口秀"和"YouTube/播客封面"。

**两者最终生成字幕**
- MSR-VTT：`a man is talking about psychology`
- VideoUFO：`a man is talking about psychology`

**实际评分**
- k=5：两者均为 **0.0818**；Δ = **0.0000**
- k=7：Δ = 0.0000
- 补充 k=7 证据：VideoUFO 第 6/7 条为 `A sign that says thanks for watching on a red background.`、`A flyer for the theatrical academy podcast.`；MSR-VTT 第 6/7 条为 `a voice over describes the qualities of an owl`、`a young adult is interviewed`。

**可能原因（假设）**：检索证据在两个库中都没有覆盖"心理健康"这一核心主题，最终字幕主要来自模型对视频（人物坐着讲话、办公室场景）的视觉理解与"心理学"先验。两个库的输出完全相同，说明**当检索证据与视频主题都较弱时，数据库差异不会改变结果**。

---

## 汇总表（8 个代表案例）

| 视频 | 组别 | CIDEr k5 (MSR-VTT) | CIDEr k5 (VideoUFO) | Δ k5 | Δ k7 | 最终字幕是否相同 |
|---|---|---:|---:|---:|---:|---|
| video9141 | 明显更差 | 3.2275 | 0.000003 | −3.2275 | −3.2275 | 否 |
| video9422 | 明显更差 | 2.6331 | 0.6615 | −1.9716 | −1.9716 | 否 |
| video7711 | 明显更差 | 3.0763 | 1.1733 | −1.9030 | −1.9030 | 否 |
| video7361 | 明显更好 | 0.3840 | 2.2734 | +1.8894 | +0.1341 | 否 |
| video7846 | 明显更好 | 0.7900 | 2.6976 | +1.9076 | +2.6103 | 否 |
| video9145 | 明显更好 | 0.6352 | 3.2989 | +2.6637 | +2.5525 | 否 |
| video7011 | 接近 | 0.6251 | 0.6251 | 0.0000 | −0.6164 | 是（k5） |
| video7012 | 接近 | 0.0818 | 0.0818 | 0.0000 | 0.0000 | 是 |

> 再次强调：这 8 个案例是按 ΔCIDEr 的极端/接近 0 值确定性抽取的，**不能**用它们的比例代表全测试集。总体统计见 `TEACHER_REPORT_ZH.md` 第 2 节与 `RETRIEVAL_DISTRIBUTION_STATS.json`。
