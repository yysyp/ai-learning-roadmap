# 人工智能循序渐进学习计划

## Executive Summary

这份学习计划为有志于系统学习人工智能的学习者设计，按照"地基→主体→专精→实战"的逻辑分为四个阶段，涵盖数学基础、编程技能、机器学习、深度学习、大模型应用等核心内容。以每天 1-2 小时的学习强度计算，从零基础成长为具备独立项目能力的 AI 工程师，完整周期约为 18-24 个月。计划特别整合了国内外顶级免费资源，包括李沐《动手学深度学习》、吴恩达 Coursera 系列、fast.ai、Datawhale 社区等，兼顾中英文学习者需求。

---

## Background

人工智能正在以前所未有的速度重塑各个行业。根据美国劳工统计局数据，AI 相关岗位在 2023-2033 年间预计增长 23%，远超平均水平；2025 年美国 AI 工程师平均年薪已达约 $206,000。但 AI 的学习路径往往令初学者望而生畏——数学、编程、算法、工具、论文，千头万绪，无从下手。

这份学习计划的核心原则是：**循序渐进、重视实践、以项目驱动学习**。每个阶段都有明确的学习目标、可执行的资源清单和具体的实战项目，让你清楚地知道"现在学什么、为什么学、学完能做什么"。

---

## Phase 0: 认知启蒙（1-2 周）

在正式开始系统学习之前，先建立对 AI 领域的全局认知，避免盲目学习。

**目标：** 搞清楚 AI 是什么、有哪些子领域、自己的学习目标在哪里。

**推荐资源：**

- 吴恩达（Andrew Ng）在 Coursera 上的 AI for Everyone（中文字幕可用），约 6 小时，免费旁听，帮助你用非技术语言理解 AI 的全貌。链接：coursera.org/learn/ai-for-everyone
- 3Blue1Brown 的 Neural Networks 可视化系列（YouTube），哪怕现在看不懂原理，也能对神经网络建立直观的感性认识。
- 《人工智能：一种现代方法》前两章（选读），了解 AI 历史与学科边界。

**阶段产出：** 能清晰描述 AI、机器学习、深度学习、大语言模型之间的关系；确定自己的目标方向（偏算法研究？偏工程应用？偏大模型使用？）。

---

## Phase 1: 地基建设——数学与编程（3-5 个月）

这是很多人跳过但最终会后悔跳过的阶段。扎实的数学基础决定了你未来能理解多深、走多远。

### 1.1 数学基础（约 2-3 个月）

**线性代数（最重要，约 4-6 周）**

核心概念包括：向量与矩阵运算、矩阵乘法与转置、行列式与逆矩阵、特征值与特征向量、奇异值分解（SVD）、向量空间与线性变换。这些概念是神经网络前向传播、反向传播、PCA 降维、注意力机制等核心算法的数学语言。

推荐资源：3Blue1Brown 的 Essence of Linear Algebra 系列（YouTube，共 16 集，强烈推荐，可视化极佳）；MIT 18.06 Gilbert Strang 公开课（ocw.mit.edu）；《数学：机器学习》（Mathematics for Machine Learning）电子书，mml-book.github.io，免费开源。

**微积分（约 2-3 周）**

核心概念包括：导数与偏导数、链式法则（反向传播的数学基础）、梯度与方向导数、多元函数优化（梯度下降的理论依据）。

推荐资源：3Blue1Brown 的 Essence of Calculus 系列（YouTube）；Khan Academy 微积分课程（免费，中文界面可切换）。

**概率与统计（约 3-4 周）**

核心概念包括：概率基础与贝叶斯定理、常见概率分布（正态、伯努利、泊松）、期望与方差、最大似然估计、假设检验基础。

推荐资源：StatQuest with Josh Starmer（YouTube，讲解非常清晰直观）；Khan Academy 统计与概率（免费）；《统计学习方法》（李航著，中文，适合进阶）。

**实际建议：** 不需要把每一个数学课程都学得非常深入，AI 学习中需要"够用即可，用到再深挖"。优先把线性代数学扎实，微积分和概率统计大致理解即可开始下一步。

### 1.2 Python 编程基础（约 1-2 个月）

Python 是 AI 领域的第一语言，根据 2025 年的职位调查，71% 的 AI 工程师职位明确要求 Python。

**核心技能：** Python 语法基础（变量、控制流、函数、类）、文件操作与异常处理、NumPy（数组运算，深度学习框架的底层逻辑）、Pandas（数据处理与分析）、Matplotlib/Seaborn（数据可视化）、Jupyter Notebook 使用。

**推荐资源：**

- Python 官方教程 docs.python.org（中文版可用）
- 廖雪峰 Python 教程（liaoxuefeng.com，中文，适合国内学习者）
- freeCodeCamp Python 全套教程（YouTube，免费）
- Kaggle 的 Python、Pandas、Data Visualization 微课（kaggle.com/learn，免费，附带可运行的 Notebook）

**阶段实战项目：**

完成以下小项目来验证学习成果：用 Pandas 分析一份公开数据集（如 Titanic 生存数据），探索数据分布、计算统计指标并绘制图表；用 NumPy 实现一个简单的矩阵乘法和线性回归的最小二乘求解；在 Jupyter Notebook 中完整呈现以上分析，并写出自己的结论。

---

## Phase 2: 主体建设——机器学习核心（4-6 个月）

完成地基建设后，进入 AI 学习的核心阶段。这一阶段包括经典机器学习算法和深度学习基础。

### 2.1 经典机器学习（约 2-3 个月）

**核心算法（按重要性排序）：** 线性回归与逻辑回归（理解损失函数和梯度下降）、决策树与随机森林（理解集成学习思想）、支持向量机（SVM）、K 近邻（KNN）、K-Means 聚类、主成分分析（PCA）降维、模型评估方法（交叉验证、ROC 曲线、Precision/Recall）。

**首选课程：** 吴恩达的 Machine Learning Specialization（Coursera，deeplearning.ai 与 Stanford 联合出品），共 3 门子课程，约 3 个月学完。这是全球最受推荐的入门课程，2022 年全面重写为 Python + scikit-learn 版本，配合课程直接上手实践。免费旁听可获得学习内容，付费可获认证（约 $49/月）。链接：coursera.org/specializations/machine-learning-introduction

**配套工具：** scikit-learn（Python 机器学习库，统一的 fit/predict 接口极其易用）、scikit-learn 官方文档有丰富的教程和示例（sklearn.org）。

**中文资源：** 周志华《机器学习》（"西瓜书"）是国内 ML 领域的经典教材，理论严谨，适合有一定数学基础后精读；配合 Datawhale 开源的《南瓜书》（pumpkinbook.cn）食用，将西瓜书中的数学推导补全，可大幅降低阅读难度。

**实战项目（推荐在 Kaggle 上完成）：**

Titanic 生存预测（Kaggle 最经典的入门竞赛，了解完整的 ML 流程：数据探索→特征工程→建模→评估）；房价预测（Kaggle House Prices，回归问题的经典实践）；手写数字识别（MNIST，用 scikit-learn 的分类器，了解多分类问题）。

### 2.2 深度学习基础（约 2-3 个月）

**核心概念：** 神经网络基础（感知机、激活函数、全连接层）、前向传播与反向传播的数学原理、常见优化器（SGD、Adam、RMSProp）、正则化方法（Dropout、Batch Normalization）、卷积神经网络（CNN）原理与应用、循环神经网络（RNN）与 LSTM。

**首选课程：** 吴恩达的 Deep Learning Specialization（Coursera，deeplearning.ai），共 5 门子课程，是深度学习最系统的入门课程之一。课程内容涵盖神经网络基础、CNN、序列模型、结构化项目等，总时长约 3-4 个月（每周 5-7 小时）。链接：coursera.org/specializations/deep-learning

另一个强力推荐是 fast.ai 的 Practical Deep Learning for Coders（course.fast.ai，完全免费），采用"自顶向下"的教学方法——先让你跑出成果，再解释原理。对于喜欢动手的学习者非常友好。

**框架选择：** 建议从 PyTorch 入门。PyTorch 在学术界和工业界都占主导地位（2025 年职位中 37.7% 要求 PyTorch，高于 TensorFlow 的 32.9%），语法直观，调试便捷，也是大多数最新研究论文的首选框架。PyTorch 官方有极优质的 60 分钟入门教程（pytorch.org/tutorials）。

**中文顶级资源：** 李沐（Mu Li）的《动手学深度学习》（d2l.ai，中英文均有，PyTorch/MXNet 双版本），内容系统且代码可直接运行，配合 B 站视频（搜索"李沐 动手学深度学习"，免费，全程中文讲解），是目前质量最高的中文深度学习课程，强烈推荐。李宏毅（台湾大学）的机器学习课程（YouTube 有中文版，Datawhale 有整理的笔记），幽默风趣，概念解释生动，是很好的辅助资料。

**实战项目：**

图像分类（使用 PyTorch + 预训练的 ResNet 对 CIFAR-10 数据集分类）；情感分析（用简单的 LSTM 对影评进行正负面分类）；在 Kaggle 上参与一个 Getting Started 级别的竞赛，完整走完深度学习项目流程。

---

## Phase 3: 专精方向——选择一个深度学习方向（4-6 个月）

完成前两个阶段后，你应当根据自己的兴趣和职业目标，选择一个方向深入专研。以下是 2025 年最主流的几个方向及对应资源。

### 方向 A：大语言模型与 NLP（推荐指数 ★★★★★）

这是 2023 年以来最热门的方向，也是当前 AI 岗位需求最旺盛的领域（NLP 占 AI 工程师岗位的 19.7%）。

核心学习内容包括：Transformer 架构（Attention Is All You Need 论文精读）、BERT、GPT 系列原理、提示工程（Prompt Engineering）、RAG（检索增强生成，占岗位需求的 13.6%）、模型微调（Fine-tuning，LoRA、QLoRA 等高效方法，占岗位需求的 14.8%）、LLM 应用开发（LangChain、LlamaIndex）。

推荐课程：斯坦福 CS224N（Natural Language Processing with Deep Learning，youtube.com 免费观看）；deeplearning.ai 的 LangChain 系列短课程（learn.deeplearning.ai，多数免费）；HuggingFace 官方课程（huggingface.co/learn，完全免费，涵盖 Transformers、Diffusers、RL 等）。

实战项目：基于 HuggingFace 微调一个文本分类模型；搭建一个 RAG 知识库问答系统；部署一个本地运行的 LLM 并开发简单的聊天应用。

### 方向 B：计算机视觉（推荐指数 ★★★★☆）

计算机视觉是深度学习最早成熟的应用领域，工业落地丰富（自动驾驶、医疗影像、安防等）。

核心学习内容包括：CNN 进阶（ResNet、EfficientNet、ViT）、目标检测（YOLO 系列、Faster R-CNN）、图像分割、生成模型（Stable Diffusion、Diffusion Models 原理）。

推荐课程：斯坦福 CS231n（Convolutional Neural Networks for Visual Recognition，cs231n.stanford.edu）；fast.ai 课程中的视觉部分；HuggingFace Diffusers 教程。

### 方向 C：强化学习（推荐指数 ★★★☆☆，难度较高）

强化学习是 AlphaGo、大模型 RLHF 对齐等突破性成果的核心技术，理论深度大但工程应用相对门槛高。

推荐课程：David Silver 的 RL 课程（UCL，YouTube 可免费观看）；Hugging Face 的 Deep RL Course（免费，huggingface.co/learn/deep-rl-course）；Sutton & Barto《强化学习：导论》（电子书免费，incompleteideas.net）。

### 方向 D：MLOps / AI 工程化（推荐指数 ★★★★☆）

如果目标是进入工业界而非做研究，MLOps 方向的重要性不亚于算法本身（Kubernetes 占岗位需求的 17.6%，Docker 占 15.4%）。

核心学习内容：Docker 与容器化、模型部署（Flask/FastAPI 封装、ONNX 模型格式）、实验追踪（MLflow、Weights & Biases）、云平台部署（AWS SageMaker、Google Cloud AI Platform、Azure ML）、CI/CD for ML。

推荐课程：Made With ML（madewithml.com，免费，MLOps 最好的系统教程）；Full Stack Deep Learning（fullstackdeeplearning.com，免费）。

---

## Phase 4: 持续成长——社区与竞赛（长期）

学习 AI 本质上是一个持续迭代的过程。进入第四阶段，重点从"学知识"转向"做贡献、建社区、打竞赛、追前沿"。

**参与社区：**

国内最值得加入的 AI 学习社区是 Datawhale（datawhale.cn），提供免费课程、打卡活动、组队学习，是学生群体中最活跃的 AI 开源学习组织。知乎的"机器学习"、"深度学习"话题下有大量优质问答和学习总结。机器之心（jiqizhixin.com）和量子位（qbitai.com）是国内最好的 AI 行业资讯媒体，跟踪前沿动态必读。

**参加竞赛：**

Kaggle（kaggle.com）是全球最大的 ML 竞赛平台，有丰富的公开数据集、免费 GPU（Notebook 环境）和从入门到专家的系列竞赛。即使不获奖，参与竞赛、阅读顶部团队分享的方案（Solution），是提升实战能力最快的方式之一。天池（阿里云 AI 竞赛平台）是国内对应的竞赛平台，更多中文支持。

**追踪前沿：**

顶级会议论文：NeurIPS、ICML、ICLR、CVPR、ACL 是 AI 各子领域的顶级会议，论文均可在 arxiv.org 免费获取。Papers With Code（paperswithcode.com）汇集了附有开源代码的 AI 论文，是了解"最新 SOTA"的最佳入口。两周发一次的 Arxiv Sanity（arxiv-sanity-lite.com）帮助你按兴趣筛选值得读的论文。

**建设个人作品集：**

整理好 GitHub 主页，展示你在各阶段完成的项目，包括数据集处理、模型训练代码和结果分析。参与 HuggingFace Hub，上传微调后的模型或数据集，积累社区声誉。在知乎或个人博客记录学习笔记和项目心得，既巩固知识，也建立个人品牌。

---

## Learning Schedule: 每周学习时间规划参考

以下是每天约 1.5 小时、每周 7-10 小时的学习节奏建议：

在 Phase 1（地基阶段），建议周一至周三学习数学（每天 1.5 小时），周四至周五学习 Python（每天 1.5 小时），周末完成一个小的编程练习。在 Phase 2（核心阶段），建议工作日跟课（每天 1 节课视频 + 对应作业），周末做实战项目（2-4 小时）。在 Phase 3（专精阶段），建议工作日阅读论文/文档（每天 1 小时），周末做专项项目（4-6 小时），每月参与一次 Kaggle 竞赛或社区活动。

---

## Key Resources Summary

以下是按类别整理的核心资源清单：

**数学基础**：3Blue1Brown 线性代数与微积分系列（youtube.com/@3blue1brown）；StatQuest with Josh Starmer（youtube.com/@statquest）；Mathematics for Machine Learning 免费电子书（mml-book.github.io）；Khan Academy 数学课程（khanacademy.org，中文界面可用）。

**编程基础**：廖雪峰 Python 教程（liaoxuefeng.com）；Kaggle Learn Python & Pandas 微课（kaggle.com/learn）；NumPy 官方教程（numpy.org/learn）。

**机器学习**：吴恩达 Machine Learning Specialization（coursera.org）；周志华《机器学习》西瓜书 + Datawhale 南瓜书（pumpkinbook.cn）；scikit-learn 官方文档与教程（scikit-learn.org）。

**深度学习**：吴恩达 Deep Learning Specialization（coursera.org）；李沐《动手学深度学习》（d2l.ai + B 站视频）；fast.ai Practical Deep Learning for Coders（course.fast.ai，免费）；李宏毅机器学习课程（Datawhale 整理笔记，github.com/datawhalechina/leedl-tutorial）；PyTorch 官方教程（pytorch.org/tutorials）。

**大模型/NLP**：斯坦福 CS224N（youtube）；HuggingFace 完整课程（huggingface.co/learn）；DeepLearning.AI LangChain 系列（learn.deeplearning.ai）。

**社区与竞赛**：Datawhale 学习社区（datawhale.cn）；Kaggle（kaggle.com）；机器之心（jiqizhixin.com）；量子位（qbitai.com）；Papers With Code（paperswithcode.com）。

---

## Analysis: 学习路径选择建议

学习路径因目标不同而有所差异，可参考以下分类：

如果目标是**AI 应用开发工程师**（最多人的目标），建议完整走完 Phase 0-2，然后在 Phase 3 选择大模型/NLP 方向，重点学习 HuggingFace 生态、RAG、Agent 开发和 LangChain，同时掌握 Docker 和基础云部署，完成 2-3 个有完整工程实现的项目。

如果目标是**算法研究员/科学家**，建议在 Phase 2 之后深入学习数学（凸优化、信息论），精读论文，参与 Kaggle 高阶竞赛，并尝试复现或改进已发表的工作，注重理论创新能力。

如果目标是**AI 产品经理/应用者**（非工程背景），可以在 Phase 0 后直接跳到 Phase 3，重点学习 Prompt Engineering、AI 工具使用、工作流搭建（Coze、n8n）等，不必深入学习数学和编程细节。

---

## Conclusion

人工智能的学习不存在捷径，但存在**正确的路径**。这份学习计划的核心逻辑是：先把数学和编程的地基打牢，再系统学习机器学习和深度学习的主体框架，然后根据自己的目标深入一个专精方向，最后通过社区、竞赛和项目持续成长。

需要特别强调的是：**学 AI 最忌讳的是只看视频不动手**。每一个阶段都应当配合可运行的代码和实际项目。哪怕是一个简单的情感分析模型，从数据处理到模型训练到结果分析走一遍完整流程，所获得的理解远超反复观看课程视频。

以每天 1.5 小时的学习投入，Phase 1 约需 3-5 个月，Phase 2 约需 4-6 个月，Phase 3 约需 4-6 个月，加上 Phase 0 的 1-2 周，完整周期约为 13-19 个月。这是一段需要持续投入的旅程，但每完成一个阶段，你都会明显感受到自己的成长。

根据 2025 年的职位数据，33% 的 AI 工程师岗位不明确要求经验年限，更看重技能证明与项目作品集。这意味着只要你能展示出扎实的项目经验，即使没有名校学历或多年工作经历，依然有很强的竞争力。

---

## Limitations

本计划中的时间估算基于"每天 1-1.5 小时"的学习强度，有编程基础的学习者可大幅缩短 Phase 1 的时间，数学基础较弱的学习者则需在 Phase 1 多花时间，请根据自身情况灵活调整节奏。此外，AI 领域发展极为迅速，本计划中的工具和框架推荐以 2025-2026 年的主流为准，建议定期参考 Roadmap.sh（roadmap.sh/ai-data-scientist）和 Papers With Code 等平台获取最新信息。

---

## References

1. [Coursera AI Learning Roadmap: From Beginner to Expert (2026)](https://www.coursera.org/resources/ai-learning-roadmap)
2. [DeepLearning.AI Machine Learning Specialization](https://learn.deeplearning.ai/specializations/machine-learning/information)
3. [fast.ai - Practical Deep Learning for Coders](https://www.fast.ai/)
4. [李沐《动手学深度学习》d2l.ai](https://d2l.ai/)
5. [HuggingFace Learn - NLP, Diffusion, RL Courses](https://huggingface.co/learn)
6. [Mathematics for Machine Learning (Free Book)](https://mml-book.github.io/)
7. [Datawhale AI 开源学习社区](https://datawhale.cn/)
8. [365 Data Science - AI Engineer Job Outlook 2025](https://365datascience.com/career-advice/career-guides/ai-engineer-job-outlook-2025/)
9. [Kaggle Learn - Free Micro-Courses](https://www.kaggle.com/learn)
10. [GitHub - Mathematics for ML Resources](https://github.com/dair-ai/Mathematics-for-ML)
11. [Papers With Code - State of the Art ML](https://paperswithcode.com/)
12. [Datawhale 完备 AI 学习路线](https://zhuanlan.zhihu.com/p/64052743)
13. [斯坦福 CS224N - Natural Language Processing with DL](https://web.stanford.edu/class/cs224n/)
14. [Made With ML - MLOps Course (Free)](https://madewithml.com/)
15. [李宏毅机器学习 Datawhale 笔记](https://github.com/datawhalechina/leedl-tutorial)
