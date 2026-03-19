项目简介
本项目专为地质勘探场景设计，旨在解决国产卫星（高分/资源系列）原始数据格式异构、预处理人工干预多、数据质量参差不齐的问题。通过构建一个基于 感知-决策-行动 (Perception-Decision-Action) 架构的 AI Agent，实现从原始 XML/TIF 数据到高价值特征张量的自动化转化。

核心功能
-多模态语义感知：利用配置驱动的标签映射，自动对齐不同卫星型号的异构 XML 元数据。
-自主准入控制：智能识别云量等环境参数，自动拦截不合格数据，节省计算资源。
-大数据量处理优化：采用 Numpy Memory-mapping (mmap) 技术，支持 GB 级大型张量的平稳读取。
-自动化 QA 闭环：内置 2% 线性拉伸算法与分布统计模块，产出符合 AI 训练标准的标准化报告。

RS_Agent_Project/
├── data/                # 原始输入数据 (XML/NPY)
├── output/              # Agent 产出的质检报告与特征图
├── config.yaml          # 核心配置文件 (解耦业务逻辑)
├── main.py              # Agent 主控流水线
└── create_mock_data.py  # 大规模仿真数据生成脚本（用于测试）

配置文件说明 (config.yaml)
通过修改配置文件，无需改动逻辑代码即可适配新机型：
-tag_mapping: 预设不同卫星的 XML 标签别名。
-task_settings: 设置任务目标（如 iron_oxide_detection）与准入阈值。

效果展示（output）
Agent 处理后的 qa_report.png 包含：
-特征预览图：经过 2% 线性拉伸对比度增强后的地质蚀变特征。
-分布统计图：用于监控数据信噪比与正态性。
