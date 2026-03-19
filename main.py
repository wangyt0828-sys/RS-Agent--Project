import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET


# ==========================================
# Block 0: 配置加载模块 (Config Loader)
# 功能：实现“逻辑与配置分离”，方便跨卫星任务迁移
# ==========================================
def load_config(config_path="config.yaml"):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"未找到配置文件: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ==========================================
# Block 1: 语义对齐解析模块 (Metadata Parser)
# 功能：通过模糊匹配解决不同卫星 XML 标签不统一的问题
# ==========================================
def parse_metadata(config):
    xml_path = os.path.join(config['data_io']['input_folder'], config['data_io']['metadata_file'])
    print(f"[*] 正在解析元数据: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    parsed_results = {"gain": 1.0, "cloud": 0.0}

    # 核心逻辑：从 YAML 配置的标签库中动态提取 Gain (增益)
    for tag in config['tag_mapping']['gain_tags']:
        node = root.find(f".//{tag}")
        if node is not None:
            parsed_results["gain"] = float(node.text)
            break

    # 提取 Cloud (云量) 用于准入控制
    for tag in config['tag_mapping']['cloud_tags']:
        node = root.find(f".//{tag}")
        if node is not None:
            parsed_results["cloud"] = float(node.text)
            break

    return parsed_results


# ==========================================
# Block 2: 特征工程算子 (Feature Engineering)
# 功能：执行辐射定标与地质特征提取算法
# ==========================================
def run_feature_extraction(params, config):
    data_path = os.path.join(config['data_io']['input_folder'], "image_raw.npy")

    if os.path.exists(data_path):
        print("[*] 正在使用内存映射 (mmap) 模式读取大型张量...")
        full_data = np.load(data_path, mmap_mode='r')

        # 仅截取一截 (Tile) 进行处理，分块逻辑
        tile_size = config['task_settings']['tile_size']
        tile = full_data[0:tile_size, 0:tile_size, :].astype(np.float32)
    else:
        # 如果没找到大文件，回退到随机生成
        tile = np.random.randint(50, 2000, size=(512, 512, 3)).astype(np.float32)

    # 执行 Agent 的物理计算
    gain = params['gain']
    feature_map = (tile[:, :, 2] * gain) / (tile[:, :, 0] * gain + 1e-6)

    return feature_map


# ==========================================
# Block 3: 自动化质检与可视化 (QA & Viz)
# 功能：生成质检报告，确保输出数据符合 AI 训练要求
# ==========================================
def generate_qa_report(feature_map, config):
    """
    加入 2% 线性拉伸算法，解决遥感图像对比度低、看不清的问题
    """
    out_dir = config['data_io']['output_folder']
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # 剔除两端 2% 的异常值（防止极值拉低整体对比度）
    p2, p98 = np.percentile(feature_map, (2, 98))
    # 将数据缩放到 0-1 之间，确保 imshow 能显示出丰富的层次
    rescaled_map = np.clip((feature_map - p2) / (p98 - p2 + 1e-6), 0, 1)
    # --------------------------------

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：使用 'terrain' (地形) 或 'magma' 色板，展示拉伸后的特征图
    im = ax1.imshow(rescaled_map, cmap='terrain')
    ax1.set_title("Geological Feature (Contrast Enhanced)")
    fig.colorbar(im, ax=ax1, label="Normalized Index")

    # 右图：光谱分布直方图 (用于监控 Agent 处理后的数据质量)
    ax2.hist(feature_map.flatten(), bins=50, color='royalblue', alpha=0.7)
    ax2.set_title("Data Distribution Analysis")
    ax2.set_xlabel("Original Index Value")
    ax2.set_ylabel("Frequency")

    report_path = os.path.join(out_dir, "qa_report_2026.png")
    plt.tight_layout()
    plt.savefig(report_path)
    plt.close()
    print(f"[√] 增强版质检报告已生成: {report_path}")


# ==========================================
# 主控链路 (The Agent Pipeline)
# ==========================================
def main():
    try:
        # 1. 加载配置
        cfg = load_config()

        # 2. 感知：解析元数据
        meta = parse_metadata(cfg)

        # 3. 决策：准入控制
        print(f"[*] 当前卫星云量: {meta['cloud']}% (阈值: {cfg['task_settings']['cloud_threshold']}%)")
        if meta['cloud'] > cfg['task_settings']['cloud_threshold']:
            print("[X] 拒绝处理：该区域云覆盖过高，无法提取有效光谱特征。")
            return

        # 4. 执行：特征提取与流水线运算
        print(f"[*] 启动 AI 算子: {cfg['task_settings']['goal']}...")
        features = run_feature_extraction(meta, cfg)

        # 5. 反思：生成 QA 报告
        generate_qa_report(features, cfg)
        print("[*] 恭喜！Agent 任务流水线执行成功。")

    except Exception as e:
        print(f"[!] 系统运行异常: {e}")


if __name__ == "__main__":
    main()