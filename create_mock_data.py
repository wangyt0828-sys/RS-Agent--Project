import numpy as np
import os
from scipy.ndimage import gaussian_filter  # 如果报错请 pip install scipy


def generate_structured_mock_data(folder="./data"):
    size = 2048  # 减小一点尺寸，方便快速渲染查看效果
    print("[...] 正在生成具有地质特征的模拟数据...")

    # 创建三个基础波段
    b1 = np.random.randint(100, 500, (size, size)).astype(float)
    b2 = np.random.randint(100, 500, (size, size)).astype(float)
    b3 = np.random.randint(100, 500, (size, size)).astype(float)

    # 【关键】加入高斯滤波，模拟地表的连续岩层或植被分布
    b1 = gaussian_filter(b1, sigma=15)
    b3 = gaussian_filter(b3, sigma=15) + 50  # 让红波段稍微强一点，模拟蚀变

    # 合并并保存
    structured_data = np.stack([b1, b2, b3], axis=-1).astype(np.uint16)
    np.save(os.path.join(folder, "image_raw.npy"), structured_data)
    print("[√] 结构化仿真数据已生成，现在它看起来更像真实地形了。")


if __name__ == "__main__":
    generate_structured_mock_data()