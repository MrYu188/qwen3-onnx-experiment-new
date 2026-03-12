import onnxruntime
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
import numpy as np
import os

# ================= 1. 自动适配的校准数据读取器 =================
class QwenCalibrationDataReader(CalibrationDataReader):
    def __init__(self, model_path, batch_size=1, seq_len=32, num_samples=8):
        self.num_samples = num_samples
        self.current_sample = 0
        self.data_list = []
        
        # 探测模型到底需要哪些输入（解决输入被优化掉的问题）
        session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_names = [i.name for i in session.get_inputs()]
        print(f">>> 模型实际需要的输入节点: {input_names}")

        print(">>> 正在生成校准数据...")
        for _ in range(num_samples):
            # 准备一份完整的可能输入
            full_data = {
                "input_ids": np.random.randint(1, 10000, size=(batch_size, seq_len), dtype=np.int64),
                "attention_mask": np.ones((batch_size, seq_len), dtype=np.int64)
            }
            # 【核心修改】：只保留模型真正需要的输入字段
            self.data_list.append({k: v for k, v in full_data.items() if k in input_names})

    def get_next(self):
        if self.current_sample < self.num_samples:
            data = self.data_list[self.current_sample]
            self.current_sample += 1
            return data
        else:
            return None

# ================= 2. 执行静态量化 =================
def main():
    input_model_path = "qwen3_fp32.onnx"
    output_model_path = "qwen3_int8.onnx"

    if not os.path.exists(input_model_path):
        print(f"❌ 错误：找不到 {input_model_path}")
        return

    # 初始化读取器（传入模型路径进行探测）
    calibration_data_reader = QwenCalibrationDataReader(input_model_path)

    print(f"--- 开始 INT8 静态量化 ---")
    try:
        quantize_static(
            model_input=input_model_path,
            model_output=output_model_path,
            calibration_data_reader=calibration_data_reader,
            activation_type=QuantType.QUInt8, 
            weight_type=QuantType.QInt8,
            use_external_data_format=True # 保持这行，防止文件过大
        )
        print(f"\n✅ 量化成功！")

        # 计算并显示压缩比
        original_size = os.path.getsize(input_model_path) / (1024 * 1024)
        # 注意：因为使用了外部数据格式，真实大小是 .onnx + .data
        quantized_main_size = os.path.getsize(output_model_path) / (1024 * 1024)
        print(f"\n📊 [实验数据]")
        print(f"原始 (FP32) 大小: {original_size:.2f} MB")
        print(f"量化 (INT8) 骨架大小: {quantized_main_size:.2f} MB")
        print(f"提示：真实权重已保存在同目录的 .data 后缀文件中")
        
    except Exception as e:
        print(f"\n❌ 量化失败: {e}")

if __name__ == "__main__":
    main()