import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer
import time

# ================= 1. 配置路径 =================
# 确保这两个路径和你电脑上的实际路径完全一致
model_path = "qwen3_int8.onnx"
tokenizer_path = "D:/Qwen3-1-1.7B" 

print("--- 正在加载模型与分词器 ---")
# 创建推理会话
sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

# ================= 2. 核心生成函数 =================
def generate(prompt, max_tokens=50):
    # 构造对话模板
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(text, return_tensors="np")
    input_ids = inputs["input_ids"].astype(np.int64)
    
    print(f"Qwen: ", end="", flush=True)
    
    start_time = time.time()
    token_count = 0

    for _ in range(max_tokens):
        # --- 维度适配逻辑：强制将长度对齐为 32 ---
        current_seq_len = input_ids.shape[1]
        
        if current_seq_len < 32:
            # 场景A：太短了，向右填充 0 (Padding)
            pad_len = 32 - current_seq_len
            padding = np.zeros((1, pad_len), dtype=np.int64)
            model_input = np.concatenate([input_ids, padding], axis=1)
            # 我们要找的“最后一个有效字”的位置就在 current_seq_len - 1
            target_idx = current_seq_len - 1
        else:
            # 场景B：太长了，截取最后的 32 个词 (Sliding Window)
            model_input = input_ids[:, -32:]
            target_idx = 31
        
        # 1. 构造输入字典
        ort_inputs = {"input_ids": model_input}
        
        # 2. 执行推理
        outputs = sess.run(None, ort_inputs)
        logits = outputs[0]  # 形状为 [1, 32, vocab_size]
        
        # 3. 提取预测结果
        # 从对应位置提取概率最大的 token
        next_token = np.argmax(logits[0, target_idx, :])
        
        # 4. 结束条件
        if next_token == tokenizer.eos_token_id:
            break
            
        # 5. 实时解码显示
        word = tokenizer.decode([next_token])
        print(word, end="", flush=True)
        
        # 6. 更新 input_ids 序列（用于下一轮循环）
        new_token_arr = np.array([[next_token]], dtype=np.int64)
        input_ids = np.concatenate([input_ids, new_token_arr], axis=1)
        
        token_count += 1

    end_time = time.time()
    if token_count > 0:
        speed = token_count / (end_time - start_time)
        print(f"\n\n[统计] 生成速度: {speed:.2f} tokens/s")
    else:
        print("\n")

# ================= 3. 主循环 =================
print("✅ 实验系统就绪！请输入你的问题（输入 'exit' 退出）。")
while True:
    q = input("\nUser: ")
    if q.lower() == "exit": 
        break
    if not q.strip(): 
        continue
    try:
        generate(q)
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        print("提示：如果依然报错，请尝试重启终端并确认虚拟内存已开启。")