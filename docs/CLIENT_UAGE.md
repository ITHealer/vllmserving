---
modified: 2026-05-12T15:58:28.543Z
title: Tài liệu hướng dẫn sử dụng các Agent coding với LLM nội bộ - AthenaAI
---

# Tài liệu hướng dẫn sử dụng các Agent coding với LLM nội bộ - AthenaAI

Note: 
- Thử nghiệm chạy trên workstation (Máy AI local)
- Hỗ trợ tối đa 126K context và 4 request đồng thời.
- **Hiện tại mới chỉ test hoạt động trên Qwen Code, chưa thử nghiệm các agent coding khác**
- **OS compatible**: Tested trên linux, Window/Mac chưa kiểm chứng.

## 1. Cài đặt và setup
- Làm theo hướng dẫn của repo chính thức của Qwen Code repository tại **[đường dẫn này](https://github.com/QwenLM/qwen-code)**
- Đảm bảo môi trường shell chạy qwen không có proxy environment variable.

```bash
env | grep proxy
```

- thiết lập cấu hình trỏ vào endpoint LLM local tại đường dẫn `~/.qwen/settings.json`. file `settings.json` sẽ như thế này:
```json
{
  "$version": 3,
  "env": {
    "VLLM_API_KEY": "not-needed"
  },
  "modelProviders": {
    "openai": [
      {
        "id": "qwen3.6-35b-a3b-awq-4bit",
        "name": "Local Qwen Model from Team AI - AthenaAI",
        "envKey": "VLLM_API_KEY",
        "baseUrl": "http://10.0.212.109:8000/v1",
        "generationConfig": {
          "timeout": 300000,
          "maxRetries": 5,
          "contextWindowSize": 131072,
          "samplingParams": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          }
        }
      }
    ]
  },
  "security": {
    "auth": {
      "selectedType": "openai"
    }
  },
  "model": {
    "name": "qwen3.6-35b-a3b-awq-4bit"
  }
}
```

2. Sử dụng:
- cài đặt MCP, skills on-demand, follow instruction của qwen code trên docs chính thức [tại đây](https://github.com/QwenLM/qwen-code)