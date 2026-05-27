---
modified: 2026-05-12T15:59:24.106Z
title: LOCAL LLM USAGE DOCS
---

# LOCAL LLM USAGE DOCS

## 1. Test thực tiếp trên UI:

```text
http://10.0.212.109:3000/
```

## 2. Dev

```text
# Model base URL, Truy cập trực tiếp từ local.
http://10.0.212.109:8000/v1
```

Test kết nối (đảm bảo env không có biến môi trường proxy nào): list model để lấy model-name
```bash
curl http://10.0.212.109:8000/v1/models
```

### curl
Chat completion:

```bash
curl --noproxy 10.0.212.109 \
  http://10.0.212.109:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer not-needed" \
  -d '{
    "model": "<model-name>",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Say hello in Vietnamese."}
    ],
    "temperature": 0.2
  }'
```

### LangChain

Install:

```bash
pip install langchain langchain-openai
```

Usage:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="<model-name>",
    api_key="not-needed",
    base_url="http://10.0.212.109:8000/v1",
    temperature=0.2,
)

response = llm.invoke("Explain vector database in simple terms.")
print(response.content)
```

### OpenAI

Install:

```bash
pip install openai
```

Usage:

```python
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://10.0.212.109:8000/v1",
)

models = client.models.list()
print(models)

response = client.chat.completions.create(
    model="<model-name>",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Introduce yourself in Vietnamese."},
    ],
    temperature=0.2,
)

print(response.choices[0].message.content)
```