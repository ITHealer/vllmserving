# Gemma 4 thinking control

```python
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://10.0.212.109:8000/v1",
)

# 1) Tắt thinking
resp = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Giải thích ngắn gọn vì sao 9.8 lớn hơn 9.11."}],
    temperature=0.0,
    max_tokens=256,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    },
)

# 2) Bật thinking, budget 32
resp = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Giải thích ngắn gọn vì sao 9.8 lớn hơn 9.11."}],
    temperature=0.0,
    max_tokens=512,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": True
        },
        "thinking_token_budget": 32
    },
)

# 3) Bật thinking, budget 64
resp = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Giải thích ngắn gọn vì sao 9.8 lớn hơn 9.11."}],
    temperature=0.0,
    max_tokens=512,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": True
        },
        "thinking_token_budget": 64
    },
)

# 4) Bật thinking, budget 128
resp = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Giải thích ngắn gọn vì sao 9.8 lớn hơn 9.11."}],
    temperature=0.0,
    max_tokens=1024,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": True
        },
        "thinking_token_budget": 128
    },
)
```