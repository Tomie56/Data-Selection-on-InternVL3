from openai import OpenAI
import os

# 设置不使用代理
# os.environ['http_proxy'] = ''
# os.environ['https_proxy'] = ''
# os.environ['HTTP_PROXY'] = ''
# os.environ['HTTPS_PROXY'] = ''

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="empty",
)
# For non-thinking mode, we suggest using 
# Temperature=0.7, TopP=0.8, TopK=20, and MinP=0. For more detailed guidance, please refer to the Best Practices section.
completion = client.chat.completions.create(
    model="Qwen3-8B-sft-student",
    max_tokens=2048,
    temperature=0.7,
    top_p=0.8,
    messages=[
        {"role": "user", "content": "请问1+1等于多少？"}
    ],
    extra_body={"chat_template_kwargs":{"enable_thinking":False}}
)

print(completion.choices[0].message.content)