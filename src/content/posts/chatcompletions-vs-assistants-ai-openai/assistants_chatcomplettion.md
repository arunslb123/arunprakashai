---
title: "OpenAI ChatCompletions vs OpenAI Assistants API: A Hands-on Comparison"
description: "Assistants API offers advanced features like conversation threading, code execution, and data retrieval, ideal for complex AI applications. In contrast, Chat Completion Models are lightweight and efficient, ideal for simple AI applications."
date: 2024-01-20
topic: api
cover:
  motif: split
  idea: "Who keeps the memory?"
tags: ["llm","openai","openai_assistants_api","chat_completions","handson"]
note: "This post compares Chat Completions with OpenAI’s Assistants API, which OpenAI shut down on 26 August 2026. The Responses API replaces it. The model used here, gpt-4-1106-preview, was shut down on 23 October 2026, so you also need a current model."
---

```python
import json
import os
from dotenv import load_dotenv
import openai
from openai import OpenAI
client = OpenAI()
load_dotenv()
# openai key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY
from IPython.display import display, Markdown
```

###### API Keys: https://platform.openai.com/api-keys

## Chat Completions API

- Takes a user’s message and a model as inputs
- Generates responses to user inputs
- Messages serve as the fundamental component in Chat Completions API operations

## Chat Completion Models: Drawbacks

- No message history tracking
- Lack of support for file inputs (e.g., PDFs, CSVs)
- Challenges with computational tasks
- No management of context windows
- Operate synchronously

## Assistants API

- Manages conversation Threads for Context Maintenance
- Tools: Code Interpreter, Retrieval, Function calling
- Supports file handling
- Asynchronous support
- Can generate graphs, charts, and process various file types

```python
# !pip3 install openai --upgrade
```

```python
# openai version
openai.__version__
```

<div class="cell-output cell-output-display">

```text
'1.8.0'
```

</div>

## 1. No Message Histories in ChatCompletions

```python
response = client.chat.completions.create(
    model="gpt-4-1106-preview",
    messages=[
        {"role": "user", "content": "What's the capital of Japan"},
    ],
    temperature=0.3,
    seed=1,
)
```

```python
display(Markdown(response.choices[0].message.content))
```

<div class="cell-output cell-output-markdown">

The capital of Japan is Tokyo.

</div>

```python
response = client.chat.completions.create(
    model="gpt-4-1106-preview",
    messages=[
        {"role": "user", "content": "Tell me something about that city"},
    ],
    temperature=0.3,
    seed=1,
)
```

```python
display(Markdown(response.choices[0].message.content))
```

<div class="cell-output cell-output-markdown">

I’m sorry, but you didn’t specify which city you’re referring to. Could you please provide the name of the city you’re interested in learning about?

</div>

## No Code Interpreter - Computational Tasks

```python
response = client.chat.completions.create(
    model="gpt-4-1106-preview",
    messages=[
        {"role": "user", "content": "reverse the string openaichatgpt"},
    ],
    temperature=0.3,
    seed=1,
)
```

```python
display(Markdown(response.choices[0].message.content))
```

<div class="cell-output cell-output-markdown">

To reverse the string “openaichatgpt”, you would simply reverse the order of the characters to get “tpgtaahcianepo”.

</div>

```python
"tpgtahciapeneo" == "openaichatgpt"[::-1]
```

<div class="cell-output cell-output-display">

```text
False
```

</div>

```python
response = client.chat.completions.create(
    model="gpt-4-1106-preview",
    messages=[
        {"role": "user", "content": "what's todays date?"},
    ],
    temperature=0.3,
    seed=1,
)
```

```python
display(Markdown(response.choices[0].message.content))
```

<div class="cell-output cell-output-markdown">

As an AI, I don’t have real-time capabilities, so I can’t provide the current date. However, you can easily check the date on your computer, smartphone, or any other device with a calendar function.

</div>

## Context Window Handling

## Synchronous

```python
response = client.chat.completions.create(
    model="gpt-4-1106-preview",
    messages=[
        {"role": "user", "content": "reverse the string openaichatgpt"},
    ],
    temperature=0.3,
    seed=1,
)
```

## Assistants API

```python
assistant = client.beta.assistants.create(
    name="Python Tutor",
    instructions="You are a python tutor teaching someone who has experience in Java",
    tools=[{"type":"code_interpreter"}],
    model="gpt-4-1106-preview"
)
```

```python
assistant
```

<div class="cell-output cell-output-display">

```text
Assistant(id='asst_4bTZR8hx96VEvyFca4hnmoe1', created_at=1705686038, description=None, file_ids=[], instructions='You are a python tutor teaching someone who has experience in Java', metadata={}, model='gpt-4-1106-preview', name='Python Tutor', object='assistant', tools=[ToolCodeInterpreter(type='code_interpreter')])
```

</div>

```python
thread = client.beta.threads.create()
thread
```

<div class="cell-output cell-output-display">

```text
Thread(id='thread_z12e0BsDI8SfaePTmRMsApXo', created_at=1705686038, metadata={}, object='thread')
```

</div>

```python
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="reverse the string openaichatgpt"
)
```

```python
run = client.beta.threads.runs.create(
    thread_id=thread.id,
    assistant_id=assistant.id)
```

```python
print(json.dumps(run.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "run_npuaz95TU2HdDGu3cgRhkOsW",
    "assistant_id": "asst_4bTZR8hx96VEvyFca4hnmoe1",
    "cancelled_at": null,
    "completed_at": null,
    "created_at": 1705686039,
    "expires_at": 1705686639,
    "failed_at": null,
    "file_ids": [],
    "instructions": "You are a python tutor teaching someone who has experience in Java",
    "last_error": null,
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "object": "thread.run",
    "required_action": null,
    "started_at": null,
    "status": "queued",
    "thread_id": "thread_z12e0BsDI8SfaePTmRMsApXo",
    "tools": [
        {
            "type": "code_interpreter"
        }
    ]
}
```

</div>

```python
run = client.beta.threads.runs.retrieve(
  thread_id=thread.id,
  run_id=run.id
)
```

```python
run.status
```

<div class="cell-output cell-output-display">

```text
'in_progress'
```

</div>

```python
messages = client.beta.threads.messages.list(
  thread_id=thread.id
)

messages
```

<div class="cell-output cell-output-display">

```text
SyncCursorPage[ThreadMessage](data=[ThreadMessage(id='msg_j9CJRJRiYrsfl7pk6a07u72c', assistant_id=None, content=[MessageContentText(text=Text(annotations=[], value='reverse the string openaichatgpt'), type='text')], created_at=1705686038, file_ids=[], metadata={}, object='thread.message', role='user', run_id=None, thread_id='thread_z12e0BsDI8SfaePTmRMsApXo')], object='list', first_id='msg_j9CJRJRiYrsfl7pk6a07u72c', last_id='msg_j9CJRJRiYrsfl7pk6a07u72c', has_more=False)
```

</div>

```python
print(json.dumps(messages.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "data": [
        {
            "id": "msg_j9CJRJRiYrsfl7pk6a07u72c",
            "assistant_id": null,
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "reverse the string openaichatgpt"
                    },
                    "type": "text"
                }
            ],
            "created_at": 1705686038,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "user",
            "run_id": null,
            "thread_id": "thread_z12e0BsDI8SfaePTmRMsApXo"
        }
    ],
    "object": "list",
    "first_id": "msg_j9CJRJRiYrsfl7pk6a07u72c",
    "last_id": "msg_j9CJRJRiYrsfl7pk6a07u72c",
    "has_more": false
}
```

</div>

```python
display(Markdown(messages.data[0].content[0].text.value))
```

<div class="cell-output cell-output-markdown">

reverse the string openaichatgpt

</div>

```python
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="make the previous input as uppercase and tell me the length of the string"
)
```

```python
import time
```

```python
# new run
run = client.beta.threads.runs.create(
  thread_id=thread.id,
  assistant_id=assistant.id,
)

# wait for run to complete
while run.status == "queued" or run.status == "in_progress":
    run = client.beta.threads.runs.retrieve(
      thread_id=thread.id,
      run_id=run.id
    )
    print(run.status)
    time.sleep(2)
```

<div class="cell-output cell-output-stdout">

```text
in_progress
in_progress
in_progress
completed
```

</div>

```python
messages = client.beta.threads.messages.list(
    thread_id=thread.id
    )
```

```python
display(Markdown(messages.data[0].content[0].text.value))
```

<div class="cell-output cell-output-markdown">

The reversed string “tpgtahcianepo” in uppercase is “TPGTAHCIANEPO”. The length of this string is 13 characters.

</div>
