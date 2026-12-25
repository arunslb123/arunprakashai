---
title: "OpenAI Chat Completions vs Assistants API: a hands-on comparison"
searchTitle: "Hands-on: OpenAI Chat Completions vs Assistants API"
description: "Chat Completions kept no history and reversed a string wrongly. The Assistants API, with its code tool, kept the thread and got it right. With Python code."
date: 2024-01-20
updated: 2026-12-25
topic: api
cover:
  motif: split
  idea: "Who keeps the memory?"
tags: ["llm","openai","openai_assistants_api","chat_completions","handson"]
note: "This post compares Chat Completions with OpenAI’s Assistants API, which OpenAI shut down on 26 August 2026. The Responses API replaces it. The model used here, gpt-4-1106-preview, was shut down on 23 October 2026, so you also need a current model."
---

**Chat Completions keeps nothing between two calls. The Assistants API keeps the whole conversation.** We ran small tests on both, with the same model. Through Chat Completions, it no longer knew which city we had just talked about, and it reversed a short string with one letter too many. The assistant remembered what came before, and with a code tool at hand it got the string right.

## Who keeps the conversation<span id="chat-completions-api"></span><span id="chat-completion-models-drawbacks"></span><span id="assistants-api"></span>

With **Chat Completions**, you send a list of messages and the name of a model, and you get one reply. OpenAI doesn’t link that call to the next one. If the model should know what was said before, you store the messages yourself and send all of them again each time.

The **Assistants API** turns this around. The conversation is a **thread** that OpenAI stores. You add a message to it, and an **assistant**, which is a model with instructions and tools, reads the thread and replies. [](#fig-memory) shows the difference with the messages from this post.

<figure class="figure" id="fig-memory" data-draw="chat-or-assistant/memory">
<figcaption>Our messages are white. With Chat Completions the second request arrives alone, so “that city” means nothing. In the thread everything stays, so the assistant can look up “the previous input”. We didn’t print its first reply. The second one tells us what it was.</figcaption>
</figure>

Memory is the largest difference, but not the only one. [](#table-compare) has the others.

| | Chat Completions | Assistants API |
| --- | --- | --- |
| **Earlier messages** | You store them and send them again | Kept in a thread |
| **Long conversations** | You make them fit the context window, the most text a model can read at once | [Shortened for you](https://developers.openai.com/api/docs/assistants/deep-dive) when they get too long |
| **Files such as PDF and CSV** | Not accepted | Accepted |
| **Tools** | Function calling | Function calling, code interpreter, retrieval (search in your files) |
| **Waiting for the reply** | The call returns when the reply is ready | You start a run and check on it |

*Table: The two APIs in January 2024. With code interpreter, an assistant can also draw charts and create files. {#table-compare}*

## Set up

All the tests use the `openai` package and a key from [platform.openai.com/api-keys](https://platform.openai.com/api-keys). `OpenAI()` looks for the key in the environment as soon as you call it. If yours is only in a `.env` file, move `load_dotenv()` above `client = OpenAI()`, or the block stops with an error.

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

## Chat Completions forgets<span id="1-no-message-histories-in-chatcompletions"></span><span id="no-message-histories-in-chatcompletions"></span>

We ask for the capital of Japan.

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

Then we ask about “that city” in a second call.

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

The model never saw the first question. To make this work, the second call would have to include the first question, its answer and then the new question.

## It can’t run code<span id="no-code-interpreter---computational-tasks"></span>

Next we ask for something that takes one line of Python: turning a string around.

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

The answer looks right and is wrong. The string in the check below isn’t letter for letter what the model wrote, but neither of them is the true reverse.

```python
"tpgtahciapeneo" == "openaichatgpt"[::-1]
```

<div class="cell-output cell-output-display">

```text
False
```

</div>

[](#fig-letters) puts the model’s answer under the real one. A language model reads and writes text in pieces called tokens, which are often several letters long. That makes a task about single letters hard for it.

<figure class="figure" id="fig-letters" data-draw="chat-or-assistant/letters">
<figcaption>The true reverse has 13 letters, the model’s answer has 14. The gap in the middle row is there only to line up the letters.</figcaption>
</figure>

Today’s date is another thing that a program knows and the model doesn’t. Here at least it says so.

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

## One call, one wait<span id="context-window-handling"></span><span id="synchronous"></span>

A Chat Completions call is synchronous. The one below doesn’t return until the whole reply is there, and our program waits with it.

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

The call also has to fit in the model’s context window. If you send the whole conversation each time, it grows with every turn, and it is up to you to shorten it before it gets too long.

## The same question to an assistant<span id="assistants-api-1"></span>

The Assistants API works with separate parts, shown in [](#fig-parts). You create the assistant once, and you create a thread for each conversation. A **run** puts one to work on the other.

<figure class="figure" id="fig-parts" data-draw="chat-or-assistant/parts">
<figcaption>A run needs only two ids. The conversation itself is never sent again. The three states are the ones we see below.</figcaption>
</figure>

### Create the assistant and the thread

The assistant gets a name, instructions, a model and one tool. The tool is **code interpreter**, which lets it write Python and run it at OpenAI.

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

The thread starts out empty. We add the question about the string to it.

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

### Start a run

Nothing has happened yet, because a message alone doesn’t wake the assistant. The run does. The call returns at once, with the status `queued`.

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

A moment later it is at work. Our program was free to do something else in the meantime.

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

If we look at the thread now, it holds only our own message. The reply isn’t there yet.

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

## The thread remembers

When the first run is over, we add a second message. It says “the previous input” and doesn’t repeat the string.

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

A new run answers it. This time we check every two seconds until the status is `completed`.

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

The newest message in the thread is the reply.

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

The assistant knew what “the previous input” meant without being sent anything twice. It took it to be its own last answer, the reversed string. That string is correct this time, and so is its length. We didn’t print the steps of the run, so we can’t show that it used code to get there, but it had the tool to do it.
