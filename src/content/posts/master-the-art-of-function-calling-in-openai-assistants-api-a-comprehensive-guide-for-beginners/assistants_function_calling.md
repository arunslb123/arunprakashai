---
title: "Master the Art of Function Calling in OpenAI Assistants API: A Comprehensive Guide for Beginners"
description: "Discover how to leverage function calling in the OpenAI Assistant API with our comprehensive guide. This tutorial, suitable for both seasoned developers and beginners, covers the basics of function calling, creating an assistant, initiating a thread, and more. Learn how to identify when a message requires a function call, determine which function to call and what arguments to pass, and retrieve the response from a function call. We illustrate these concepts with a simple demo of reversing a string using a function integrated with the assistant. Enhance your AI applications with a clear, practical understanding of function calling in the OpenAI Assistant API"
date: 2024-01-05
topic: tools
cover:
  motif: cycle
  idea: "Ask, run, hand back the result"
  ground: deep
tags: ["llm","openai","function_calling","openai_assistants_api"]
note: "The code uses OpenAI’s Assistants API, which OpenAI shut down on 26 August 2026. The Responses API replaces it. The model used here, gpt-4-1106-preview, was shut down on 23 October 2026, so you also need a current model."
---

![Illustration of a person in profile wearing futuristic headphones](./assistant.png)

```python
# !pip3 install openai -U
```

Welcome to our comprehensive guide on leveraging function calling in the OpenAI Assistant API. Whether you’re a seasoned developer or a curious beginner, this tutorial is designed to help you understand and implement this powerful feature in your AI projects.

Here’s what we’ll be diving into:

- The basics of function calling in the OpenAI Assistant API
- Steps to create an assistant
- Crafting a message and initiating a thread
- Identifying when a message requires a function call
- Determining which function to call and what arguments to pass
- Retrieving the response from a function call
- Understanding the final response

OpenAI Assistants are equipped with a variety of tools, including retrieval, code interpretation, and function calling. In this guide, we’ll be focusing primarily on the function calling capabilities.

To illustrate these concepts, we’ll walk you through a simple demo. We’ll start by demonstrating a common challenge - reversing a string - and then show you how to overcome this challenge by creating a function that reverses the string and integrating it with the assistant.

Our goal is to provide you with a clear, practical understanding of function calling in the OpenAI Assistant API, empowering you to create more dynamic and interactive AI applications. Let’s get started!

In general, assistants can use tools such as retrrieval, code interpreter, and function calling.

In this tutorial we focus more on function calling capabilities of assistants.

We create a simple demo that shows the failure of reversing a string and then we create a function that reverses the string and connect it with the assistant.

```python
# dictionary print indentatio
```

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
# openai version
openai.__version__
```

<div class="cell-output cell-output-display">

```text
'1.6.1'
```

</div>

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

To reverse the string “openaichatgpt”, you would simply reverse the order of the characters to get “tpgtahciapeneo”.

</div>

```python
"tpgtahciapeneo" == "openaichatgpt"[::-1]
```

<div class="cell-output cell-output-display">

```text
False
```

</div>

Large Language Models use tokens to split text into smaller pieces, and reversing a string is not a usual data that is has seen during training, so it is not able to predict it correctly.

We can fix this by creating a function that will reverse the string, and use the model to ask us to call the function and get results and pass it to the model.

```python
def reverse_string(string):
    return string[::-1]
```

## Creating an Assistant

```python
# function_json for reverse_string
function_json = {'type':'function',
            'function':{
                'name': 'reverse_string',
                'parameters':{
                    "type":"object",
                      "properties":{
                          "string": {'type':'string','description':"A single word"},
                      },
                    'required' : ["string"]
                }

    }
}
```

```python
available_functions = {
    "reverse_string": reverse_string
}
```

```python
from openai import OpenAI
client = OpenAI()
```

```python
assistant = client.beta.assistants.create(
    name="Python Tutor",
    instructions="You are a personal python tutor.",
    tools=[function_json],
    model="gpt-4-1106-preview"
)
```

```python
assistant
```

<div class="cell-output cell-output-display">

```text
Assistant(id='asst_UQEBrB5fuKnzx472Sf5qWYdH', created_at=1704457106, description=None, file_ids=[], instructions='You are a personal python tutor.', metadata={}, model='gpt-4-1106-preview', name='Python Tutor', object='assistant', tools=[ToolFunction(function=FunctionDefinition(name='reverse_string', description=None, parameters={'type': 'object', 'properties': {'string': {'type': 'string', 'description': 'A single word'}}, 'required': ['string']}), type='function')])
```

</div>

```python
print(json.dumps(assistant.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
    "created_at": 1704457106,
    "description": null,
    "file_ids": [],
    "instructions": "You are a personal python tutor.",
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "name": "Python Tutor",
    "object": "assistant",
    "tools": [
        {
            "function": {
                "name": "reverse_string",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "string": {
                            "type": "string",
                            "description": "A single word"
                        }
                    },
                    "required": [
                        "string"
                    ]
                }
            },
            "type": "function"
        }
    ]
}
```

</div>

```python
type(assistant)
```

<div class="cell-output cell-output-display">

```text
openai.types.beta.assistant.Assistant
```

</div>

## Thread

```python
thread = client.beta.threads.create()
```

```python
thread.model_dump()
```

<div class="cell-output cell-output-display">

```text
{'id': 'thread_3fT59LTUrodHJPjBQYsIYm6F',
 'created_at': 1704457106,
 'metadata': {},
 'object': 'thread'}
```

</div>

```python
thread
```

<div class="cell-output cell-output-display">

```text
Thread(id='thread_3fT59LTUrodHJPjBQYsIYm6F', created_at=1704457106, metadata={}, object='thread')
```

</div>

## Add a Message to a Thread

```python
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="what are different loops in python?"
)
```

```python
message
```

<div class="cell-output cell-output-display">

```text
ThreadMessage(id='msg_UDx8nMLlKxvriXAEBeW0AJ9f', assistant_id=None, content=[MessageContentText(text=Text(annotations=[], value='what are different loops in python?'), type='text')], created_at=1704457107, file_ids=[], metadata={}, object='thread.message', role='user', run_id=None, thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F')
```

</div>

```python
message.model_dump()
```

<div class="cell-output cell-output-display">

```text
{'id': 'msg_UDx8nMLlKxvriXAEBeW0AJ9f',
 'assistant_id': None,
 'content': [{'text': {'annotations': [],
    'value': 'what are different loops in python?'},
   'type': 'text'}],
 'created_at': 1704457107,
 'file_ids': [],
 'metadata': {},
 'object': 'thread.message',
 'role': 'user',
 'run_id': None,
 'thread_id': 'thread_3fT59LTUrodHJPjBQYsIYm6F'}
```

</div>

```python
thread_messages = client.beta.threads.messages.list(thread_id=thread.id)
thread_messages.data
```

<div class="cell-output cell-output-display">

```text
[ThreadMessage(id='msg_UDx8nMLlKxvriXAEBeW0AJ9f', assistant_id=None, content=[MessageContentText(text=Text(annotations=[], value='what are different loops in python?'), type='text')], created_at=1704457107, file_ids=[], metadata={}, object='thread.message', role='user', run_id=None, thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F')]
```

</div>

```python
thread_messages.model_dump()
```

<div class="cell-output cell-output-display">

```text
{'data': [{'id': 'msg_UDx8nMLlKxvriXAEBeW0AJ9f',
   'assistant_id': None,
   'content': [{'text': {'annotations': [],
      'value': 'what are different loops in python?'},
     'type': 'text'}],
   'created_at': 1704457107,
   'file_ids': [],
   'metadata': {},
   'object': 'thread.message',
   'role': 'user',
   'run_id': None,
   'thread_id': 'thread_3fT59LTUrodHJPjBQYsIYm6F'}],
 'object': 'list',
 'first_id': 'msg_UDx8nMLlKxvriXAEBeW0AJ9f',
 'last_id': 'msg_UDx8nMLlKxvriXAEBeW0AJ9f',
 'has_more': False}
```

</div>

```python
run = client.beta.threads.runs.create(
  thread_id=thread.id,
  assistant_id=assistant.id,
)
```

```python
print(json.dumps(run.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "run_BLZnD60Vl7wePLUsdmUFR5zd",
    "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
    "cancelled_at": null,
    "completed_at": null,
    "created_at": 1704457108,
    "expires_at": 1704457708,
    "failed_at": null,
    "file_ids": [],
    "instructions": "You are a personal python tutor.",
    "last_error": null,
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "object": "thread.run",
    "required_action": null,
    "started_at": null,
    "status": "queued",
    "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F",
    "tools": [
        {
            "function": {
                "name": "reverse_string",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "string": {
                            "type": "string",
                            "description": "A single word"
                        }
                    },
                    "required": [
                        "string"
                    ]
                }
            },
            "type": "function"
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
print(json.dumps(run.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "run_BLZnD60Vl7wePLUsdmUFR5zd",
    "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
    "cancelled_at": null,
    "completed_at": null,
    "created_at": 1704457108,
    "expires_at": 1704457708,
    "failed_at": null,
    "file_ids": [],
    "instructions": "You are a personal python tutor.",
    "last_error": null,
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "object": "thread.run",
    "required_action": null,
    "started_at": 1704457108,
    "status": "in_progress",
    "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F",
    "tools": [
        {
            "function": {
                "name": "reverse_string",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "string": {
                            "type": "string",
                            "description": "A single word"
                        }
                    },
                    "required": [
                        "string"
                    ]
                }
            },
            "type": "function"
        }
    ]
}
```

</div>

```python
run
```

<div class="cell-output cell-output-display">

```text
Run(id='run_BLZnD60Vl7wePLUsdmUFR5zd', assistant_id='asst_UQEBrB5fuKnzx472Sf5qWYdH', cancelled_at=None, completed_at=None, created_at=1704457108, expires_at=1704457708, failed_at=None, file_ids=[], instructions='You are a personal python tutor.', last_error=None, metadata={}, model='gpt-4-1106-preview', object='thread.run', required_action=None, started_at=1704457108, status='in_progress', thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F', tools=[ToolAssistantToolsFunction(function=FunctionDefinition(name='reverse_string', description=None, parameters={'type': 'object', 'properties': {'string': {'type': 'string', 'description': 'A single word'}}, 'required': ['string']}), type='function')])
```

</div>

```python
run.status
```

<div class="cell-output cell-output-display">

```text
'in_progress'
```

</div>

```python
import time
```

```python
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
in_progress
in_progress
in_progress
in_progress
in_progress
in_progress
in_progress
in_progress
in_progress
in_progress
completed
```

</div>

```python
run
```

<div class="cell-output cell-output-display">

```text
Run(id='run_BLZnD60Vl7wePLUsdmUFR5zd', assistant_id='asst_UQEBrB5fuKnzx472Sf5qWYdH', cancelled_at=None, completed_at=1704457140, created_at=1704457108, expires_at=None, failed_at=None, file_ids=[], instructions='You are a personal python tutor.', last_error=None, metadata={}, model='gpt-4-1106-preview', object='thread.run', required_action=None, started_at=1704457108, status='completed', thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F', tools=[ToolAssistantToolsFunction(function=FunctionDefinition(name='reverse_string', description=None, parameters={'type': 'object', 'properties': {'string': {'type': 'string', 'description': 'A single word'}}, 'required': ['string']}), type='function')])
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
SyncCursorPage[ThreadMessage](data=[ThreadMessage(id='msg_a5FW3oicgn271ztQwcIa6kQ6', assistant_id='asst_UQEBrB5fuKnzx472Sf5qWYdH', content=[MessageContentText(text=Text(annotations=[], value='In Python, there are two primary types of loops that allow you to execute a block of code repeatedly:\n\n1. `for` Loop: This loop is used for iterating over a sequence (which could be a list, tuple, dictionary, set, or string) with the ability to execute a block of code for each item in the sequence. An example of a `for` loop:\n\n```python\nfor item in ["apple", "banana", "cherry"]:\n    print(item)\n```\n\n2. `while` Loop: This loop repeatedly executes the target statement(s) as long as the given condition is true. The condition is evaluated before executing the body of the loop. Here\'s an example of a `while` loop:\n\n```python\ncount = 0\nwhile count < 5:\n    print(count)\n    count += 1\n```\n\nPython also provides some loop control statements that can be used within these loops:\n\n- `break`: Terminates the loop and transfers execution to the statement immediately following the loop.\n- `continue`: Skips the remaining part of the loop for the current iteration and moves to the next iteration.\n- `else`: An optional clause associated with loops that is executed if the loop completes normally (i.e., not terminated by a `break` statement).\n\nHere\'s an example of using `break`, `continue`, and `else` with a `for` loop:\n\n```python\nfor num in range(2, 10):\n    if num % 2 == 0:\n        print("Found an even number", num)\n        continue\n    print("Found a number", num)\nelse:\n    print("The loop is completed without a break statement.")\n```\n\nAnd an example using `while` loop:\n\n```python\ncount = 1\nwhile count < 10:\n    if count == 5:\n        break\n    print(count)\n    count += 1\nelse:\n    print("Reached the value of 5 and stopped the loop with a break statement.")\n```\n\nAdditionally, Python allows the use of nested loops (a loop inside another loop), which can be useful for more complex iteration scenarios. However, it\'s important to use them judiciously as they can lead to high computational complexity, especially with large datasets.'), type='text')], created_at=1704457109, file_ids=[], metadata={}, object='thread.message', role='assistant', run_id='run_BLZnD60Vl7wePLUsdmUFR5zd', thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F'), ThreadMessage(id='msg_UDx8nMLlKxvriXAEBeW0AJ9f', assistant_id=None, content=[MessageContentText(text=Text(annotations=[], value='what are different loops in python?'), type='text')], created_at=1704457107, file_ids=[], metadata={}, object='thread.message', role='user', run_id=None, thread_id='thread_3fT59LTUrodHJPjBQYsIYm6F')], object='list', first_id='msg_a5FW3oicgn271ztQwcIa6kQ6', last_id='msg_UDx8nMLlKxvriXAEBeW0AJ9f', has_more=False)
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
            "id": "msg_a5FW3oicgn271ztQwcIa6kQ6",
            "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "In Python, there are two primary types of loops that allow you to execute a block of code repeatedly:\n\n1. `for` Loop: This loop is used for iterating over a sequence (which could be a list, tuple, dictionary, set, or string) with the ability to execute a block of code for each item in the sequence. An example of a `for` loop:\n\n```python\nfor item in [\"apple\", \"banana\", \"cherry\"]:\n    print(item)\n```\n\n2. `while` Loop: This loop repeatedly executes the target statement(s) as long as the given condition is true. The condition is evaluated before executing the body of the loop. Here's an example of a `while` loop:\n\n```python\ncount = 0\nwhile count < 5:\n    print(count)\n    count += 1\n```\n\nPython also provides some loop control statements that can be used within these loops:\n\n- `break`: Terminates the loop and transfers execution to the statement immediately following the loop.\n- `continue`: Skips the remaining part of the loop for the current iteration and moves to the next iteration.\n- `else`: An optional clause associated with loops that is executed if the loop completes normally (i.e., not terminated by a `break` statement).\n\nHere's an example of using `break`, `continue`, and `else` with a `for` loop:\n\n```python\nfor num in range(2, 10):\n    if num % 2 == 0:\n        print(\"Found an even number\", num)\n        continue\n    print(\"Found a number\", num)\nelse:\n    print(\"The loop is completed without a break statement.\")\n```\n\nAnd an example using `while` loop:\n\n```python\ncount = 1\nwhile count < 10:\n    if count == 5:\n        break\n    print(count)\n    count += 1\nelse:\n    print(\"Reached the value of 5 and stopped the loop with a break statement.\")\n```\n\nAdditionally, Python allows the use of nested loops (a loop inside another loop), which can be useful for more complex iteration scenarios. However, it's important to use them judiciously as they can lead to high computational complexity, especially with large datasets."
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457109,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "assistant",
            "run_id": "run_BLZnD60Vl7wePLUsdmUFR5zd",
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        },
        {
            "id": "msg_UDx8nMLlKxvriXAEBeW0AJ9f",
            "assistant_id": null,
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "what are different loops in python?"
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457107,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "user",
            "run_id": null,
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        }
    ],
    "object": "list",
    "first_id": "msg_a5FW3oicgn271ztQwcIa6kQ6",
    "last_id": "msg_UDx8nMLlKxvriXAEBeW0AJ9f",
    "has_more": false
}
```

</div>

```python
display(Markdown(messages.data[0].content[0].text.value))
```

<div class="cell-output cell-output-markdown">

In Python, there are two primary types of loops that allow you to execute a block of code repeatedly:

1.  `for` Loop: This loop is used for iterating over a sequence (which could be a list, tuple, dictionary, set, or string) with the ability to execute a block of code for each item in the sequence. An example of a `for` loop:

```python
for item in ["apple", "banana", "cherry"]:
    print(item)
```

2.  `while` Loop: This loop repeatedly executes the target statement(s) as long as the given condition is true. The condition is evaluated before executing the body of the loop. Here’s an example of a `while` loop:

```python
count = 0
while count < 5:
    print(count)
    count += 1
```

Python also provides some loop control statements that can be used within these loops:

- `break`: Terminates the loop and transfers execution to the statement immediately following the loop.
- `continue`: Skips the remaining part of the loop for the current iteration and moves to the next iteration.
- `else`: An optional clause associated with loops that is executed if the loop completes normally (i.e., not terminated by a `break` statement).

Here’s an example of using `break`, `continue`, and `else` with a `for` loop:

```python
for num in range(2, 10):
    if num % 2 == 0:
        print("Found an even number", num)
        continue
    print("Found a number", num)
else:
    print("The loop is completed without a break statement.")
```

And an example using `while` loop:

```python
count = 1
while count < 10:
    if count == 5:
        break
    print(count)
    count += 1
else:
    print("Reached the value of 5 and stopped the loop with a break statement.")
```

Additionally, Python allows the use of nested loops (a loop inside another loop), which can be useful for more complex iteration scenarios. However, it’s important to use them judiciously as they can lead to high computational complexity, especially with large datasets.

</div>

```python
# new message
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="what's the reverse of the string openaichatgpt?"
)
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
requires_action
```

</div>

```python
run.status
```

<div class="cell-output cell-output-display">

```text
'requires_action'
```

</div>

```python
print(json.dumps(run.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "run_dmH9mQUYjLLQJEYuXZQZJOHH",
    "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
    "cancelled_at": null,
    "completed_at": null,
    "created_at": 1704457145,
    "expires_at": 1704457745,
    "failed_at": null,
    "file_ids": [],
    "instructions": "You are a personal python tutor.",
    "last_error": null,
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "object": "thread.run",
    "required_action": {
        "submit_tool_outputs": {
            "tool_calls": [
                {
                    "id": "call_aQzOoDu3V00J5lkG6zVNtdqc",
                    "function": {
                        "arguments": "{\"string\":\"openaichatgpt\"}",
                        "name": "reverse_string"
                    },
                    "type": "function"
                }
            ]
        },
        "type": "submit_tool_outputs"
    },
    "started_at": 1704457145,
    "status": "requires_action",
    "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F",
    "tools": [
        {
            "function": {
                "name": "reverse_string",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "string": {
                            "type": "string",
                            "description": "A single word"
                        }
                    },
                    "required": [
                        "string"
                    ]
                }
            },
            "type": "function"
        }
    ]
}
```

</div>

```python
run.required_action
```

<div class="cell-output cell-output-display">

```text
RequiredAction(submit_tool_outputs=RequiredActionSubmitToolOutputs(tool_calls=[RequiredActionFunctionToolCall(id='call_aQzOoDu3V00J5lkG6zVNtdqc', function=Function(arguments='{"string":"openaichatgpt"}', name='reverse_string'), type='function')]), type='submit_tool_outputs')
```

</div>

```python
if run.status == "requires_action":
    tool_call = run.required_action.submit_tool_outputs.tool_calls[0]
    print("Tool call: ", tool_call)
    function_name = tool_call.function.name
    print("Function name: ", function_name)
    arguments = json.loads(tool_call.function.arguments)
    print("Function arguments: ", arguments)
```

<div class="cell-output cell-output-stdout">

```text
Tool call:  RequiredActionFunctionToolCall(id='call_aQzOoDu3V00J5lkG6zVNtdqc', function=Function(arguments='{"string":"openaichatgpt"}', name='reverse_string'), type='function')
Function name:  reverse_string
Function arguments:  {'string': 'openaichatgpt'}
```

</div>

```python
# call the function
if run.status == "requires_action":
    tool_call = run.required_action.submit_tool_outputs.tool_calls[0]
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    function = available_functions[function_name]
    output = function(**arguments)
    print("Function output: ", output)
```

<div class="cell-output cell-output-stdout">

```text
Function output:  tpgtahcianepo
```

</div>

```python
print(json.dumps(run.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "id": "run_dmH9mQUYjLLQJEYuXZQZJOHH",
    "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
    "cancelled_at": null,
    "completed_at": null,
    "created_at": 1704457145,
    "expires_at": 1704457745,
    "failed_at": null,
    "file_ids": [],
    "instructions": "You are a personal python tutor.",
    "last_error": null,
    "metadata": {},
    "model": "gpt-4-1106-preview",
    "object": "thread.run",
    "required_action": {
        "submit_tool_outputs": {
            "tool_calls": [
                {
                    "id": "call_aQzOoDu3V00J5lkG6zVNtdqc",
                    "function": {
                        "arguments": "{\"string\":\"openaichatgpt\"}",
                        "name": "reverse_string"
                    },
                    "type": "function"
                }
            ]
        },
        "type": "submit_tool_outputs"
    },
    "started_at": 1704457145,
    "status": "requires_action",
    "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F",
    "tools": [
        {
            "function": {
                "name": "reverse_string",
                "description": null,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "string": {
                            "type": "string",
                            "description": "A single word"
                        }
                    },
                    "required": [
                        "string"
                    ]
                }
            },
            "type": "function"
        }
    ]
}
```

</div>

## Let the Model Know about the function outputs

```python
run = client.beta.threads.runs.submit_tool_outputs(
    thread_id=thread.id,
    run_id=run.id,
    tool_outputs=[{"tool_call_id": tool_call.id, "output": json.dumps(output)}],
)
```

```python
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
completed
```

</div>

## Retrieve the message from history and display the output

```python
messages = client.beta.threads.messages.list(
    thread_id=thread.id
    )
```

```python
print(json.dumps(messages.model_dump(), indent=4))
```

<div class="cell-output cell-output-stdout">

```text
{
    "data": [
        {
            "id": "msg_vp29v6UA7Amr7isw4LdGNhcW",
            "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "The reverse of the string \"openaichatgpt\" is \"tpgtahcianepo\"."
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457154,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "assistant",
            "run_id": "run_dmH9mQUYjLLQJEYuXZQZJOHH",
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        },
        {
            "id": "msg_QPbWzZkoRFveMIRPWtvREz0s",
            "assistant_id": null,
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "what's the reverse of the string openaichatgpt?"
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457145,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "user",
            "run_id": null,
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        },
        {
            "id": "msg_a5FW3oicgn271ztQwcIa6kQ6",
            "assistant_id": "asst_UQEBrB5fuKnzx472Sf5qWYdH",
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "In Python, there are two primary types of loops that allow you to execute a block of code repeatedly:\n\n1. `for` Loop: This loop is used for iterating over a sequence (which could be a list, tuple, dictionary, set, or string) with the ability to execute a block of code for each item in the sequence. An example of a `for` loop:\n\n```python\nfor item in [\"apple\", \"banana\", \"cherry\"]:\n    print(item)\n```\n\n2. `while` Loop: This loop repeatedly executes the target statement(s) as long as the given condition is true. The condition is evaluated before executing the body of the loop. Here's an example of a `while` loop:\n\n```python\ncount = 0\nwhile count < 5:\n    print(count)\n    count += 1\n```\n\nPython also provides some loop control statements that can be used within these loops:\n\n- `break`: Terminates the loop and transfers execution to the statement immediately following the loop.\n- `continue`: Skips the remaining part of the loop for the current iteration and moves to the next iteration.\n- `else`: An optional clause associated with loops that is executed if the loop completes normally (i.e., not terminated by a `break` statement).\n\nHere's an example of using `break`, `continue`, and `else` with a `for` loop:\n\n```python\nfor num in range(2, 10):\n    if num % 2 == 0:\n        print(\"Found an even number\", num)\n        continue\n    print(\"Found a number\", num)\nelse:\n    print(\"The loop is completed without a break statement.\")\n```\n\nAnd an example using `while` loop:\n\n```python\ncount = 1\nwhile count < 10:\n    if count == 5:\n        break\n    print(count)\n    count += 1\nelse:\n    print(\"Reached the value of 5 and stopped the loop with a break statement.\")\n```\n\nAdditionally, Python allows the use of nested loops (a loop inside another loop), which can be useful for more complex iteration scenarios. However, it's important to use them judiciously as they can lead to high computational complexity, especially with large datasets."
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457109,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "assistant",
            "run_id": "run_BLZnD60Vl7wePLUsdmUFR5zd",
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        },
        {
            "id": "msg_UDx8nMLlKxvriXAEBeW0AJ9f",
            "assistant_id": null,
            "content": [
                {
                    "text": {
                        "annotations": [],
                        "value": "what are different loops in python?"
                    },
                    "type": "text"
                }
            ],
            "created_at": 1704457107,
            "file_ids": [],
            "metadata": {},
            "object": "thread.message",
            "role": "user",
            "run_id": null,
            "thread_id": "thread_3fT59LTUrodHJPjBQYsIYm6F"
        }
    ],
    "object": "list",
    "first_id": "msg_vp29v6UA7Amr7isw4LdGNhcW",
    "last_id": "msg_UDx8nMLlKxvriXAEBeW0AJ9f",
    "has_more": false
}
```

</div>

```python
for message in messages.data:
    display(Markdown(message.content[0].text.value))
    print("*" * 80)
```

<div class="cell-output cell-output-markdown">

The reverse of the string “openaichatgpt” is “tpgtahcianepo”.

</div>

<div class="cell-output cell-output-stdout">

```text
********************************************************************************
********************************************************************************
********************************************************************************
********************************************************************************
```

</div>

<div class="cell-output cell-output-markdown">

what’s the reverse of the string openaichatgpt?

</div>

<div class="cell-output cell-output-markdown">

In Python, there are two primary types of loops that allow you to execute a block of code repeatedly:

1.  `for` Loop: This loop is used for iterating over a sequence (which could be a list, tuple, dictionary, set, or string) with the ability to execute a block of code for each item in the sequence. An example of a `for` loop:

```python
for item in ["apple", "banana", "cherry"]:
    print(item)
```

2.  `while` Loop: This loop repeatedly executes the target statement(s) as long as the given condition is true. The condition is evaluated before executing the body of the loop. Here’s an example of a `while` loop:

```python
count = 0
while count < 5:
    print(count)
    count += 1
```

Python also provides some loop control statements that can be used within these loops:

- `break`: Terminates the loop and transfers execution to the statement immediately following the loop.
- `continue`: Skips the remaining part of the loop for the current iteration and moves to the next iteration.
- `else`: An optional clause associated with loops that is executed if the loop completes normally (i.e., not terminated by a `break` statement).

Here’s an example of using `break`, `continue`, and `else` with a `for` loop:

```python
for num in range(2, 10):
    if num % 2 == 0:
        print("Found an even number", num)
        continue
    print("Found a number", num)
else:
    print("The loop is completed without a break statement.")
```

And an example using `while` loop:

```python
count = 1
while count < 10:
    if count == 5:
        break
    print(count)
    count += 1
else:
    print("Reached the value of 5 and stopped the loop with a break statement.")
```

Additionally, Python allows the use of nested loops (a loop inside another loop), which can be useful for more complex iteration scenarios. However, it’s important to use them judiciously as they can lead to high computational complexity, especially with large datasets.

</div>

<div class="cell-output cell-output-markdown">

what are different loops in python?

</div>

## Delete the Assistant

```python
response = client.beta.assistants.delete(assistant_id=assistant.id)
print(response)
```

<div class="cell-output cell-output-stdout">

```text
AssistantDeleted(id='asst_UQEBrB5fuKnzx472Sf5qWYdH', deleted=True, object='assistant.deleted')
```

</div>
