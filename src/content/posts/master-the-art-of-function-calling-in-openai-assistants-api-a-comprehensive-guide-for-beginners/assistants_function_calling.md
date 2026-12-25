---
title: "Function Calling in the OpenAI Assistants API: A Guide for Beginners"
searchTitle: "Function Calling in the OpenAI Assistants API for Beginners"
description: "Create an OpenAI assistant, see when a run asks for your function, reverse a string in Python and send the result back. A beginner example from 2024."
date: 2024-01-05
updated: 2026-12-25
topic: tools
cover:
  motif: cycle
  idea: "Ask, run, hand back the result"
  ground: deep
tags: ["llm","openai","function_calling","openai_assistants_api"]
note: "The code uses OpenAI’s Assistants API, which OpenAI shut down on 26 August 2026. The Responses API replaces it. The model used here, gpt-4-1106-preview, was shut down on 23 October 2026, so you also need a current model."
---

**An assistant can’t run your Python function. It stops, tells you which function to call and with which arguments, and waits until you send the result.** In this guide we create an assistant, ask it to reverse a word, and watch each step until the answer arrives. Before that, we ask the same model without the function, and it gets the word wrong.

Assistants have three kinds of tools: retrieval, code interpreter and **function calling**. We only use function calling here.

## How the parts fit together

We work with four parts of the Assistants API:

- An **assistant** is a model with instructions and a list of tools.
- A **thread** is one conversation.
- A **message** is one entry in a thread, from the user or from the assistant.
- A **run** puts an assistant to work on a thread. It reads the messages and adds its reply.

[](#fig-parts) shows ours at the end of the post. One thread holds two questions and two answers, and each answer took one run. The thread stays with OpenAI, so we never send the earlier messages again.

<figure class="figure" id="fig-parts" data-draw="assistant-calls/parts">
<figcaption>What we build. Our code adds the violet messages and starts the runs. The runs add the green ones. The first question needs no function, and the second one does.</figcaption>
</figure>

## The states of a run

A run takes a while, and the call that creates it doesn’t wait for the answer. It returns at once with the status `queued`. After that, our code has to keep asking how the run is doing. The `status` says whose turn it is ([](#fig-states)).

<figure class="figure" id="fig-states" data-draw="assistant-calls/states">
<figcaption>The states of a run that needs our function. Violet is our turn: the run does nothing until the result is there. Each time the model asks for a function, the run goes around the loop once.</figcaption>
</figure>

[](#table-states) says what our code does in each case.

| Status | What it means | What our code does |
| --- | --- | --- |
| queued | The run waits for its turn, at the start and again after we submit a result | Asks again |
| in_progress | The model is working | Asks again |
| requires_action | The model wants a function call | Runs the function and submits the result |
| completed | The reply is in the thread | Reads the messages |
| failed, cancelled, expired | The run has ended early | Stops. After a failure, `last_error` says why |

*Table: What each status asks of our code. {#table-states}*

A run expires about ten minutes after we create it. If the result of the function comes later than that, it is too late. OpenAI’s guide has [the whole life of a run](https://developers.openai.com/api/docs/assistants/deep-dive).

## The model alone gets it wrong

We use version 1.6.1 of the `openai` package. `OpenAI()` looks for the key in the environment as soon as you call it. If yours is only in a `.env` file, move `load_dotenv()` above `client = OpenAI()`. In the order below, the block would stop with an error.

```python
# !pip3 install openai -U
```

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

First we ask the model directly, with no assistant and no function.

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

Python can check the answer:

```python
"tpgtahciapeneo" == "openaichatgpt"[::-1]
```

<div class="cell-output cell-output-display">

```text
False
```

</div>

The start is right, but the word ends in `peneo` where it should end in `nepo`. The model reads its text as **tokens**, which are mostly words and pieces of words, not single letters. Reversing a string is also not something it sees often in its training data.

## Create the assistant <span id="creating-an-assistant"></span>

Python reverses a string without mistakes, so we give the job to a function.

```python
def reverse_string(string):
    return string[::-1]
```

The model never sees this code. It sees a description of the function as a JSON schema: its name, and the parameters with their types.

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

The model will answer with the name of a function, which is only text. This dictionary maps the name to the real function. The block after it makes the client again; the one from before would do as well.

```python
available_functions = {
    "reverse_string": reverse_string
}
```

```python
from openai import OpenAI
client = OpenAI()
```

Now we create the assistant with a name, instructions, the list of tools and a model.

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

The same object is easier to read as JSON:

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

The assistant is stored at OpenAI, and we refer to it by its `id` from now on. The `description` of the function is `null` because we didn’t write one. The name `reverse_string` says enough here. With several functions, a description helps the model to choose.

## The first question: no function needed

### Open a thread <span id="thread"></span>

A new thread is empty. It knows nothing about our assistant.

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

### Add a message <span id="add-a-message-to-a-thread"></span>

The first question has nothing to do with reversing strings, so we can watch a run that doesn’t need us.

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

The thread now holds this one message.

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

Nobody has answered yet. A message waits in the thread until a run reads it.

### Start a run and wait

The run brings the assistant and the thread together.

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

The status is `queued`, and `started_at` is still empty. `expires_at` is 600 seconds after `created_at`, the ten minutes we mentioned above.

To see how the run is doing, we retrieve it again.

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

It is `in_progress` now. We put the same call in a loop that looks every two seconds, for as long as the run is waiting or working.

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

`required_action` is `None`: the model had the function and didn’t ask for it. `completed_at` is 32 seconds after `created_at`.

The answer isn’t in the run. It is a new message in the thread, and the newest message comes first in the list.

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

The explanation is fine, but the last example contradicts it. Its `else` prints that a `break` stopped the loop, and an `else` only runs when there was no `break`. So that line is never printed.

## The second question: the run needs us

Now we ask for the reversed word, in the same thread. A run works through a thread once, so a new question needs a new run. The loop is the same as before.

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

This time the loop ends with `requires_action`. The run has stopped, and it waits for us.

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

`required_action` is no longer empty. It holds the function call that the model wants:

```python
run.required_action
```

<div class="cell-output cell-output-display">

```text
RequiredAction(submit_tool_outputs=RequiredActionSubmitToolOutputs(tool_calls=[RequiredActionFunctionToolCall(id='call_aQzOoDu3V00J5lkG6zVNtdqc', function=Function(arguments='{"string":"openaichatgpt"}', name='reverse_string'), type='function')]), type='submit_tool_outputs')
```

</div>

### Read the call and run the function

[](#fig-handover) shows where each part of the call goes. The name finds our function, and the arguments go into it. We keep the `id`, because the result has to carry it back.

<figure class="figure" id="fig-handover" data-draw="assistant-calls/handover">
<figcaption>From the function call to the result, with the values of this run. Amber comes from OpenAI, and green is what we add.</figcaption>
</figure>

The arguments arrive as a string of JSON, so `json.loads` turns them into a dictionary.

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

Then we look up the function and call it.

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

That is the right answer, but so far only our own program knows it. The run hasn’t moved:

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

### Send the result back <span id="let-the-model-know-about-the-function-outputs"></span>

`submit_tool_outputs` hands the result to the run, together with the `id` of the call.

```python
run = client.beta.threads.runs.submit_tool_outputs(
    thread_id=thread.id,
    run_id=run.id,
    tool_outputs=[{"tool_call_id": tool_call.id, "output": json.dumps(output)}],
)
```

Our code only reads the first call, `tool_calls[0]`. A model can also ask for several functions at once, as in [this post with five calls in one reply](/posts/openai-parallel-function-calling-handson-tools/function_calling.html). Then collect all the results in the `tool_outputs` list before you submit it.

The run goes on from where it stopped, and we wait with the same loop.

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

[](#fig-polls) puts the two runs under each other. In the middle of the second one, nothing happens at OpenAI until our code has done its part.

<figure class="figure" id="fig-polls" data-draw="assistant-calls/polls">
<figcaption>What the loops printed. Each small box is one look at the status, with two seconds of sleep between them. When the drawing plays, one second stands for about eight. The time that our own function took was not measured.</figcaption>
</figure>

## Read the answer <span id="retrieve-the-message-from-history-and-display-the-output"></span>

The answer is in the thread again, as the newest of four messages.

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

Each reply has the `run_id` of the run that wrote it. The questions have none, because we added them ourselves.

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

The first message printed is the last answer: `tpgtahcianepo`, the same as in Python. (The saved page shows the four lines of stars together. The loop prints one after each message.)

## Delete the assistant

An assistant stays in your account until you delete it. We don’t need ours any more.

```python
response = client.beta.assistants.delete(assistant_id=assistant.id)
print(response)
```

<div class="cell-output cell-output-stdout">

```text
AssistantDeleted(id='asst_UQEBrB5fuKnzx472Sf5qWYdH', deleted=True, object='assistant.deleted')
```

</div>
