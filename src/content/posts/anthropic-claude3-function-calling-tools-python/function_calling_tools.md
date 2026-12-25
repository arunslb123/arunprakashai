---
title: "Anthropic Claude 3: Function Calling Tools in Python"
searchTitle: "Claude 3 Function Calling in Python, Step by Step"
description: "Claude 3 Opus reverses a string wrongly, so we give it a Python function. See how to describe the tool, read the call, run it and return the result."
date: 2024-03-22
updated: 2026-12-25
topic: tools
cover:
  motif: slots
  idea: "Claude asks, your code runs"
tags: ["llm","claude3","function-calling","python","anthropic"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026, and a tools package that is no longer maintained. The Claude API now supports tools directly."
---

**Ask Claude 3 Opus to reverse the string `encyclopediachatgpt` and it slips in an extra letter. Give it a one-line Python function for the job and the answer is right.** This is **function calling**: the model writes down which function it wants and with which arguments, your code runs that function, and the model answers with the result in front of it. The same exchange lets a model query a database, call an API or do a long calculation.

When we wrote this, in March 2024, the Messages API had no parameter for tools ([it came to every Claude 3 model](https://claude.com/blog/tool-use-ga) at the end of May). So we describe the function in the system prompt, in XML, and read Claude’s call out of its reply. First we go through the exchange step by step. Then we run it, and at the end we hand the same job to Anthropic’s `anthropic-tools` package.

## How the exchange works

Claude never runs anything. It can only write text, and a function call is text in a format we agreed on. That is why one question takes two requests, as [](#fig-exchange) shows: one to find out which function Claude wants, and one to give it the result.

<figure class="figure" id="fig-exchange" data-draw="claude-tools/exchange">
<figcaption>The whole exchange for one question. The function runs on your machine, between the first reply and the second request.</figcaption>
</figure>

The API doesn’t remember the first request. The second one has to carry the question, Claude’s own call and the result.

## The exchange in nine steps

Each step is a few lines of code, shown here with the string “Hello, World!”. The next sections define the helper functions and run everything with our longer string.

### Describe the function

1\. Write the function Claude may use. It can be any Python function.

```python
def reverse_string(string):
    return string[::-1]
```

2\. Describe it as a **tool**: its name, what it does, and the name, type and meaning of each parameter. Claude never sees the Python code, so this description is all it has to go on. `construct_format_tool_for_claude_prompt` turns it into XML.

```python
tool_name = "reverse_string"
tool_description = "Reverses the provided string."

parameters = [
    {
        "name": "string",
        "type": "str",
        "description": "The string to be reversed."
    }
]

tool = construct_format_tool_for_claude_prompt(tool_name, tool_description, parameters)
```

3\. Put the tool in the system prompt. `construct_tool_use_system_prompt` adds the instructions that tell Claude how to write a call.

```python
system_prompt = construct_tool_use_system_prompt([tool])
```

### Let Claude ask for it

4\. Write the user’s message as usual.

```python
reverse_message = {
    "role": "user",
    "content": "Reverse the string 'Hello, World!'"
}
```

5\. Send both to Claude. The important part is the stop sequence `</function_calls>`. Claude stops as soon as it has finished its call, before it can make up a result.

```python
function_calling_message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[reverse_message],
    system=system_prompt,
    stop_sequences=["\n\nHuman:", "\n\nAssistant", "</function_calls>"]
).content[0].text
```

### Run it

6\. Take the argument out of the reply. It stands between two tags named after the parameter.

```python
string = extract_between_tags("string", function_calling_message)[0]
```

7\. Call the function with it.

```python
reversed_string = reverse_string(string)
```

### Send the result back

8\. Wrap the result in XML too, so that Claude can tell it apart from the rest of the text.

```python
formatted_results = [{
    'tool_name': 'reverse_string',
    'tool_result': reversed_string
}]
function_results = construct_successful_function_run_injection_prompt(formatted_results)
```

9\. Add the result to what Claude had written, and send that back as the start of its own message. Claude carries on from there and writes the answer.

```python
partial_assistant_message = function_calling_message + "</function_calls>" + function_results

final_message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        reverse_message,
        {
            "role": "assistant",
            "content": partial_assistant_message
        }
    ],
    system=system_prompt
).content[0].text
```

## Set up the client and the XML helpers

Now the full version. We install the `anthropic` package, load the API key from a `.env` file and create the client.

```python
!pip install anthropic --upgrade
```

<div class="cell-output cell-output-stdout">

```text
Requirement already satisfied: anthropic in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (0.16.0)
Collecting anthropic
  Using cached anthropic-0.21.0-py3-none-any.whl (851 kB)
Requirement already satisfied: anyio<5,>=3.5.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (3.7.1)
Requirement already satisfied: distro<2,>=1.7.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (1.8.0)
Requirement already satisfied: httpx<1,>=0.23.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (0.25.0)
Requirement already satisfied: pydantic<3,>=1.9.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (2.4.2)
Requirement already satisfied: sniffio in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (1.3.0)
Requirement already satisfied: tokenizers>=0.13.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (0.14.1)
Requirement already satisfied: typing-extensions<5,>=4.7 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic) (4.8.0)
Requirement already satisfied: idna>=2.8 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anyio<5,>=3.5.0->anthropic) (3.4)
Requirement already satisfied: certifi in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from httpx<1,>=0.23.0->anthropic) (2023.7.22)
Requirement already satisfied: httpcore<0.19.0,>=0.18.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from httpx<1,>=0.23.0->anthropic) (0.18.0)
Requirement already satisfied: annotated-types>=0.4.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from pydantic<3,>=1.9.0->anthropic) (0.6.0)
Requirement already satisfied: pydantic-core==2.10.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from pydantic<3,>=1.9.0->anthropic) (2.10.1)
Requirement already satisfied: huggingface_hub<0.18,>=0.16.4 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from tokenizers>=0.13.0->anthropic) (0.17.3)
Requirement already satisfied: h11<0.15,>=0.13 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from httpcore<0.19.0,>=0.18.0->httpx<1,>=0.23.0->anthropic) (0.14.0)
Requirement already satisfied: filelock in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (3.12.4)
Requirement already satisfied: fsspec in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (2023.9.2)
Requirement already satisfied: requests in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (2.31.0)
Requirement already satisfied: tqdm>=4.42.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (4.66.1)
Requirement already satisfied: pyyaml>=5.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (6.0.1)
Requirement already satisfied: packaging>=20.9 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (23.2)
Requirement already satisfied: charset-normalizer<4,>=2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from requests->huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (3.3.0)
Requirement already satisfied: urllib3<3,>=1.21.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from requests->huggingface_hub<0.18,>=0.16.4->tokenizers>=0.13.0->anthropic) (1.26.18)
Installing collected packages: anthropic
  Attempting uninstall: anthropic
    Found existing installation: anthropic 0.16.0
    Uninstalling anthropic-0.16.0:
      Successfully uninstalled anthropic-0.16.0
Successfully installed anthropic-0.21.0
```

</div>

```python
import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
```

```python
import anthropic
import re
import json

client = anthropic.Anthropic(
    # defaults to os.environ.get("ANTHROPIC_API_KEY")
    api_key=api_key,
)
```

The next three functions build the prompt, each around the one before. The first writes one `<parameter>` block for each argument, the second puts them in a `<tool_description>`, and the third writes the system prompt around the list of tools.

```python
def construct_format_parameters_prompt(parameters):
    constructed_prompt = "\n".join(
        f"<parameter>\n<name>{parameter['name']}</name>\n<type>{parameter['type']}</type>\n<description>{parameter['description']}</description>\n</parameter>"
        for parameter in parameters
    )
    return constructed_prompt
```

```python
def construct_format_tool_for_claude_prompt(name, description, parameters):
    constructed_prompt = (
        "<tool_description>\n"
        f"<tool_name>{name}</tool_name>\n"
        "<description>\n"
        f"{description}\n"
        "</description>\n"
        "<parameters>\n"
        f"{construct_format_parameters_prompt(parameters)}\n"
        "</parameters>\n"
        "</tool_description>"
    )
    return constructed_prompt
```

```python
def construct_tool_use_system_prompt(tools):
    tool_use_system_prompt = (
        "In this environment you have access to a set of tools you can use to answer the user's question.\n"
        "\n"
        "You may call them like this:\n"
        "<function_calls>\n"
        "<invoke>\n"
        "<tool_name>$TOOL_NAME</tool_name>\n"
        "<parameters>\n"
        "<$PARAMETER_NAME>$PARAMETER_VALUE</$PARAMETER_NAME>\n"
        "...\n"
        "</parameters>\n"
        "</invoke>\n"
        "</function_calls>\n"
        "\n"
        "Here are the tools available:\n"
        "<tools>\n"
        + '\n'.join([tool for tool in tools]) +
        "\n</tools>"
    )
    return tool_use_system_prompt
```

The last helper goes the other way. It finds the text between an opening and a closing tag, and we use it to read Claude’s call.

```python
def extract_between_tags(tag: str, string: str, strip: bool = False) -> list[str]:
    ext_list = re.findall(f"<{tag}>(.+?)</{tag}>", string, re.DOTALL)
    if strip:
        ext_list = [e.strip() for e in ext_list]
    return ext_list
```

## Claude alone adds a letter

Before we give Claude the function, we check that it needs one.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user", 
            "content": "Reverse the string encyclopediachatgpt"
        },

    ]
).content[0].text
print(message)
```

<div class="cell-output cell-output-stdout">

```text
tpgtahcaidepcolcycne
```

</div>

```python
"tpgtahcaidepcolcycne" == "encyclopediachatgpt"[::-1]
```

<div class="cell-output cell-output-display">

```text
False
```

</div>

The answer looks right at a glance, but Python disagrees. [](#fig-letters) puts it next to the correct one.

<figure class="figure" id="fig-letters" data-draw="claude-tools/letters">
<figcaption>Claude’s answer without a tool, letter by letter. Everything before and after the extra c is correct.</figcaption>
</figure>

A language model doesn’t read text letter by letter. It reads [tokens](https://platform.claude.com/docs/en/about-claude/glossary), pieces that can be whole words or parts of words, so a job that goes one letter at a time is hard for it. For Python it is one line.

## Give Claude the function

This is the same function as in step 1, with its description and the finished system prompt.

```python
def reverse_string(string):
    return string[::-1]
```

```python
tool_name = "reverse_string"
tool_description = "Reverses the provided string."

parameters = [
    {
        "name": "string",
        "type": "str",
        "description": "The string to be reversed."
    }
]

tool = construct_format_tool_for_claude_prompt(tool_name, tool_description, parameters)
system_prompt = construct_tool_use_system_prompt([tool])
```

It helps to print what the helpers made. This is the tool as Claude sees it:

```python
print(tool)
```

<div class="cell-output cell-output-stdout">

```text
<tool_description>
<tool_name>reverse_string</tool_name>
<description>
Reverses the provided string.
</description>
<parameters>
<parameter>
<name>string</name>
<type>str</type>
<description>The string to be reversed.</description>
</parameter>
</parameters>
</tool_description>
```

</div>

And this is the whole system prompt. The first part shows Claude the shape of a call, with `$TOOL_NAME` and `$PARAMETER_NAME` as blanks to fill in.

```python
print(system_prompt)
```

<div class="cell-output cell-output-stdout">

```text
In this environment you have access to a set of tools you can use to answer the user's question.

You may call them like this:
<function_calls>
<invoke>
<tool_name>$TOOL_NAME</tool_name>
<parameters>
<$PARAMETER_NAME>$PARAMETER_VALUE</$PARAMETER_NAME>
...
</parameters>
</invoke>
</function_calls>

Here are the tools available:
<tools>
<tool_description>
<tool_name>reverse_string</tool_name>
<description>
Reverses the provided string.
</description>
<parameters>
<parameter>
<name>string</name>
<type>str</type>
<description>The string to be reversed.</description>
</parameter>
</parameters>
</tool_description>
</tools>
```

</div>

### Claude writes the call

We send the same question as before, now with the system prompt.

```python
reverse_message = {
    "role": "user",
    "content": "Reverse the string encyclopediachatgpt"
}
```

```python
function_calling_message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[reverse_message],
    system=system_prompt,
    stop_sequences=["\n\nHuman:", "\n\nAssistant", "</function_calls>"]
).content[0].text

print(function_calling_message)
```

<div class="cell-output cell-output-stdout">

```text
Okay, let's reverse the string "encyclopediachatgpt" using the reverse_string tool:

<function_calls>
<invoke>
<tool_name>reverse_string</tool_name>
<parameters>
<string>encyclopediachatgpt</string>
</parameters>
</invoke>
```

</div>

Claude filled in the blanks: `reverse_string` as the tool and our string as its argument. The closing `</function_calls>` is missing because it is our stop sequence, and the API doesn’t return the sequence it stopped at.

### We run it and write the result

We read the argument, run the function, and write the result in a `<function_results>` block. The `<stdout>` tag holds what the function gave back.

```python
string = extract_between_tags("string", function_calling_message)[0]
reversed_string = reverse_string(string)
```

```python
def construct_successful_function_run_injection_prompt(invoke_results):
    constructed_prompt = (
        "<function_results>\n"
        + '\n'.join(
            f"<result>\n<tool_name>{res['tool_name']}</tool_name>\n<stdout>\n{res['tool_result']}\n</stdout>\n</result>" 
            for res in invoke_results
        ) + "\n</function_results>"
    )
    
    return constructed_prompt
```

```python
formatted_results = [{
    'tool_name': 'reverse_string',
    'tool_result': reversed_string
}]
function_results = construct_successful_function_run_injection_prompt(formatted_results)
```

```python
print(function_results)
```

<div class="cell-output cell-output-stdout">

```text
<function_results>
<result>
<tool_name>reverse_string</tool_name>
<stdout>
tpgtahcaidepolcycne
</stdout>
</result>
</function_results>
```

</div>

### Claude finishes its own message

The last step is the odd one. We don’t send the result as a new message from the user. We glue it to Claude’s unfinished message, so that one message has two authors, as in [](#fig-turn). To Claude it reads as if it had called the function and seen the output.

<figure class="figure" id="fig-turn" data-draw="claude-tools/turn">
<figcaption>The assistant message at the end of the exchange. Parts 1 and 2 go into the second request. Part 3 is Claude’s reply to it.</figcaption>
</figure>

In the code, `partial_assistant_message` holds parts 1 and 2. It also puts back the closing tag that the stop sequence took away.

```python
partial_assistant_message = function_calling_message + "</function_calls>" + function_results

final_message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        reverse_message,
        {
            "role": "assistant",
            "content": partial_assistant_message
        }
    ],
    system=system_prompt
).content[0].text

print(partial_assistant_message + final_message)
```

<div class="cell-output cell-output-stdout">

```text
Okay, let's reverse the string "encyclopediachatgpt" using the reverse_string tool:

<function_calls>
<invoke>
<tool_name>reverse_string</tool_name>
<parameters>
<string>encyclopediachatgpt</string>
</parameters>
</invoke>
</function_calls><function_results>
<result>
<tool_name>reverse_string</tool_name>
<stdout>
tpgtahcaidepolcycne
</stdout>
</result>
</function_results>

"encyclopediachatgpt" reversed is "tpgtahcaidepolcycne".
```

</div>

The reply itself is only the last sentence, and this time the string is right.

```python
print(final_message)
```

<div class="cell-output cell-output-stdout">

```text

"encyclopediachatgpt" reversed is "tpgtahcaidepolcycne".
```

</div>

## Let a package run the loop <span id="another-approach"></span><span id="tools"></span>

We wrote the XML, looked for the tags and sent the second request ourselves. Anthropic’s `anthropic-tools` package does all of that in a class called `ToolUser`. The conversation is a list of messages, and there are two new kinds next to `user` and `assistant`. A `tool_inputs` message is Claude asking for a function, and a `tool_outputs` message is what the function returned.

`ToolUser` has two modes. They differ in who runs the function, as [](#fig-modes) shows.

<figure class="figure" id="fig-modes" data-draw="claude-tools/modes">
<figcaption>The same four steps in both modes. Only the third one moves. If Claude needs another function after that, steps two and three repeat.</figcaption>
</figure>

Automatic mode is simpler. Manual mode takes more code, and gives you a place to check what Claude asked for before anything runs ([](#table-modes)).

|  | Automatic | Manual |
| --- | --- | --- |
| Who runs the function | `ToolUser` | your code |
| What `use_tools` returns | the final answer | Claude’s next message, which is a request or the answer |
| Good for | the least code | checking arguments and handling errors your own way |

*Table: The two modes of `ToolUser`, set with `execution_mode`. {#table-modes}*

### Install the package <span id="anthropic-tools-installation"></span>

We clone the repository, install its requirements and copy the package folder next to the notebook. The requirements ask for version 0.16.0 of `anthropic`, older than the one we installed above.

```python
!git clone https://github.com/anthropics/anthropic-tools.git
!cd anthropic-tools && pip install -r requirements.txt
!cd anthropic-tools && cp -r tool_use_package ../
```

<div class="cell-output cell-output-stdout">

```text
Cloning into 'anthropic-tools'...
remote: Enumerating objects: 478, done.
remote: Counting objects: 100% (52/52), done.
remote: Compressing objects: 100% (21/21), done.
remote: Total 478 (delta 35), reused 31 (delta 31), pack-reused 426
Receiving objects: 100% (478/478), 1.94 MiB | 5.31 MiB/s, done.
Resolving deltas: 100% (343/343), done.
Requirement already satisfied: aiohttp==3.8.6 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 1)) (3.8.6)
Requirement already satisfied: aiosignal==1.3.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 2)) (1.3.1)
Requirement already satisfied: annotated-types==0.6.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 3)) (0.6.0)
Requirement already satisfied: anthropic==0.16.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 4)) (0.16.0)
Requirement already satisfied: anthropic-bedrock==0.8.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 5)) (0.8.0)
Requirement already satisfied: anyio==3.7.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 6)) (3.7.1)
Requirement already satisfied: async-timeout==4.0.3 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 7)) (4.0.3)
Requirement already satisfied: attrs==23.1.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 8)) (23.1.0)
Requirement already satisfied: beautifulsoup4==4.12.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 9)) (4.12.2)
Requirement already satisfied: certifi==2023.7.22 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 10)) (2023.7.22)
Requirement already satisfied: charset-normalizer==3.3.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 11)) (3.3.0)
Requirement already satisfied: dataclasses==0.6 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 12)) (0.6)
Requirement already satisfied: distro==1.8.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 13)) (1.8.0)
Requirement already satisfied: dnspython==2.4.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 14)) (2.4.2)
Requirement already satisfied: elastic-transport==8.4.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 15)) (8.4.1)
Requirement already satisfied: elasticsearch==8.10.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 16)) (8.10.1)
Requirement already satisfied: exceptiongroup==1.1.3 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 17)) (1.1.3)
Requirement already satisfied: filelock==3.12.4 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 18)) (3.12.4)
Requirement already satisfied: frozenlist==1.4.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 19)) (1.4.0)
Requirement already satisfied: fsspec==2023.9.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 20)) (2023.9.2)
Requirement already satisfied: h11==0.14.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 21)) (0.14.0)
Requirement already satisfied: httpcore==0.18.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 22)) (0.18.0)
Requirement already satisfied: httpx==0.25.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 23)) (0.25.0)
Requirement already satisfied: huggingface-hub==0.17.3 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 24)) (0.17.3)
Requirement already satisfied: idna==3.4 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 25)) (3.4)
Requirement already satisfied: install==1.3.5 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 26)) (1.3.5)
Requirement already satisfied: loguru==0.7.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 27)) (0.7.2)
Requirement already satisfied: more-itertools==10.1.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 28)) (10.1.0)
Requirement already satisfied: multidict==6.0.4 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 29)) (6.0.4)
Requirement already satisfied: numpy==1.26.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 30)) (1.26.1)
Requirement already satisfied: packaging==23.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 31)) (23.2)
Requirement already satisfied: pinecone-client==2.2.4 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 32)) (2.2.4)
Requirement already satisfied: pydantic==2.4.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 33)) (2.4.2)
Requirement already satisfied: pydantic_core==2.10.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 34)) (2.10.1)
Requirement already satisfied: python-dateutil==2.8.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 35)) (2.8.2)
Requirement already satisfied: PyYAML==6.0.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 36)) (6.0.1)
Requirement already satisfied: requests==2.31.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 37)) (2.31.0)
Requirement already satisfied: six==1.16.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 38)) (1.16.0)
Requirement already satisfied: sniffio==1.3.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 39)) (1.3.0)
Requirement already satisfied: soupsieve==2.5 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 40)) (2.5)
Requirement already satisfied: tenacity==8.2.3 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 41)) (8.2.3)
Requirement already satisfied: tokenizers==0.14.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 42)) (0.14.1)
Requirement already satisfied: tqdm==4.66.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 43)) (4.66.1)
Requirement already satisfied: typing_extensions==4.8.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 44)) (4.8.0)
Requirement already satisfied: urllib3==1.26.18 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 45)) (1.26.18)
Requirement already satisfied: wikipedia==1.4.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 46)) (1.4.0)
Requirement already satisfied: yarl==1.9.2 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from -r requirements.txt (line 47)) (1.9.2)
Requirement already satisfied: boto3>=1.28.57 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic-bedrock==0.8.0->-r requirements.txt (line 5)) (1.28.58)
Requirement already satisfied: botocore>=1.31.57 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from anthropic-bedrock==0.8.0->-r requirements.txt (line 5)) (1.31.58)
Requirement already satisfied: jmespath<2.0.0,>=0.7.1 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from boto3>=1.28.57->anthropic-bedrock==0.8.0->-r requirements.txt (line 5)) (1.0.1)
Requirement already satisfied: s3transfer<0.8.0,>=0.7.0 in ~/opt/anaconda3/envs/gpt/lib/python3.11/site-packages (from boto3>=1.28.57->anthropic-bedrock==0.8.0->-r requirements.txt (line 5)) (0.7.0)
```

</div>

### Automatic mode <span id="tools-with-execution-mode-automatic"></span>

A tool is now a class that inherits from `BaseTool`, and the function goes into its `use_tool` method. The name, description and parameters are the same three things as before.

```python
import requests

from tool_use_package.tools.base_tool import BaseTool
from tool_use_package.tool_user import ToolUser
```

```python
class StringReversalTool(BaseTool):
    """Reverses a given string."""

    def use_tool(self, string: str):
        """Reverses the characters in the given string."""
        reversed_string = string[::-1]
        return {"reversed_string": reversed_string}
```

```python
tool_name = "reverse_string"
tool_description = """The reverse_string tool will return the reversed version of the given string."""
tool_parameters = [
    {"name": "string", "type": "str", "description": "The string to be reversed."}
]
```

```python
string_reversal_tool = StringReversalTool(tool_name, tool_description, tool_parameters)
```

We pass the tool to a `ToolUser`, and one call does the whole exchange.

```python
# Pass the tool instance into the ToolUser
tool_user = ToolUser([string_reversal_tool])
```

```python
# Call the tool_user with a prompt to get a version of Claude that can use your tools!
messages = [{"role": "user", "content": "Reverse the string 'encyclopeida'"}]
print(tool_user.use_tools(messages, execution_mode='automatic'))
```

<div class="cell-output cell-output-stdout">

```text

So the reversed string is: 
adiepolcycne
```

</div>

The word in this question is misspelled, and the function reversed it exactly as it was written.

### Manual mode <span id="tools-with-execution-mode-manual"></span>

In manual mode we need a function that decides what to do with each message from Claude. `handle_manual_claude_res` looks at the message’s role. If it is `assistant`, Claude is done and the next move is the user’s. If it is `tool_inputs`, the function finds the tool, runs it, adds a `tool_outputs` message and says that Claude should go again. The branch for a tool that doesn’t exist is a good example of what manual mode is for: Claude gets an error message it can react to.

```python
# Define the function to handle manual Claude responses
def handle_manual_claude_res(messages, claude_res, tool_user):
    """
    - messages does not include claude_res
    - tool_user should be the ToolUser instance you have been using for previous messages
    """
    # Append Claude's response to messages.
    messages.append(claude_res)
    
    if claude_res['role'] == "assistant":
        # If the message is not trying to use a tool we should not automatically respond to Claude, and instead we should ask the user for input.
        return {"next_action": "user_input", "messages": messages}
    elif claude_res['role'] == "tool_inputs":
        # If the message is trying to use a tool we should parse the tool and arguments, use the tool, create the tool_outputs message with the results, and append that message to messages.
        tool_outputs = []
        for tool_input in claude_res['tool_inputs']:
            tool = next((t for t in tool_user.tools if t.name == tool_input['tool_name']), None)
            if tool is None:
                messages.append({"role": "tool_outputs", "tool_outputs": None, "tool_error": f"No tool named <tool_name>{tool_input['tool_name']}</tool_name> available."})
                return {"next_action": "auto_respond", "messages": messages}

            tool_result = tool.use_tool(**tool_input['tool_arguments'])
            tool_outputs.append({"tool_name": tool_input['tool_name'], "tool_result": tool_result})
        
        messages.append({"role": "tool_outputs", "tool_outputs": tool_outputs, "tool_error": None})
        return {"next_action": "auto_respond", "messages": messages}
    else:
        raise ValueError(f"Provided role should be assistant or tool_inputs, got {claude_res['role']}")
```

```python
# Call the tool_user with a prompt to get a version of Claude that can use your tools!
user_message = {"role": "user", "content": "Reverse the string 'encyclopeida'"}
messages = [user_message]
```

The loop calls Claude until the next move is the user’s, which means that the last message is an answer.

```python
while True:
    claude_res = tool_user.use_tools(messages, execution_mode='manual')
    result = handle_manual_claude_res(messages, claude_res, tool_user)
    messages = result['messages']

    if result['next_action'] == 'user_input':
        print(claude_res['content'])
        break
    elif result['next_action'] == 'auto_respond':
        continue
```

<div class="cell-output cell-output-stdout">

```text

So the reversed string is "adiepolcycne".

Therefore, the string "encyclopeida" reversed is "adiepolcycne".
```

</div>

With one function call the loop goes round twice: once for the call and once for the answer.
