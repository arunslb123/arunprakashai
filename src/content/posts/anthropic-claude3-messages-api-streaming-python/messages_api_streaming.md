---
title: "Anthropic Claude 3: Messages API with Streaming"
searchTitle: "Claude 3 Streaming in Python with the Anthropic API"
description: "Print Claude 3’s answer as it is written instead of waiting about 22 seconds for all of it. Python code, plus the order in which stream events arrive."
date: 2024-03-22
updated: 2026-12-25
topic: api
cover:
  motif: stream
  idea: "Words arrive as they are made"
tags: ["llm","claude3","messages-api","anthropic","server-sent events","SSE","sdk","conversational"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026. To run it today, use a current model, remove the temperature setting and pick out the text block by its type."
---

**To print Claude 3’s answer while it is still being written, call `client.messages.stream()` instead of `client.messages.create()` and loop over `stream.text_stream`.** Without streaming, a list of ten places to visit in Sydney took about 22 seconds, and nothing showed until the end. With streaming, the words appear as Claude writes them.

Below, we ask the same question both ways. Then we look inside the stream: which events the API sends, and what else the Python object can do with them.

## What streaming changes

Claude writes an answer piece by piece in both cases. `create()` waits until the last piece is there and returns the finished message. `stream()` passes each piece on as soon as it arrives, as [](#fig-wait) shows. Claude doesn’t write any faster, but you can read along.

<figure class="figure" id="fig-wait" data-draw="streaming/wait">
<figcaption>Each box is one of the ten places in the answer. When it plays, one second stands for about four. We timed only the first call, so the second row shows the order of things and not their times.</figcaption>
</figure>

This is worth it when a person is waiting for the answer. When only your code reads it, for example to [parse JSON](/posts/anthropic-claude3-messages-api-json-mode/messages_api_json.html), the code usually needs the whole text anyway, and `create()` is simpler.

## Set up the client

Install the `anthropic` package, keep your key in a `.env` file as `ANTHROPIC_API_KEY`, and create the client.

```python
# !pip install anthropic --upgrade
```

```python
import os
from dotenv import load_dotenv

load_dotenv()
```

<div class="cell-output cell-output-display">

```text
True
```

</div>

```python
api_key = os.getenv("ANTHROPIC_API_KEY")
```

```python
import anthropic

client = anthropic.Anthropic(
    # defaults to os.environ.get("ANTHROPIC_API_KEY")
    api_key=api_key,
)
```

## Without streaming

First the ordinary call. The program stops at this line until the whole answer is there.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    temperature=0.0,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top places to visit in Sydney"}
    ]
)

print(message.content)
```

<div class="cell-output cell-output-stdout">

```text
[ContentBlock(text="Here are some of the top places to visit in Sydney, Australia:\n\n1. Sydney Opera House - This iconic building is a UNESCO World Heritage site and a must-see attraction.\n\n2. Sydney Harbour Bridge - Take a walk across the bridge or participate in a guided climb for stunning views of the city and harbor.\n\n3. Bondi Beach - One of Australia's most famous beaches, known for its golden sand, surfing, and vibrant beach culture.\n\n4. The Rocks - A historic neighborhood with cobblestone streets, colonial buildings, museums, and markets.\n\n5. Darling Harbour - A waterfront precinct with restaurants, shops, and attractions like the SEA LIFE Sydney Aquarium and the Australian National Maritime Museum.\n\n6. Royal Botanic Garden Sydney - A beautiful park featuring diverse plant collections, harbor views, and a colony of flying foxes.\n\n7. Taronga Zoo - Located on the shores of Sydney Harbour, this zoo is home to a wide variety of native Australian and exotic animals.\n\n8. Manly Beach - Take a ferry from Circular Quay to Manly to enjoy the beach, walk along the Manly Corso, and visit the Manly SEA LIFE Sanctuary.\n\n9. Queen Victoria Building (QVB) - A historic shopping center with intricate Romanesque architecture and high-end boutiques.\n\n10. Blue Mountains National Park - Located about 1.5 hours from Sydney, this stunning park offers hiking trails, waterfalls, and the famous Three Sisters rock formation.", type='text')]
```

</div>

The text is in `message.content[0].text`. We show it as Markdown, which is easier to read.

```python
from IPython.display import display, HTML, Markdown
```

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are some of the top places to visit in Sydney, Australia:

1.  Sydney Opera House - This iconic building is a UNESCO World Heritage site and a must-see attraction.

2.  Sydney Harbour Bridge - Take a walk across the bridge or participate in a guided climb for stunning views of the city and harbor.

3.  Bondi Beach - One of Australia’s most famous beaches, known for its golden sand, surfing, and vibrant beach culture.

4.  The Rocks - A historic neighborhood with cobblestone streets, colonial buildings, museums, and markets.

5.  Darling Harbour - A waterfront precinct with restaurants, shops, and attractions like the SEA LIFE Sydney Aquarium and the Australian National Maritime Museum.

6.  Royal Botanic Garden Sydney - A beautiful park featuring diverse plant collections, harbor views, and a colony of flying foxes.

7.  Taronga Zoo - Located on the shores of Sydney Harbour, this zoo is home to a wide variety of native Australian and exotic animals.

8.  Manly Beach - Take a ferry from Circular Quay to Manly to enjoy the beach, walk along the Manly Corso, and visit the Manly SEA LIFE Sanctuary.

9.  Queen Victoria Building (QVB) - A historic shopping center with intricate Romanesque architecture and high-end boutiques.

10. Blue Mountains National Park - Located about 1.5 hours from Sydney, this stunning park offers hiking trails, waterfalls, and the famous Three Sisters rock formation.

</div>

This call took about 22 seconds.

## With streaming

`stream()` takes the same arguments as `create()`. The `with` block closes the connection at the end, and `text_stream` gives the loop one piece of text at a time. `end=""` keeps `print` from starting a new line after every piece, and `flush=True` puts each piece on the screen at once.

```python
with client.messages.stream(
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Top places to visit in Sydney"}
    ],
    model="claude-3-opus-20240229",
) as stream:
  for text in stream.text_stream:
      print(text, end="", flush=True)
```

<div class="cell-output cell-output-stdout">

```text
Here are some of the top places to visit in Sydney, Australia:

1. Sydney Opera House - This iconic building is a UNESCO World Heritage site and a must-see attraction.

2. Sydney Harbour Bridge - Climb the bridge for stunning views of the city or walk across it for free.

3. Bondi Beach - One of Australia's most famous beaches, known for its surf, sand, and cafes.

4. The Rocks - A historic neighborhood with cobblestone streets, markets, and museums.

5. Royal Botanic Garden Sydney - A beautiful park with stunning views of the harbor and city skyline.

6. Taronga Zoo - A world-class zoo with a wide variety of animals and stunning views of the city.

7. Darling Harbour - A waterfront precinct with restaurants, bars, and entertainment venues.

8. Sydney Tower Eye - The tallest structure in Sydney, offering panoramic views of the city.

9. Manly Beach - A popular beach town that can be reached by ferry from Circular Quay.

10. Blue Mountains National Park - A stunning national park with hiking trails, waterfalls, and scenic lookouts, located just outside the city.

These are just a few of the many attractions Sydney has to offer. The city is also known for its diverse food scene, vibrant nightlife, and cultural events throughout the year.
```

</div>

The saved output shows only the finished text. While the code runs, it appears bit by bit.

The list is a little different from the first one. The question is the same, but this call has no system prompt and leaves out `temperature=0.0`.

## Which events make up a stream

The API sends a stream as **server-sent events** (SSE), which are small messages that arrive one after another over the same connection. Each event has a name, which says what kind of event it is, and some data in JSON. `text_stream` hides the events and keeps only the text inside them ([](#fig-events)).

<figure class="figure" id="fig-events" data-draw="streaming/events">
<figcaption>The events of one answer, from top to bottom. We made up where the text is cut; the real pieces vary in length.</figcaption>
</figure>

They always come in this order:

1. `message_start` opens the stream. It carries a `Message` object whose `content` is still empty.
2. The content blocks follow, one after another. Each begins with `content_block_start`, gets its content from one or more `content_block_delta` events and ends with `content_block_stop`. Its `index` is its place in the `content` list of the final message.
3. `message_delta` comes once or more. It changes the message as a whole, for example by setting its `stop_reason`.
4. `message_stop` says that the message is complete.

Anthropic’s [page on streaming](https://platform.claude.com/docs/en/build-with-claude/streaming) adds two events that can turn up anywhere in between: `ping`, which you can ignore, and `error`. To see the events of your own request, loop over the stream itself with `for event in stream` and print `event.type`. Newer versions of the Python package add some events of their own there, such as `text`.

### How the message fills up

While the events arrive, the SDK puts them together into one message ([](#fig-build)). `current_message_snapshot` shows it at any moment.

<figure class="figure" id="fig-build" data-draw="streaming/build">
<figcaption>The same message at four moments. <code>"end_turn"</code> means that Claude finished on its own.</figcaption>
</figure>

After the last event, `get_final_message()` returns the message in the same form as `create()` does. So you can print the text while it arrives and still check at the end why Claude stopped.

## What the stream object offers

In Python, all of this is behind the variable `stream`. Its type is `MessageStream`.

```python
type(stream)
```

<div class="cell-output cell-output-display">

```text
anthropic.lib.streaming._messages.MessageStream
```

</div>

This line lists what is on it. It leaves out the names that start with an underscore, which are for the SDK’s own use.

```python
[f for f in dir(stream) if not f.startswith("_")]
```

<div class="cell-output cell-output-display">

```text
['close',
 'current_message_snapshot',
 'get_final_message',
 'get_final_text',
 'on_content_block',
 'on_end',
 'on_exception',
 'on_message',
 'on_stream_event',
 'on_text',
 'on_timeout',
 'response',
 'text_stream',
 'until_done']
```

</div>

[](#table-names) sorts those names by what they are for.

<figure class="figure tabular" id="table-names">
<table>
<colgroup><col style="width: 44%"><col></colgroup>
<thead><tr><th>Name</th><th>What it does</th></tr></thead>
<tbody>
<tr><td><code>text_<wbr>stream</code></td><td>Gives you the text, one piece at a time</td></tr>
<tr><td><code>current_<wbr>message_<wbr>snapshot</code></td><td>Holds the message as far as it has arrived</td></tr>
<tr><td><code>get_<wbr>final_<wbr>message()</code><br><code>get_<wbr>final_<wbr>text()</code></td><td>Wait for the end, then return the whole message or just its text</td></tr>
<tr><td><code>until_<wbr>done()</code></td><td>Waits for the end and returns nothing</td></tr>
<tr><td><code>on_<wbr>text()</code><br><code>on_<wbr>content_<wbr>block()</code><br><code>on_<wbr>message()</code><br><code>on_<wbr>stream_<wbr>event()</code></td><td>Functions of your own that run for each piece of text, each finished block, the finished message, or every event</td></tr>
<tr><td><code>on_<wbr>end()</code><br><code>on_<wbr>exception()</code><br><code>on_<wbr>timeout()</code></td><td>Functions of your own that run when the stream ends, fails or takes too long</td></tr>
<tr><td><code>close()</code></td><td>Stops the stream early</td></tr>
<tr><td><code>response</code></td><td>The HTTP response underneath</td></tr>
</tbody>
</table>
<figcaption>What the names are for, from the <a href="https://github.com/anthropics/anthropic-sdk-python/blob/v0.21.3/helpers.md">notes</a> and the <a href="https://github.com/anthropics/anthropic-sdk-python/blob/v0.21.3/src/anthropic/lib/streaming/_messages.py">code</a> of the Python SDK of March 2024. Version 0.28.0, of May 2024, <a href="https://github.com/anthropics/anthropic-sdk-python/blob/main/CHANGELOG.md">removed</a> the names that start with <code>on_</code>.</figcaption>
</figure>
