---
title: "Anthropic Claude 3: Messages API with Multimodal Input"
searchTitle: "Claude 3 Messages API in Python: Parameters Explained"
description: "Call Claude 3 Opus and Sonnet with the Messages API in Python, and see what max_tokens, stop_sequences, temperature, top_p and top_k do to the answers."
date: 2024-03-22
updated: 2026-12-25
topic: api
cover:
  motif: bubbles
  idea: "Every call resends the chat"
tags: ["llm","claude3","messages-api","anthropic","system prompt","images","multi-turn conversations"]
note: "The code uses Claude 3 Opus and Claude 3 Sonnet, which Anthropic has retired. The newest Claude models also no longer accept the temperature, top_p and top_k settings shown here, or an answer that you begin yourself."
---

**To call Claude 3 from Python, pass a list of messages to `client.messages.create()` and read the answer from `message.content[0].text`.** The same function works for all three Claude 3 models. It takes text and pictures, and it can carry on a conversation.

We start with what goes into a call and what comes back, and ask Opus and Sonnet the same question. Then we look at the list of messages, and at the settings that decide when an answer stops and how Claude picks its words.

Three shorter posts go further: [streaming](/posts/anthropic-claude3-messages-api-streaming-python/messages_api_streaming.html), [images](/posts/anthropic-claude3-messages-images-claude/messages_api_images.html) and [JSON output](/posts/anthropic-claude3-messages-api-json-mode/messages_api_json.html).

## What goes in and what comes back

[](#fig-call) shows the first call in this post. You name a model, choose a few settings and pass your `messages`. What comes back is a message too. Its role is always `assistant`, and its `content` holds the answer.

<figure class="figure" id="fig-call" data-draw="messages/call">
<figcaption>One request and its answer. Violet is what you write, and green is what Claude writes.</figcaption>
</figure>

`content` is a list, because a message can have several blocks. This answer has one, so its text is at `message.content[0].text`.

Lengths are counted in **tokens**, which are pieces of text about as long as a short word. [](#table-settings) lists the settings that we use. Only the first three are required.

<figure class="figure tabular" id="table-settings">
<table>
<colgroup><col style="width: 8.75rem"><col></colgroup>
<thead><tr><th>Setting</th><th>What it does</th></tr></thead>
<tbody>
<tr><td><code>model</code></td><td>Names the model that answers</td></tr>
<tr><td><code>messages</code></td><td>Holds the conversation so far</td></tr>
<tr><td><code>max_tokens</code></td><td>Limits the length of the answer</td></tr>
<tr><td><code>system</code></td><td>Tells Claude what role to play</td></tr>
<tr><td><code>stop_sequences</code></td><td>Ends the answer when Claude writes one of these texts</td></tr>
<tr><td><code>temperature</code></td><td>Sets how much chance there is in the choice of tokens</td></tr>
<tr><td><code>top_p</code></td><td>Keeps only the likeliest tokens, up to a total probability</td></tr>
<tr><td><code>top_k</code></td><td>Keeps only the likeliest tokens, up to a fixed number</td></tr>
</tbody>
</table>
<figcaption>The settings in this post. All of them are arguments of <code>create()</code>.</figcaption>
</figure>

## Set up the client <span id="installation"></span>

Install Anthropic’s Python package, then load the API key from a `.env` file. That way the key is not in the code.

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

## Ask Claude 3 Opus <span id="messages-api"></span>

This creates the client and sends the request from [](#fig-call).

```python
import anthropic

client = anthropic.Anthropic(
    # defaults to os.environ.get("ANTHROPIC_API_KEY")
    api_key=api_key,
)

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
[ContentBlock(text="Here are some of the top places to visit in Sydney, Australia:\n\n1. Sydney Opera House - This iconic building is a UNESCO World Heritage site and a must-see attraction.\n\n2. Sydney Harbour Bridge - Take a walk across the bridge or participate in a guided climb for stunning views of the city and harbor.\n\n3. Bondi Beach - One of Australia's most famous beaches, known for its golden sand, surfing, and vibrant beach culture.\n\n4. The Rocks - A historic neighborhood with cobblestone streets, museums, galleries, and markets.\n\n5. Darling Harbour - A waterfront precinct with restaurants, shops, and attractions like the SEA LIFE Sydney Aquarium and the Australian National Maritime Museum.\n\n6. Royal Botanic Garden Sydney - A beautiful oasis in the heart of the city, with diverse plant collections and stunning harbor views.\n\n7. Taronga Zoo - Located on the shores of Sydney Harbour, this zoo is home to a wide variety of native Australian and exotic animals.\n\n8. Queen Victoria Building (QVB) - A historic shopping center with over 200 high-end stores, cafes, and restaurants.\n\n9. Manly Beach - Take a ferry from Circular Quay to Manly for a day of swimming, sunbathing, and exploring the charming beachside town.\n\n10. Blue Mountains National Park - Located just outside Sydney, this stunning park offers hiking trails, waterfalls, and the famous Three Sisters rock formation.", type='text')]
```

</div>

`message.content` is a list with one `ContentBlock` in it. Its text has `\n` for each new line, so we display it as Markdown.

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

4.  The Rocks - A historic neighborhood with cobblestone streets, museums, galleries, and markets.

5.  Darling Harbour - A waterfront precinct with restaurants, shops, and attractions like the SEA LIFE Sydney Aquarium and the Australian National Maritime Museum.

6.  Royal Botanic Garden Sydney - A beautiful oasis in the heart of the city, with diverse plant collections and stunning harbor views.

7.  Taronga Zoo - Located on the shores of Sydney Harbour, this zoo is home to a wide variety of native Australian and exotic animals.

8.  Queen Victoria Building (QVB) - A historic shopping center with over 200 high-end stores, cafes, and restaurants.

9.  Manly Beach - Take a ferry from Circular Quay to Manly for a day of swimming, sunbathing, and exploring the charming beachside town.

10. Blue Mountains National Park - Located just outside Sydney, this stunning park offers hiking trails, waterfalls, and the famous Three Sisters rock formation.

</div>

## Ask Claude 3 Sonnet the same question <span id="claude-3-sonnet"></span>

To ask another model, change the name and nothing else. [](#fig-names) has the names from Anthropic’s documentation. Haiku was not out yet when this picture was taken.

![Model names: Claude 3 Opus is claude-3-opus-20240229, Claude 3 Sonnet is claude-3-sonnet-20240229 and Claude 3 Haiku is coming soon](./cell-10-1-image.png)

*The names to use for `model`. The date at the end fixes the version, so your program stays on the same model when a new one comes out. {#fig-names}*

```python
message = client.messages.create(
    model="claude-3-sonnet-20240229",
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
[ContentBlock(text="Here are some of the top places to visit in Sydney, Australia:\n\n1. Sydney Opera House: This iconic UNESCO World Heritage Site is a must-see with its distinctive sail-like design and excellent performances.\n\n2. Sydney Harbour Bridge: Climb to the top of this steel arch bridge for breathtaking views or just admire it from the ground.\n\n3. Bondi Beach: One of Australia's most famous beaches, known for its great surfing, coastal walk, and lively atmosphere.\n\n4. The Rocks: This historic district offers a glimpse into Sydney's past with its cobblestone streets, museums, galleries, and lively markets.\n\n5. Darling Harbour: A popular waterfront area with restaurants, shops, attractions like the SEA LIFE Sydney Aquarium and Chinese Garden of Friendship.\n\n6. Royal Botanic Garden: Sprawling gardens right next to the Sydney Opera House, perfect for a stroll or picnic.\n\n7. Taronga Zoo: This zoo set on shores of Sydney Harbour is home to Australian wildlife like kangaroos and koalas.\n\n8. Manly Beach: Catch a ferry across the harbor to this laid-back beach suburb with great surfing and scenic walks.\n\n9. Sydney Tower Eye: Get 360-degree panoramic views from the observation deck of this tall tower.\n\n10. The Grounds of Alexandria: A charming outdoor precinct with gardens, cafes, markets and more in an old industrial area.", type='text')]
```

</div>

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are some of the top places to visit in Sydney, Australia:

1.  Sydney Opera House: This iconic UNESCO World Heritage Site is a must-see with its distinctive sail-like design and excellent performances.

2.  Sydney Harbour Bridge: Climb to the top of this steel arch bridge for breathtaking views or just admire it from the ground.

3.  Bondi Beach: One of Australia’s most famous beaches, known for its great surfing, coastal walk, and lively atmosphere.

4.  The Rocks: This historic district offers a glimpse into Sydney’s past with its cobblestone streets, museums, galleries, and lively markets.

5.  Darling Harbour: A popular waterfront area with restaurants, shops, attractions like the SEA LIFE Sydney Aquarium and Chinese Garden of Friendship.

6.  Royal Botanic Garden: Sprawling gardens right next to the Sydney Opera House, perfect for a stroll or picnic.

7.  Taronga Zoo: This zoo set on shores of Sydney Harbour is home to Australian wildlife like kangaroos and koalas.

8.  Manly Beach: Catch a ferry across the harbor to this laid-back beach suburb with great surfing and scenic walks.

9.  Sydney Tower Eye: Get 360-degree panoramic views from the observation deck of this tall tower.

10. The Grounds of Alexandria: A charming outdoor precinct with gardens, cafes, markets and more in an old industrial area.

</div>

Both models begin with the same seven places, in the same order. Their last three differ, apart from Manly Beach.

### Which model to choose

All three models read pictures and can take in 200K tokens at once. They differ in ability, speed and price, as [](#fig-models) shows. Opus costs five times as much as Sonnet, and Sonnet costs twelve times as much as Haiku.

<div style="max-width: 22rem">

![Comparison of Claude 3 Opus, Sonnet and Haiku: strengths, speed, context window and cost](./cell-14-1-image.png)

*Anthropic’s comparison of the three models. Prices are for a million tokens, first for what the model reads and then for what it writes. {#fig-models}*

</div>

[](#fig-cost) draws the same choice as a line, from cheap and simple to expensive and able. The [model card](https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf) has the test results.

![Chart of intelligence against cost: Haiku is lowest on both, Sonnet is in the middle and Opus is highest](./cell-15-1-image.png)

*Benchmark scores against price, from Anthropic. The price axis is logarithmic, so equal steps multiply the price. {#fig-cost}*

## What goes in the messages list <span id="messages-api-parameters"></span>

Each message has a `role`, which is `"user"` or `"assistant"`, and a `content`. The first message has to come from the user, and after that the two take turns.

The API remembers nothing between calls. To go on with a conversation, you send all of it again and add your new question at the end. [](#fig-memory) shows how the list grows.

<figure class="figure" id="fig-memory" data-draw="messages/memory">
<figcaption>The <code>messages</code> list in three calls. The first three messages are from the example conversation below, shortened. You pay for every token that Claude reads, so a longer list costs more.</figcaption>
</figure>

Four examples show what the list can hold.

### One question

A single message from the user is enough.

```text
[{"role": "user", "content": "What are the top 5 must-visit places in Sydney, Australia?"}]
```

### A conversation

This is the second call in [](#fig-memory). Claude’s first answer is in the list, so it knows what the new question is about.

```text
[
  {"role": "user", "content": "I'm planning a trip to Sydney. What should I see there?"},
  {"role": "assistant", "content": "Some top attractions in Sydney include the Opera House, Bondi Beach, Harbor Bridge, Taronga Zoo, and the Royal Botanic Garden. What kind of activities interest you?"},
  {"role": "user", "content": "I love outdoor activities and beautiful views. Any recommendations?"}
]
```

### An answer that you begin

If the last message is from the assistant, Claude goes on from the point where it ends. The [JSON post](/posts/anthropic-claude3-messages-api-json-mode/messages_api_json.html) uses this to get answers that start with `{`.

```text
[
  {"role": "user", "content": "What's the best way to see the Sydney Opera House?"},
  {"role": "assistant", "content": "To get the most out of your visit to the Sydney Opera House, I recommend"}
]
```

### A picture and a question

So far `content` was a string, which is short for a list with one text block. Write the list yourself to put a picture next to the text. The [post on images](/posts/anthropic-claude3-messages-images-claude/messages_api_images.html) explains the `data` part.

```text
{"role": "user", "content": [
  {
    "type": "image", 
    "source": {
      "type": "base64",
      "media_type": "image/jpeg",
      "data": "/9j/4AAQSkZJRg..."
    }
  },
  {"type": "text", "text": "Can you identify this famous Sydney landmark in the image?"}
]}
```

## When the answer stops

Claude normally stops when its answer is complete. Two settings can end it sooner, and `message.stop_reason` says which one did ([](#fig-stops)).

<figure class="figure" id="fig-stops" data-draw="messages/stops">
<figcaption>Three answers from this post, with a box for each numbered point. We did not print <code>stop_reason</code>. Its values are from <a href="https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons">Anthropic’s documentation</a>.</figcaption>
</figure>

### max_tokens

`max_tokens` is a hard limit. The answer is not made shorter to fit; it is cut when the limit is reached. We ask Sonnet for ways to learn Python and allow 100 tokens.

```python
message = client.messages.create(
    model="claude-3-sonnet-20240229",
    max_tokens=100,
    temperature=0.0,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top resources to learn python"}
    ]
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are some of the top resources to learn Python:

1.  **Official Python Documentation**: The official Python documentation (https://docs.python.org/) is a comprehensive resource that covers everything from the basics to advanced topics. It’s a great reference for learning the language and its standard library.

2.  **Python for Everybody** (Coursera): This is a free online course offered by the University of Michigan on Coursera. It’s designed for beginners and covers the

</div>

The second point ends in the middle of a sentence. When you see this, raise `max_tokens` and ask again.

### stop_sequences

`stop_sequences` is a list of texts. As soon as Claude writes one of them, the answer ends. Here we ask for ten places and stop at `5.`, so we get four.

```python
message = client.messages.create(
    model="claude-3-sonnet-20240229",
    max_tokens=1000,
    temperature=0.0,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney"}
    ],
    stop_sequences=["5."]
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, Australia:

1.  Sydney Opera House - This iconic UNESCO World Heritage Site is a must-see with its distinctive sail-like design and excellent performances.

2.  Sydney Harbour Bridge - Climb to the top of this steel arch bridge for breathtaking views or just admire it from the ground.

3.  Bondi Beach - One of Australia’s most famous beaches, known for its great surfing, coastal walk, and lively atmosphere.

4.  The Rocks - This historic district offers a glimpse into Sydney’s past with its cobblestone streets, museums, galleries, and lively markets.

</div>

The `5.` itself is not in the answer.

## How Claude picks the next word

Claude writes one token at a time. For each one it works out how likely every possible token is, and then it draws one by chance. Three settings change that draw, and [](#fig-sampling) shows how.

<figure class="figure" id="fig-sampling" data-draw="messages/sampling">
<figcaption>Five words that could follow “Experience the”. We made up the odds and the settings to show the idea. The words that stay after <code>top_p</code> or <code>top_k</code> then share the whole 100%.</figcaption>
</figure>

To see the settings at work, we ask Opus seven times for ten places in Sydney with a slogan for each. Watch the slogan of the Opera House, which comes first in every list.

### temperature

`temperature` sets how much chance there is in the draw. It goes from 0.0 to 1.0, and the default is 1.0. A low value suits analysis and multiple-choice questions, and a high one suits creative writing. Even at 0.0 the answers are not always the same.

[Understanding OpenAI ChatCompletion Model Parameters](/posts/understanding-openai-chatcompletion-model-parameters/llm_temperature.html) shows what `temperature` and `top_p` do to the odds of each word.

We start with 0.0. This call also has a different system prompt, “You are an expert python programmer”, so the temperature is not the only thing that changes in the next one.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    temperature=0.0,
    system="You are an expert python programmer",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each place:

1.  Sydney Opera House Slogan: “Experience the iconic symbol of Australia’s cultural heart.”

2.  Sydney Harbour Bridge Slogan: “Climb to the top for breathtaking views and unforgettable memories.”

3.  Bondi Beach Slogan: “Dive into the quintessential Aussie beach lifestyle at Bondi.”

4.  Taronga Zoo Slogan: “Discover the wonders of Australian wildlife with a view like no other.”

5.  The Rocks Slogan: “Step back in time and explore the birthplace of modern Sydney.”

6.  Royal Botanic Garden Slogan: “Immerse yourself in a lush oasis in the heart of the city.”

7.  Darling Harbour Slogan: “Indulge in a vibrant waterfront playground for all ages.”

8.  Blue Mountains National Park Slogan: “Escape to a world of natural beauty and adventure, just a stone’s throw from Sydney.”

9.  Manly Beach Slogan: “Ride the waves and soak up the laid-back charm of this iconic seaside suburb.”

10. Sydney Tower Eye Slogan: “Elevate your Sydney experience with 360-degree views from the city’s highest point.”

</div>

Now with 1.0 and the travel guide.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    temperature=1.0,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each:

1.  Sydney Opera House Slogan: “Experience the heart of Sydney’s cultural scene”

2.  Sydney Harbour Bridge Slogan: “Climb to the top for unforgettable views”

3.  Bondi Beach Slogan: “Surf, sun, and sand: The ultimate Aussie beach experience”

4.  Taronga Zoo Slogan: “Discover Australia’s unique wildlife with a view”

5.  The Rocks Slogan: “Step back in time and explore Sydney’s historic heart”

6.  Royal Botanic Garden Slogan: “Escape to an oasis of tranquility in the city”

7.  Darling Harbour Slogan: “Entertainment, dining, and fun for the whole family”

8.  Blue Mountains National Park Slogan: “Immerse yourself in nature’s breathtaking beauty”

9.  Sydney Tower Eye Slogan: “See Sydney from a new perspective”

10. Manly Beach Slogan: “Take a ferry ride to paradise”

These slogans highlight the unique features and experiences each location offers, enticing visitors to explore and enjoy the best of Sydney.

</div>

### top_p

`top_p` is also called **nucleus sampling**. It sorts the tokens from the likeliest down, adds up their probabilities and drops the rest once the sum reaches `top_p`. Most of the time `temperature` is all you need. If you do use `top_p`, leave `temperature` alone.

With 0.2, very few tokens stay in the draw.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    top_p=0.2,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each:

1.  Sydney Opera House Slogan: “Experience the iconic symbol of Australia’s cultural heart”

2.  Sydney Harbour Bridge Slogan: “Climb to the top for unforgettable views of the city”

3.  Bondi Beach Slogan: “Soak up the sun, surf, and laid-back lifestyle at Australia’s most famous beach”

4.  The Rocks Slogan: “Discover Sydney’s historic heart and vibrant entertainment precinct”

5.  Taronga Zoo Slogan: “Get up close with Australia’s unique wildlife in a stunning harbourside setting”

6.  Royal Botanic Garden Slogan: “Immerse yourself in a lush oasis in the heart of the city”

7.  Darling Harbour Slogan: “Indulge in waterfront dining, entertainment, and family fun”

8.  Blue Mountains National Park Slogan: “Escape to a world of natural wonders and breathtaking landscapes”

9.  Manly Beach Slogan: “Ride the ferry to Sydney’s premier seaside destination”

10. Queen Victoria Building (QVB) Slogan: “Shop in style at Sydney’s most elegant and historic shopping arcade”

</div>

With 0.9, most of the probability stays in.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    top_p=0.9,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each place:

1.  Sydney Opera House - “Experience the iconic masterpiece that defines Sydney’s skyline.”

2.  Sydney Harbour Bridge - “Climb to the top and witness the city from a breathtaking perspective.”

3.  Bondi Beach - “Dive into the heart of Sydney’s beach culture and soak up the sun.”

4.  The Rocks - “Step back in time and explore the birthplace of modern Sydney.”

5.  Royal Botanic Garden Sydney - “Immerse yourself in a lush oasis in the heart of the city.”

6.  Taronga Zoo Sydney - “Embark on a wildlife adventure with stunning harbor views.”

7.  Darling Harbour - “Indulge in a waterfront paradise of entertainment, dining, and leisure.”

8.  Sydney Tower Eye - “Elevate your senses and take in the city’s panoramic views from above.”

9.  Manly Beach - “Escape to a coastal getaway just a ferry ride away from the city center.”

10. Museum of Contemporary Art Australia - “Discover the cutting edge of Australian and international art in a historic setting.”

</div>

### top_k

`top_k` keeps a fixed number of tokens, the K likeliest ones. It cuts off the long tail of unlikely words. Like `top_p`, it is for special cases.

With 5, Claude chooses between five tokens at each step.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    top_k=5,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each place:

1.  Sydney Opera House Slogan: “Experience the iconic symbol of Australia’s cultural heart”

2.  Sydney Harbour Bridge Slogan: “Climb to the top for breathtaking views of the city”

3.  Bondi Beach Slogan: “Surf, sun, and sand: the ultimate Aussie beach experience”

4.  Taronga Zoo Slogan: “Discover the wonders of Australian wildlife with a view”

5.  The Rocks Slogan: “Step back in time and explore Sydney’s historic heart”

6.  Royal Botanic Garden Slogan: “Immerse yourself in a green oasis in the heart of the city”

7.  Darling Harbour Slogan: “Dine, shop, and play at Sydney’s vibrant waterfront precinct”

8.  Museum of Contemporary Art Australia Slogan: “Ignite your creativity at Sydney’s cutting-edge art museum”

9.  Manly Beach Slogan: “Escape the city and embrace the laid-back beach lifestyle”

10. Blue Mountains National Park Slogan: “Adventure awaits in the rugged beauty of the Blue Mountains”

</div>

With 100, it has far more to choose from.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    top_k=100,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here are the top 10 places to visit in Sydney, along with a marketing slogan for each place:

1.  Sydney Opera House - “Experience the harmony of architecture and the arts.”

2.  Sydney Harbour Bridge - “Climb to the top for unforgettable views.”

3.  Bondi Beach - “Surf, sun, and sand: the ultimate Aussie beach experience.”

4.  Taronga Zoo - “Discover the wonders of wildlife with a view like no other.”

5.  The Rocks - “Step back in time and explore Sydney’s historic heart.”

6.  Darling Harbour - “Entertainment, dining, and adventure all in one place.”

7.  Royal Botanic Garden - “Immerse yourself in the beauty of nature in the city’s oasis.”

8.  Sydney Tower Eye - “Reach new heights and see Sydney from a different perspective.”

9.  Manly Beach - “Escape the city and embrace the laid-back beach lifestyle.”

10. Blue Mountains National Park - “Explore the rugged beauty of the great outdoors, just a stone’s throw from the city.”

</div>

### All three together <span id="putting-it-all-together"></span>

The last call sets all three, each to a value that rules out almost nothing.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1000,
    top_k=1000,
    top_p=1.0,
    temperature=1,
    system="You are an expert travel guide",
    messages=[
        {"role": "user", "content": "Top 10 places to visit in Sydney with marketing slogan for each place"}
    ],
)

display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

1.  Sydney Opera House - “Experience the iconic wonder of architecture and the arts”

2.  Bondi Beach - “Soak up the sun, surf, and style at Australia’s most famous beach”

3.  Sydney Harbour Bridge - “Climb to the top for unforgettable views of the city and beyond”

4.  The Rocks - “Discover the historic heart of Sydney, where the past meets the present”

5.  Taronga Zoo - “Embark on a wildlife adventure with breathtaking harbour views”

6.  Royal Botanic Garden - “Immerse yourself in a lush oasis in the heart of the city”

7.  Darling Harbour - “Indulge in waterfront dining, entertainment, and family fun”

8.  Blue Mountains - “Escape to a world of natural wonders, just a stone’s throw from the city”

9.  Manly Beach - “Ride the ferry to paradise and experience the laid-back coastal lifestyle”

10. Sydney Tower Eye - “Elevate your perspective and see the city from new heights”

</div>

### What the settings changed

[](#table-slogans) puts the seven Opera House slogans next to each other. The three narrow settings gave the same words. The four wide ones gave four different slogans.

<figure class="figure tabular" id="table-slogans">
<table>
<colgroup><col style="width: 9.5rem"><col></colgroup>
<thead><tr><th>Setting</th><th>Slogan for the Opera House</th></tr></thead>
<tbody>
<tr><td><code>temperature=0.0</code></td><td>Experience the iconic symbol of Australia’s cultural heart</td></tr>
<tr><td><code>top_p=0.2</code></td><td>Experience the iconic symbol of Australia’s cultural heart</td></tr>
<tr><td><code>top_k=5</code></td><td>Experience the iconic symbol of Australia’s cultural heart</td></tr>
<tr><td><code>temperature=1.0</code></td><td>Experience the heart of Sydney’s cultural scene</td></tr>
<tr><td><code>top_p=0.9</code></td><td>Experience the iconic masterpiece that defines Sydney’s skyline</td></tr>
<tr><td><code>top_k=100</code></td><td>Experience the harmony of architecture and the arts</td></tr>
<tr><td>all three</td><td>Experience the iconic wonder of architecture and the arts</td></tr>
</tbody>
</table>
<figcaption>The first slogan of each answer, with the narrow settings on top. We ran each setting once, and the first call had another system prompt, so this is an example and not a measurement.</figcaption>
</figure>
