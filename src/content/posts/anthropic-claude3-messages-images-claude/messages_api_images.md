---
title: "Anthropic Claude 3: Messages API with Images"
searchTitle: "Claude 3 Vision: Send Images to the Anthropic API in Python"
description: "Send images to Claude 3 Opus from Python: get chart code from a benchmark table, a recipe from a picture and advice on shoes for a blue suit."
date: 2024-03-22
updated: 2026-12-25
topic: api
cover:
  motif: parts
  idea: "Pictures go inside the message"
tags: ["llm","claude3","messages-api","image-analysis","anthropic","jpeg","png","webp","gif"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026. The image limits and token formula shown here have also changed, and you can now send a picture as a URL too."
---

**To show Claude 3 a picture, turn the file into base64 text and put that text in your message as an `image` block, next to a `text` block with your question.**

We do this with five pictures. Claude describes a table of test scores and writes the code to plot it, writes a recipe for an éclair, and picks the shoes that go with a blue suit.

## How a picture gets into a message <span id="claude-vision"></span>

A message can hold a list of **content blocks**. Each block has a `type`, and one message can mix pictures and text. The request itself is plain text (JSON), so the bytes of the picture have to be written as letters first. [](#fig-inside) shows the way from the file to the message.

<figure class="figure" id="fig-inside" data-draw="images/inside">
<figcaption>The first picture in this post on its way into the request. <strong>Base64</strong> is a way to write any file with 64 plain letters, digits and signs. It makes the file a third longer.</figcaption>
</figure>

The picture can be a JPEG, PNG, GIF or WebP file, and `media_type` has to say which. When we wrote this, one request could hold up to 20 pictures.

Claude 3 only reads pictures. It can’t make or change them.

## Set up and test the client

We install the package and load the API key from a `.env` file.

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

Before we add a picture, a call with text alone shows that the key works. The [post on the Messages API](/posts/anthropic-claude3-messages-api-python/messages_api.html) explains each setting.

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
[ContentBlock(text="Here are some of the top places to visit in Sydney, Australia:\n\n1. Sydney Opera House - This iconic building is a UNESCO World Heritage site and a must-see attraction.\n\n2. Sydney Harbour Bridge - Take a walk across the bridge or participate in a guided climb for stunning views of the city and harbor.\n\n3. Bondi Beach - One of Australia's most famous beaches, known for its golden sand, surfing, and vibrant beach culture.\n\n4. The Rocks - A historic neighborhood with cobblestone streets, museums, galleries, and markets.\n\n5. Darling Harbour - A waterfront precinct with restaurants, shops, and attractions like the SEA LIFE Sydney Aquarium and the Australian National Maritime Museum.\n\n6. Royal Botanic Garden Sydney - A beautiful oasis in the heart of the city, with diverse plant collections and stunning harbor views.\n\n7. Taronga Zoo - Located on the shores of Sydney Harbour, this zoo is home to a wide variety of native Australian and exotic animals.\n\n8. Sydney Tower Eye - The tallest structure in Sydney, offering 360-degree views of the city from the observation deck and revolving restaurant.\n\n9. Manly Beach - A popular beach located a short ferry ride from the city center, known for its laid-back atmosphere and water activities.\n\n10. Blue Mountains National Park - A scenic park located about 2 hours from Sydney, known for its dramatic rock formations, waterfalls, and hiking trails.\n\nThese are just a few of the many attractions Sydney has to offer, and there are plenty of other neighborhoods, beaches, and cultural experiences to explore in this vibrant city.", type='text')]
```

</div>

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

8.  Sydney Tower Eye - The tallest structure in Sydney, offering 360-degree views of the city from the observation deck and revolving restaurant.

9.  Manly Beach - A popular beach located a short ferry ride from the city center, known for its laid-back atmosphere and water activities.

10. Blue Mountains National Park - A scenic park located about 2 hours from Sydney, known for its dramatic rock formations, waterfalls, and hiking trails.

These are just a few of the many attractions Sydney has to offer, and there are plenty of other neighborhoods, beaches, and cultural experiences to explore in this vibrant city.

</div>

## Turn the picture into text

Our first picture is Anthropic’s table of test scores for Claude 3 and other models.

```python
from IPython.display import Image
```

```python
Image('claude_results.jpeg', width=800)
```

<div class="cell-output cell-output-display">

![Benchmark table comparing Claude 3 Opus, Sonnet and Haiku with GPT-4, GPT-3.5 and Gemini 1.0](./cell-10-output-1.jpeg)

</div>

Base64 takes three bytes at a time and writes them as four letters. [](#fig-base64) does this for the first three bytes of our file.

<figure class="figure" id="fig-base64" data-draw="images/base64">
<figcaption>Six bits can count from 0 to 63, so each group of six picks one of 64 letters. The numbers run through A to Z, a to z, 0 to 9, + and /.</figcaption>
</figure>

In Python it takes one line: read the bytes, encode them, and turn the result into a string.

```python
# load image and convert to base64
import base64
from PIL import Image
from io import BytesIO

image_data = base64.b64encode(open('claude_results.jpeg', 'rb').read()).decode('utf-8')
```

```python
type(image_data)
```

<div class="cell-output cell-output-display">

```text
str
```

</div>

Its first 100 letters begin with `/9j/`, as in [](#fig-base64). Every JPEG file starts with the same three bytes, so every JPEG in base64 starts like this.

```python
image_data[:100]
```

<div class="cell-output cell-output-display">

```text
'/9j/4AAQSkZJRgABAgEASABIAAD/4QDKRXhpZgAATU0AKgAAAAgABgESAAMAAAABAAEAAAEaAAUAAAABAAAAVgEbAAUAAAABAAAA'
```

</div>

## Describe the picture <span id="describe-an-image"></span>

The `content` of the message is now a list with two blocks. The picture comes first and the question after it, which is the order that [Anthropic recommends](https://platform.claude.com/docs/en/build-with-claude/vision).

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Describe this image."
                }
            ],
        }
    ],
)
print(message)
```

<div class="cell-output cell-output-stdout">

```text
Message(id='msg_01Xd14cQdncxYH1Cqt7ULGte', content=[ContentBlock(text='This image shows a comparison table of performance metrics across different AI language models.\n\nThe models compared include Claude 3 (in its Opus, Sonnet and Haiku variants), GPT-4, GPT-3.5, and two versions of Gemini 1.0.\n\nVarious metrics are listed down the left side, including:\n- Undergraduate level knowledge (MMLU)\n- Graduate level reasoning (GQPA, Diamond)\n- Grade school math (GSM8K)  \n- Math problem-solving (MATH)\n- Multilingual math (MGSM)\n- Code generation (HumanEval)\n- Reasoning over text (DROP, F1 score) \n- Mixed evaluations (BIG-Bench-Hard)\n- Knowledge Q&A (ARC-Challenge)\n- Common Knowledge (HellaSwag)\n\nThe cells contain the score each model achieved on the corresponding metric. The score format varies by row, with some showing x-shot scores, others showing raw scores, F1 scores, or number of shots.\n\nOverall, this table enables a side-by-side comparison of how well these prominent language models perform across a diverse set of NLP benchmarks and capability assessments. The color coding also helps highlight relative strengths and weaknesses.', type='text')], model='claude-3-opus-20240229', role='assistant', stop_reason='end_turn', stop_sequence=None, type='message', usage=Usage(input_tokens=1640, output_tokens=291))
```

</div>

Claude finds all seven models and all ten tests. It doesn’t say which two versions of Gemini 1.0 they are, and it writes GPQA as GQPA. We print the answer once more as Markdown. The words differ from the ones above, so this text is from another run of the same call.

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

This image shows a comparison table of various metrics across different AI language models, including Claude 3 (in Opus, Sonnet and Haiku variants), GPT-4, GPT-3.5, and two versions of Gemini.

The metrics compared include: - Undergraduate level knowledge (MMLU) - Graduate level reasoning (GPQA, Diamond) - Grade school math (GSM8K) - Math problem-solving (MATH) - Multilingual math (MGSM) - Code generation (HumanEval) - Reasoning over text (DROP, F1 score) - Mixed evaluations (BIG-Bench-Hard) - Knowledge Q&A (ARC-Challenge) - Common Knowledge (HellaSwag)

For each metric, the scores are provided along with the number of “shots” used in the evaluation (e.g. 0-shot, 5-shot, 10-shot etc.). The scores are given as percentages, except for the DROP reasoning metric which uses an F1 score.

Overall, the table allows comparing the performance of these different AI models across a range of knowledge domains and reasoning tasks. The color coding appears to highlight the best performing model for each metric.

</div>

### What the picture costs

You pay for a picture in tokens, as you do for text. For Claude 3 the rule is roughly the width times the height in pixels, divided by 750.

Our table is 2200 × 1954 pixels, which makes 5,732 tokens. Yet `usage` in the output above shows only 1,640 input tokens, and that includes the question. The reason is that large pictures are [made smaller](https://platform.claude.com/docs/en/build-with-claude/vision) before Claude sees them. [](#fig-shrink) compares the table with the éclair from later in this post. For the éclair, the count is close to what the formula gives for the full size.

<figure class="figure" id="fig-shrink" data-draw="images/shrink">
<figcaption>Both pictures, drawn to scale. The counts are from the outputs in this post and include the question. We worked out the size of the smaller table from its count.</figcaption>
</figure>

Anthropic’s advice for Claude 3 was to stay under 1.15 megapixels, with no side longer than 1568 pixels. A picture far above that shows Claude no more detail and only takes longer to send.

## Get the code for a bar plot <span id="generate-code"></span>

Claude can also use what it reads. We send the same picture and ask for Python code that plots the three Claude columns.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Write python code to create a bar plot from the image table. Only Claude columns, dont include other models. x label is all the metrics, y label is the values."
                }
            ],
        }
    ],
)
print(message)
```

<div class="cell-output cell-output-stdout">

```text
Message(id='msg_01THwqDdZn2oWfVF2XNu45w3', content=[ContentBlock(text="Here's the Python code to create a bar plot from the image table, including only the Claude columns:\n\n```python\nimport matplotlib.pyplot as plt\n\nmetrics = ['Undergraduate level knowledge MMLU',\n           'Graduate level reasoning GFQA, Diamond',\n           'Grade school math GSMSB',\n           'Math problem-solving MATH',\n           'Multilingual math MGSM',\n           'Code HumanEval',\n           'Reasoning over text DROP, F1 score',\n           'Mixed evaluations BIG-Bench-Hard',\n           'Knowledge Q&A ARC-Challenge',\n           'Common Knowledge HellaSwag']\n\nclaude_3_opus = [86.8, 50.4, 95.0, 60.1, 90.7, 84.9, 83.1, 86.8, 96.4, 95.4]\nclaude_3_sonnet = [79.0, 40.4, 92.3, 43.1, 83.5, 73.0, 78.9, 82.9, 93.2, 89.0]\nclaude_3_haiku = [75.2, 33.3, 88.9, 38.9, 75.1, 75.9, 78.4, 73.7, 89.2, 85.9]\n\nx = range(len(metrics))\nwidth = 0.25\n\nfig, ax = plt.subplots(figsize=(12, 8))\n\nax.bar(x, claude_3_opus, width, label='Claude 3 Opus')\nax.bar([i + width for i in x], claude_3_sonnet, width, label='Claude 3 Sonnet')\nax.bar([i + 2*width for i in x], claude_3_haiku, width, label='Claude 3 Haiku')\n\nax.set_xlabel('Metrics')\nax.set_ylabel('Values')\nax.set_xticks([i + width for i in x])\nax.set_xticklabels(metrics, rotation=45, ha='right')\nax.legend()\n\nplt.tight_layout()\nplt.show()\n```\n\nThis code does the following:\n\n1. It imports the necessary matplotlib.pyplot module.\n\n2. It defines the metrics as a list of strings.\n\n3. It extracts the values for each Claude model (Opus, Sonnet, and Haiku) into separate lists.\n\n4. It sets up the x-coordinates and width for the bars.\n\n5. It creates a figure and an axis using `plt.subplots()`.\n\n6. It creates the bars for each Claude model using `ax.bar()`, with appropriate offsets for the x-coordinates.\n\n7. It sets the x-label and y-label using `ax.set_xlabel()` and `ax.set_ylabel()`, respectively.\n\n8. It sets the x-tick positions and labels using `ax.set_xticks()` and `ax.set_xticklabels()`, with rotation and horizontal alignment for better readability.\n\n9. It adds a legend using `ax.legend()`.\n\n10. It adjusts the layout using `plt.tight_layout()` to ensure the labels and titles fit nicely.\n\n11. Finally, it displays the plot using `plt.show()`.\n\nWhen you run this code, it will generate a bar plot comparing the performance of the Claude models (Opus, Sonnet, and Haiku) across various metrics.", type='text')], model='claude-3-opus-20240229', role='assistant', stop_reason='end_turn', stop_sequence=None, type='message', usage=Usage(input_tokens=1670, output_tokens=825))
```

</div>

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Here’s the Python code to create a bar plot from the image table, including only the Claude columns:

```python
import matplotlib.pyplot as plt

metrics = ['Undergraduate level knowledge MMLU',
           'Graduate level reasoning GFQA, Diamond',
           'Grade school math GSMSB',
           'Math problem-solving MATH',
           'Multilingual math MGSM',
           'Code HumanEval',
           'Reasoning over text DROP, F1 score',
           'Mixed evaluations BIG-Bench-Hard',
           'Knowledge Q&A ARC-Challenge',
           'Common Knowledge HellaSwag']

claude_3_opus = [86.8, 50.4, 95.0, 60.1, 90.7, 84.9, 83.1, 86.8, 96.4, 95.4]
claude_3_sonnet = [79.0, 40.4, 92.3, 43.1, 83.5, 73.0, 78.9, 82.9, 93.2, 89.0]
claude_3_haiku = [75.2, 33.3, 88.9, 38.9, 75.1, 75.9, 78.4, 73.7, 89.2, 85.9]

x = range(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 8))

ax.bar(x, claude_3_opus, width, label='Claude 3 Opus')
ax.bar([i + width for i in x], claude_3_sonnet, width, label='Claude 3 Sonnet')
ax.bar([i + 2*width for i in x], claude_3_haiku, width, label='Claude 3 Haiku')

ax.set_xlabel('Metrics')
ax.set_ylabel('Values')
ax.set_xticks([i + width for i in x])
ax.set_xticklabels(metrics, rotation=45, ha='right')
ax.legend()

plt.tight_layout()
plt.show()
```

This code does the following:

1.  It imports the necessary matplotlib.pyplot module.

2.  It defines the metrics as a list of strings.

3.  It extracts the values for each Claude model (Opus, Sonnet, and Haiku) into separate lists.

4.  It sets up the x-coordinates and width for the bars.

5.  It creates a figure and an axis using `plt.subplots()`.

6.  It creates the bars for each Claude model using `ax.bar()`, with appropriate offsets for the x-coordinates.

7.  It sets the x-label and y-label using `ax.set_xlabel()` and `ax.set_ylabel()`, respectively.

8.  It sets the x-tick positions and labels using `ax.set_xticks()` and `ax.set_xticklabels()`, with rotation and horizontal alignment for better readability.

9.  It adds a legend using `ax.legend()`.

10. It adjusts the layout using `plt.tight_layout()` to ensure the labels and titles fit nicely.

11. Finally, it displays the plot using `plt.show()`.

When you run this code, it will generate a bar plot comparing the performance of the Claude models (Opus, Sonnet, and Haiku) across various metrics.

</div>

We compared the code with the picture. All 30 scores are right. Two names of tests are not: GPQA became GFQA, and GSM8K became GSMSB. So check what Claude reads from a picture before you use it, above all short codes like these.

This is the version that we ran. It has GPQA right, but GSM8K is still misspelled.

```python
import matplotlib.pyplot as plt

metrics = ['Undergraduate level knowledge MMLU',
           'Graduate level reasoning GPQA, Diamond',
           'Grade school math GSMSK',
           'Math problem-solving MATH',
           'Multilingual math MGSM',
           'Code HumanEval',
           'Reasoning over text DROP, F1 score',
           'Mixed evaluations BIG-Bench-Hard',
           'Knowledge Q&A ARC-Challenge',
           'Common Knowledge HellaSwag']

claude_3_opus = [86.8, 50.4, 95.0, 60.1, 90.7, 84.9, 83.1, 86.8, 96.4, 95.4]
claude_3_sonnet = [79.0, 40.4, 92.3, 43.1, 83.5, 73.0, 78.9, 82.9, 93.2, 89.0]
claude_3_haiku = [75.2, 33.3, 88.9, 38.9, 75.1, 75.9, 78.4, 73.7, 89.2, 85.9]

x = range(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 8))
ax.bar(x, claude_3_opus, width, label='Claude 3 Opus')
ax.bar([i + width for i in x], claude_3_sonnet, width, label='Claude 3 Sonnet')
ax.bar([i + width*2 for i in x], claude_3_haiku, width, label='Claude 3 Haiku')

ax.set_ylabel('Values')
ax.set_xticks([i + width for i in x])
ax.set_xticklabels(metrics, rotation=45, ha='right')
ax.legend()

plt.tight_layout()
plt.show()
```

<div class="cell-output cell-output-display">

![Bar chart of the benchmark scores of Claude 3 Opus, Sonnet and Haiku](./cell-18-output-1.png)

</div>

## Get a recipe from a picture <span id="recipe-generation"></span>

We encode the next picture in the same way and look at it.

```python
recipe_data = base64.b64encode(open('recipe.jpg', 'rb').read()).decode('utf-8')
```

```python
from IPython.display import Image
```

```python
#display the image
Image('recipe.jpg', width=800)
```

<div class="cell-output cell-output-display">

![Pastry filled with cream and topped with chocolate and raspberries](./cell-21-output-1.jpeg)

</div>

The prompt I used to generate the image is ‘A single perfect éclair, dark chocolate glaze, a single raspberry on top, cracked surface revealing vanilla custard’.

Claude gets the picture and one short request.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": recipe_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Generate recipe for the given image."
                }
            ],
        }
    ],
)
print(message)
```

<div class="cell-output cell-output-stdout">

```text
Message(id='msg_01L7JH75i2MPegcQa4b597DS', content=[ContentBlock(text='This image shows an appetizing raspberry chocolate eclair or cream puff dessert. The eclair pastry is golden brown and flaky looking, filled with a luscious vanilla cream filling, and topped with a rich chocolate ganache glaze and fresh raspberries dusted with cocoa powder.\n\nTo make raspberry chocolate eclairs, you would need to:\n\n1. Prepare choux pastry dough, pipe it into eclair shapes, and bake until puffed and golden.\n\n2. Make a vanilla pastry cream filling, let it chill, then pipe it into the cooled eclair shells. \n\n3. Prepare a shiny chocolate ganache glaze and dip or spread it on top of the filled eclairs.\n\n4. Top with fresh raspberries and dust with cocoa powder for the finishing touch. \n\n5. Chill the assembled eclairs for a couple hours to allow flavors to meld before serving.\n\nThe combination of crisp pastry, silky cream, bittersweet chocolate and tart-sweet raspberries makes for an irresistible treat that is sure to impress. While eclairs take some time and technique, the end result of this classic French patisserie is well worth the effort for a special occasion dessert.', type='text')], model='claude-3-opus-20240229', role='assistant', stop_reason='end_turn', stop_sequence=None, type='message', usage=Usage(input_tokens=1648, output_tokens=279))
```

</div>

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

This image shows an appetizing raspberry chocolate eclair or cream puff dessert. The eclair pastry is golden brown and flaky looking, filled with a luscious vanilla cream filling, and topped with a rich chocolate ganache glaze and fresh raspberries dusted with cocoa powder.

To make raspberry chocolate eclairs, you would need to:

1.  Prepare choux pastry dough, pipe it into eclair shapes, and bake until puffed and golden.

2.  Make a vanilla pastry cream filling, let it chill, then pipe it into the cooled eclair shells.

3.  Prepare a shiny chocolate ganache glaze and dip or spread it on top of the filled eclairs.

4.  Top with fresh raspberries and dust with cocoa powder for the finishing touch.

5.  Chill the assembled eclairs for a couple hours to allow flavors to meld before serving.

The combination of crisp pastry, silky cream, bittersweet chocolate and tart-sweet raspberries makes for an irresistible treat that is sure to impress. While eclairs take some time and technique, the end result of this classic French patisserie is well worth the effort for a special occasion dessert.

</div>

The prompt for the image asked for one raspberry and did not mention cocoa. The picture has several raspberries and a dusting of cocoa, and Claude describes both. It saw only the picture and not that prompt.

### Add a system prompt <span id="image-with-system-prompt"></span>

The recipe above has no amounts. Now we add a system prompt that makes Claude a chef who writes in French. The picture and the request stay the same.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    system="You are an expert chef, who can generate recipes from images in french.",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": recipe_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Generate recipe for the given image."
                }
            ],
        }
    ],
)
print(message)
```

<div class="cell-output cell-output-stdout">

```text
Message(id='msg_01QGkczZma6tD84ZQoNccyzW', content=[ContentBlock(text="Voici une recette pour un éclair au chocolat et aux framboises, inspirée de l'image :\n\nPâte à choux :\n- 125 ml d'eau\n- 50 g de beurre\n- 65 g de farine \n- 2 œufs\n- 1 pincée de sel\n\nCrème pâtissière à la vanille :\n- 250 ml de lait\n- 50 g de sucre\n- 30 g de farine\n- 2 jaunes d'œufs \n- 1 gousse de vanille\n\nGanache au chocolat :\n- 100 g de chocolat noir\n- 100 ml de crème fraîche liquide\n\nDécoration :\n- Cacao en poudre\n- Framboises fraîches\n\nInstructions :\n\n1. Préparez la pâte à choux en portant à ébullition l'eau, le beurre et le sel. Hors du feu, incorporez la farine d'un coup puis remettez sur feu doux en mélangeant jusqu'à ce que la pâte se décolle. Laissez tiédir puis incorporez les œufs un par un. Pochez sur une plaque et faites cuire 30 min à 180°C.\n\n2. Pour la crème, portez le lait et la vanille à ébullition. À part, mélangez sucre, farine et jaunes d'œufs. Versez le lait dessus en mélangeant, puis remettez sur feu doux jusqu'à épaississement. Laissez refroidir.\n\n3. Préparez la ganache en faisant fondre le chocolat avec la crème chauffée.\n\n4. Fourrez les éclairs refroidis de crème pâtissière, glacez-les de ganache, saupoudrez de cacao et décorez de framboises fraîches. \n\nDégustez ces délicieux éclairs faits maison, alliant le croquant de la pâte, la douceur vanillée de la crème et l'intense chocolat, rehaussés de framboises acidulées.", type='text')], model='claude-3-opus-20240229', role='assistant', stop_reason='end_turn', stop_sequence=None, type='message', usage=Usage(input_tokens=1664, output_tokens=543))
```

</div>

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Voici une recette pour un éclair au chocolat et aux framboises, inspirée de l’image :

Pâte à choux : - 125 ml d’eau - 50 g de beurre - 65 g de farine - 2 œufs - 1 pincée de sel

Crème pâtissière à la vanille : - 250 ml de lait - 50 g de sucre - 30 g de farine - 2 jaunes d’œufs - 1 gousse de vanille

Ganache au chocolat : - 100 g de chocolat noir - 100 ml de crème fraîche liquide

Décoration : - Cacao en poudre - Framboises fraîches

Instructions :

1.  Préparez la pâte à choux en portant à ébullition l’eau, le beurre et le sel. Hors du feu, incorporez la farine d’un coup puis remettez sur feu doux en mélangeant jusqu’à ce que la pâte se décolle. Laissez tiédir puis incorporez les œufs un par un. Pochez sur une plaque et faites cuire 30 min à 180°C.

2.  Pour la crème, portez le lait et la vanille à ébullition. À part, mélangez sucre, farine et jaunes d’œufs. Versez le lait dessus en mélangeant, puis remettez sur feu doux jusqu’à épaississement. Laissez refroidir.

3.  Préparez la ganache en faisant fondre le chocolat avec la crème chauffée.

4.  Fourrez les éclairs refroidis de crème pâtissière, glacez-les de ganache, saupoudrez de cacao et décorez de framboises fraîches.

Dégustez ces délicieux éclairs faits maison, alliant le croquant de la pâte, la douceur vanillée de la crème et l’intense chocolat, rehaussés de framboises acidulées.

</div>

This time we get a full recipe in French, with an amount for almost every ingredient, an oven temperature and a baking time.

## Compare several pictures <span id="multiple-images-getting-feedback-on-what-shoe-to-wear-for-a-blue-suit"></span>

Last, we ask which shoes to wear with a blue suit. That takes three pictures: the suit, a black pair and a brown pair.

```python
blue_suit = base64.b64encode(open('suit.jpeg', 'rb').read()).decode('utf-8')
black_shoes = base64.b64encode(open('black_shoe.jpeg', 'rb').read()).decode('utf-8')
brown_shoes = base64.b64encode(open('brown_shoe.jpeg', 'rb').read()).decode('utf-8')
```

```python
Image('suit.jpeg', width=500)
```

<div class="cell-output cell-output-display">

![Person in a blue suit and blue shirt wearing a watch](./cell-27-output-1.jpeg)

</div>

```python
Image('black_shoe.jpeg', width=500)
```

<div class="cell-output cell-output-display">

![Black leather lace-up shoes](./cell-28-output-1.jpeg)

</div>

```python
Image('brown_shoe.jpeg', width=500)
```

<div class="cell-output cell-output-display">

![Tan leather lace-up shoes on cobblestones among autumn leaves](./cell-29-output-1.jpeg)

</div>

Claude has to know which picture is which. So we put a short text block in front of each one, and the question at the end ([](#fig-several)). The answer can then use the same names.

<figure class="figure" id="fig-several" data-draw="images/several">
<figcaption>The seven blocks of the message. Violet is text and amber is a picture. The question is shortened.</figcaption>
</figure>

We encode the three files again, under the names that the message uses, and send them.

```python
suit_data = base64.b64encode(open('suit.jpeg', 'rb').read()).decode('utf-8')
black_shoe_data = base64.b64encode(open('black_shoe.jpeg', 'rb').read()).decode('utf-8')
brown_shoe_data = base64.b64encode(open('brown_shoe.jpeg', 'rb').read()).decode('utf-8')
```

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    system="You are a fashion expert who has excellent knowledge of color combinations and can recommend the best color shoe for the given suit.",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Suit:"
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": suit_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Shoe 1:"
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": black_shoe_data,
                    },
                },
                {
                    "type": "text",
                    "text": "Shoe 2:"
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": brown_shoe_data,
                    },
                },
                {
                    "type": "text",
                    "text": "For my suit, Look into  my suit color, and recommend what color shoe should I wear? Black or brown? Give reasons."
                
                }
               
            ],
        }
    ],
)
```

```python
display(Markdown(message.content[0].text))
```

<div class="cell-output cell-output-markdown">

Based on the blue plaid suit shown in the image, I would recommend pairing it with the brown leather dress shoes (Shoe 2) rather than the black ones (Shoe 1). Here are a few reasons why:

1.  Brown shoes complement blue suits very well, creating a harmonious and stylish color combination. The warm tones of the brown leather pair nicely with the cool blue hues of the suit fabric.

2.  Wearing brown shoes with a blue suit is a classic and versatile look that can work for both business and more casual occasions. It’s not quite as formal as a black shoe, but still polished and put-together.

3.  The rich, burnished leather of the brown shoes in the photo would add some nice visual texture and depth to offset the plaid pattern of the suit. The broguing details on the shoes also provide an extra touch of style.

4.  Black shoes, while always appropriate with a navy solid suit, can sometimes look a bit stark or severe with lighter shades of blue or bolder patterns like the plaid shown here. The brown option allows the suit to remain the focal point.

So in summary, while you can’t go wrong with either, I’d suggest the brown dress shoes as the optimal pairing to elevate this blue plaid suit. The combination strikes the right balance of dapper and distinctive.

</div>

Claude picks the brown shoes and calls them Shoe 2. It also noticed that the suit is plaid, which we had not told it.

## What Claude does less well

Anthropic lists some weak points, and they are good reasons to check an answer:

- **People.** Claude does not say who is in a picture.
- **Positions.** It is not exact about where things are.
- **Counting.** It can be wrong about how many things there are, most of all when they are many and small.
- **Images made by AI.** It can’t tell whether a picture was made by AI.

The full list and today’s limits are on Anthropic’s [page about vision](https://platform.claude.com/docs/en/build-with-claude/vision).
