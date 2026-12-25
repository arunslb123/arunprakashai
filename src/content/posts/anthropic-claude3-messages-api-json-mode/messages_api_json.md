---
title: "Anthropic Claude 3: Messages API with JSON Mode"
searchTitle: "Claude 3 JSON Mode: How to Get JSON from the Anthropic API"
description: "Claude 3 has no built-in JSON mode. Start its answer with an opening brace and parse the rest in Python, with a recipe and month names as examples."
date: 2024-03-22
updated: 2026-12-25
topic: api
cover:
  motif: braces
  idea: "Give the answer a shape"
tags: ["llm","claude3","messages-api","anthropic","structured output","xml"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026. The Claude API now has structured outputs, which replace the technique shown here. Claude 4.6 and later models return an error for it."
---

**Claude 3 has no JSON mode, but it will continue an answer that you start.** End the list of messages with an assistant turn that already says `Here is the JSON requested:` and opens a `{`. Claude carries on from there, so the reply is JSON with no greeting in front of it. One line of Python then puts the `{` back and parses the text: `json.loads("{" + message[:message.rfind("}") + 1])`.

We do this twice: first to turn a banana bread recipe into a list of ingredients, then to get the names of the months in four languages. If you use Claude 4.6 or later, go to [the last section](#what-to-use-on-newer-models), because those models no longer accept a started answer.

## How to get JSON without a JSON mode <span id="how-to-use-json-mode"></span>

JSON is text that a program can read: names and values, inside braces. When an answer comes as JSON, the rest of your code can use it directly. Claude 3 writes JSON when you ask for it, but it may add a sentence before or after it, and `json.loads()` fails on that extra text.

The way around it is called **prefilling**. The list of messages normally ends with a user turn. We add an assistant turn after it, with the first words of the answer. Claude takes those words as its own and writes what comes next, as [](#fig-prefill) shows.

<figure class="figure" id="fig-prefill" data-draw="json/prefill">
<figcaption>The request and the answer from the recipe example below. The assistant turn is one message with two authors: we write the start and Claude writes the rest.</figcaption>
</figure>

After an opening brace there is no place for a greeting, so the next thing Claude writes is the first name in the JSON. The brace itself is not in the reply, because Claude didn’t write it. We have to add it again before we parse.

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

## Turn a recipe into JSON

This is the text we start from. Some lines say how to prepare the ingredient, some don’t, and the instructions begin on the same line as the flour.

```python
recipe_text = """
Banana Bread Recipe
Ingredients:

3 ripe bananas, mashed
1/3 cup melted butter
1/2 cup sugar
1 egg, beaten
1 teaspoon vanilla
1 teaspoon baking soda
Pinch of salt
1 1⁄2 cups all-purpose flour Instructions: Preheat oven to 350°F. Mix butter into the mashed bananas in a large mixing bowl. Mix in the sugar, egg, and vanilla. Sprinkle the baking soda and salt over the mixture and mix in. Add the flour last, mix just enough to blend the ingredients. Pour mixture into a buttered 4x8 inch loaf pan. Bake for 1 hour. Cool on a rack before removing from pan. Slice to serve. """
```

The prompt gives the recipe first and the question after it.

```python
prompt = f"""

RECIPE: {recipe_text}

Give me a JSON dictionay of ingredients and quantities.
"""
```

### Ask, and start the answer

The first message is the prompt. The second is the prefill: its role is `assistant` and its last character is the opening brace.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user", 
            "content": prompt
        },
        {
            "role":"assistant",
            "content": "Here is the JSON requested:\n{"
        }
    ]
).content[0].text
print(message)
```

<div class="cell-output cell-output-stdout">

```text

  "ingredients":[  
    {
      "item":"ripe bananas",
      "amount":"3",
      "notes":"mashed"
    },
    {
      "item":"butter", 
      "amount":"1/3 cup",
      "notes":"melted"
    },
    {
      "item":"sugar",
      "amount":"1/2 cup"
    },
    {
      "item":"egg",
      "amount":"1",
      "notes":"beaten"  
    },
    {
      "item":"vanilla",
      "amount":"1 teaspoon"
    },
    {
      "item":"baking soda",  
      "amount":"1 teaspoon"
    },
    {
      "item":"salt",
      "amount":"1 pinch"
    },
    {
      "item":"all-purpose flour",
      "amount":"1 1/2 cups"  
    }
  ]

}
```

</div>

The reply begins with `"ingredients"`. There is no greeting, and there is no opening `{` either.

### Put the brace back and parse

The text needs two repairs before Python can read it ([](#fig-parse)). `"{" +` puts the missing brace in front. `message.rfind("}")` finds the last closing brace, and anything after it is dropped.

<figure class="figure" id="fig-parse" data-draw="json/parse">
<figcaption>The parsing line, piece by piece. In this run nothing came after the last brace. The cut is there for the times when Claude adds a remark.</figcaption>
</figure>

```python
import json
```

```python
output_json = json.loads("{" + message[:message.rfind("}") + 1])
output_json
```

<div class="cell-output cell-output-display">

```text
{'ingredients': [{'item': 'ripe bananas', 'amount': '3', 'notes': 'mashed'},
  {'item': 'butter', 'amount': '1/3 cup', 'notes': 'melted'},
  {'item': 'sugar', 'amount': '1/2 cup'},
  {'item': 'egg', 'amount': '1', 'notes': 'beaten'},
  {'item': 'vanilla', 'amount': '1 teaspoon'},
  {'item': 'baking soda', 'amount': '1 teaspoon'},
  {'item': 'salt', 'amount': '1 pinch'},
  {'item': 'all-purpose flour', 'amount': '1 1/2 cups'}]}
```

</div>

`output_json` is now an ordinary dictionary that holds a list of eight ingredients.

We also tried the line on damaged copies of this reply. With a sentence added at the end, it still works, as long as that sentence has no `}` of its own. With the second half missing, `json.loads()` raises a `JSONDecodeError`. That happens when an answer reaches `max_tokens` before the JSON is finished. The code above keeps only the text of the answer. Keep the whole message and you can check first: its `stop_reason` is `"max_tokens"` when it was cut off.

### See which fields Claude chose

The prompt never said what the fields should be called. Claude picked `item`, `amount` and `notes`, and sorted each line of the recipe into them. [](#fig-fields) shows four of the eight.

<figure class="figure" id="fig-fields" data-draw="json/fields">
<figcaption>Four lines of the recipe and the record that each became. The dashed box marks a field that Claude left out.</figcaption>
</figure>

“Pinch” became `1 pinch`, and only three of the eight ingredients have `notes`. Claude made those choices, and on another recipe it may make different ones. If your code reads `amount`, ask for `amount` in the prompt.

## Ask for the shape you need <span id="generate-month-names-in-english-tamil-spanish-and-french"></span>

The next prompt does that. It asks for month names in English, Tamil, Spanish and French, and says what the JSON should look like: the languages are the keys, and each value is a list of names. The prefill stays the same.

```python
message = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {
            "role": "user", 
            "content": "Generate month names in English, Tamil, Spanish, and French in JSON format. Language as keys, and list of month names as values."
        },
        {
            "role":"assistant",
            "content": "Here is the JSON requested:\n{"
        }
    ]
).content[0].text
print(message)
```

<div class="cell-output cell-output-stdout">

```text

  "English":
  [
    "January",
    "February", 
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December"
  ],
  "Tamil":
  [
    "ஜனவரி",
    "பிப்ரவரி",
    "மார்ச்",
    "ஏப்ரல்",
    "மே",
    "ஜூன்",
    "ஜூலை",
    "ஆகஸ்ட்",
    "செப்டம்பர்",
    "அக்டோபர்",
    "நவம்பர்",
    "டிசம்பர்"
  ],
  "Spanish":
  [
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre"
  ],
  "French":
  [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre"
  ]
}
```

</div>

The same line parses it.

```python
output_json = json.loads("{" + message[:message.rfind("}") + 1])
output_json
```

<div class="cell-output cell-output-display">

```text
{'English': ['January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December'],
 'Tamil': ['ஜனவரி',
  'பிப்ரவரி',
  'மார்ச்',
  'ஏப்ரல்',
  'மே',
  'ஜூன்',
  'ஜூலை',
  'ஆகஸ்ட்',
  'செப்டம்பர்',
  'அக்டோபர்',
  'நவம்பர்',
  'டிசம்பர்'],
 'Spanish': ['enero',
  'febrero',
  'marzo',
  'abril',
  'mayo',
  'junio',
  'julio',
  'agosto',
  'septiembre',
  'octubre',
  'noviembre',
  'diciembre'],
 'French': ['janvier',
  'février',
  'mars',
  'avril',
  'mai',
  'juin',
  'juillet',
  'août',
  'septembre',
  'octobre',
  'novembre',
  'décembre']}
```

</div>

The result has the shape we asked for: four keys, with twelve names in each list. One list is one lookup away.

```python
output_json["English"]
```

<div class="cell-output cell-output-display">

```text
['January',
 'February',
 'March',
 'April',
 'May',
 'June',
 'July',
 'August',
 'September',
 'October',
 'November',
 'December']
```

</div>

## Other ways to keep the JSON clean

[](#table-ways) lists what can get in the way of the JSON, and what to do about it. The first four fixes are also in Anthropic’s [cookbook page on JSON](https://platform.claude.com/cookbook/misc-how-to-enable-json-mode).

| The problem | What to do | Used above |
| --- | --- | --- |
| Words before the JSON | Start the answer yourself, up to the `{` | Yes |
| Words after the JSON | Cut the text at the last `}` | Yes |
| Words after the JSON | Set a stop sequence, so that Claude stops where the JSON ends | No |
| Several JSON objects in one answer | Ask for each one inside its own tags, such as `<recipe>` and `</recipe>`, and find them with a regular expression | No |
| Field names you didn’t expect | Name the fields in the prompt, or show an example | For the months |

*Table: What can go wrong with JSON in an answer. The last column says whether the code in this post uses the fix. {#table-ways}*

Prefilling has a cost. Claude has to begin with the JSON, so it can’t work through a hard question in words first.

## What to use on newer models

Claude 4.6 and later models [return an error](https://platform.claude.com/docs/en/api/errors) when the last message is an assistant turn, so prefilling no longer works there.

They have [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) instead. You describe the fields in a JSON schema and send it with the request, as `output_config={"format": {"type": "json_schema", "schema": …}}`. The answer then follows your schema, with your field names, and there is no brace to put back. `max_tokens` can still cut it short, so check `stop_reason` before you parse.
