---
title: "Anthropic Claude3: Messages API with JSON Mode"
description: "Anthropic’s Claude AI model can generate structured JSON data by following specific techniques. By providing clear instructions and examples, developers can extract JSON from Claude’s responses using string parsing, partial responses, stop sequences, or XML-like tags. The JSON can then be easily parsed and integrated into applications or workflows."
date: 2024-03-22
topic: api
cover:
  motif: braces
  idea: "Give the answer a shape"
tags: ["llm","claude3","messages-api"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026. The Claude API now has structured outputs, which replace the technique shown here."
---

## How to Use JSON Mode

- JSON (JavaScript Object Notation) is a lightweight data interchange format that is easy for humans to read and write, and easy for machines to parse and generate.

- When working with AI models like Claude, you may want to receive structured data in the form of JSON, rather than plain text. This allows for easier processing and extraction of information.

- Although Claude doesn’t have a built-in “JSON mode,” you can still get reliable JSON output by following a few techniques:

  - Use string parsing to extract the JSON from Claude’s response by finding the text between “{” and “}” characters.
  - Provide a partial response in the “assistant” role to remove any preamble text before the JSON. For example, send “Here is the JSON requested:\n{” to start the JSON output immediately.
  - If the JSON output is followed by additional text, you can use a stop sequence to truncate the response after the JSON ends.

- For more complex prompts that may include multiple JSON outputs, you can instruct Claude to wrap each JSON object in specific XML-like tags. This makes it easier to extract the JSON using regular expressions later.

- Once you have extracted the JSON string from Claude’s response, you can use the `json.loads()` function in Python to parse it into a dictionary or list, depending on the structure of the JSON.

- By following these techniques, you can effectively use Claude to generate structured JSON data, which can be easily integrated into your applications or workflows.

Remember, while Claude is capable of generating JSON, it’s essential to provide clear instructions and examples to ensure you get the desired output format.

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

```python
prompt = f"""

RECIPE: {recipe_text}

Give me a JSON dictionay of ingredients and quantities.
"""
```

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

## Generate Month names in English, Tamil, Spanish, and French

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
