---
title: "Understanding OpenAI ChatCompletion Model Parameters"
searchTitle: "OpenAI Temperature, Top-p and Penalty Settings Explained"
description: "See how temperature, top_p, frequency_penalty and presence_penalty change GPT-3.5 Turbo answers, with the range, default and suggested values of each."
date: 2023-12-17
updated: 2026-12-25
topic: models
cover:
  motif: curve
  idea: "Temperature reshapes the odds"
tags: ["llm","openai","log_probs","logprobs","token probabilities"]
note: "The code uses GPT-3.5 Turbo, which OpenAI shut down on 23 October 2026. The ideas still hold, but some reasoning models no longer accept these settings."
---

Ask a language model the same question twice and you can get two different answers. Four settings of OpenAI’s Chat Completions API control how different they are: `temperature`, `top_p`, `frequency_penalty` and `presence_penalty`. We work out the first two by hand, on a list of 20 words. Then we try all four on GPT-3.5 Turbo and shade every word of the answer by how likely it was.

- **Temperature changes the odds of every token** (a word or a piece of one). In our list, the likeliest word goes from 19% to 49% at a temperature of 0.4, and down to 11% at 1.9.
- **top_p throws the unlikely tokens away.** At 0.2 it gave the same answer as temperature 0, word for word, even with the temperature turned up to 1.5.
- **The frequency penalty grows with every use.** At 2, the model wrote “ChatGPT” in six slogans and then never again.
- **The presence penalty is charged once.** At 1.5, all ten slogans still said “ChatGPT”.

## How a model picks the next token <span id="tokens"></span>

A language model reads and writes text in **tokens**. A token can be a word, a piece of a word or a single character. GPT-3.5 and GPT-4 cut text up with **byte-pair encoding**, which was first a way to compress text. It looks for the two pieces of text that turn up together most often, joins them into a new token, and does this again and again. A common word ends up as one token, and a rare one is written with several. [](#fig-tokenizer) shows a text on [OpenAI’s tokenizer page](https://platform.openai.com/tokenizer).

![OpenAI’s tokenizer page, with each token of the text in its own colour](./cell-11-1-image.png)

*A text of 700 characters is 149 tokens. Most words are one token. “tokenized” is two: “token” and “ized”. {#fig-tokenizer}*

The model writes one token at a time. In each round it gives every token it knows a probability, and then one of them is drawn by chance. The four settings act between those two moments, as [](#fig-pick) shows.

<figure class="figure" id="fig-pick" data-draw="temperature/pick">
<figcaption>One round of writing. The bars are made-up odds for eight tokens, after each step. OpenAI’s descriptions of the settings don’t say whether temperature or top_p comes first. We drew the order that <a href="https://huggingface.co/transformers/v4.10.1/_modules/transformers/generation_utils.html">Transformers</a> uses, a widely used open library.</figcaption>
</figure>

[](#table-settings) lists the four settings.

| Setting | Range (default) | What it does |
| --- | --- | --- |
| temperature | 0 to 2 (1) | Makes the odds steeper or flatter |
| top_p | 0 to 1 (1) | Keeps only the likeliest tokens |
| frequency_penalty | −2 to 2 (0) | Lowers a token for every time it was used |
| presence_penalty | −2 to 2 (0) | Lowers a token once, after its first use |

*Table: The four settings. A penalty below zero does the opposite and makes repeats more likely. {#table-settings}*

[](#fig-map) puts them on a hand-drawn map.

![Hand-drawn map of temperature, top-p, frequency penalty and presence penalty, with their ranges and defaults](./cell-2-1-IMG_F4CC52CE7F7F-1.jpeg)

*The four settings on one page, with their ranges and defaults. {#fig-map}*

## Shade each word by how likely it was

To see what a setting does, we ask the API for the odds of every token it wrote, and shade the answer with them. Dark green means likely, white means unlikely.

The API gives each token a **log probability**, or logprob. That is the logarithm of its probability, so raising *e* to it gives the probability back. [](#fig-shade) does this for the first five tokens of an answer we will see below.

<figure class="figure" id="fig-shade" data-draw="temperature/shade">
<figcaption>The first five tokens of the answer at temperature 0. The model was almost sure of the first three, which repeat the question. After that it had real choices.</figcaption>
</figure>

This is the question behind all the answers up to the two penalties:

```python
question = """

What is machine learning? Explain it to a five year old.
Answer within 100 words, 3 paragraphs
"""

model = "gpt-3.5-turbo"
```

I wrote two helper functions. `highlight_openai_response` takes the text and the logprobs out of a response and turns each logprob into a probability with `np.exp`. `highlight` colours the words.

```python
import seaborn as sns
from IPython.display import HTML
import matplotlib.colors as mcolors
import numpy as np


def highlight_openai_response(response):
    messages = response.choices[0].message.content
    probabilities = []

    for res in response.choices[0].logprobs.content:
        probabilities.append(np.exp(res.logprob))

    highlight(messages, probabilities)


def highlight(text, probabilities):
    # Split the text into words, preserving newlines and spaces
    words = []
    for line in text.split("\n"):
        words.extend([(word, " ") for word in line.split(" ")] + [("\n", "")])

    # Remove the last element if it is a newline, added due to the split
    if words[-1][0] == "\n":
        words.pop()

    # Ensure probabilities list matches the number of non-empty words
    normalized_probs = [min(max(0, p), 1) for p in probabilities]

    # Use a Seaborn color palette and map probabilities to colors
    palette = sns.light_palette("green", as_cmap=True)

    # Start building the HTML string using the 'pre' tag to preserve whitespace
    html_string = "<pre style='font-family: inherit; white-space: pre-wrap; word-break: break-all;'>"


    prob_index = 0  # Index for the current probability

    for word, space in words:
        if word and word != "\n":  # If the element is not a space or newline
            rgba_color = palette(normalized_probs[prob_index])
            hex_color = mcolors.to_hex(rgba_color)
            # Set the text color to black and the background color to the word's color
            html_string += f"<span style='background-color: {hex_color}; color: black;'>{word}</span>"
            if space:
                # Set the space's background color to the word's color
                html_string += f"<span style='background-color: {hex_color}; color: black;'>{space}</span>"
            prob_index += 1
        elif word == "\n":
            # Add a newline in HTML, and reset the color for the next line
            html_string += "<br>"
        else:
            # This case handles multiple spaces in a row
            previous_hex_color = mcolors.to_hex(
                palette(normalized_probs[prob_index - 1])
            )
            html_string += (
                f"<span style='background-color: {previous_hex_color};'> </span>"
            )

    html_string += "</pre>"  # Close the 'pre' tag

    # Display the HTML string
    display(HTML(html_string))
```

A test with made-up probabilities, from 0.9 down to 0.4:

```python
highlight("Hello I am Arun", [0.9, 0.8, 0.6, 0.4])
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#6dce95">Hello </span><span style="background:#7cd3a0">I </span><span style="background:#99ddb5">am </span><span style="background:#b7e7cb">Arun </span></pre>

</div>

**Take the shades as a rough guide.** The helper gives the first word the odds of the first token, the second word the odds of the second token, and so on. But a full stop or a comma is a token of its own. From the first one on, each word gets the shade of a token that came a little earlier. How much of an answer is dark or pale is right. Which word is pale is only exact up to the first full stop or comma.

Next we load the API key, connect and choose a **seed**. The seed asks for the same draws in every run, so that two answers differ only because of the setting we change. OpenAI [doesn’t promise](https://developers.openai.com/api/docs/guides/advanced-usage) that they always will, and further down we see the same request give two answers.

```python
import os
from dotenv import load_dotenv
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
```

```python
from openai import OpenAI, __version__
print(f"OpenAI version: {__version__}")
client = OpenAI()
```

<div class="cell-output cell-output-stdout">

```text
OpenAI version: 1.5.0
```

</div>

```python
seed = 42
```

## Temperature reshapes the odds <span id="temperature"></span>

A model first gives every token a score. Its probability comes from that score, and **temperature** is the number the score is divided by on the way. Dividing by a small number pulls the scores apart, and the favourite wins almost every time. Dividing by a large one pushes them together, and long shots get a chance.

We can follow this with real numbers. After “Machine learning is”, GPT-3.5 Turbo gave “like” a logprob of −0.31 and “when” one of −1.79. We can use the logprobs as scores, because a token’s logprob is its score minus a number that is the same for every token. [](#fig-worked) divides the two logprobs by three temperatures.

<figure class="figure" id="fig-worked" data-draw="temperature/worked">
<figcaption>Two candidates for the fourth word. The logprobs come from the outputs further down, and we rounded only at the end. We have them for these two alone, so the shares leave out every other token.</figcaption>
</figure>

At 1, “like” is more than four times as likely as “when”. At 0.2 it wins almost every time. At 1.6 it is only 2.5 times as likely.

### The formula

The same thing can be written with probabilities instead of scores. Each one is raised to the power 1/T, and then divided by the total so that they add up to 1 again.

$$
P'(w_i) = \frac{P(w_i)^{\frac{1}{T}}}{\sum_{j=1}^{V} P(w_j)^{\frac{1}{T}}}
$$

Here $$P(w_i)$$ is the original probability of the word $$w_i$$, $$P'(w_i)$$ is the new one, $$T$$ is the temperature, and $$V$$ is the number of words the model can choose from.

Take a word with a probability of 0.15. At a temperature of 1.9, the top half of the formula makes it larger:

```python
0.15** (1/1.9)
```

<div class="cell-output cell-output-display">

```text
0.368437494723581
```

</div>

At 0.7 it makes it smaller:

```python
0.15** (1/0.7)
```

<div class="cell-output cell-output-display">

```text
0.06652540281931184
```

</div>

### The whole formula on 20 words

Now a full list: 20 made-up words with probabilities from 0.19 down to 0.01. [](#fig-spread) shows what a low and a high temperature do to it.

<figure class="figure" id="fig-spread" data-draw="temperature/spread">
<figcaption>The same 20 words at three temperatures, all on one scale. The dark bar is <code>word0</code>, the likeliest one. You can move the temperature yourself in <a href="/#demo-title">the demo</a> on the home page, which uses the same numbers.</figcaption>
</figure>

The code works out the lists for 1.9 and 0.4. For each temperature, the “adjusted” column is the top half of the formula and the “normalized” column is the final probability.

```python
import pandas as pd

# Base probabilities for 20 words
base_probabilities = [
    0.19, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03,
    0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01
]

# Temperatures
high_temperature = 1.9
low_temperature = 0.4

# Adjusted probabilities with high temperature
adjusted_probabilities_high = [p ** (1 / high_temperature) for p in base_probabilities]

# Adjusted probabilities with low temperature
adjusted_probabilities_low = [p ** (1 / low_temperature) for p in base_probabilities]

# Normalizing the adjusted probabilities for high temperature
sum_adjusted_probabilities_high = sum(adjusted_probabilities_high)
normalized_probabilities_high = [p / sum_adjusted_probabilities_high for p in adjusted_probabilities_high]

# Normalizing the adjusted probabilities for low temperature
sum_adjusted_probabilities_low = sum(adjusted_probabilities_low)
normalized_probabilities_low = [p / sum_adjusted_probabilities_low for p in adjusted_probabilities_low]

words = [f"word{i}" for i in range(20)]

# Create a DataFrame with the words and their probabilities, adjusted for high and low temperatures
df = pd.DataFrame({
    "word": words,
    "base_probability": base_probabilities,
    "adjusted_probability_high=1.9": adjusted_probabilities_high,
    "normalized_probabilities_high=1.9": normalized_probabilities_high,
    "adjusted_probability_low=0.4": adjusted_probabilities_low,
    "normalized_probabilities_low=0.4": normalized_probabilities_low
})

df
```

<div class="cell-output cell-output-display">

|  | word | base_probability | adjusted_probability_high=1.9 | normalized_probabilities_high=1.9 | adjusted_probability_low=0.4 | normalized_probabilities_low=0.4 |
|----|----|----|----|----|----|----|
| 0 | word0 | 0.19 | 0.417250 | 0.111183 | 0.015736 | 0.493728 |
| 1 | word1 | 0.12 | 0.327611 | 0.087298 | 0.004988 | 0.156515 |
| 2 | word2 | 0.10 | 0.297635 | 0.079310 | 0.003162 | 0.099221 |
| 3 | word3 | 0.09 | 0.281580 | 0.075032 | 0.002430 | 0.076245 |
| 4 | word4 | 0.08 | 0.264654 | 0.070522 | 0.001810 | 0.056797 |
| 5 | word5 | 0.07 | 0.246693 | 0.065736 | 0.001296 | 0.040677 |
| 6 | word6 | 0.06 | 0.227469 | 0.060613 | 0.000882 | 0.027668 |
| 7 | word7 | 0.05 | 0.206656 | 0.055067 | 0.000559 | 0.017540 |
| 8 | word8 | 0.04 | 0.183756 | 0.048965 | 0.000320 | 0.010040 |
| 9 | word9 | 0.03 | 0.157937 | 0.042085 | 0.000156 | 0.004891 |
| 10 | word10 | 0.03 | 0.157937 | 0.042085 | 0.000156 | 0.004891 |
| 11 | word11 | 0.03 | 0.157937 | 0.042085 | 0.000156 | 0.004891 |
| 12 | word12 | 0.02 | 0.127587 | 0.033998 | 0.000057 | 0.001775 |
| 13 | word13 | 0.02 | 0.127587 | 0.033998 | 0.000057 | 0.001775 |
| 14 | word14 | 0.02 | 0.127587 | 0.033998 | 0.000057 | 0.001775 |
| 15 | word15 | 0.01 | 0.088587 | 0.023605 | 0.000010 | 0.000314 |
| 16 | word16 | 0.01 | 0.088587 | 0.023605 | 0.000010 | 0.000314 |
| 17 | word17 | 0.01 | 0.088587 | 0.023605 | 0.000010 | 0.000314 |
| 18 | word18 | 0.01 | 0.088587 | 0.023605 | 0.000010 | 0.000314 |
| 19 | word19 | 0.01 | 0.088587 | 0.023605 | 0.000010 | 0.000314 |

</div>

Read the first row and the last one. At 1.9, `word0` falls from 0.19 to about 0.11 and `word19` rises from 0.01 to about 0.024. The list is flatter, so the model is less certain and its answers vary more. At 0.4 it goes the other way: `word0` rises to 0.49 and `word19` all but disappears.

The probabilities we started from add up to 1, as they should:

```python
df["base_probability"].sum()
```

<div class="cell-output cell-output-display">

```text
1.0
```

</div>

The plot has the three lists as lines:

```python
# plot the probabilities
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.plot(words, base_probabilities, label="Base Probabilities")
plt.plot(words, normalized_probabilities_high, label="High Temperature")
plt.plot(words, normalized_probabilities_low, label="Low Temperature")
plt.xticks(rotation=90)
plt.xlabel("Words")
plt.ylabel("Probability")
plt.legend()
plt.show()
```

<div class="cell-output cell-output-display">

![Line chart of the probabilities of 20 words. Low temperature favours the first word strongly and high temperature flattens the line](./cell-12-output-1.png)

</div>

### Temperature 0 takes the likeliest token <span id="temperature--0-deterministic"></span><span id="temperature-0-deterministic"></span>

The formula can’t divide by 0, so 0 is a special case: the model takes the likeliest token every time. `logprobs=True` asks for the odds along with the text.

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=0,
  seed=seed
)
```

```python
print(response.choices[0].message.content)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#86d6a7">like </span><span style="background:#bfead1">having </span><span style="background:#5ec98a">a </span><span style="background:#b8e7cc">super </span><span style="background:#68cc91">smart </span><span style="background:#9ddeb7">robot </span><span style="background:#71cf98">friend </span><span style="background:#a6e1be">that </span><span style="background:#79d29d">can </span><span style="background:#5fc98a">learn </span><span style="background:#9bdeb7">things </span><span style="background:#9edeb8">on </span><span style="background:#5ec98a">its own. </span><span style="background:#6ece95">Just </span><span style="background:#98dcb4">like </span><span style="background:#5ec98a">how </span><span style="background:#b7e7cb">you </span><span style="background:#70cf97">learn </span><span style="background:#5fc98b">new </span><span style="background:#82d5a4">things </span><span style="background:#60ca8b">by </span><span style="background:#77d19c">practicing </span><span style="background:#92dbb0">and </span><span style="background:#8ad8aa">trying </span><span style="background:#86d7a7">different </span><span style="background:#87d7a8">things, </span><span style="background:#88d7a9">machine </span><span style="background:#5ec98a">learning </span><span style="background:#80d4a3">is </span><span style="background:#5ec98a">when </span><span style="background:#a5e1bd">a </span><span style="background:#7fd4a2">computer </span><span style="background:#70cf97">program </span><span style="background:#5fc98b">learns </span><span style="background:#8bd8ab">from </span><span style="background:#8dd9ac">lots </span><span style="background:#bde9cf">of </span><span style="background:#7fd4a2">examples </span><span style="background:#79d29e">and </span><span style="background:#86d6a7">gets </span><span style="background:#70cf97">better </span><span style="background:#71cf98">at </span><span style="background:#66cc90">doing a </span><span style="background:#6fcf96">task. </span><span style="background:#a3e0bc">For </span><span style="background:#7fd4a2">example, </span><span style="background:#a5e1bd">if </span><span style="background:#b1e5c7">you </span><span style="background:#5ec98a">show the </span><span style="background:#91daaf">robot </span><span style="background:#85d6a6">friend </span><span style="background:#7ad39f">lots </span><span style="background:#7ed4a1">of </span><span style="background:#b1e5c7">pictures </span><span style="background:#6cce94">of </span><span style="background:#81d5a3">cats </span><span style="background:#5ec98a">and dogs, it </span><span style="background:#91daaf">can </span><span style="background:#69cd92">learn </span><span style="background:#67cc91">to </span><span style="background:#80d4a3">tell </span><span style="background:#5fc98a">the </span><span style="background:#6ecf96">difference </span><span style="background:#62ca8d">between </span><span style="background:#63cb8e">them. </span><span style="background:#64cb8e">It's </span><span style="background:#76d19b">like </span><span style="background:#5ec98a">magic, </span><span style="background:#60ca8b">but </span><span style="background:#62ca8d">really </span><span style="background:#9edfb9">it's </span><span style="background:#9edeb8">just </span><span style="background:#a0dfba">the </span><span style="background:#8cd8ab">computer </span><span style="background:#b8e7cc">using </span><span style="background:#a5e1bd">math </span><span style="background:#7cd3a0">and </span><span style="background:#9cdeb7">patterns </span><span style="background:#62ca8d">to </span><span style="background:#5fc98a">figure </span><span style="background:#64cb8f">things </span><span style="background:#abe3c2">out. </span></pre>

</div>

The first five logprobs are the ones in [](#fig-shade):

```python
response.choices[0].logprobs.content[:5] # first 5 tokens
```

<div class="cell-output cell-output-display">

```text
[ChatCompletionTokenLogprob(token='Machine', bytes=[77, 97, 99, 104, 105, 110, 101], logprob=-0.001537835, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' learning', bytes=[32, 108, 101, 97, 114, 110, 105, 110, 103], logprob=-0.00058532227, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' is', bytes=[32, 105, 115], logprob=-0.00044044392, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' like', bytes=[32, 108, 105, 107, 101], logprob=-0.31134152, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' having', bytes=[32, 104, 97, 118, 105, 110, 103], logprob=-1.0659788, top_logprobs=[])]
```

</div>

We turn all of them into probabilities and count how many tokens were likely and how many were not:

```python
probs = []
```

```python
import numpy as np

for res in response.choices[0].logprobs.content:
    probs.append(np.exp(res.logprob))
```

```python
plt.hist(probs);
plt.xlabel("Probability")
plt.ylabel("Count")
plt.show()
```

<div class="cell-output cell-output-display">

![Histogram of token probabilities, with the tallest bar near 1](./cell-18-output-1.png)

</div>

There are no long shots here. Every token had odds of more than a third, and the tallest bar is the one next to 100%.

`system_fingerprint` is a code for the setup OpenAI ran the request on. When it changes, the same seed can give another answer. After that we shade the answer again with the helper:

```python
response.system_fingerprint
```

```python
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#86d6a7">like </span><span style="background:#bfead1">having </span><span style="background:#5ec98a">a </span><span style="background:#bae8cd">super </span><span style="background:#67cc91">smart </span><span style="background:#9cdeb7">robot </span><span style="background:#71cf98">friend </span><span style="background:#a6e1be">that </span><span style="background:#79d29d">can </span><span style="background:#5fc98a">learn </span><span style="background:#9bdeb7">things </span><span style="background:#9edeb8">on </span><span style="background:#5ec98a">its own. </span><span style="background:#6ece95">Just </span><span style="background:#98dcb4">like </span><span style="background:#5ec98a">how </span><span style="background:#b6e7ca">you </span><span style="background:#70cf97">learn </span><span style="background:#5fc98b">new </span><span style="background:#85d6a6">things </span><span style="background:#60ca8b">by </span><span style="background:#77d19c">practicing </span><span style="background:#92dbb0">and </span><span style="background:#8bd8ab">trying </span><span style="background:#86d7a7">different things, </span><span style="background:#88d7a8">machine </span><span style="background:#5ec98a">learning </span><span style="background:#7fd4a2">is </span><span style="background:#5ec98a">when </span><span style="background:#a5e1bd">a </span><span style="background:#7fd4a2">computer </span><span style="background:#70cf97">program </span><span style="background:#5fc98b">learns </span><span style="background:#8bd8ab">from </span><span style="background:#8dd9ac">lots </span><span style="background:#bde9cf">of </span><span style="background:#7fd4a2">examples </span><span style="background:#79d29e">and </span><span style="background:#86d7a7">gets </span><span style="background:#70cf97">better </span><span style="background:#71cf98">at </span><span style="background:#66cc90">doing a </span><span style="background:#6fcf96">task. </span><span style="background:#a3e0bc">For </span><span style="background:#7fd4a2">example, </span><span style="background:#a5e1be">if </span><span style="background:#b1e5c7">you </span><span style="background:#5ec98a">show the </span><span style="background:#91daaf">robot </span><span style="background:#85d6a6">friend </span><span style="background:#7ad39f">lots </span><span style="background:#7ed4a1">of </span><span style="background:#b9e7cc">pictures </span><span style="background:#6bcd93">of </span><span style="background:#82d5a4">cats </span><span style="background:#5ec98a">and dogs, it </span><span style="background:#91daaf">can </span><span style="background:#68cc91">learn </span><span style="background:#67cc91">to </span><span style="background:#7fd4a2">tell </span><span style="background:#5fc98a">the </span><span style="background:#70cf97">difference </span><span style="background:#62ca8d">between </span><span style="background:#63cb8e">them. </span><span style="background:#65cb8f">It's </span><span style="background:#77d19c">like </span><span style="background:#5ec98a">magic, </span><span style="background:#60ca8b">but </span><span style="background:#63cb8e">really </span><span style="background:#a1dfbb">it's </span><span style="background:#9edfb9">just </span><span style="background:#a1dfbb">the </span><span style="background:#8fd9ad">computer </span><span style="background:#b9e7cc">using </span><span style="background:#a2e0bc">math </span><span style="background:#7cd3a0">and </span><span style="background:#97dcb4">patterns </span><span style="background:#63cb8e">to </span><span style="background:#5fc98a">figure </span><span style="background:#67cc90">things </span><span style="background:#aee4c4">out. </span></pre>

</div>

### Temperature 1.6 lets long shots through <span id="high-temperature--more-randomness"></span><span id="high-temperature-more-randomness"></span>

The same question at a temperature of 1.6:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1.6,
  seed=seed
)
```

```python
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#daf3e4">when </span><span style="background:#f2fbf5">computer </span><span style="background:#62ca8d">programs </span><span style="background:#c4ebd4">can </span><span style="background:#61ca8c">learn </span><span style="background:#94dbb1">and </span><span style="background:#dcf3e6">improve </span><span style="background:#bde9cf">by </span><span style="background:#5ec98a">themselves.  </span><br><span style="background:#5ec98a"> </span><br><span style="background:#c3ebd3">Imagine </span><span style="background:#f2fbf6">you </span><span style="background:#73d099">have </span><span style="background:#61ca8c">a </span><span style="background:#60ca8b">puzzle </span><span style="background:#5ec98a">toy </span><span style="background:#f2fbf6">with pictures </span><span style="background:#ade3c3">on </span><span style="background:#f2fbf6">it. </span><span style="background:#c7ecd6">At </span><span style="background:#65cb8f">first </span><span style="background:#80d4a3">it's </span><span style="background:#7ed4a1">all </span><span style="background:#5fc98a">mixed </span><span style="background:#f2fbf6">up </span><span style="background:#83d5a5">and </span><span style="background:#a2e0bc">you </span><span style="background:#70cf97">don't </span><span style="background:#5ec98a">know </span><span style="background:#93dbb1">how </span><span style="background:#62ca8d">to </span><span style="background:#74d09a">make </span><span style="background:#5ec98a">it right. </span><span style="background:#c0ead1">When </span><span style="background:#61ca8c">you </span><span style="background:#f2fbf5">start </span><span style="background:#def4e7">solving </span><span style="background:#b5e6c9">it </span><span style="background:#5ec98a">a </span><span style="background:#f2fbf6">few </span><span style="background:#5ec98a">times, </span><span style="background:#c6ecd6">you </span><span style="background:#f0faf4">start </span><span style="background:#79d29e">getting </span><span style="background:#f2fbf6">better </span><span style="background:#75d19b">and </span><span style="background:#5ec98a">can </span><span style="background:#5fc98a">finish </span><span style="background:#67cc90">the </span><span style="background:#cdeedb">puzzle </span><span style="background:#eaf8f0">faster. </span><span style="background:#65cb8f">That's </span><span style="background:#7fd4a2">how </span><span style="background:#eef9f3">machines </span><span style="background:#e6f7ed">work </span><span style="background:#eff9f3">too, </span><span style="background:#5fc98b">they </span><span style="background:#6ecf96">start </span><span style="background:#69cd92">with </span><span style="background:#96dcb2">learning </span><span style="background:#5fc98b">puzzles </span><span style="background:#c5ecd5">and </span><span style="background:#ebf8f1">every </span><span style="background:#f2fbf5">time </span><span style="background:#63cb8e">they </span><span style="background:#ebf8f0">make </span><span style="background:#c6ecd6">a </span><span style="background:#c6ecd5">mistake, </span><span style="background:#84d6a6">they </span><span style="background:#f2fbf6">remember that </span><span style="background:#8ad8aa">and </span><span style="background:#f2fbf6">try </span><span style="background:#5ec98a">not to </span><span style="background:#f0faf4">make </span><span style="background:#67cc91">the </span><span style="background:#5fc98b">same </span><span style="background:#67cc90">mistake </span><span style="background:#5fc98a">again. </span><span style="background:#f1faf5">They </span><span style="background:#effaf4">keep </span><span style="background:#9edeb8">getting </span><span style="background:#6cce94">better </span><span style="background:#b5e6c9">and </span><span style="background:#5ec98a">better! </span><span style="background:#83d5a5">They </span><span style="background:#aae3c2">can </span><span style="background:#5ec98a">use what </span><span style="background:#62ca8d">they </span><span style="background:#6fcf96">have </span><span style="background:#c9edd8">learned </span><span style="background:#69cd92">to </span><span style="background:#bfead1">help </span><span style="background:#81d5a4">us, </span><span style="background:#7ad29e">like </span><span style="background:#72d098">find </span><span style="background:#f2fbf6">things </span><span style="background:#f0faf4">on </span><span style="background:#79d29e">the </span><span style="background:#dff4e8">internet </span><span style="background:#d3f0df">or </span><span style="background:#5ec98a">even </span><span style="background:#e3f6eb">drive </span><span style="background:#5ec98a">cars. </span></pre>

</div>

This answer takes another road at the fourth word, “when” instead of “like”. The word after it, “computer”, had odds of under 1%. The API reports the odds from before the temperature changes them: “when” has the same shade here as in the next answer, at temperature 1. So a pale word is one that the model itself thought unlikely.

```python
probs = []
for res in response.choices[0].logprobs.content:
    probs.append(np.exp(res.logprob))

plt.hist(probs);
plt.xlabel("Probability")
plt.ylabel("Count")
plt.show()
```

<div class="cell-output cell-output-display">

![Histogram of token probabilities, with tall bars at both ends, near 0 and near 1](./cell-23-output-1.png)

</div>

About 27 of some 125 tokens had odds under 10%. At temperature 0 there were none.

### Temperature 1 is the default <span id="temperature--1--default"></span><span id="temperature-1-default"></span>

At 1, dividing the scores changes nothing, and the tokens are drawn with the odds the model gave them.

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed
)
```

```python
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#daf3e4">when </span><span style="background:#7fd4a2">computers </span><span style="background:#91daaf">learn </span><span style="background:#ddf4e6">things </span><span style="background:#9fdfb9">on </span><span style="background:#5ec98a">their own, </span><span style="background:#95dbb2">just </span><span style="background:#afe4c5">like </span><span style="background:#5ec98a">how </span><span style="background:#7cd3a0">you </span><span style="background:#80d4a3">learn </span><span style="background:#5ec98a">new </span><span style="background:#71cf98">things. </span><span style="background:#5ec98a">Imagine </span><span style="background:#cceeda">you </span><span style="background:#b1e5c6">have </span><span style="background:#69cd92">a </span><span style="background:#61ca8c">special </span><span style="background:#5fc98a">toy </span><span style="background:#cfefdc">that </span><span style="background:#b3e5c7">can </span><span style="background:#62ca8d">remember </span><span style="background:#72d098">things </span><span style="background:#f0faf4">it </span><span style="background:#c2ebd3">sees </span><span style="background:#eff9f3">and </span><span style="background:#72d098">hears. </span><span style="background:#94dbb1">When </span><span style="background:#7fd4a2">you </span><span style="background:#61ca8c">show </span><span style="background:#c6ecd6">it </span><span style="background:#62ca8d">a </span><span style="background:#65cb8f">picture </span><span style="background:#82d5a4">of </span><span style="background:#70cf97">a cat </span><span style="background:#5fc98a">and </span><span style="background:#64cb8f">tell </span><span style="background:#95dbb2">it </span><span style="background:#a0dfba">"this </span><span style="background:#8dd9ac">is </span><span style="background:#5ec98a">a </span><span style="background:#c7ecd6">cat," </span><span style="background:#94dbb1">the </span><span style="background:#5ec98a">toy remembers that. </span><span style="background:#83d5a5">Then, </span><span style="background:#c7ecd6">when </span><span style="background:#5ec98a">you </span><span style="background:#82d5a4">show </span><span style="background:#88d7a9">it </span><span style="background:#8ed9ad">another </span><span style="background:#74d09a">picture </span><span style="background:#66cc90">of </span><span style="background:#6dce95">a </span><span style="background:#65cb8f">cat </span><span style="background:#5ec98a">without </span><span style="background:#5fc98a">telling </span><span style="background:#b3e5c7">it </span><span style="background:#5ec98a">anything, </span><span style="background:#7ad39f">the </span><span style="background:#5fc98a">toy </span><span style="background:#61ca8c">can </span><span style="background:#e9f8ef">recognize </span><span style="background:#6acd93">that </span><span style="background:#5ec98a">it's </span><span style="background:#b2e5c7">a </span><span style="background:#5ec98a">cat </span><span style="background:#70cf97">too! </span><span style="background:#5ec98a">This </span><span style="background:#73d09a">is </span><span style="background:#ddf4e6">because </span><span style="background:#94dbb1">the </span><span style="background:#5ec98a">toy </span><span style="background:#85d6a6">learned </span><span style="background:#6acd93">from </span><span style="background:#5ec98a">the </span><span style="background:#bde9cf">first </span><span style="background:#ace3c2">picture.  </span><br><span style="background:#ace3c2"> </span><br><span style="background:#e9f8ef">Machine </span><span style="background:#5fc98a">learning </span><span style="background:#9ddeb7">is </span><span style="background:#69cd92">like </span><span style="background:#5ec98a">that </span><span style="background:#b8e7cc">toy, </span><span style="background:#80d4a3">but </span><span style="background:#60ca8b">with </span><span style="background:#5fc98a">big </span><span style="background:#5fc98b">computers. </span><span style="background:#9cdeb7">They </span><span style="background:#b7e7cb">can </span><span style="background:#c5ecd5">learn </span><span style="background:#5ec98a">from </span><span style="background:#8ed9ad">lots </span><span style="background:#83d5a5">of </span><span style="background:#a8e2c0">pictures, </span><span style="background:#b1e5c7">sounds, </span><span style="background:#72d099">and </span><span style="background:#5fc98b">information </span><span style="background:#daf3e4">to </span><span style="background:#dbf3e5">understand </span><span style="background:#77d19c">things </span><span style="background:#93dbb1">all </span><span style="background:#9edfb9">by </span><span style="background:#79d29e">themselves. </span><span style="background:#70cf97">The </span><span style="background:#77d19c">more </span><span style="background:#64cb8f">they </span><span style="background:#94dbb1">learn, </span><span style="background:#71cf98">the </span><span style="background:#99ddb5">smarter </span><span style="background:#61ca8c">they </span><span style="background:#5ec98a">become. </span><span style="background:#88d7a8">They </span><span style="background:#d3f0df">can </span><span style="background:#90daae">even </span><span style="background:#d0efdd">help </span><span style="background:#aee4c4">us </span><span style="background:#ebf8f1">do </span><span style="background:#63cb8e">things </span><span style="background:#5ec98a">like </span><span style="background:#5fc98b">finding </span><span style="background:#f2fbf5">answers </span><span style="background:#6acd93">to </span><span style="background:#8fdaae">questions, </span><span style="background:#5fc98a">predicting </span><span style="background:#5ec98a">what might </span><span style="background:#bae8cd">happen </span><span style="background:#5fc98a">next, </span><span style="background:#7cd3a0">and </span><span style="background:#b4e6c9">making </span><span style="background:#81d5a4">decisions. </span><span style="background:#5fc98b">It's </span><span style="background:#c0ead2">like </span><span style="background:#81d5a4">having </span><span style="background:#b3e5c7">a </span><span style="background:#abe3c2">really </span><span style="background:#7ad39f">smart </span><span style="background:#77d19c">friend </span><span style="background:#ceefdc">who </span><span style="background:#eff9f3">knows </span><span style="background:#6dce95">so </span><span style="background:#74d09a">many </span><span style="background:#9ddeb7">things! </span></pre>

</div>

```python
probs = []
for res in response.choices[0].logprobs.content:
    probs.append(np.exp(res.logprob))

plt.hist(probs)
plt.xlabel("Probability")
plt.ylabel("Count")
plt.show()
```

<div class="cell-output cell-output-display">

![Histogram of token probabilities, with the tallest bar near 1](./cell-26-output-1.png)

</div>

This time only about 8 of some 175 tokens had odds under 10%.

### What OpenAI recommends for temperature <span id="openai-recommendations-for-temperature"></span>

[](#fig-temperatures) puts the three answers together.

![Answers at temperature 0, 1.6 and 1, with likely tokens in green and unlikely ones in white](./cell-39-1-image-3.png)

*The answers at temperature 0, 1.6 and 1. The higher the temperature, the more white. {#fig-temperatures}*

The default is 1 and the range is 0 to 2. OpenAI’s description ([](#fig-temperature-docs)) calls a value like 0.8 more random and one like 0.2 more focused. It also advises changing `temperature` or `top_p`, not both.

![OpenAI’s description of temperature: between 0 and 2, default 1. Higher values are more random](./cell-39-2-image.png)

*The description of `temperature` in OpenAI’s documentation when this post was written. {#fig-temperature-docs}*

## top_p drops the unlikely tokens <span id="top-p-nucleus-sampling"></span>

**top_p** shortens the list instead of reshaping it. It starts at the likeliest token and adds up the odds until they reach `p`. The tokens up to that point stay, and the rest can’t be picked. The method is also called [nucleus sampling](https://arxiv.org/abs/1904.09751), because it draws only from the core of the list. [](#fig-cut) does it to our 20 words.

<figure class="figure" id="fig-cut" data-draw="temperature/cut">
<figcaption>The same 20 words, cut at 0.8 and at 0.2. The odds of the words that stay are scaled up until they add up to 100% again.</figcaption>
</figure>

The lower `p`, the shorter the list and the more predictable the answer. In code, `cumsum` adds up the probabilities from the top:

```python
df_p = df[['word', 'base_probability']].copy()

df_p['cumulative_probability'] = df_p['base_probability'].cumsum()

df_p
```

<div class="cell-output cell-output-display">

|     | word   | base_probability | cumulative_probability |
|-----|--------|------------------|------------------------|
| 0   | word0  | 0.19             | 0.19                   |
| 1   | word1  | 0.12             | 0.31                   |
| 2   | word2  | 0.10             | 0.41                   |
| 3   | word3  | 0.09             | 0.50                   |
| 4   | word4  | 0.08             | 0.58                   |
| 5   | word5  | 0.07             | 0.65                   |
| 6   | word6  | 0.06             | 0.71                   |
| 7   | word7  | 0.05             | 0.76                   |
| 8   | word8  | 0.04             | 0.80                   |
| 9   | word9  | 0.03             | 0.83                   |
| 10  | word10 | 0.03             | 0.86                   |
| 11  | word11 | 0.03             | 0.89                   |
| 12  | word12 | 0.02             | 0.91                   |
| 13  | word13 | 0.02             | 0.93                   |
| 14  | word14 | 0.02             | 0.95                   |
| 15  | word15 | 0.01             | 0.96                   |
| 16  | word16 | 0.01             | 0.97                   |
| 17  | word17 | 0.01             | 0.98                   |
| 18  | word18 | 0.01             | 0.99                   |
| 19  | word19 | 0.01             | 1.00                   |

</div>

With a `top_p` of 0.8, the words marked in yellow stay. They are the first nine, `word0` to `word8`. The next line of code marks them by checking for sums of 0.8 or less. That works here because the ninth word lands exactly on 0.8. At 0.2 it would mark only `word0`, while `top_p` also keeps the word that takes the sum past the limit, as in [](#fig-cut).

```python
df_p.style.apply(lambda x: ['background: yellow' if x.cumulative_probability <= 0.8 else '' for i in x], axis=1)
```

<div class="cell-output cell-output-display">

<style type="text/css">
#T_b7719_row0_col0, #T_b7719_row0_col1, #T_b7719_row0_col2, #T_b7719_row1_col0, #T_b7719_row1_col1, #T_b7719_row1_col2, #T_b7719_row2_col0, #T_b7719_row2_col1, #T_b7719_row2_col2, #T_b7719_row3_col0, #T_b7719_row3_col1, #T_b7719_row3_col2, #T_b7719_row4_col0, #T_b7719_row4_col1, #T_b7719_row4_col2, #T_b7719_row5_col0, #T_b7719_row5_col1, #T_b7719_row5_col2, #T_b7719_row6_col0, #T_b7719_row6_col1, #T_b7719_row6_col2, #T_b7719_row7_col0, #T_b7719_row7_col1, #T_b7719_row7_col2, #T_b7719_row8_col0, #T_b7719_row8_col1, #T_b7719_row8_col2 {
  background: yellow;
}
</style>
<table id="T_b7719" data-quarto-postprocess="true" class="table table-sm table-striped small">
<thead>
<tr class="header">
<th class="blank level0" data-quarto-table-cell-role="th">&nbsp;</th>
<th id="T_b7719_level0_col0" class="col_heading level0 col0" data-quarto-table-cell-role="th">word</th>
<th id="T_b7719_level0_col1" class="col_heading level0 col1" data-quarto-table-cell-role="th">base_probability</th>
<th id="T_b7719_level0_col2" class="col_heading level0 col2" data-quarto-table-cell-role="th">cumulative_probability</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td id="T_b7719_level0_row0" class="row_heading level0 row0" data-quarto-table-cell-role="th">0</td>
<td id="T_b7719_row0_col0" class="data row0 col0">word0</td>
<td id="T_b7719_row0_col1" class="data row0 col1">0.190000</td>
<td id="T_b7719_row0_col2" class="data row0 col2">0.190000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row1" class="row_heading level0 row1" data-quarto-table-cell-role="th">1</td>
<td id="T_b7719_row1_col0" class="data row1 col0">word1</td>
<td id="T_b7719_row1_col1" class="data row1 col1">0.120000</td>
<td id="T_b7719_row1_col2" class="data row1 col2">0.310000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row2" class="row_heading level0 row2" data-quarto-table-cell-role="th">2</td>
<td id="T_b7719_row2_col0" class="data row2 col0">word2</td>
<td id="T_b7719_row2_col1" class="data row2 col1">0.100000</td>
<td id="T_b7719_row2_col2" class="data row2 col2">0.410000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row3" class="row_heading level0 row3" data-quarto-table-cell-role="th">3</td>
<td id="T_b7719_row3_col0" class="data row3 col0">word3</td>
<td id="T_b7719_row3_col1" class="data row3 col1">0.090000</td>
<td id="T_b7719_row3_col2" class="data row3 col2">0.500000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row4" class="row_heading level0 row4" data-quarto-table-cell-role="th">4</td>
<td id="T_b7719_row4_col0" class="data row4 col0">word4</td>
<td id="T_b7719_row4_col1" class="data row4 col1">0.080000</td>
<td id="T_b7719_row4_col2" class="data row4 col2">0.580000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row5" class="row_heading level0 row5" data-quarto-table-cell-role="th">5</td>
<td id="T_b7719_row5_col0" class="data row5 col0">word5</td>
<td id="T_b7719_row5_col1" class="data row5 col1">0.070000</td>
<td id="T_b7719_row5_col2" class="data row5 col2">0.650000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row6" class="row_heading level0 row6" data-quarto-table-cell-role="th">6</td>
<td id="T_b7719_row6_col0" class="data row6 col0">word6</td>
<td id="T_b7719_row6_col1" class="data row6 col1">0.060000</td>
<td id="T_b7719_row6_col2" class="data row6 col2">0.710000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row7" class="row_heading level0 row7" data-quarto-table-cell-role="th">7</td>
<td id="T_b7719_row7_col0" class="data row7 col0">word7</td>
<td id="T_b7719_row7_col1" class="data row7 col1">0.050000</td>
<td id="T_b7719_row7_col2" class="data row7 col2">0.760000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row8" class="row_heading level0 row8" data-quarto-table-cell-role="th">8</td>
<td id="T_b7719_row8_col0" class="data row8 col0">word8</td>
<td id="T_b7719_row8_col1" class="data row8 col1">0.040000</td>
<td id="T_b7719_row8_col2" class="data row8 col2">0.800000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row9" class="row_heading level0 row9" data-quarto-table-cell-role="th">9</td>
<td id="T_b7719_row9_col0" class="data row9 col0">word9</td>
<td id="T_b7719_row9_col1" class="data row9 col1">0.030000</td>
<td id="T_b7719_row9_col2" class="data row9 col2">0.830000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row10" class="row_heading level0 row10" data-quarto-table-cell-role="th">10</td>
<td id="T_b7719_row10_col0" class="data row10 col0">word10</td>
<td id="T_b7719_row10_col1" class="data row10 col1">0.030000</td>
<td id="T_b7719_row10_col2" class="data row10 col2">0.860000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row11" class="row_heading level0 row11" data-quarto-table-cell-role="th">11</td>
<td id="T_b7719_row11_col0" class="data row11 col0">word11</td>
<td id="T_b7719_row11_col1" class="data row11 col1">0.030000</td>
<td id="T_b7719_row11_col2" class="data row11 col2">0.890000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row12" class="row_heading level0 row12" data-quarto-table-cell-role="th">12</td>
<td id="T_b7719_row12_col0" class="data row12 col0">word12</td>
<td id="T_b7719_row12_col1" class="data row12 col1">0.020000</td>
<td id="T_b7719_row12_col2" class="data row12 col2">0.910000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row13" class="row_heading level0 row13" data-quarto-table-cell-role="th">13</td>
<td id="T_b7719_row13_col0" class="data row13 col0">word13</td>
<td id="T_b7719_row13_col1" class="data row13 col1">0.020000</td>
<td id="T_b7719_row13_col2" class="data row13 col2">0.930000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row14" class="row_heading level0 row14" data-quarto-table-cell-role="th">14</td>
<td id="T_b7719_row14_col0" class="data row14 col0">word14</td>
<td id="T_b7719_row14_col1" class="data row14 col1">0.020000</td>
<td id="T_b7719_row14_col2" class="data row14 col2">0.950000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row15" class="row_heading level0 row15" data-quarto-table-cell-role="th">15</td>
<td id="T_b7719_row15_col0" class="data row15 col0">word15</td>
<td id="T_b7719_row15_col1" class="data row15 col1">0.010000</td>
<td id="T_b7719_row15_col2" class="data row15 col2">0.960000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row16" class="row_heading level0 row16" data-quarto-table-cell-role="th">16</td>
<td id="T_b7719_row16_col0" class="data row16 col0">word16</td>
<td id="T_b7719_row16_col1" class="data row16 col1">0.010000</td>
<td id="T_b7719_row16_col2" class="data row16 col2">0.970000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row17" class="row_heading level0 row17" data-quarto-table-cell-role="th">17</td>
<td id="T_b7719_row17_col0" class="data row17 col0">word17</td>
<td id="T_b7719_row17_col1" class="data row17 col1">0.010000</td>
<td id="T_b7719_row17_col2" class="data row17 col2">0.980000</td>
</tr>
<tr class="odd">
<td id="T_b7719_level0_row18" class="row_heading level0 row18" data-quarto-table-cell-role="th">18</td>
<td id="T_b7719_row18_col0" class="data row18 col0">word18</td>
<td id="T_b7719_row18_col1" class="data row18 col1">0.010000</td>
<td id="T_b7719_row18_col2" class="data row18 col2">0.990000</td>
</tr>
<tr class="even">
<td id="T_b7719_level0_row19" class="row_heading level0 row19" data-quarto-table-cell-role="th">19</td>
<td id="T_b7719_row19_col0" class="data row19 col0">word19</td>
<td id="T_b7719_row19_col1" class="data row19 col1">0.010000</td>
<td id="T_b7719_row19_col2" class="data row19 col2">1.000000</td>
</tr>
</tbody>
</table>

</div>

```python
df_p["base_probability"].sum()
```

<div class="cell-output cell-output-display">

```text
1.0
```

</div>

### top_p 1 keeps every token <span id="high-top-p--includes-more-tokens-to-sample"></span><span id="high-top-p-includes-more-tokens-to-sample"></span>

At 1, the default, nothing is cut:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=1,
  seed=seed
)
```

```python
print(response.choices[0].message.content)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#daf3e4">when </span><span style="background:#7fd4a2">computers </span><span style="background:#91daaf">learn </span><span style="background:#ddf4e6">things </span><span style="background:#9fdfb9">on </span><span style="background:#5ec98a">their own, </span><span style="background:#96dcb2">just </span><span style="background:#afe4c5">like </span><span style="background:#5ec98a">how </span><span style="background:#7ed4a1">you </span><span style="background:#80d4a3">learn </span><span style="background:#5ec98a">new </span><span style="background:#70cf97">things. </span><span style="background:#5ec98a">Imagine </span><span style="background:#cceeda">you </span><span style="background:#b1e5c6">have </span><span style="background:#69cd92">a </span><span style="background:#61ca8c">special </span><span style="background:#5fc98a">toy </span><span style="background:#cfefdc">that </span><span style="background:#b3e5c7">can </span><span style="background:#62ca8d">remember </span><span style="background:#72d099">things </span><span style="background:#f0faf4">it </span><span style="background:#c2ebd3">sees </span><span style="background:#eff9f3">and </span><span style="background:#72d098">hears. </span><span style="background:#94dbb1">When </span><span style="background:#7fd4a2">you </span><span style="background:#61ca8c">show </span><span style="background:#c6ecd6">it </span><span style="background:#62ca8d">a </span><span style="background:#65cb8f">picture </span><span style="background:#81d5a4">of </span><span style="background:#6fcf96">a </span><span style="background:#70cf97">cat </span><span style="background:#5fc98a">and </span><span style="background:#64cb8f">tell </span><span style="background:#95dbb2">it </span><span style="background:#9fdfb9">"this </span><span style="background:#8dd9ac">is </span><span style="background:#5ec98a">a </span><span style="background:#c7ecd6">cat," </span><span style="background:#94dbb1">the </span><span style="background:#5ec98a">toy remembers that. </span><span style="background:#83d5a5">Then, </span><span style="background:#c7ecd7">when </span><span style="background:#5ec98a">you </span><span style="background:#82d5a4">show </span><span style="background:#88d7a8">it </span><span style="background:#8dd9ac">another </span><span style="background:#73d09a">picture </span><span style="background:#66cc90">of </span><span style="background:#6dce95">a </span><span style="background:#64cb8f">cat </span><span style="background:#5ec98a">without </span><span style="background:#5fc98a">telling </span><span style="background:#b2e5c7">it </span><span style="background:#5ec98a">anything, </span><span style="background:#7ad39f">the </span><span style="background:#5fc98a">toy </span><span style="background:#61ca8c">can </span><span style="background:#e9f8ef">recognize </span><span style="background:#69cd92">that </span><span style="background:#5ec98a">it's </span><span style="background:#b3e5c7">a </span><span style="background:#5ec98a">cat </span><span style="background:#70cf97">too! </span><span style="background:#5ec98a">This </span><span style="background:#74d09a">is </span><span style="background:#ddf4e6">because </span><span style="background:#93dbb1">the </span><span style="background:#5ec98a">toy </span><span style="background:#85d6a6">learned </span><span style="background:#69cd92">from </span><span style="background:#5ec98a">the </span><span style="background:#bee9d0">first </span><span style="background:#aae2c1">picture.  </span><br><span style="background:#aae2c1"> </span><br><span style="background:#e9f8ef">Machine </span><span style="background:#5fc98a">learning </span><span style="background:#9edfb9">is </span><span style="background:#69cd92">like </span><span style="background:#5ec98a">that </span><span style="background:#b8e7cc">toy, </span><span style="background:#80d4a3">but </span><span style="background:#60ca8b">with </span><span style="background:#5fc98a">big </span><span style="background:#5fc98b">computers. </span><span style="background:#94dbb1">They </span><span style="background:#b9e7cc">can </span><span style="background:#c6ecd6">learn </span><span style="background:#5ec98a">from </span><span style="background:#8dd9ac">lots </span><span style="background:#83d5a5">of </span><span style="background:#aae2c1">pictures, </span><span style="background:#b1e5c7">sounds, </span><span style="background:#72d099">and </span><span style="background:#5fc98b">information </span><span style="background:#d9f2e3">to </span><span style="background:#dbf3e5">understand </span><span style="background:#77d19c">things </span><span style="background:#92dbb0">all </span><span style="background:#9cdeb7">by </span><span style="background:#79d29e">themselves. </span><span style="background:#70cf97">The </span><span style="background:#74d09a">more </span><span style="background:#64cb8f">they </span><span style="background:#94dbb1">learn, </span><span style="background:#72d099">the </span><span style="background:#98dcb4">smarter </span><span style="background:#61ca8c">they </span><span style="background:#5ec98a">become. </span><span style="background:#86d6a7">They </span><span style="background:#d0efdd">can </span><span style="background:#90daae">even </span><span style="background:#cfefdc">help </span><span style="background:#aee4c4">us </span><span style="background:#ebf8f1">do </span><span style="background:#63cb8e">things </span><span style="background:#5ec98a">like </span><span style="background:#5fc98b">finding </span><span style="background:#f2fbf5">answers </span><span style="background:#6bcd93">to </span><span style="background:#8fd9ad">questions, </span><span style="background:#5fc98a">predicting </span><span style="background:#5ec98a">what might </span><span style="background:#bae8cd">happen </span><span style="background:#5fc98a">next, </span><span style="background:#7dd3a0">and </span><span style="background:#b3e6c8">making </span><span style="background:#7fd4a2">decisions. </span><span style="background:#5fc98b">It's </span><span style="background:#c2ead2">like </span><span style="background:#81d5a3">having </span><span style="background:#b3e5c7">a </span><span style="background:#abe3c2">really </span><span style="background:#7ad29e">smart </span><span style="background:#77d19c">friend </span><span style="background:#cfefdc">who </span><span style="background:#eff9f3">knows </span><span style="background:#6dce95">so </span><span style="background:#73d09a">many </span><span style="background:#9bdeb7">things! </span></pre>

</div>

This is the answer we got at temperature 1, word for word. The two requests are the same, because each one leaves the other setting at its default, and here the seed did its job.

```python
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

```text
Machine learning is when computers learn things on their own, just like how you learn new things. Imagine you have a special toy that can remember things it sees and hears. When you show it a picture of a cat and tell it "this is a cat," the toy remembers that. Then, when you show it another picture of a cat without telling it anything, the toy can recognize that it's a cat too! This is because the toy learned from the first picture.   Machine learning is like that toy, but with big computers. They can learn from lots of pictures, sounds, and information to understand things all by themselves. The more they learn, the smarter they become. They can even help us do things like finding answers to questions, predicting what might happen next, and making decisions. It's like having a really smart friend who knows so many things! 
```

</div>

The first five logprobs show where this answer leaves the one at temperature 0:

```python
response.choices[0].logprobs.content[:5] # first 5 tokens
```

<div class="cell-output cell-output-display">

```text
[ChatCompletionTokenLogprob(token='Machine', bytes=[77, 97, 99, 104, 105, 110, 101], logprob=-0.0015492603, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' learning', bytes=[32, 108, 101, 97, 114, 110, 105, 110, 103], logprob=-0.0005857991, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' is', bytes=[32, 105, 115], logprob=-0.00047642877, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' when', bytes=[32, 119, 104, 101, 110], logprob=-1.7854097, top_logprobs=[]),
 ChatCompletionTokenLogprob(token=' computers', bytes=[32, 99, 111, 109, 112, 117, 116, 101, 114, 115], logprob=-0.25018257, top_logprobs=[])]
```

</div>

“when” has a logprob of −1.79, or odds of 17%. At temperature 0 its place went to “like”, with 73%.

```python
probs = []
for res in response.choices[0].logprobs.content:
    probs.append(np.exp(res.logprob))

plt.hist(probs);
plt.xlabel("Probability")
plt.ylabel("Count")
plt.show()
```

<div class="cell-output cell-output-display">

![Histogram of token probabilities, with the tallest bar near 1](./cell-34-output-1.png)

</div>

### top_p 0.2 keeps only the favourites <span id="low-top-p--more-deterministic"></span><span id="low-top-p-more-deterministic"></span>

At 0.2, a favourite with odds of 20% or more is alone on the list. After “Machine learning is”, that is “like” with its 73%.

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=0.2,
  seed=seed
)
```

```python
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#86d6a7">like </span><span style="background:#c0ead1">having </span><span style="background:#5ec98a">a </span><span style="background:#bae8cd">super </span><span style="background:#68cc91">smart </span><span style="background:#9ddeb7">robot </span><span style="background:#71cf98">friend </span><span style="background:#a6e1be">that </span><span style="background:#79d29d">can </span><span style="background:#5fc98a">learn </span><span style="background:#9bdeb7">things </span><span style="background:#9edeb8">on </span><span style="background:#5ec98a">its own. </span><span style="background:#6ece95">Just </span><span style="background:#98dcb4">like </span><span style="background:#5ec98a">how </span><span style="background:#b7e7cb">you </span><span style="background:#70cf97">learn </span><span style="background:#5fc98b">new </span><span style="background:#83d5a5">things </span><span style="background:#60ca8b">by </span><span style="background:#77d19c">practicing </span><span style="background:#92dbb0">and </span><span style="background:#8ad8aa">trying </span><span style="background:#86d7a7">different </span><span style="background:#87d7a8">things, </span><span style="background:#88d7a9">machine </span><span style="background:#5ec98a">learning </span><span style="background:#7fd4a2">is </span><span style="background:#5ec98a">when </span><span style="background:#a5e1bd">a </span><span style="background:#7fd4a2">computer </span><span style="background:#70cf97">program </span><span style="background:#5fc98b">learns </span><span style="background:#8bd8ab">from </span><span style="background:#8dd9ac">lots </span><span style="background:#bee9d0">of </span><span style="background:#7fd4a2">examples </span><span style="background:#79d29e">and </span><span style="background:#85d6a6">gets </span><span style="background:#70cf97">better at </span><span style="background:#66cc90">doing </span><span style="background:#65cb8f">a </span><span style="background:#6fcf96">task. </span><span style="background:#a3e0bc">For </span><span style="background:#7fd4a2">example, </span><span style="background:#a5e1bd">if </span><span style="background:#b1e5c7">you </span><span style="background:#5ec98a">show the </span><span style="background:#90daae">robot </span><span style="background:#85d6a6">friend </span><span style="background:#7ad29e">lots </span><span style="background:#7ed4a1">of </span><span style="background:#b1e5c7">pictures </span><span style="background:#6cce94">of </span><span style="background:#81d5a4">cats </span><span style="background:#5ec98a">and dogs, it </span><span style="background:#91daaf">can </span><span style="background:#69cd92">learn </span><span style="background:#68cc91">to </span><span style="background:#7fd4a2">tell </span><span style="background:#5fc98a">the </span><span style="background:#6ecf96">difference </span><span style="background:#62ca8d">between </span><span style="background:#63cb8e">them. </span><span style="background:#64cb8e">It's </span><span style="background:#75d19b">like </span><span style="background:#5ec98a">magic, </span><span style="background:#60ca8b">but </span><span style="background:#63cb8e">really </span><span style="background:#9edfb9">it's </span><span style="background:#9edeb8">just </span><span style="background:#a6e1be">the </span><span style="background:#8cd8ab">computer </span><span style="background:#b9e7cc">using </span><span style="background:#a5e1bd">math </span><span style="background:#7cd3a0">and </span><span style="background:#9cdeb7">patterns </span><span style="background:#62ca8d">to </span><span style="background:#5fc98a">figure </span><span style="background:#64cb8f">things </span><span style="background:#abe3c2">out. </span></pre>

</div>

**This is the answer from temperature 0, word for word.** Every token in that answer had odds of more than a third, so with a cut at 0.2 there was never a second one to pick.

```python
probs = []
for res in response.choices[0].logprobs.content:
    probs.append(np.exp(res.logprob))

plt.hist(probs);
plt.xlabel("Probability")
plt.ylabel("Count")
plt.show()
```

<div class="cell-output cell-output-display">

![Histogram of token probabilities, with the tallest bar near 1](./cell-37-output-1.png)

</div>

### What OpenAI recommends for top_p <span id="openai-recommendations-for-top-p"></span>

In OpenAI’s own example ([](#fig-top-p-docs)), 0.1 means that only the tokens in the top 10% of the odds are considered. The advice is the same as before: change this or `temperature`, not both.

![OpenAI’s description of top_p: 0.1 means only the tokens in the top 10% of probability are considered](./cell-56-1-image.png)

*The description of `top_p` in OpenAI’s documentation when this post was written. {#fig-top-p-docs}*

[](#fig-top-ps) has the two answers together.

![Answers at top-p 1 and top-p 0.2, with likely tokens in green](./cell-57-1-image-2.png)

*The answers at a `top_p` of 1 and of 0.2. {#fig-top-ps}*

## Temperature and top_p together <span id="interactions-between-temperature-and-top-p"></span>

OpenAI advises against changing both. What happens if we do? We try the four combinations of a high and a low value.

### High temperature, high top_p <span id="high-temperature-high-top-p"></span>

A temperature of 1.6 with nothing cut from the list:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=1,
  temperature=1.6,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#d9f2e3">when </span><span style="background:#f2fbf5">computer </span><span style="background:#62ca8d">programs </span><span style="background:#c4ebd4">can </span><span style="background:#61ca8c">learn </span><span style="background:#95dbb2">and </span><span style="background:#ddf4e6">improve </span><span style="background:#bce9ce">by </span><span style="background:#5ec98a">themselves.  </span><br><span style="background:#5ec98a"> </span><br><span style="background:#c4ebd4">Imagine </span><span style="background:#f2fbf6">you </span><span style="background:#72d099">have </span><span style="background:#61ca8c">a </span><span style="background:#60ca8b">puzzle </span><span style="background:#5ec98a">toy </span><span style="background:#f2fbf6">with pictures </span><span style="background:#abe3c2">on </span><span style="background:#f2fbf6">it. </span><span style="background:#c9edd8">At </span><span style="background:#65cb8f">first </span><span style="background:#81d5a4">it's </span><span style="background:#7fd4a2">all </span><span style="background:#5fc98a">mixed </span><span style="background:#f2fbf6">up </span><span style="background:#80d4a3">and </span><span style="background:#a3e0bc">you </span><span style="background:#6ece95">don't </span><span style="background:#5ec98a">know </span><span style="background:#92dab0">how </span><span style="background:#62ca8d">to </span><span style="background:#74d09a">make </span><span style="background:#5ec98a">it right. </span><span style="background:#c0ead1">When </span><span style="background:#61ca8c">you </span><span style="background:#f2fbf5">start </span><span style="background:#ddf4e6">solving </span><span style="background:#b0e5c6">it </span><span style="background:#5ec98a">a </span><span style="background:#f2fbf6">few </span><span style="background:#5fc98a">times, </span><span style="background:#c5ecd5">you </span><span style="background:#f0faf4">start </span><span style="background:#7ad29e">getting </span><span style="background:#f2fbf6">better </span><span style="background:#7ed4a1">and </span><span style="background:#5ec98a">can </span><span style="background:#5fc98a">finish </span><span style="background:#67cc91">the </span><span style="background:#ceefdc">puzzle </span><span style="background:#eaf8ef">faster.  </span><br><span style="background:#eaf8ef"> </span><br><span style="background:#64cb8f">Machine </span><span style="background:#7fd4a2">learning </span><span style="background:#edf9f2">works </span><span style="background:#e5f6ec">a </span><span style="background:#eff9f3">bit </span><span style="background:#5fc98b">like </span><span style="background:#6fcf96">that. </span><span style="background:#69cd92">It's </span><span style="background:#def4e7">like </span><span style="background:#8bd8ab">a </span><span style="background:#5ec98a">really </span><span style="background:#e7f7ee">smart </span><span style="background:#e6f7ed">program </span><span style="background:#6acd93">that </span><span style="background:#5ec98a">learns </span><span style="background:#61ca8c">from </span><span style="background:#7cd3a0">doing </span><span style="background:#e0f5e9">things </span><span style="background:#73d09a">over </span><span style="background:#a7e2bf">and </span><span style="background:#bbe8ce">over </span><span style="background:#f2fbf5">again. </span><span style="background:#63cb8e">It </span><span style="background:#f0faf4">gets </span><span style="background:#5ec98a">more </span><span style="background:#eaf8f0">and </span><span style="background:#7cd3a0">more </span><span style="background:#d0efdd">powerful, </span><span style="background:#75d19b">by </span><span style="background:#79d29d">learning </span><span style="background:#5ec98a">from its </span><span style="background:#74d09a">own </span><span style="background:#72d098">experiences! </span><span style="background:#6ecf96">So </span><span style="background:#cdeedb">just </span><span style="background:#f2fbf6">like </span><span style="background:#6dce95">you, </span><span style="background:#5ec98a">the </span><span style="background:#f2fbf6">computer </span><span style="background:#edf9f2">program </span><span style="background:#f2fbf6">gets </span><span style="background:#d3f0df">better </span><span style="background:#6dce95">and better </span><span style="background:#cbeed9">at </span><span style="background:#d8f2e3">solving </span><span style="background:#f2fbf6">the </span><span style="background:#ddf4e6">problems </span><span style="background:#e2f5ea">it </span><span style="background:#5ec98a">faces. </span><span style="background:#6ecf96">Isn’t </span><span style="background:#e8f7ee">that </span><span style="background:#b1e5c7">amazing?! </span></pre>

</div>

With `top_p` at 1, this is the request from temperature 1.6 again, with the same seed. The first 55 words are the same as before, and then the two answers part. A seed makes runs alike, but not always identical.

### High temperature, low top_p <span id="high-temperature-low-top-p"></span>

Almost the same temperature, but now with a short list:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=0.2,
  temperature=1.5,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

```text
Machine learning is like having a super smart robot friend that can learn things on its own. Just like how you learn new things by practicing and trying different things, machine learning is when a computer program learns from lots of examples and gets better at doing a task. For example, if you show the robot friend lots of pictures of cats and dogs, it can learn to tell the difference between them. It's like magic, but really it's just the computer using math and patterns to figure things out. 
```

</div>

This is the answer from temperature 0 once more. A temperature of 1.5 makes the odds flatter, but with a `top_p` of 0.2 there is almost nothing left to choose from.

### Low temperature, high top_p <span id="low-temperature-high-top-p"></span>

Now the other way round, steep odds and the whole list:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=1,
  temperature=0.2,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#86d6a7">like </span><span style="background:#bee9d0">having </span><span style="background:#5ec98a">a </span><span style="background:#b9e7cc">super </span><span style="background:#68cc91">smart </span><span style="background:#9ddeb7">robot </span><span style="background:#71cf98">friend </span><span style="background:#a3e0bc">that </span><span style="background:#7bd39f">can </span><span style="background:#5fc98a">learn </span><span style="background:#99ddb5">things </span><span style="background:#9edfb9">on </span><span style="background:#5ec98a">its own. </span><span style="background:#6ece95">It's </span><span style="background:#d4f1e0">like </span><span style="background:#96dcb3">when </span><span style="background:#ace3c2">you </span><span style="background:#7dd3a0">play </span><span style="background:#5fc98a">a </span><span style="background:#a8e2c0">game </span><span style="background:#89d7a9">and </span><span style="background:#72d099">get </span><span style="background:#85d6a6">better </span><span style="background:#b4e6c9">each </span><span style="background:#5fc98a">time </span><span style="background:#a2e0bc">because </span><span style="background:#5ec98a">you </span><span style="background:#a0dfba">remember </span><span style="background:#5ec98a">what </span><span style="background:#66cc90">you </span><span style="background:#64cb8f">did </span><span style="background:#b4e6c8">before. </span><span style="background:#5fc98a">But </span><span style="background:#6dce95">instead </span><span style="background:#61ca8c">of </span><span style="background:#95dbb2">a </span><span style="background:#81d5a4">game, </span><span style="background:#5ec98a">the </span><span style="background:#7dd3a0">robot </span><span style="background:#65cb8f">friend </span><span style="background:#5ec98a">learns </span><span style="background:#73d09a">from </span><span style="background:#61ca8c">lots </span><span style="background:#69cd92">of </span><span style="background:#76d19b">information </span><span style="background:#64cb8f">and </span><span style="background:#75d19b">figures </span><span style="background:#9bdeb7">out </span><span style="background:#70cf97">patterns </span><span style="background:#84d6a6">and </span><span style="background:#b3e5c7">rules. </span><span style="background:#61ca8c">Then </span><span style="background:#8bd8ab">it </span><span style="background:#bae8cd">can </span><span style="background:#62ca8d">use </span><span style="background:#99ddb5">what </span><span style="background:#a4e1bd">it </span><span style="background:#a9e2c1">learned </span><span style="background:#7fd4a2">to </span><span style="background:#62ca8d">make </span><span style="background:#9fdfb9">predictions </span><span style="background:#5ec98a">or </span><span style="background:#62ca8d">do </span><span style="background:#5ec98a">tasks </span><span style="background:#bce9ce">without </span><span style="background:#85d6a6">being </span><span style="background:#6bcd93">told </span><span style="background:#b1e5c6">exactly </span><span style="background:#a7e2bf">what </span><span style="background:#85d6a6">to </span><span style="background:#83d5a5">do. </span><span style="background:#5fc98b">It's </span><span style="background:#77d19c">like </span><span style="background:#5fc98a">having </span><span style="background:#5ec98a">a really </span><span style="background:#75d19b">clever </span><span style="background:#77d19c">friend </span><span style="background:#5fc98a">who </span><span style="background:#9bdeb7">can </span><span style="background:#69cd92">help </span><span style="background:#5fc98a">you </span><span style="background:#8ed9ad">with </span><span style="background:#8dd9ac">all </span><span style="background:#98dcb4">sorts </span><span style="background:#82d5a4">of </span><span style="background:#69cd92">things! </span></pre>

</div>

A temperature of 0.2 still leaves a little chance. This answer starts like the one at temperature 0 and leaves it at the 18th word.

### Low temperature, low top_p <span id="low-temperature-low-top-p"></span>

And both low, the strictest of the four:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  top_p=0.2,
  temperature=0.2,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">Machine learning is </span><span style="background:#86d6a7">like </span><span style="background:#bee9d0">having </span><span style="background:#5ec98a">a </span><span style="background:#b9e7cc">super </span><span style="background:#68cc91">smart </span><span style="background:#9ddeb7">robot </span><span style="background:#71cf98">friend </span><span style="background:#a3e0bc">that </span><span style="background:#7bd39f">can </span><span style="background:#5fc98a">learn </span><span style="background:#99ddb5">things </span><span style="background:#9edfb9">on </span><span style="background:#5ec98a">its own. </span><span style="background:#6ece95">Just </span><span style="background:#97dcb4">like </span><span style="background:#5ec98a">how </span><span style="background:#b8e7cc">you </span><span style="background:#70cf97">learn </span><span style="background:#5fc98b">new </span><span style="background:#82d5a4">things </span><span style="background:#60ca8b">by </span><span style="background:#77d19c">practicing </span><span style="background:#96dcb2">and </span><span style="background:#8ad8aa">trying </span><span style="background:#86d7a7">different </span><span style="background:#86d6a7">things, </span><span style="background:#88d7a8">machine </span><span style="background:#5ec98a">learning </span><span style="background:#80d4a3">is </span><span style="background:#5ec98a">when </span><span style="background:#a5e1bd">a </span><span style="background:#7fd4a2">computer </span><span style="background:#70cf97">program </span><span style="background:#5fc98b">learns </span><span style="background:#8bd8ab">from </span><span style="background:#8dd9ac">lots </span><span style="background:#bfe9d0">of </span><span style="background:#7fd4a2">examples </span><span style="background:#77d19c">and </span><span style="background:#87d7a8">gets </span><span style="background:#70cf97">better </span><span style="background:#71cf98">at </span><span style="background:#66cc90">doing a </span><span style="background:#6fcf96">task. </span><span style="background:#a3e0bc">For </span><span style="background:#7fd4a2">example, </span><span style="background:#a7e1bf">if </span><span style="background:#b5e6c9">you </span><span style="background:#5ec98a">show the </span><span style="background:#90daae">robot </span><span style="background:#85d6a6">friend </span><span style="background:#7bd39f">lots </span><span style="background:#7ed4a1">of </span><span style="background:#b1e5c7">pictures </span><span style="background:#6cce94">of </span><span style="background:#81d5a3">cats </span><span style="background:#5ec98a">and dogs, it </span><span style="background:#91daaf">can </span><span style="background:#68cc91">learn to </span><span style="background:#7fd4a2">tell </span><span style="background:#5fc98a">the </span><span style="background:#6ecf96">difference </span><span style="background:#62ca8d">between </span><span style="background:#63cb8e">them. </span><span style="background:#64cb8e">It's </span><span style="background:#75d19b">like </span><span style="background:#5ec98a">magic, </span><span style="background:#60ca8b">but </span><span style="background:#63cb8e">really </span><span style="background:#a0dfba">it's </span><span style="background:#9edfb9">just </span><span style="background:#aae2c1">a </span><span style="background:#8cd8ab">computer </span><span style="background:#bbe8cd">using </span><span style="background:#a6e1be">math </span><span style="background:#7ad29e">to </span><span style="background:#9ddeb7">learn </span><span style="background:#62ca8d">and </span><span style="background:#5fc98a">make </span><span style="background:#64cb8f">decisions. </span></pre>

</div>

Only the last words are different: “a computer using math to learn and make decisions” instead of “the computer using math and patterns to figure things out”. Our settings can’t explain that, because they leave one token to pick at that point. The model’s own odds must have come out a little different in this run.

### Where the answers part

[](#fig-paths) puts all the answers to our question on one tree. One other token is enough to send the rest of an answer somewhere else.

<figure class="figure" id="fig-paths" data-draw="temperature/paths">
<figcaption>Where our nine answers part, with the settings of each run. The answer at temperature 1 and top_p 1 came up twice.</figcaption>
</figure>

## The frequency penalty grows with every use <span id="frequency-penalty"></span>

The last two settings are about repetition. In [](#fig-australia), “National Park” comes up twice in a list of ten. The **frequency penalty** makes that less likely. It takes points off the score of a token for every time the token has already been used.

![List of ten things to do in Australia, with likely words in darker green](./cell-70-1-image.png)

*Ten things to do in Australia. “National Park” is in the fourth and in the eighth. {#fig-australia}*

The **presence penalty** does this only once, however often the token is used. [](#fig-penalty) shows both on the slogans we are about to ask for.

<figure class="figure" id="fig-penalty" data-draw="temperature/penalty">
<figcaption>Points taken off the score of “ChatGPT” before each of ten slogans, and which slogans still say it. GPT-3.5 Turbo writes “ChatGPT” with three tokens, “Chat”, “G” and “PT”. The bars follow the last one.</figcaption>
</figure>

A few points are a lot. Each point divides a token’s odds against the others by *e*, about 2.7, so 12 points divide them by about 160,000. The range is −2 to 2, and a value below zero adds points, which makes repeats more likely. For fewer repeats, OpenAI [suggests](https://developers.openai.com/api/docs/guides/advanced-usage) values from 0.1 to 1. It warns that going up to 2 can make the text worse.

Slogans make repetition easy to see, so we change the question:

```python
question = """

Write 10 slogans for ChatGPT

"""
```

First without a penalty:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#cfefdc">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9ddeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion!" </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#92dbb0">with </span><span style="background:#5fc98b">ChatGPT </span><span style="background:#5ec98a">- </span><span style="background:#60ca8b">Chat </span><span style="background:#91daaf">smarter, </span><span style="background:#f0faf4">not </span><span style="background:#b7e7cb">harder!" </span><br><span style="background:#5ec98a">4. </span><span style="background:#7fd4a2">"Break </span><span style="background:#97dcb3">the </span><span style="background:#5ec98a">Ice with ChatGPT </span><span style="background:#f1faf5">- </span><span style="background:#e8f7ee">The </span><span style="background:#77d19c">Ultimate </span><span style="background:#d0efdd">Conversation </span><span style="background:#62ca8d">Starter!" </span><br><span style="background:#5ec98a">5. "ChatGPT: </span><span style="background:#c5ecd5">With </span><span style="background:#ddf4e6">every chat, </span><span style="background:#62ca8d">we'll </span><span style="background:#6bcd94">wow </span><span style="background:#5ec98a">you!" </span><br><span style="background:#5ec98a">6. "ChatGPT: Making Conversations </span><span style="background:#f2fbf6">Magical!" </span><br><span style="background:#73d09a">7. </span><span style="background:#e1f5e9">"Experience </span><span style="background:#72d099">Smarter </span><span style="background:#5ec98a">Chats with ChatGPT </span><span style="background:#63cb8e">- </span><span style="background:#dff4e8">Your </span><span style="background:#70cf97">virtual </span><span style="background:#8ad8aa">chat </span><span style="background:#5fc98a">guru!" </span><br><span style="background:#5ec98a">8. "Elevate Your Chats </span><span style="background:#7cd3a0">with </span><span style="background:#5ec98a">ChatGPT - </span><span style="background:#6ecf96">Your </span><span style="background:#f2fbf6">chatbot </span><span style="background:#e4f6eb">companion!" </span><br><span style="background:#aae2c1">9. </span><span style="background:#61ca8c">"ChatGPT: </span><span style="background:#b6e7ca">The </span><span style="background:#eaf8ef">Perfect </span><span style="background:#eff9f3">Balance </span><span style="background:#66cc90">of </span><span style="background:#6dce95">Wit </span><span style="background:#5ec98a">and Intelligence!" </span><br><span style="background:#5ec98a">10. </span><span style="background:#a9e2c1">"Unlock </span><span style="background:#61ca8c">the </span><span style="background:#5ec98a">Potential </span><span style="background:#7dd3a0">of </span><span style="background:#e1f5e9">Chat </span><span style="background:#72d098">with </span><span style="background:#5ec98a">ChatGPT </span><span style="background:#effaf4">- </span><span style="background:#86d6a7">Conversations </span><span style="background:#5ec98a">made effortless!" </span></pre>

</div>

All ten slogans say “ChatGPT”, and four of them open with it.

### A frequency penalty of 2 <span id="high-frequency-penalty"></span>

The same request with the highest value:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  frequency_penalty=2
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#cfefdc">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9ddeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion." </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#92dbb0">and </span><span style="background:#66cc90">Engaging </span><span style="background:#5ec98a">Chats </span><span style="background:#60ca8b">with </span><span style="background:#91daaf">ChatGPT!" </span><br><span style="background:#f0faf4">4. </span><span style="background:#b6e7ca">"Elevate </span><span style="background:#5ec98a">Your </span><span style="background:#7fd4a2">Conversations </span><span style="background:#8bd8ab">with </span><span style="background:#5ec98a">the Intelligence of </span><span style="background:#f0faf4">ChatGPT." </span><br><span style="background:#e5f6ec">5. </span><span style="background:#72d098">"Chat </span><span style="background:#79d29d">Smarter, </span><span style="background:#67cc90">With </span><span style="background:#60ca8b">Confidence </span><span style="background:#bae8cd">- </span><span style="background:#5ec98a">Made </span><span style="background:#62ca8d">Possible </span><span style="background:#5ec98a">by ChatGPT!" </span><br><span style="background:#5ec98a">6. </span><span style="background:#a6e1be">"Discover </span><span style="background:#5ec98a">a New Level </span><span style="background:#e1f5e9">of </span><span style="background:#5ec98a">Conversation Excellence </span><span style="background:#b4e6c9">with </span><span style="background:#6ecf96">ChatGPT." </span><br><span style="background:#5ec98a">7. </span><span style="background:#77d19c">“Experience </span><span style="background:#7bd39f">Artificial </span><span style="background:#b5e6c9">Intelligence </span><span style="background:#5ec98a">that Feels Human – </span><span style="background:#5fc98b">Meet </span><span style="background:#5ec98a">chatbot </span><span style="background:#5fc98a">G.” </span><br><span style="background:#5fc98a">8.“Make </span><span style="background:#ceeedb">Every </span><span style="background:#76d19b">Interaction </span><span style="background:#5ec98a">Count – </span><span style="background:#f2fbf6">Talk </span><span style="background:#bbe8ce">to </span><span style="background:#91daaf">Our </span><span style="background:#f2fbf6">Powerful </span><span style="background:#61ca8c">AI </span><span style="background:#5ec98a">Assistant!” </span><br><span style="background:#5fc98b">9.“Unlock Boundless </span><span style="background:#5fc98a">Knowledge </span><span style="background:#b3e6c8">and </span><span style="background:#5ec98a">Vivid </span><span style="background:#63cb8e">Imagination– </span><span style="background:#68cc91">Say </span><span style="background:#e6f7ed">Hi </span><span style="background:#94dbb1">to </span><span style="background:#85d6a6">Our </span><span style="background:#a3e0bc">Intelligent </span><span style="background:#5ec98a">AI </span><span style="background:#ace3c3">friend!"  </span><br><span style="background:#91daaf">10."Connect, </span><span style="background:#b7e7cb">Collaborate, </span><span style="background:#65cb8f">Converse </span><span style="background:#62ca8d">like </span><span style="background:#63cb8e">never </span><span style="background:#66cc90">before </span><span style="background:#5ec98a">- </span><span style="background:#83d5a5">Powered </span><span style="background:#d3f0df">by </span><span style="background:#e3f6eb">the </span><span style="background:#effaf4">Amazingness </span><span style="background:#69cd92">Of </span><span style="background:#e2f5ea">'Yethe'" </span></pre>

</div>

“ChatGPT” is in the first six slogans and then never again. Slogan 7 makes do with “chatbot G.”, and slogan 10 ends in “Yethe”, which isn’t a word. The usual tokens have become so unlikely that the model reaches for odd ones.

### A frequency penalty of −0.5 <span id="low-frequency-penalty"></span>

A value below zero turns the penalty into a small reward:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  frequency_penalty=-0.5
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#def4e7">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#97dcb3">with </span><span style="background:#d0efdd">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9edeb8">"ChatGPT: </span><span style="background:#d0efdd">Your </span><span style="background:#5ec98a">Trusted Conversational Companion!" </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#93dbb1">with </span><span style="background:#5fc98a">ChatGPT!" </span><br><span style="background:#5ec98a">4. </span><span style="background:#5fc98b">"ChatGPT: </span><span style="background:#90daae">Making </span><span style="background:#f0faf4">Conversations </span><span style="background:#b8e7cb">Smarter!" </span><br><span style="background:#5ec98a">5. </span><span style="background:#7fd4a2">"Connect, </span><span style="background:#8cd8ab">Engage, </span><span style="background:#5ec98a">and Learn with </span><span style="background:#f2fbf5">ChatGPT!" </span><br><span style="background:#eaf8ef">6. </span><span style="background:#7ad29e">"Elevate </span><span style="background:#c1ead2">Your </span><span style="background:#61ca8c">Conversations </span><span style="background:#5ec98a">with ChatGPT!" </span><br><span style="background:#a7e2bf">7. </span><span style="background:#5ec98a">"ChatGPT: Your Virtual </span><span style="background:#74d09a">Conversational </span><span style="background:#5ec98a">Superpower!" </span><br><span style="background:#5ec98a">8. "Experience </span><span style="background:#e3f5ea">the </span><span style="background:#6acd93">Future </span><span style="background:#5ec98a">of </span><span style="background:#69cd92">Chat </span><span style="background:#5ec98a">with </span><span style="background:#77d19c">ChatGPT!" </span><br><span style="background:#5ec98a">9. "ChatGPT: Making </span><span style="background:#f1faf5">Talk </span><span style="background:#9bdeb7">as </span><span style="background:#e8f7ee">Intelligent </span><span style="background:#5ec98a">as You!" </span><br><span style="background:#67cc90">10. </span><span style="background:#c5ecd5">"ChatGPT: </span><span style="background:#5ec98a">Your Chatbot Buddy for Every Occasion!" </span></pre>

</div>

Now each use adds half a point. All ten slogans say “ChatGPT”, and five open with it.

[](#fig-frequency-docs) is OpenAI’s description of the setting.

![OpenAI’s description of frequency_penalty: between -2 and 2, default 0. Positive values make repeated lines less likely](./cell-77-1-image.png)

*The description of `frequency_penalty` in OpenAI’s documentation when this post was written. {#fig-frequency-docs}*

[](#fig-frequencies) has the three lists together.

![Slogans written with a frequency penalty of 0, 2 and -0.5, with likely tokens in green](./cell-78-1-image.png)

*The slogans with a frequency penalty of 0, 2 and −0.5. {#fig-frequencies}*

## The presence penalty is charged once <span id="presence-penalty"></span>

The presence penalty only asks whether a token has been used at all. A positive value nudges the model towards new words and new topics, but a word that has already been used doesn’t get less and less likely.

We start without a penalty again. This is the same request with the same seed as before, and it repeats the first four slogans and then goes its own way:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#cfefdc">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9ddeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion!" </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#92dbb0">with </span><span style="background:#5fc98b">ChatGPT </span><span style="background:#5ec98a">- </span><span style="background:#60ca8b">Chat </span><span style="background:#90daae">smarter, </span><span style="background:#f0faf4">not </span><span style="background:#b7e7cb">harder!" </span><br><span style="background:#5ec98a">4. </span><span style="background:#7fd4a2">"Break </span><span style="background:#97dcb3">the </span><span style="background:#5ec98a">Ice with ChatGPT </span><span style="background:#f1faf5">- </span><span style="background:#e6f7ed">The </span><span style="background:#75d19b">Ultimate </span><span style="background:#ceefdc">Conversation </span><span style="background:#62ca8d">Starter!" </span><br><span style="background:#5ec98a">5. "ChatGPT: </span><span style="background:#c7ecd6">With </span><span style="background:#dff4e8">every </span><span style="background:#dcf3e5">chat, </span><span style="background:#63cb8e">knowledge </span><span style="background:#6dce95">expands!" </span><br><span style="background:#5ec98a">6. </span><span style="background:#5fc98a">"Join </span><span style="background:#5ec98a">the Chat Revolution </span><span style="background:#f2fbf6">- </span><span style="background:#75d19b">Welcome </span><span style="background:#e5f6ec">to </span><span style="background:#72d098">ChatGPT!" </span><br><span style="background:#5ec98a">7. "Experience Chat </span><span style="background:#64cb8e">Brilliance </span><span style="background:#e1f5e9">with </span><span style="background:#70cf97">ChatGPT </span><span style="background:#86d6a7">- </span><span style="background:#5fc98a">Seamless </span><span style="background:#5ec98a">Conversations, Unmatched Results!" </span><br><span style="background:#5ec98a">8. </span><span style="background:#7bd39f">"Chat </span><span style="background:#5ec98a">Smarter, Talk </span><span style="background:#70cf97">Faster </span><span style="background:#f2fbf6">with </span><span style="background:#e4f6ec">ChatGPT!" </span><br><span style="background:#b8e7cb">9. </span><span style="background:#61ca8c">"ChatGPT: </span><span style="background:#e9f8ef">The </span><span style="background:#9addb6">Intelligent </span><span style="background:#62ca8d">Chatbot </span><span style="background:#5ec98a">for All Your </span><span style="background:#f2fbf6">Conversational </span><span style="background:#5ec98a">Needs!" </span><br><span style="background:#67cc90">10. </span><span style="background:#94dbb1">"Unlock </span><span style="background:#ddf4e6">the </span><span style="background:#eaf8ef">Potential </span><span style="background:#5ec98a">of </span><span style="background:#80d4a3">Chat </span><span style="background:#5ec98a">with ChatGPT </span><span style="background:#60ca8b">- </span><span style="background:#5ec98a">Conversations Redefined!" </span></pre>

</div>

### A presence penalty of 1.5 <span id="high-presence-penalty"></span>

With a one-off charge of 1.5 points:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  presence_penalty=1.5
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#d2f0de">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9ddeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion." </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#92dbb0">and </span><span style="background:#62ca8d">Engaging </span><span style="background:#5ec98a">Chats </span><span style="background:#5fc98b">with </span><span style="background:#90daae">ChatGPT!" </span><br><span style="background:#f0faf4">4. </span><span style="background:#b6e7ca">"Elevate </span><span style="background:#5ec98a">Your </span><span style="background:#7fd4a2">Conversations </span><span style="background:#94dbb1">with </span><span style="background:#5ec98a">ChatGPT's Intelligent AI." </span><br><span style="background:#f0faf4">5. </span><span style="background:#e5f6ec">"ChatGPT: </span><span style="background:#72d099">With </span><span style="background:#7dd3a0">You </span><span style="background:#67cc91">Every </span><span style="background:#60ca8b">Step </span><span style="background:#caedd8">of </span><span style="background:#5ec98a">the </span><span style="background:#61ca8c">Conversation." </span><br><span style="background:#5ec98a">6. "Unlock New </span><span style="background:#a6e1be">Possibilities </span><span style="background:#5ec98a">in Dialogue with </span><span style="background:#e3f6eb">ChatGPT." </span><br><span style="background:#5ec98a">7. "Experience </span><span style="background:#a2e0bc">Natural </span><span style="background:#6bcd93">Language </span><span style="background:#5ec98a">Communication </span><span style="background:#61ca8c">with </span><span style="background:#89d7a9">ChatGPT." </span><br><span style="background:#5ec98a">8. "Supercharge </span><span style="background:#70cf97">Your </span><span style="background:#def4e7">Conversations </span><span style="background:#b3e5c7">with </span><span style="background:#61ca8c">ChatGPT's </span><span style="background:#5ec98a">AI Assistant." </span><br><span style="background:#5ec98a">9. </span><span style="background:#bde9cf">"Chat </span><span style="background:#6fcf96">Smarter, </span><span style="background:#5ec98a">Not </span><span style="background:#62ca8d">Harder, </span><span style="background:#f2fbf6">with </span><span style="background:#86d7a7">ChatGPT." </span><br><span style="background:#82d5a4">10. </span><span style="background:#5ec98a">"Say Hello </span><span style="background:#5fc98a">to </span><span style="background:#77d19c">Seamless </span><span style="background:#62ca8d">Chats </span><span style="background:#5ec98a">and Intelligent Responses </span><span style="background:#d2f0de">with </span><span style="background:#e8f7ee">ChatGPT!" </span></pre>

</div>

All ten slogans still say “ChatGPT”. Losing 1.5 points once isn’t enough to push out the name that the slogans are about. But only two of them open with it.

### A presence penalty of −2 <span id="low-presence-penalty"></span>

And with a one-off gift of 2 points:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  presence_penalty=-2
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#d2f0de">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9ddeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion!" </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"ChatGPT: Chatting just </span><span style="background:#93dbb1">got </span><span style="background:#5ec98a">Smarter!" </span><br><span style="background:#5ec98a">4. </span><span style="background:#60ca8b">"Connect </span><span style="background:#91daaf">with </span><span style="background:#f0faf4">ChatGPT: </span><span style="background:#bbe8ce">Your </span><span style="background:#5ec98a">Virtual </span><span style="background:#7fd4a2">Chatting </span><span style="background:#6bcd94">Guru!" </span><br><span style="background:#5ec98a">5. "ChatGPT: Arm </span><span style="background:#6bcd94">Your </span><span style="background:#5ec98a">Conversations With Intelligence!" </span><br><span style="background:#e1f5e9">6. </span><span style="background:#a4e1bd">"ChatGPT: </span><span style="background:#f2fbf6">Chatting </span><span style="background:#5ec98a">Perfected </span><span style="background:#a9e2c1">with </span><span style="background:#5ec98a">Artificial </span><span style="background:#69cd92">Intelligence!" </span><br><span style="background:#5ec98a">7. "ChatGPT: Your </span><span style="background:#f2fbf5">Personal </span><span style="background:#c0ead2">Chatting </span><span style="background:#63cb8e">Assistant </span><span style="background:#5ec98a">with the </span><span style="background:#7fd4a2">Power </span><span style="background:#b7e7cb">of </span><span style="background:#cceeda">AI!" </span><br><span style="background:#aae2c1">8. </span><span style="background:#88d7a9">"ChatGPT: </span><span style="background:#e4f6eb">Elevate </span><span style="background:#5ec98a">Your Conversations to the </span><span style="background:#6acd93">Next </span><span style="background:#5ec98a">Level!" </span><br><span style="background:#5ec98a">9. "ChatGPT: </span><span style="background:#f2fbf6">Your </span><span style="background:#e6f7ed">Smart </span><span style="background:#64cb8e">Friend </span><span style="background:#5ec98a">for </span><span style="background:#f2fbf6">Engaging </span><span style="background:#99ddb5">Chats!" </span><br><span style="background:#5ec98a">10. "ChatGPT: Intelligent Conversations </span><span style="background:#77d19c">Made </span><span style="background:#61ca8c">Effortless!" </span></pre>

</div>

Eight of the ten now open with “ChatGPT:”, and four use the word “Chatting”.

[](#fig-presence-docs) is OpenAI’s description.

![OpenAI’s description of presence_penalty: between -2 and 2, default 0. Positive values make new topics more likely](./cell-85-1-image.png)

*The description of `presence_penalty` in OpenAI’s documentation when this post was written. {#fig-presence-docs}*

[](#fig-presences) has the three lists together.

![Slogans written with a presence penalty of 0, 1.5 and -1.5, with likely tokens in green](./cell-86-1-image.png)

*The slogans with a presence penalty of 0, 1.5 and −2. The heading over the last list says −1.5, but the request above used −2. {#fig-presences}*

## Both penalties together <span id="interaction-between-frequency-penalty-and-presence-penalty"></span>

The two can be set in one request, and their points add up.

### Both at 1.8 <span id="high-frequency-penalty-and-high-presence-penalty"></span>

A token now loses 3.6 points after its first use and 1.8 more after each further one:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  presence_penalty=1.8,
  frequency_penalty=1.8
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#def4e7">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#97dcb3">with </span><span style="background:#d0efdd">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9edeb8">"ChatGPT: </span><span style="background:#d0efdd">Your </span><span style="background:#61ca8c">Trusted </span><span style="background:#5ec98a">Conversational Companion." </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"Get Instant Answers </span><span style="background:#93dbb1">and </span><span style="background:#7ed4a1">Engaging </span><span style="background:#5ec98a">Chats </span><span style="background:#5fc98b">with </span><span style="background:#8fdaae">ChatGPT!" </span><br><span style="background:#f0faf4">4. </span><span style="background:#b6e6ca">"Elevate </span><span style="background:#5ec98a">Your </span><span style="background:#7fd4a2">Conversations </span><span style="background:#7cd3a0">with </span><span style="background:#5ec98a">AI-Powered ChatGPT." </span><br><span style="background:#5ec98a">5. </span><span style="background:#effaf4">"Let's </span><span style="background:#e4f6ec">Talk! </span><span style="background:#72d099">With </span><span style="background:#73d099">Dynamic </span><span style="background:#66cc90">Dialogue </span><span style="background:#60ca8b">Made </span><span style="background:#8ad8aa">Easy </span><span style="background:#5ec98a">by </span><span style="background:#6fcf96">ChatGPT." </span><br><span style="background:#5ec98a">6. "Discover Smarter, </span><span style="background:#aae3c2">More </span><span style="background:#5ec98a">Natural Chats Using </span><span style="background:#def4e7">ChatGPT." </span><br><span style="background:#5ec98a">7. "Unlock </span><span style="background:#dff4e8">a </span><span style="background:#94dbb1">World </span><span style="background:#5ec98a">of </span><span style="background:#a1dfbb">Seamless </span><span style="background:#bde9cf">Communication </span><span style="background:#69cd92">with </span><span style="background:#5ec98a">ChatGPT."  </span><br><span style="background:#76d19b">8 </span><span style="background:#75d19b">."Experience </span><span style="background:#5ec98a">Human-Like </span><span style="background:#62ca8d">Interactions </span><span style="background:#5ec98a">using </span><span style="background:#60ca8b">our </span><span style="background:#5fc98b">Advanced </span><span style="background:#f2fbf5">Assistant </span><span style="background:#b3e6c8">-Chat </span><span style="background:#60ca8b">Gpt" </span><br><span style="background:#afe4c5">9 </span><span style="background:#f2fbf6">."Your Virtual </span><span style="background:#b2e5c7">Conversation </span><span style="background:#f2fbf6">Buddy </span><span style="background:#b8e7cb">– </span><span style="background:#61ca8c">Get </span><span style="background:#60ca8b">Talking </span><span style="background:#61ca8c">With </span><span style="background:#60ca8b">Chat </span><span style="background:#68cc91">Gpt </span><span style="background:#5ec98a">Now </span><span style="background:#68cc91">! </span><span style="background:#6dce95">" </span><br><span style="background:#eaf8ef">10 </span><span style="background:#f1faf5">."Revolutionize </span><span style="background:#5ec98a">Your </span><span style="background:#b3e5c7">Conversations </span><span style="background:#83d5a5">w </span></pre>

</div>

Seven slogans say “ChatGPT”. In the next two the name comes back as “Chat Gpt”. That spelling ends in other tokens, which had not been used until then. The saved output breaks off in the tenth.

### Both at −0.5 <span id="low-frequency-penalty-and-low-presence-penalty"></span>

The same below zero, so that a used token gains points:

```python
response = client.chat.completions.create(
  model=model,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": question}
  ],
  logprobs=True,
  temperature=1,
  seed=seed,
  presence_penalty=-0.5,
  frequency_penalty=-0.5
)
highlight_openai_response(response)
```

<div class="cell-output cell-output-display">

<pre class="shaded"><span style="background:#5ec98a">1. "Unleash the </span><span style="background:#dff4e8">Power </span><span style="background:#5ec98a">of Chat </span><span style="background:#98dcb4">with </span><span style="background:#d0efdd">ChatGPT!" </span><br><span style="background:#5ec98a">2. </span><span style="background:#9cdeb7">"ChatGPT: </span><span style="background:#cdeedb">Your </span><span style="background:#5ec98a">Trusted Conversational Companion!" </span><br><span style="background:#68cc91">3. </span><span style="background:#5ec98a">"ChatGPT: Chatting just </span><span style="background:#92dbb0">got </span><span style="background:#5ec98a">Smarter!" </span><br><span style="background:#5ec98a">4. </span><span style="background:#60ca8b">"Connect </span><span style="background:#91daaf">with </span><span style="background:#f0faf4">ChatGPT: </span><span style="background:#b9e7cc">Chatting </span><span style="background:#5ec98a">with </span><span style="background:#7fd4a2">Intelligence!" </span><br><span style="background:#7ad29e">5. </span><span style="background:#5ec98a">"ChatGPT: Revolutionizing Chatting, </span><span style="background:#7ed4a1">One </span><span style="background:#5ec98a">Conversation at a </span><span style="background:#e3f5ea">Time!" </span><br><span style="background:#9bdeb7">6. </span><span style="background:#f2fbf6">"ChatGPT: </span><span style="background:#5ec98a">Your </span><span style="background:#a9e2c1">Virtual </span><span style="background:#5ec98a">Chatting </span><span style="background:#70cf97">Expert!" </span><br><span style="background:#5ec98a">7. "ChatGPT: Chatting </span><span style="background:#f1faf5">with </span><span style="background:#ddf4e6">Artificial </span><span style="background:#61ca8c">Intelligence </span><span style="background:#5ec98a">that Feels </span><span style="background:#8dd9ac">Human!" </span><br><span style="background:#d2f0de">8. </span><span style="background:#72d098">"ChatGPT: </span><span style="background:#ddf4e6">Chatting </span><span style="background:#d2f0de">made </span><span style="background:#5ec98a">Easy, Chatting made Powerful!" </span><br><span style="background:#77d19c">9. </span><span style="background:#5ec98a">"ChatGPT: Chatting with </span><span style="background:#eaf8f0">the </span><span style="background:#5fc98b">Next </span><span style="background:#ceefdc">Level </span><span style="background:#86d6a7">of </span><span style="background:#d3f0df">Chatbot </span><span style="background:#62ca8d">Technology!" </span><br><span style="background:#61ca8c">10. </span><span style="background:#5ec98a">"ChatGPT: Chatting. Redefined. " </span></pre>

</div>

Eight slogans open with “ChatGPT:”, and the word “Chatting” comes up nine times. [](#table-slogans) counts the name in all the lists.

| Penalties | Slogans that say “ChatGPT” | Slogans that open with “ChatGPT:” |
| --- | --- | --- |
| None, first run | 10 | 4 |
| None, second run | 10 | 3 |
| Frequency 2 | 6 | 1 |
| Frequency −0.5 | 10 | 5 |
| Presence 1.5 | 10 | 2 |
| Presence −2 | 10 | 8 |
| Both 1.8 | 7 | 1 |
| Both −0.5 | 10 | 8 |

*Table: Ten slogans in each run, counted from the outputs above. One run each, so small differences mean little. {#table-slogans}*

## Settings to start from <span id="practical-use-cases"></span><span id="industry-1-creative-writing-eg-novels-short-stories"></span><span id="industry-1-creative-writing-e.g.-novels-short-stories"></span><span id="industry-2-customer-support-eg-chatbots-for-service-queries"></span><span id="industry-2-customer-support-e.g.-chatbots-for-service-queries"></span><span id="explanation"></span>

[](#table-start) has values to start from for two kinds of work.

| Setting | Creative writing | Customer support |
| --- | --- | --- |
| temperature | 0.8 to 0.9 | 0.3 to 0.4 |
| top_p | about 0.9 | about 0.8 |
| frequency_penalty | 0.5 | 0.6 to 0.8 |
| presence_penalty | 0.3 to 0.4 | 0.5 |

*Table: Where to start for novels and short stories, and for a chatbot that answers customers. {#table-start}*

**Creative writing** gains from unexpected turns of phrase, so the temperature is higher and `top_p` leaves a wide choice. The frequency penalty keeps the wording fresh. The presence penalty stays low, so that themes and key phrases can come back.

**Customer support** needs answers that are predictable, relevant and clear, so the temperature is lower. The penalties are a little higher: fewer stock phrases, and a reply that covers more of what the customer may need.

To follow OpenAI’s advice and change only one of the first two, start with the temperature and leave `top_p` at 1.
