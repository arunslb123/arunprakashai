---
title: "Morning with Jarvis: build an AI news briefing from your social media feeds"
searchTitle: "Morning with Jarvis: Build Your Own AI News Briefing"
description: "Capture Twitter, Reddit and GitHub with Selenium, read the screenshots with Tesseract, and have OpenAI write and voice a briefing sent to Telegram."
date: 2024-01-14
updated: 2026-12-25
topic: tools
cover:
  motif: hub
  idea: "Many feeds, one morning briefing"
tags: ["llm","openai","function_calling","openai_assistants_api","handson","DuckDuckGo","text to speech","social media","personalized","audio"]
note: "The code uses OpenAI’s Assistants API, which OpenAI shut down on 26 August 2026. The Responses API replaces it. The model used here, gpt-4-1106-preview, was shut down on 23 October 2026, so you also need a current model."
---

**Every morning, Jarvis goes through my feeds and sends me the news.** It opens Twitter, Reddit, GitHub and two more sites, takes screenshots, and turns them into one article about OpenAI and language models. The article reaches my phone through Telegram in two forms: an audio file to listen to over coffee, and a Word document with a link for every story.

It saves sifting through all those accounts by hand. This post has the whole program and the output of one run. It also shows three places where the briefing falls short: the audio stops before the end, some links don’t fit their story, and the document leaves out the opening and the conclusion.

## What happens each morning<span id="tools-and-technologies"></span>

[](#fig-pipeline) shows the path from feed to phone. The first half is an ordinary script. It takes the pictures, reads them and has GPT-4 write the article. In the second half two OpenAI assistants take over. They look up the links, write the document and have both files sent.

<figure class="figure" id="fig-pipeline" data-draw="news/pipeline">
<figcaption>The whole project, with the names used in the code. Each small box at the top is one screenshot.</figcaption>
</figure>

[](#table-tools) lists the tools behind these steps.

| Tool | Its job here |
|---|---|
| Selenium | Opens the sites in Chrome, scrolls, and takes the screenshots |
| EditThisCookie | Exports the cookies that log us in to Twitter and Reddit |
| Tesseract | Reads the text in the screenshots |
| OpenAI API | Writes the article and reads it aloud |
| DuckDuckGo | Finds a link for each story |
| OpenAI Assistants API | Decides which function to call, and writes the Word document |
| Telegram API | Brings both files to the phone |

*Table: The tools and what each one does. {#table-tools}*

My list also had Streamlit, to put a web app with a chatbot on top. This post doesn’t build that part.

## Take screenshots of the feeds<span id="download-screenshots"></span>

A few packages first.

```python
# !pip install selenium
# !pip install webdriver-manager
# !pip install fpdf
# !pip install python-telegram-bot
# !pip install nest_asyncio
```

`get_content` at the end of the next block visits five sites, one after the other. For each site it calls two functions:

- `load_and_add_cookies` opens the site. If there is a file with cookies, it adds them, so that we are logged in. Only Twitter and Reddit need that.
- `capture_scroll_screenshots` opens the page we want, saves a picture, scrolls to the bottom and does it again, up to five times.

There are two ways to start Chrome. `setup_driver` opens a window on your own computer. `setup_headless_driver` needs no screen, so it also works on Colab.

```python
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.alert import Alert
from selenium.common.exceptions import NoSuchElementException, NoAlertPresentException
import time
import json
import os

def setup_driver():
    """
    Sets up and returns a Chrome WebDriver.
    """
    chrome_options = Options()
    chrome_options.add_argument("--disable-notifications") 
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)

def setup_headless_driver():
    """
    Sets up and returns a headless Chrome WebDriver with a user agent that mimics a supported browser.
    """
    user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/98.0.4758.102 Safari/537.36"

    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Enables headless mode
    chrome_options.add_argument(f"user-agent={user_agent}")  # Sets user agent to a supported browser version
    chrome_options.add_argument("--no-sandbox")  # Bypass OS security model
    chrome_options.add_argument("--disable-dev-shm-usage")  # Overcome limited resource problems
    chrome_options.add_argument("--disable-gpu")  # Applicable to windows os only
    chrome_options.add_argument("--disable-extensions")  # Disabling extensions
    chrome_options.add_argument("--disable-dev-shm-usage")  # Overcome limited resource problems
    chrome_options.add_argument("--window-size=1920,1080")  # Specify the window size
    chrome_options.add_argument("--disable-notifications") # Disable notifications



    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)

def load_and_add_cookies(driver, website_url, cookies_file=None):
    """
    Loads a given website and adds cookies from a specified file.
    
    :param driver: The WebDriver instance.
    :param website_url: URL of the website to load.
    :param cookies_file: Path to the cookies file in JSON format.
    """
    driver.get(website_url)
    # if cookies file
    if cookies_file:
        with open(cookies_file, "r") as cookiesfile:
            cookies = json.load(cookiesfile)
            for cookie in cookies:
                if 'sameSite' in cookie and cookie['sameSite'] not in ['Strict', 'Lax', 'None']:
                    cookie['sameSite'] = 'None'
                driver.add_cookie(cookie)

def capture_scroll_screenshots(driver, url, num_screenshots, screenshot_prefix):
    """
    Captures and saves a specified number of screenshots while scrolling through a webpage.
    
    :param driver: The WebDriver instance.
    :param url: URL of the page to capture.
    :param num_screenshots: Number of screenshots to take.
    :param screenshot_prefix: Prefix for naming the screenshot files.
    """
    driver.get(url)
    time.sleep(2)
    for i in range(1, num_screenshots + 1):
        try:
            # Check for the presence of the notification popup and close it
            notification_popup = driver.find_element(By.XPATH, '//div[contains(@style, "notification")]//button[text()="Block"]')
            notification_popup.click()
        except NoSuchElementException:
            # If no popup, do nothing
            pass
        except NoAlertPresentException:
            # Handle the case where the alert is not present
            pass

        driver.save_screenshot(f'screenshots/{screenshot_prefix}_{i}.png')
        
        # Scroll to the bottom of the page
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1)

def get_content():
    """
    Main function to perform web scraping tasks.
    """
    driver = setup_driver() # use this for local
    #driver = setup_headless_driver() # use this for colab

    # Twitter
    load_and_add_cookies(driver, "https://www.twitter.com", "twitter_cookies.json")
    capture_scroll_screenshots(driver, "https://twitter.com/search?q=openai&src=typeahead_click", 5, 'twitter_screenshot')

    # Reddit
    load_and_add_cookies(driver, "https://www.reddit.com", "reddit_cookies.json")
    capture_scroll_screenshots(driver, "https://www.reddit.com/r/OpenAI/", 5, 'reddit_screenshot')

    #openai
    load_and_add_cookies(driver, "https://community.openai.com/")
    capture_scroll_screenshots(driver, "https://community.openai.com/", 3, 'openai_screenshot')

    # github
    load_and_add_cookies(driver, "https://github.com/trending")
    capture_scroll_screenshots(driver, "https://github.com/trending", 3, 'github_screenshot')

    # hackernews
    load_and_add_cookies(driver, "https://news.ycombinator.com/news")
    capture_scroll_screenshots(driver, "https://news.ycombinator.com/news", 1, 'hackernews_screenshot')

    driver.quit()


get_content()
```

The two cookies files come from `EditThisCookie`, a browser extension that exports your cookies as JSON. Treat such a file like a password: whoever has it is logged in as you. Be careful with the extension too. At the end of 2024 the original disappeared from the Chrome Web Store, while [a malicious copy with almost the same name](https://www.ghacks.net/2024/12/31/google-chrome-legit-editthiscookie-extension-removed-instead-of-malicious-copycat/) was still there. And check what each site says about automated visits before you run this.

## Turn the screenshots into text<span id="screenshots-to-text"></span>

I tried three ways to read the pictures. GPT-4 Vision came first, but it couldn’t process images with people in them, which made it unsuitable for social media. Then I tried Gemini Pro Vision, and the results did not meet my expectations. Finally I used Tesseract, an open-source engine for text recognition. It gave excellent results.

We sort the files by site.

```python
screenshots_folder = 'screenshots'
```

```python
twitter_files = [f for f in os.listdir(screenshots_folder) if f.startswith('twitter_screenshot')]
reddit_files = [f for f in os.listdir(screenshots_folder) if f.startswith('reddit_screenshot')]
openai_files = [f for f in os.listdir(screenshots_folder) if f.startswith('openai_screenshot')]
github_files = [f for f in os.listdir(screenshots_folder) if f.startswith('github_screenshot')]
hackernews_files = [f for f in os.listdir(screenshots_folder) if f.startswith('hackernews_screenshot')]
```

```python
twitter_files
```

<div class="cell-output cell-output-display">

```text
['twitter_screenshot_2.png',
 'twitter_screenshot_3.png',
 'twitter_screenshot_1.png',
 'twitter_screenshot_4.png',
 'twitter_screenshot_5.png']
```

</div>

[](#fig-forum) is one of the seventeen, the list of topics on OpenAI’s developer forum.

![Screenshot of topics on the OpenAI developer forum](./openai_screenshot_2.png)

*One screenshot of the OpenAI forum. Every topic is a row, with its replies, views and age on the right. {#fig-forum}*

Tesseract gives us the words but not the layout. It reads this page block by block, as [](#fig-ocr) shows: the menu, then all the titles, then each column of numbers. The question about scraping websites has 20 replies and 7.6k views, but the text no longer says so. Of the ten reply counts, only the two with two digits are found at all.

<figure class="figure" id="fig-ocr" data-draw="news/ocr">
<figcaption>Four of the rows in the screenshot, and the order in which Tesseract returns them. One number is also misread: 110 became 10.</figcaption>
</figure>

```python
from PIL import Image
import pytesseract

# Load the image from file
image_path = f"{screenshots_folder}/{openai_files[0]}"
image = Image.open(image_path)

# Use tesseract to do OCR on the image
text = pytesseract.image_to_string(image)

text
```

<div class="cell-output cell-output-display">

```text
"oo OG GO\n\nG OpenAl\n\nTopics\n\nMore\n\nRESOURCES\nDocumentation\nAPI reference\n\nHelp center\n\nCATEGORIES\nAnnouncements\n\nAPI\n\nPrompting\nDocumentation\n\nPlugins / Actions builders\n\nAll categories\n\nTAGS\n\nchatgpt\n\ngpt-4\n\napi\nplugin-development\nlost-user\n\nAlltags\n\nDocumentation\n\nAPI reference\n\nHM DUg\nHi Bugs gpt-4\n\n@ Cannot publish my GPT store because of the name while\n\nothers have published similar\n™@ GPT builders chatgpt\n\nAny tools out there to pull/scrape complete website data and\n\nfeed it into GPT?\nH API gpt-4, api\n\nBuilder Profile Website Verified, but will not activate\n® Plugins / Actions builders lost-user\n\nBuilders with the Most GPTs\nGPT builders chatgpt, gpts, gpt-builder\n\nGenerating Traffic or ads to GPT - Best way to go about it\n® Plugins / Actions builders gpt-4, plugin-development, chatgpt-plugin\n\n“4 Whisper error 400 “Unrecognized file format.”\nH API whisper\n\nGpt-4-vision-preview model for other document types not just\nimages\nBH API\n\nChatCompletionMessag is returning content=None when\nfinish_reason='stop’\nWAPI\n\nWhich Model is the Best for Writing?\nWAPI\n\nRetrieving Complete Structured Data Objects Using Assistants\n\nAPI File Search Feature\nWAPI\n\na\n\nANSE\n\n-@0:°@\n\nw2Q@e\n\nad\n\nv\n\n20\n\n14\n\nvt\n\n27\n\n7.6k\n\n148\n\n10\n\n613\n\n357\n\n88\n\n74\n\n75\n\n25\n\neu\n\n2h\n\n2h\n\n2h\n\n2h\n\n3h\n\n3h\n\n3h\n\n3h\n\n3h\n\n3h\n"
```

</div>

That’s good enough for us. The titles come through almost without a mistake, and the titles are what the news is made of.

That was one picture. Now we want all of them, beginning with the five from Twitter.

```python
twitter_files
```

<div class="cell-output cell-output-display">

```text
['twitter_screenshot_2.png',
 'twitter_screenshot_3.png',
 'twitter_screenshot_1.png',
 'twitter_screenshot_4.png',
 'twitter_screenshot_5.png']
```

</div>

`extract_text_from_images` reads a list of pictures, and `combine_texts_from_sources` joins the text of all five sites into one string, `combined_text`.

```python
def extract_text_from_images(file_paths, folder='screenshots'):
    """
    Extracts text from a list of image file paths using OCR.

    :param file_paths: List of file paths for images.
    :return: A list of strings where each string is the extracted text from an image.
    """
    extracted_texts = []

    for file_path in file_paths:
        file_path = f"{folder}/{file_path}"
        try:
            with Image.open(file_path) as image:
                text = pytesseract.image_to_string(image)
                extracted_texts.append(text)
        except IOError:
            print(f"Error opening or reading image file: {file_path}")
    return extracted_texts

def combine_texts_from_sources(*args):
    """
    Combines texts from multiple sources into a single string.

    :param args: Variable length argument list where each argument is a list of file paths.
    :return: A single string containing all the extracted text.
    """
    all_texts = []
    for file_list in args:
        texts = extract_text_from_images(file_list)
        all_texts.extend(texts)
    return '\n'.join(all_texts)


# Extract and combine texts
combined_text = combine_texts_from_sources(twitter_files, reddit_files, openai_files, github_files, hackernews_files)
```

The first thousand characters show how messy it is. A post about Whisper, OpenAI’s speech model, stands between an advertisement for a phone and a list of what is trending in India.

```python
combined_text[:1000]
```

<div class="cell-output cell-output-display">

```text
"Q. openai aad nK\n\n#HelloMotoHelloColor @\nMotorola Razr 40 Ultra now in Pantone Color\n\nTop Latest People Media Lists\n\nSs omMN AaopoD x\n\nNX\n\nDo\n\n> @o\n\nWhisper (baseline) - 73 seconds\nWhisper w/ Speculative Decoding - 33 seconds\n\nAll with zero drop in performance! 4\n\nPseudocode:\n\n1. Initialise a Teacher model ex: openai/whisper-large-v2.\n\n2. Load an assistant model ex....\n\nShow more\n\noee vaibhav@hf-dgx-01: /raid/vb/open_asr_leaderboard/transformers/scripts XH\n\nCleaderboard_env) vaibhav@hf-dgx-@1: /raid/vb/open_asr_leaderboard/transformers/\nscripts$ vi spec_dec_whisper.py\n\n0:58\n\n[>\n\n© 20 tl 123 OQ 768 il 118K nN\n\nRowan Cheung @ ®) @rowancheung - Jan 11\n\nof 2024 - Peach Fuzz.\n€ Promoted by Motorola India\n\nTrending in India\n#justiceforblinkitworkers\n6,039 posts\n\nEntertainment - Trending\n#RadhikaApte\n\n1,723 posts\n\nEntertainment - Trending\n\nFamily Audience\nA8K posts\n\nShow more\n\nWho to follow\nMufaddal Vohra @\n@mufaddal vohra\n\n% Johns. @\nVY @CricCrazyJohns\n\nf Geology Page\nOpenAl's GPT Store is h"
```

</div>

## Write the news<span id="news-curation"></span>

Finding the news in that text is a job for GPT-4. The prompt asks for a headline, an article in the style of a news report, and a section called “Interesting Projects”. It also asks the model to leave out the names of private people.

```python
prompt = """



Task: As an adept assistant, your objective is to craft a news article focused on OpenAI, Large Language Models, Generative AI, drawing from textual content sourced via OCR from Twitter, Reddit, and the OpenAI community forums.

Guidelines:

1. Headline Creation: Devise a captivating and relevant headline that encapsulates the essence of the article.

2. Article Structure: Organize the content cohesively with an engaging introduction, informative body, and a conclusive ending.

3. Language and Style: 
   - Rectify any grammatical, spelling, and punctuation inaccuracies.
   - Adopt a professional and clear journalistic tone, mirroring the style of a formal news report.

4. Content Segmentation: Incorporate a distinct section titled 'Interesting Projects' to spotlight significant initiatives or ideas referenced in the source material.

5. Anonymity and Privacy: Maintain confidentiality by excluding specific personal names unless they are public figures or their identity is openly acknowledged in the material.

6. Enhanced Narration: 
   - Enrich the article by expanding on various topics.
   - Provide in-depth analysis and insights while staying true to the original content's intent and meaning.

Objective: Transform social media discourse into a structured, polished, and informative news piece that reflects journalistic standards and provides a comprehensive overview of OpenAI's impact and initiatives as perceived through social media lenses.

Do not miss any important details, as information can be at the end of the article too. Aim for 1500-2000 words


"""
```

This is a shorter prompt for the same job. Both blocks set the variable `prompt`, so if you run both, the second one counts. Write your own version for the subjects you care about.

```python
prompt = """
You are a skilled assistant tasked with transforming social media text obtained through OCR into a news article centered around OpenAI. Your sources include content from Twitter, Reddit, and the OpenAI community. Structure your article with a compelling headline and body text.

Focus on enhancing the clarity and professionalism of the content by correcting grammatical errors, spelling mistakes, and punctuation issues. Craft the article to reflect the style and tone of a news report.

In your article, include a section titled 'Interesting Projects' to highlight any notable projects or ideas mentioned in the source material. Ensure to maintain anonymity by omitting specific names unless their identity is confirmed, as the information is derived from screenshots.

Enhance the article by elaborating on different aspects and providing detailed insights while preserving the essence of the original content.

Do not miss any important details, as information can be at the end of the article too. Aim for 1500-2000 words

"""
```

The prompt goes in as the system message and all the text as the user message. A low `temperature` and a fixed `seed` keep the article much the same when we run it again.

```python
import os
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()

# openai key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
import openai
openai.api_key = OPENAI_API_KEY
client = OpenAI()
```

```python
response = client.chat.completions.create(
  model="gpt-4-1106-preview",
  messages=[
    {"role": "system", "content": prompt},
    {"role": "user", "content": combined_text}
  ],
  temperature=0.2,
  seed=1
)
```

```python
#display markdown
from IPython.display import Markdown, display
display(Markdown(response.choices[0].message.content))
```

<div class="section cell-output cell-output-markdown">

# OpenAI’s Rapid Advancements and Community Buzz: A Glimpse into the Future of AI

OpenAI, the artificial intelligence research lab known for its groundbreaking work in the field of AI, has been making waves across social media platforms and online communities. From Twitter to Reddit, users are actively discussing the latest updates, sharing insights, and expressing their opinions on OpenAI’s projects and initiatives. This article delves into the recent buzz surrounding OpenAI, highlighting interesting projects and community reactions.

## Interesting Projects

### Whisper’s Performance Leap

One of the notable advancements that caught the attention of the AI community is the improvement in OpenAI’s Whisper model. Whisper, known for its robust speech-to-text capabilities, has seen a significant boost in performance with the introduction of Speculative Decoding. The processing time for transcribing audio has been nearly halved from 73 seconds to 33 seconds without any drop in accuracy. This enhancement is a testament to OpenAI’s commitment to pushing the boundaries of AI efficiency.

### GPT Store and Custom GPTs

OpenAI’s GPT Store has been a hot topic, especially with the introduction of actions to custom GPTs. While some users have expressed concerns about the utility of most GPTs available in the store, others have shared advanced tutorials on how to improve GPTs by incorporating actions. This feature allows developers to rank higher and potentially monetize their custom GPTs, adding a new dimension to AI’s commercial viability.

### AI Hardware Innovations

The AI hardware space is also experiencing disruption, with companies like Humane raising significant funds and OpenAI reportedly raising \$1 billion for the development of the “aiPhone.” These developments indicate a shift towards AI-integrated devices that could redefine user interactions with technology.

### AI and Copyrighted Material

A contentious issue that has emerged is the use of copyrighted materials in training AI models. OpenAI has acknowledged the challenge of creating effective AI tools like ChatGPT without such materials. This has sparked a debate on the ethical and legal implications of AI development, with calls for proper consent and compensation for copyright holders.

### OpenAI’s Diverse Team

OpenAI’s diverse team composition has also been a subject of discussion, with the bulk of the team being in their 30s, 40s, and 50s. This diversity is seen as a strength, bringing a wealth of experience and perspectives to the organization’s mission of ensuring that artificial general intelligence benefits all of humanity.

## Community Reactions

### GPT-4 Usage Caps and DALL-E Output

On platforms like Reddit, users have been vocal about their experiences with OpenAI’s services. Some have noticed tighter usage caps on ChatGPT-4, leading to quicker exhaustion of their allocated resources. Others have inquired about the impact of GPT Plus subscriptions on the speed and quality of DALL-E outputs.

### Implementing RAG on Document Corpora

The community has also been seeking best practices for implementing Retrieval-Augmented Generation (RAG) on document corpora with wide-ranging topics. This highlights the growing interest in leveraging OpenAI’s models for complex information retrieval tasks.

### GPT Store’s Selection Process

Criticism has been directed at the GPT Store’s selection process, with some users pointing out a lack of vision in featuring unique and useful GPTs. The community has called for a more thoughtful curation process that prioritizes quality and utility over quantity.

### GPT Auth - Authentication for Custom GPTs

An interesting project shared by a community member is GPT Auth, which provides authentication and analytics for custom GPTs. This tool aims to help developers track users and queries, ensuring better management of their AI services.

### ChatGPT, GPT-4, and Assistant API Distinctions

There’s a growing curiosity about the differences between ChatGPT, GPT-4, and the Assistant API. While GPT-4 is the core language model, ChatGPT and the Assistant API are seen as specialized workflows built around it, each with its unique capabilities and use cases.

## Conclusion

OpenAI continues to be at the forefront of AI research and development, with its projects and updates sparking lively discussions and debates within the tech community. From performance improvements in models like Whisper to the ethical considerations of using copyrighted materials, OpenAI’s work is shaping the future of AI and its integration into our daily lives. As the community engages with these advancements, it’s clear that OpenAI’s mission to benefit all of humanity through AI is a journey that many are keen to be a part of.

</div>

The model found ten stories and left out the advertisement and the trends. The first story is the Whisper post from above, with its 73 and 33 seconds. The article has 722 words, less than half of the 1,500 we asked for.

Read it as a summary of what people are saying. The model has no way to check any of it. We keep the text in `news_content` for the steps that follow.

```python
news_content = response.choices[0].message.content
```

## Read it aloud<span id="creating-text-to-speech"></span>

`export_audio` sends the article to OpenAI’s text-to-speech model `tts-1`, in the voice called `alloy`, and saves the result as an MP3 file. The model accepts at most 4,096 characters, so the function cuts off the rest. Our article has 4,766, and [](#fig-audio) shows what is lost. The last words it reads are “ChatGPT and t”, in the middle of the tenth story. To hear all of it, split the article in two and make two files.

<figure class="figure" id="fig-audio" data-draw="news/audio">
<figcaption>The article drawn to scale, by number of characters. The numbers are the ten stories. The coral part is never read aloud.</figcaption>
</figure>

```python
def export_audio(output_file_path):
    """
    Converts given text to speech and saves the output as an audio file.
    """
    # use global text content
    text_content = news_content
    # Initialize the OpenAI client
    client = OpenAI()

    # Ensure the text content does not exceed the character limit
    truncated_text = text_content[:4096]

    # Create the speech audio from text
    response = client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=truncated_text,
    )

    # Stream the audio to the specified file
    response.stream_to_file(output_file_path)
```

## Send files to Telegram

A Telegram bot can put a file in a chat. It needs a token, which you get from BotFather when you create the bot, and the id of the chat, which can be a person or a group.

The functions that send the files are asynchronous. A notebook already has an event loop running, and `nest_asyncio` lets us start another one inside it.

```python
import nest_asyncio
nest_asyncio.apply()
```

In the first version, one function sends the audio and the other sends a PDF, both with the `python-telegram-bot` package.

```python
import asyncio
from telegram import Bot
from telegram.error import TelegramError

async def send_telegram_audio(bot_token, chat_id, audio_file_path):
    bot = Bot(token=bot_token)

    try:
        with open(audio_file_path, 'rb') as audio_file:
            await bot.send_audio(chat_id=chat_id, audio=audio_file, title='OpenAI MP3')
        print('Telegram audio sent successfully.')
    except TelegramError as e:
        print(f'Failed to send Telegram audio: {e}')

async def send_pdf(bot_token, chat_id, pdf_file_path):
    bot = Bot(token=bot_token)

    try:
        with open(pdf_file_path, 'rb') as pdf_file:
            await bot.send_document(chat_id=chat_id, document=pdf_file)
        print('Telegram PDF sent successfully.')
    except TelegramError as e:
        print(f'Failed to send Telegram PDF: {e}')
```

The second version replaces it, and this is the one we use. `send_file` posts any file to Telegram’s API. The two functions below it need only a file path, because they read the token and the chat id from environment variables. That makes them easy for an assistant to call.

```python
import os
import asyncio
import aiohttp

async def send_file(bot_token, chat_id, file_path, method):
    """
    Asynchronously sends a file to a Telegram chat.

    :param bot_token: Telegram Bot token.
    :param chat_id: Chat ID to send the file to.
    :param file_path: Path of the file to send.
    :param method: Telegram API method for sending the file (e.g., 'sendAudio', 'sendDocument').
    """
    if not bot_token or not chat_id:
        raise ValueError("Bot token and chat ID must be provided")

    if not file_path:
        raise ValueError("File path must be provided")

    # Ensure the file exists to avoid sending a None value
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file at {file_path} does not exist")

    url = f"https://api.telegram.org/bot{bot_token}/{method}"

    async with aiohttp.ClientSession() as session:
        with open(file_path, 'rb') as file:
            data = {
                'chat_id': chat_id,
                'audio' if method == 'sendAudio' else 'document': file
            }
            try:
                response = await session.post(url, data=data)
                return await response.json()
            except Exception as exc:
                raise Exception("Failed to send the file") from exc


def send_telegram_audio(audio_file_path):
    """
    Sends an audio file to a Telegram chat.

    :param audio_file_path: Path of the audio file to send.
    """
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    asyncio.run(send_file(bot_token, chat_id, audio_file_path, 'sendAudio'))

def send_telegram_document(word_file_path):
    """
    Sends a document (e.g., Word file) to a Telegram chat.

    :param word_file_path: Path of the Word file to send.
    """
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    asyncio.run(send_file(bot_token, chat_id, word_file_path, 'sendDocument'))
```

## Find a link for each story<span id="developing-feature-on-url-extraction"></span>

When I posted about the agent on X, Meri Nova asked whether it could also bring back the links ([](#fig-post)). Thanks, Meri, for the idea.

![Screenshot of a post on X about the news agent, with replies](./twitter_search.png)

*My post about the agent, and the reply that led to this feature. {#fig-post}*

A screenshot rarely shows the full address of a post, so we can’t read the link from the picture. Instead we search DuckDuckGo’s news for the subject of the story and take the first result. This is what one result looks like.

```python
# !pip install duckduckgo-search
```

```python
from duckduckgo_search import DDGS

with DDGS() as ddgs:
    keywords = 'chatgpt military ban'
    ddgs_news_gen = ddgs.news(keywords, region="wt-wt", safesearch="off", timelimit="m", max_results=20)
    ddgs_news = list(ddgs_news_gen)
    
```

```python
ddgs_news[0]
```

<div class="cell-output cell-output-display">

```text
{'date': '2024-01-12T20:32:09+00:00',
 'title': "OpenAI's military ban vanishes",
 'body': "If the military wasn't already surreptitiously using ChatGPT, it's now officially permissioned. Read more.",
 'url': 'https://www.msn.com/en-us/news/technology/openais-military-ban-vanishes/ar-AA1mSS6s',
 'image': 'https://static.seekingalpha.com/cdn/s3/uploads/getty_images/1462188008/image_1462188008.jpg?io=getty-c-w750',
 'source': 'Seeking Alpha on MSN.com'}
```

</div>

`get_ddg_news_urls` does the same search and keeps only the address of the first result.

```python
from duckduckgo_search import DDGS

def get_ddg_news_urls(keywords):
    """
    Searches for news on DuckDuckGo and returns a list of URLs.

    :param keywords: Search keywords.

    """
    with DDGS() as ddgs:
        ddgs_news_gen = ddgs.news(keywords, region="wt-wt", safesearch="off", timelimit="m", max_results=1)
        ddgs_news = list(ddgs_news_gen)

    return [news_result['url'] for news_result in ddgs_news]


keywords = 'chatgpt military ban'
news_urls = get_ddg_news_urls(keywords)
print(news_urls)
```

<div class="cell-output cell-output-stdout">

```text
['https://www.msn.com/en-us/news/technology/openais-military-ban-vanishes/ar-AA1mSS6s']
```

</div>

## Hand the work to an assistant<span id="openai-assistants-api"></span>

We now have a function for every step but the Word document, which an assistant can write itself. What’s left is to decide which function to call, and with what, and we give that to an assistant too. [](#fig-thread) shows how it goes. We write three messages in one thread, and two assistants take turns to answer. Because they share the thread, the second assistant can use the links that the first one found.

<figure class="figure" id="fig-thread" data-draw="news/thread">
<figcaption>The three messages of this section. A thread is a conversation that OpenAI stores for us, and an assistant reads all of it before it answers.</figcaption>
</figure>

The assistant works from the article, which we still have in `news_content`.

```python
news_content
```

<div class="cell-output cell-output-display">

```text
'# OpenAI\'s Rapid Advancements and Community Buzz: A Glimpse into the Future of AI\n\nOpenAI, the artificial intelligence research lab known for its groundbreaking work in the field of AI, has been making waves across social media platforms and online communities. From Twitter to Reddit, users are actively discussing the latest updates, sharing insights, and expressing their opinions on OpenAI\'s projects and initiatives. This article delves into the recent buzz surrounding OpenAI, highlighting interesting projects and community reactions.\n\n## Interesting Projects\n\n### Whisper\'s Performance Leap\nOne of the notable advancements that caught the attention of the AI community is the improvement in OpenAI\'s Whisper model. Whisper, known for its robust speech-to-text capabilities, has seen a significant boost in performance with the introduction of Speculative Decoding. The processing time for transcribing audio has been nearly halved from 73 seconds to 33 seconds without any drop in accuracy. This enhancement is a testament to OpenAI\'s commitment to pushing the boundaries of AI efficiency.\n\n### GPT Store and Custom GPTs\nOpenAI\'s GPT Store has been a hot topic, especially with the introduction of actions to custom GPTs. While some users have expressed concerns about the utility of most GPTs available in the store, others have shared advanced tutorials on how to improve GPTs by incorporating actions. This feature allows developers to rank higher and potentially monetize their custom GPTs, adding a new dimension to AI\'s commercial viability.\n\n### AI Hardware Innovations\nThe AI hardware space is also experiencing disruption, with companies like Humane raising significant funds and OpenAI reportedly raising $1 billion for the development of the "aiPhone." These developments indicate a shift towards AI-integrated devices that could redefine user interactions with technology.\n\n### AI and Copyrighted Material\nA contentious issue that has emerged is the use of copyrighted materials in training AI models. OpenAI has acknowledged the challenge of creating effective AI tools like ChatGPT without such materials. This has sparked a debate on the ethical and legal implications of AI development, with calls for proper consent and compensation for copyright holders.\n\n### OpenAI\'s Diverse Team\nOpenAI\'s diverse team composition has also been a subject of discussion, with the bulk of the team being in their 30s, 40s, and 50s. This diversity is seen as a strength, bringing a wealth of experience and perspectives to the organization\'s mission of ensuring that artificial general intelligence benefits all of humanity.\n\n## Community Reactions\n\n### GPT-4 Usage Caps and DALL-E Output\nOn platforms like Reddit, users have been vocal about their experiences with OpenAI\'s services. Some have noticed tighter usage caps on ChatGPT-4, leading to quicker exhaustion of their allocated resources. Others have inquired about the impact of GPT Plus subscriptions on the speed and quality of DALL-E outputs.\n\n### Implementing RAG on Document Corpora\nThe community has also been seeking best practices for implementing Retrieval-Augmented Generation (RAG) on document corpora with wide-ranging topics. This highlights the growing interest in leveraging OpenAI\'s models for complex information retrieval tasks.\n\n### GPT Store\'s Selection Process\nCriticism has been directed at the GPT Store\'s selection process, with some users pointing out a lack of vision in featuring unique and useful GPTs. The community has called for a more thoughtful curation process that prioritizes quality and utility over quantity.\n\n### GPT Auth - Authentication for Custom GPTs\nAn interesting project shared by a community member is GPT Auth, which provides authentication and analytics for custom GPTs. This tool aims to help developers track users and queries, ensuring better management of their AI services.\n\n### ChatGPT, GPT-4, and Assistant API Distinctions\nThere\'s a growing curiosity about the differences between ChatGPT, GPT-4, and the Assistant API. While GPT-4 is the core language model, ChatGPT and the Assistant API are seen as specialized workflows built around it, each with its unique capabilities and use cases.\n\n## Conclusion\n\nOpenAI continues to be at the forefront of AI research and development, with its projects and updates sparking lively discussions and debates within the tech community. From performance improvements in models like Whisper to the ethical considerations of using copyrighted materials, OpenAI\'s work is shaping the future of AI and its integration into our daily lives. As the community engages with these advancements, it\'s clear that OpenAI\'s mission to benefit all of humanity through AI is a journey that many are keen to be a part of.'
```

</div>

### Describe the tools

The assistant can’t see our code. It gets a description of each function in JSON, with the name, the purpose and the arguments. When it wants one of them, it sends back the name and the arguments, and we call the function.

```python
tts_json = {
    "type": "function",
    "function": {
        "name": "export_audio",
        "description": "Converts given text to speech and saves the output as an audio file.",
        "parameters": {
            "type": "object",
            "properties": {
                "output_file_path": {
                    "type": "string",
                    "description": "The file path where the audio output will be saved."
                }
            },
            "required": ["output_file_path"]
        }
    }
}
```

```python
telegram_audio_json = {
    "type": "function",
    "function": {
        "name": "send_telegram_audio",
        "description": "Sends an audio file to a Telegram chat.",
        "parameters": {
            "type": "object",
            "properties": {
                "audio_file_path": {
                    "type": "string",
                    "description": "Path of the audio file to send."
                }
            },
            "required": ["audio_file_path"]
        }
    }
}
 
```

```python
telegram_document_json = {
    "type": "function",
    "function": {
        "name": "send_telegram_document",
        "description": "Sends a document (e.g., Word file) to a Telegram chat.",
        "parameters": {
            "type": "object",
            "properties": {
                "word_file_path": {
                    "type": "string",
                    "description": "Path of the Word file to send."
                }
            },
            "required": ["word_file_path"]
        }
    }
}
```

```python
ddg_search_json = {
    "type": "function",
    "function": {
        "name": "get_ddg_news_urls",
        "description": "Searches for news on DuckDuckGo and returns a list of URLs.",
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": "Search keywords."
                }
            },
            "required": ["keywords"]
        }
    }
}
```

This dictionary maps each name to its function.

```python
available_functions = {
    "export_audio": export_audio,
    "send_telegram_audio": send_telegram_audio,
    "send_telegram_document": send_telegram_document,
    "get_ddg_news_urls": get_ddg_news_urls
}
```

The list of tools also has the code interpreter, with which the assistant can write Python and run it at OpenAI. It needs that to make a Word document.

```python
tools = [
    tts_json,
    telegram_audio_json,
    telegram_document_json,
    ddg_search_json,
    {"type":"code_interpreter"}
]
```

The instructions say what the job is and what the files are called.

```python
assistant_instructions = """
You are an News assistant tasked with creating word document, finding url for each news message, 
calling relevant functions to send files to telegram.

The news is curated from different social media platforms

For audio file names and document file names, use the following format:
news.mp3
news.docx

For creating word document, use code interpreter. Include all the details from the news along with their urls.

I am saving in the current folder, so do not need to specify the path, just the file name.

For finding url, just find one url for each news message and store it in a list.

Then add this in the news documents as read more link.
"""
```

```python
from openai import OpenAI
client = OpenAI()

news_assistant = client.beta.assistants.create(
    description="News assistant that summarizes social media content about OpenAI.",
    instructions=assistant_instructions,
    name="News Curator",
    tools=tools,
    model="gpt-4-1106-preview",
)
print(news_assistant)
```

<div class="cell-output cell-output-stdout">

```text
Assistant(id='asst_3DC1J7HuUMQmf4sj5PL9a2pz', created_at=1705168872, description='News assistant that summarizes social media content about OpenAI.', file_ids=[], instructions='\nYou are an News assistant tasked with creating word document, finding url for each news message, \ncalling relevant functions to send files to telegram.\n\nThe news is curated from different social media platforms\n\nFor audio file names and document file names, use the following format:\nnews.mp3\nnews.docx\n\nFor creating word document, use code interpreter. Include all the details from the news along with their urls.\n\nI am saving in the current folder, so do not need to specify the path, just the file name.\n\nFor finding url, just find one url for each news message and store it in a list.\n\nThen add this in the news documents as read more link.\n', metadata={}, model='gpt-4-1106-preview', name='News Curator', object='assistant', tools=[ToolFunction(function=FunctionDefinition(name='export_audio', description='Converts given text to speech and saves the output as an audio file.', parameters={'type': 'object', 'properties': {'output_file_path': {'type': 'string', 'description': 'The file path where the audio output will be saved.'}}, 'required': ['output_file_path']}), type='function'), ToolFunction(function=FunctionDefinition(name='send_telegram_audio', description='Sends an audio file to a Telegram chat.', parameters={'type': 'object', 'properties': {'audio_file_path': {'type': 'string', 'description': 'Path of the audio file to send.'}}, 'required': ['audio_file_path']}), type='function'), ToolFunction(function=FunctionDefinition(name='send_telegram_document', description='Sends a document (e.g., Word file) to a Telegram chat.', parameters={'type': 'object', 'properties': {'word_file_path': {'type': 'string', 'description': 'Path of the Word file to send.'}}, 'required': ['word_file_path']}), type='function'), ToolFunction(function=FunctionDefinition(name='get_ddg_news_urls', description='Searches for news on DuckDuckGo and returns a list of URLs.', parameters={'type': 'object', 'properties': {'keywords': {'type': 'string', 'description': 'Search keywords.'}}, 'required': ['keywords']}), type='function'), ToolCodeInterpreter(type='code_interpreter')])
```

</div>

`run_assistant` starts a run and asks for its status every five seconds. When the status is `requires_action`, it calls the functions the assistant wants and sends back what they return. When the run is completed, it shows the reply.

```python
def run_assistant(assistant_id, thread_id):
    run = client.beta.threads.runs.create(
        thread_id=thread_id,
        assistant_id=assistant_id,
    )

    while run.status in ["queued", "in_progress"]:
        run = client.beta.threads.runs.retrieve(
            thread_id=thread_id,
            run_id=run.id
        )

        display_markdown(f"**Status:** {run.status}", 'blue')

        time.sleep(5)

        if run.status == "requires_action":
            

            tool_outputs = []

            for call in run.required_action.submit_tool_outputs.tool_calls:
                function_name = call.function.name
                function = available_functions[function_name]
                arguments = json.loads(call.function.arguments)

                display_markdown(f"Now calling function {function_name} with arguments {arguments}", 'red')
                output = function(**arguments)

                tool_outputs.append({"tool_call_id": call.id, "output": json.dumps(output)})
            
            run = client.beta.threads.runs.submit_tool_outputs(
                thread_id=thread_id,
                run_id=run.id,
                tool_outputs=tool_outputs
            )

        if run.status == "completed":
            msg = client.beta.threads.messages.list(thread_id=thread_id)
            display_markdown(msg.data[0].content[0].text.value, 'green')
            return msg

def display_markdown(text, color):
    color_style = f"<span style='color: {color};'>{text}</span>"
    display(Markdown(color_style))
```

### Message 1: a link for each story

The first message asks for the links and nothing else. `news_shot` is an example with two stories and their search terms, so that the assistant sees what a good search looks like.

```python
thread = client.beta.threads.create()
```

```python
news_shot = """
News chunk: 
GPT Store: A Hub for Custom AI Solutions
The GPT Store, introduced by OpenAI, is a platform where users can discover and create custom versions of GPT models tailored to specific needs. From business operations to data management, the store offers a variety of specialized GPTs that cater to diverse requirements, enabling users to become early adopters of cutting-edge AI technology.

Search: GPT Store

DesignerGPT Takes the Lead
The AI community is buzzing with excitement as DesignerGPT, a new tool from OpenAI, has soared to the number one spot in trending topics following its official announcement. This innovative tool is designed to revolutionize the way designers work, offering AI-powered assistance that enhances creativity and efficiency.

Search: DesignerGPT OpenAI

"""
```

```python
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content=f"""
    For the following news content, find all the keywords for each news chunk, then find url.
    Each news content has 10-15 news chunks, so the search terms should be 10-15 too.

    For firs task, only find all the urls, do not do anything else
    Example:

    ```{news_shot}```

    News content:
    ```{news_content}``

    """
    
)
```

```python
messages = run_assistant(news_assistant.id, thread.id)
```

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** requires_action</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘Whisper OpenAI Speculative Decoding’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘GPT Store Custom GPTs’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘AI Hardware Innovations aiPhone’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘OpenAI Copyrighted Material Training AI’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘OpenAI Team Diversity’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘GPT-4 Usage Caps DALL-E Output’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘OpenAI Retrieval-Augmented Generation RAG Document Corpora’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘GPT Store Selection Process’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘GPT Auth Custom GPTs’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function get_ddg_news_urls with arguments {‘keywords’: ‘ChatGPT GPT-4 Assistant API differences’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** completed</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: green;">I have found URLs for each of the specified news chunks. Here they are:</span>

1.  Whisper OpenAI Speculative Decoding - [Read more](https://www.geeky-gadgets.com/speculative-decoding-what-is-it-and-why-does-it-matter/)
2.  GPT Store Custom GPTs - [Read more](https://bgr.com/tech/gpt-store-is-out-but-you-need-to-pay-for-chatgpt-to-get-it/)
3.  AI Hardware Innovations aiPhone - [Read more](https://venturebeat.com/ai/specialized-models-how-ai-is-following-the-path-of-hardware-evolution/)
4.  OpenAI Copyrighted Material Training AI - [Read more](https://arstechnica.com/information-technology/2024/01/openai-says-its-impossible-to-create-useful-ai-models-without-copyrighted-material/)
5.  OpenAI Team Diversity - [Read more](https://www.msn.com/en-in/money/news/google-eliminates-hundreds-of-jobs-across-hardware-engineering-teams/ar-AA1mRmd3)
6.  GPT-4 Usage Caps DALL-E Output - [Read more](https://www.msn.com/en-us/lifestyle/other/google-gemini-vs-gpt-4-which-is-the-best-ai/ar-AA1mtEUt)
7.  OpenAI Retrieval-Augmented Generation RAG Document Corpora - [Read more](https://www.zdnet.com/article/pinecones-ceo-is-on-a-quest-to-give-ai-something-like-knowledge/)
8.  GPT Store Selection Process - [Read more](https://www.msn.com/en-us/news/technology/openais-gpt-store-now-offers-a-selection-of-3-million-custom-ai-bots/ar-AA1mEsB6)
9.  GPT Auth Custom GPTs - [Read more](https://www.msn.com/en-us/news/technology/with-openai-gpt-store-imminent-apps-are-already-being-ripped-off-by-copycats/ar-AA1mIPMO)
10. ChatGPT GPT-4 Assistant API differences - [Read more](https://www.msn.com/en-gb/money/technology/openais-chatgpt-reigns-over-microsoft-copilot-on-mobile-even-with-free-access-to-dall-e-3-and-gpt-4/ar-AA1mLysi)

</div>

The assistant asked for ten searches in one go, one for each story. Not all the links fit. “OpenAI Team Diversity” got a report on Google cutting hardware jobs, and “GPT-4 Usage Caps DALL-E Output” got a comparison of Gemini and GPT-4. The function takes the first result, whatever it is, so open the links before you pass them on.

### Message 2: a Word document<span id="message-2-create-a-word-document"></span>

I first asked the same assistant to create the Word document, but its reply had no file in the annotations. So I made a second assistant that does only this.

```python
assistant_doc = client.beta.assistants.create(
    name="News Word Document Creater Assistant",
    instructions="""You are a helpful assistant that creates word document with the full news along with their urls for read more
    Do not miss any information.
    """,
    tools=[{"type":"code_interpreter"}],
    model="gpt-4-1106-preview",

)
```

It answers in the same thread. We add the request and start a run with the new assistant’s id.

```python
# new message
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content="Create a word document with the news content and their urls. Save the file as news.docx"
)
```

```python
messages = run_assistant(assistant_doc.id, thread.id)
```

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** completed</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: green;">The news content has been compiled into a Word document, and the file `news.docx` has been saved. You can download it from the link below:</span>

Download news.docx

</div>

The document is still at OpenAI. The reply has its file id in an annotation, and with that id we save a copy on our computer.

```python
file_id = messages.data[0].content[0].text.annotations[0].file_path.file_id
```

```python
def write_file_to_temp_dir(file_id, output_path):
    file_data = openai.files.content(file_id)
    file_data_bytes = file_data.read()
    with open(output_path, "wb") as file:
        file.write(file_data_bytes)

news_file = 'news.docx'

write_file_to_temp_dir(file_id, news_file)
```

### What the document looks like<span id="display-the-news-document"></span>

[](#fig-document) shows the first two pages. Every story has a “Read more” link, but the headings still have their Markdown signs, `##` and `###`.

<figure class="figure shot" id="fig-document">

![First page of the generated news briefing](./s1.PNG) ![Second page of the generated news briefing](./s2.PNG)

<figcaption>The first two pages of news.docx, with seven of the ten stories.</figcaption>
</figure>

The other three stories are on the last page, in [](#fig-document-end). The document ends with them. The opening and the conclusion of the article are both missing, although we told the assistant not to miss any information.

![Third page of the generated news briefing](./s3.PNG)

*The last page of news.docx. {#fig-document-end}*

### Message 3: send both files<span id="message-3-send-telegram-message"></span>

The last message goes to the News Curator again, because it has the Telegram functions. It says that both files are already in the folder, so the audio was made earlier. That call isn’t in the saved output.

```python
# new message
message = client.beta.threads.messages.create(
    thread_id=thread.id,
    role="user",
    content=f"news document is saved as {news_file}, now send both the audio file and the document file to telegram. Both the files are already saved in the current folder."
)
```

```python
messages = run_assistant(news_assistant.id, thread.id)
```

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** requires_action</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function send_telegram_audio with arguments {‘audio_file_path’: ‘news.mp3’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: red;">Now calling function send_telegram_document with arguments {‘word_file_path’: ‘news.docx’}</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** in_progress</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: blue;">**Status:** completed</span>

</div>

<div class="cell-output cell-output-markdown">

<span style="color: green;">Both the audio file `news.mp3` and the document `news.docx` have been sent to Telegram successfully.</span>

</div>

Yes, I have received both!

<div class="narrow">

![Telegram chat with the audio file and Word document sent by the bot](./telegram.PNG)

</div>

I hope you enjoyed the project. Follow me on <a href="https://twitter.com/arunprakashml" target="_blank">Twitter</a> or <a href="https://www.linkedin.com/in/arunprakashtce/" target="_blank">LinkedIn</a> for more.
