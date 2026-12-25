---
title: "Claude 3 + Python: draft property appraisals and newsletters"
searchTitle: "Claude 3 + Python: Real Estate Appraisals and Newsletters"
description: "Use Claude 3 Opus to draft property appraisals from text and photos and to write event newsletters, then put both in a Streamlit app. With Python code."
date: 2024-03-28
updated: 2026-12-25
topic: applied
cover:
  motif: house
  idea: "Photos in, draft appraisal out"
  ground: light
tags: ["ai","real-estate","property-appraisal","newsletter-generation","streamlit","claude3","anthropic","personalized"]
note: "The code uses Claude 3 Opus, which Anthropic retired on 5 January 2026. It needs a current model and small changes to run today."
---

**Claude 3 Opus can write the first draft of a property appraisal from a three-line description, and it can take photos of the house into account.** We build both versions, add a function that writes a newsletter for an event, and put all three on one page with Streamlit. The appraisals are written for the Australian market.

The drafts read well, but they also state things that nobody told Claude. After each one we look at what has to be checked.

## Three documents, three functions

Each document is one function with one call to Claude 3 Opus. As [](#fig-three) shows, the calls differ in what goes in and in the role that the `system` prompt gives to Claude.

<figure class="figure" id="fig-three" data-draw="real-estate/three">
<figcaption>What each function sends and gets back.</figcaption>
</figure>

The setup is the same for all of them. These cells install the libraries, read the API key from a `.env` file and create the client:

```python
# %pip install anthropic --upgrade
# Install required libraries
# %pip install streamlit
# %pip install anthropic
# %pip install python-dotenv
# %pip install Pillow
```

```python
import os
import anthropic
from dotenv import load_dotenv

# Load API keys from .env file
load_dotenv()
anthropic.api_key = os.getenv("ANTHROPIC_API_KEY")
```

```python
client = anthropic.Anthropic()
```

## An appraisal from a description <span id="project-1-property-appraisal"></span>

The prompt asks for about 1,000 words, for the Australian market, with placeholders for the values. The property’s description goes at the end.

```python
def summarize_text(text):
    import anthropic
    prompt = f"Please provide a detailed (approx 1000 words) and comprehensive property appraisal suitable for the Australian market based on the following information, using placeholders for the values:\n\n{text}"
    # Generate a summary using Claude model
    response = client.messages.create(
        model="claude-3-opus-20240229",
        system="You are an intelligent property appraiser with expertise in the Australian real estate market. Your goal is to write detailed and comprehensive property appraisals.",
        max_tokens=4000,
        temperature=0.7,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response
```

This is all that Claude gets to know about the house:

```python
property_description = """

This property is a modern, two-story residential home located in a quiet, suburban neighborhood in Melbourne, Australia.
 Built in 2015, it features 4 bedrooms, 2 bathrooms, and an open-plan living area.
 The 180 sq. m. house sits on a 600 sq. m. lot with a landscaped garden, a patio, and a single-car garage.
"""
```

The function returns the whole reply, so printing it shows more than the text:

```python
appraisal = summarize_text(property_description)

print(appraisal)
```

<div class="cell-output cell-output-stdout">

```text
Message(id='msg_01A2Pg1wCV6R72Y9LuBFCi3U', content=[ContentBlock(text="Property Appraisal Report\n\nSubject Property: Modern Two-Story Residential Home\nLocation: [Address], Melbourne, Australia\n\nIntroduction:\nThe purpose of this appraisal is to estimate the market value of the subject property, a modern, two-story residential home located in a quiet, suburban neighborhood in Melbourne, Australia. The appraisal is based on a thorough inspection of the property, an analysis of comparable properties in the area, and a consideration of current market conditions.\n\nProperty Description:\nThe subject property is a well-maintained, two-story residential home built in 2015. The house features a contemporary design with a rendered brick exterior and a tiled roof. The property offers a total living area of approximately 180 square meters (1,938 square feet) and is situated on a generous 600 square meter (6,458 square feet) lot.\n\nThe ground floor comprises an open-plan living area that seamlessly combines the living room, dining room, and kitchen. The modern kitchen features high-quality appliances, ample storage space, and a breakfast bar. The living area has large windows that allow for an abundance of natural light and provide views of the landscaped garden. A sliding glass door leads to the patio, perfect for outdoor entertaining.\n\nThe upper floor consists of four well-appointed bedrooms and two bathrooms. The master bedroom features a walk-in closet and an en-suite bathroom with a double vanity, a shower, and a bathtub. The remaining three bedrooms are served by a shared bathroom with a shower and a single vanity. All bedrooms have built-in wardrobes and carpet flooring.\n\nAdditional features of the property include:\n- Ducted air conditioning throughout the house\n- High ceilings (2.7 meters) on both floors\n- Double-glazed windows for improved energy efficiency\n- Hardwood flooring in the living areas and tiles in the wet areas\n- A single-car garage with internal access to the house\n- A landscaped front and rear garden with mature trees and shrubs\n- A paved patio area perfect for outdoor dining and entertaining\n\nNeighborhood Analysis:\nThe subject property is located in a well-established, quiet suburban neighborhood in Melbourne. The area is characterized by similar modern, single-family homes on medium to large-sized lots. The neighborhood has well-maintained streets, sidewalks, and streetlights. It is conveniently located near schools, parks, shopping centers, and public transportation, making it an attractive location for families and professionals.\n\nMarket Analysis:\nThe Melbourne residential property market has shown resilience and steady growth over the past few years, despite the challenges posed by the COVID-19 pandemic. Low interest rates, government incentives, and a strong demand for housing have contributed to the market's stability. The suburb in which the subject property is located has experienced a moderate increase in median house prices over the past 12 months, with a growing demand for modern, well-maintained homes.\n\nComparable Sales:\nThe following comparable sales were selected based on their similarity to the subject property in terms of location, size, age, and condition:\n\n1. [Address], Melbourne - A modern, two-story home with 4 bedrooms, 2 bathrooms, and a total living area of 185 sq. m. on a 580 sq. m. lot. Sold for $[X] in [Month, Year].\n\n2. [Address], Melbourne - A 2016-built, two-story home with 4 bedrooms, 2 bathrooms, and a total living area of 175 sq. m. on a 610 sq. m. lot. Sold for $[Y] in [Month, Year].\n\n3. [Address], Melbourne - A modern, two-story home with 4 bedrooms, 2 bathrooms, and a total living area of 190 sq. m. on a 595 sq. m. lot. Sold for $[Z] in [Month, Year].\n\nValuation:\nBased on the analysis of the subject property, the neighborhood, the current market conditions, and the comparable sales, the estimated market value of the subject property as of [Date] is:\n\n$[Estimated Market Value]\n\nThis value estimate is subject to the following assumptions and limiting conditions:\n1. The appraiser has inspected the property, but no structural or mechanical tests were conducted.\n2. The appraiser assumes no responsibility for hidden defects or non-apparent conditions of the property.\n3. The information provided by the client and other sources is assumed to be accurate and reliable.\n4. This appraisal is for the sole use of the client and intended users and should not be relied upon by any other party.\n\nConclusion:\nThe subject property is a well-maintained, modern two-story residential home in a desirable suburban neighborhood in Melbourne. Its features, location, and condition make it an attractive option for potential buyers in the current market. The estimated market value of $[Estimated Market Value] reflects the property's characteristics and is supported by the analysis of comparable sales and market trends.\n\nAppraiser:\n[Appraiser's Name]\n[Appraiser's Certification/License Number]\n[Appraisal Company Name]", type='text')], model='claude-3-opus-20240229', role='assistant', stop_reason='end_turn', stop_sequence=None, type='message', usage=Usage(input_tokens=170, output_tokens=1154))
```

</div>

At the end, `usage` gives the size of the call: 170 tokens in and 1,154 out. At [the 2024 price of Claude 3 Opus](https://www.anthropic.com/news/claude-3-family), \$15 per million tokens in and \$75 per million out, that is about 9 cents.

The next cell shows a draft as formatted text. It is from another run, so the wording differs from the one above. With `temperature=0.7`, every run gives a new draft.

```python
# display using markdown
from IPython.display import Markdown

# Display the summary in markdown format
display(Markdown(appraisal.content[0].text))
```

<div class="cell-output cell-output-markdown">

Property Appraisal Report

Property Description: The subject property is a contemporary, two-story residential dwelling situated in a tranquil, suburban neighborhood in Melbourne, Australia. Constructed in 2015, this well-maintained home offers a comfortable living space for a family or individuals seeking a modern lifestyle. The property features 4 bedrooms, 2 bathrooms, and an open-plan living area, providing ample space for both relaxation and entertainment. With a total living area of 180 square meters (1,938 square feet), the house sits on a generous 600 square meter (6,458 square feet) lot, which includes a beautifully landscaped garden, a patio, and a single-car garage.

Location and Neighborhood: The property is located in a desirable suburban area of Melbourne, known for its safety, convenience, and family-friendly atmosphere. The neighborhood is characterized by well-maintained homes, manicured lawns, and tree-lined streets, creating a pleasant and visually appealing environment. The area is served by reputable schools, both primary and secondary, making it an ideal location for families with school-aged children. Additionally, the property is in close proximity to local amenities such as shopping centers, restaurants, parks, and recreational facilities, ensuring a convenient and enjoyable lifestyle for residents.

Accessibility and Transportation: The property benefits from excellent accessibility and transportation links. It is situated within easy reach of major roads and highways, providing convenient access to Melbourne’s central business district and other key areas of the city. Public transportation options, including bus and train services, are readily available, offering an alternative and sustainable mode of travel for commuters. The nearby train station is located within a 10-minute walk from the property, while bus stops are conveniently placed throughout the neighborhood.

Property Condition and Features: The two-story residential home is in excellent condition, having been well-maintained since its construction in 2015. The exterior of the property features a modern and attractive design, with a combination of brick and rendered finishes, complemented by large windows that allow for ample natural light to enter the home. The landscaped garden, which is well-established and thoughtfully designed, provides a pleasant outdoor space for relaxation and entertaining. The patio area is perfect for alfresco dining and enjoying the mild Melbourne climate.

Inside, the open-plan living area creates a spacious and inviting atmosphere, ideal for family gatherings and entertaining guests. The living area seamlessly connects to the modern, well-appointed kitchen, which features high-quality appliances, ample storage space, and a breakfast bar for casual dining. The kitchen’s layout and finishes make it both functional and visually appealing.

The home offers 4 bedrooms, providing comfortable accommodation for a family or guests. The master bedroom is generously sized and includes a private en-suite bathroom and built-in wardrobes, offering a luxurious and convenient space for the homeowners. The remaining bedrooms are well-proportioned and feature built-in wardrobes, ensuring ample storage space for occupants.

The two bathrooms in the property are modern and well-maintained, with high-quality fixtures and fittings. The family bathroom services the three additional bedrooms, while the en-suite bathroom attached to the master bedroom provides added privacy and convenience.

The property also includes a single-car garage, providing secure parking for one vehicle and additional storage space for household items. The garage is accessible from the main house, offering a convenient and sheltered entry point.

Market Analysis and Comparable Sales: To determine the market value of the subject property, a thorough analysis of recent sales of similar properties in the area has been conducted. The following comparable sales have been identified:

1.  \[Address\], sold for \$\[X\] in \[Month, Year\]
    - Similar in size, age, and condition
    - 4 bedrooms, 2 bathrooms, single-car garage
    - 190 sq. m. house on a 580 sq. m. lot
2.  \[Address\], sold for \$\[Y\] in \[Month, Year\]
    - Comparable location and neighborhood
    - 4 bedrooms, 2 bathrooms, single-car garage
    - 175 sq. m. house on a 610 sq. m. lot
3.  \[Address\], sold for \$\[Z\] in \[Month, Year\]
    - Similar age and condition
    - 4 bedrooms, 2 bathrooms, double-car garage
    - 185 sq. m. house on a 595 sq. m. lot

Based on these comparable sales and taking into account the subject property’s unique features, location, and condition, the estimated market value of the property is between \$\[A\] and \$\[B\].

Conclusion: The subject property, a modern two-story residential home in a desirable Melbourne suburb, presents an excellent opportunity for potential buyers seeking a well-maintained, spacious, and conveniently located family home. With its 4 bedrooms, 2 bathrooms, open-plan living area, and attractive outdoor spaces, the property offers a comfortable and contemporary living environment. Its proximity to schools, amenities, and transportation links further enhances its appeal and value.

Considering the property’s features, condition, location, and recent comparable sales in the area, the estimated market value of the property is between \$\[A\] and \$\[B\]. This valuation reflects the property’s desirability and its potential to provide a high quality of life for its occupants in a sought-after Melbourne neighborhood.

</div>

### What Claude made up

[](#fig-sources) sorts parts of this draft by where they come from. Claude did use placeholders: the address, the prices and the dates are open. But it also filled in things that we never told it, such as a train station within a 10-minute walk. The three similar houses it compares with are made up as well, down to the size of the land.

<figure class="figure" id="fig-sources" data-draw="real-estate/sources">
<figcaption>Eight parts of the draft above, from top to bottom.</figcaption>
</figure>

The printed draft goes further. It says that it is “based on a thorough inspection of the property”, and nobody has inspected anything. So a person who knows the house has to go through every sentence, and real sales have to replace the three invented ones.

## An appraisal from photos <span id="project-2-property-appraisal-with-a-house-images"></span>

Now two photos go with the description:

```python
from IPython.display import display, HTML

def display_images_side_by_side(image_paths):
    html = "<div style='display: flex; justify-content: space-between;'>"
    for path in image_paths:
        html += f"<img src='{path}' style='width: 30%; height: auto;'>"
    html += "</div>"
    display(HTML(html))

image_paths = [
    "front_view.webp","side_view.webp"
]

display_images_side_by_side(image_paths)
```

<div class="cell-output cell-output-display">

![Front of a two-storey modern house with a pool](./front_view.webp)![Side of a modern house at dusk, with a pool and a fire pit](./side_view.webp)

</div>

A message to Claude can be a list of blocks. Here each block is a text or an image ([](#fig-message)). An image travels inside the request as **base64**, which is a way to write a file as plain text. The function first saves every photo as PNG, so `media_type` is always `image/png`. The short labels “Image 1:” and “Image 2:” in between are what [Anthropic’s guide to images](https://platform.claude.com/docs/en/build-with-claude/vision) recommends when there is more than one.

<figure class="figure" id="fig-message" data-draw="real-estate/message">
<figcaption>How <code>appraise_property()</code> builds its message. The white blocks are the labels.</figcaption>
</figure>

The rest is as before: the same description, and a prompt that asks for about 1,000 words with placeholders.

```python
import os
import anthropic
from dotenv import load_dotenv
from IPython.display import Markdown, Image
import base64
from PIL import Image as PILImage
import io

# Load API keys from .env file
load_dotenv()
anthropic.api_key = os.getenv("ANTHROPIC_API_KEY")

def appraise_property(description, image_paths):
    # Read and encode the images
    encoded_images = []
    for path in image_paths:
        with open(path, "rb") as image_file:
            image = PILImage.open(image_file)
            
            # Convert the image to PNG format
            png_image = io.BytesIO()
            image.save(png_image, format="PNG")
            png_image.seek(0)
            encoded_image = base64.b64encode(png_image.read()).decode("utf-8")
            
            encoded_images.append(encoded_image)
    # Construct the prompt with description and images
    prompt = f"Please provide a detailed (approx 1000 words), use placeholders for the values, and comprehensive property appraisal suitable for the Australian market based on the following information and images:\n\nDescription:\n{description}\n\nImages:\n"

    # Create the content array with text and image blocks
    content = [{"type": "text", "text": prompt}]
    for i, encoded_image in enumerate(encoded_images, start=1):
        content.append({"type": "text", "text": f"Image {i}:"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png", 
                "data": encoded_image
            }
        })
    
    # Generate appraisal using Claude model
    response = anthropic.Anthropic().messages.create(
        model="claude-3-opus-20240229",
        system="You are an intelligent property appraiser working for a real estate firm. You are an expert at property appraisal. Your goal is to write detailed and comprehensive property appraisals.",
        max_tokens=4000,
        temperature=0.7,
        messages=[{"role": "user", "content": content}]
    )
    return response.content[0].text

# Example usage
property_description = """
This property is a modern, two-story residential home located in a quiet, suburban neighborhood in Melbourne, Australia.
 Built in 2015, it features 4 bedrooms, 2 bathrooms, and an open-plan living area.
 The 180 sq. m. house sits on a 600 sq. m. lot with a landscaped garden, a patio, and a single-car garage.
"""



image_paths = [
    "front_view.webp","side_view.webp"
]

appraisal = appraise_property(property_description, image_paths)

# Display the appraisal in markdown format
display(Markdown(appraisal))
```

<div class="cell-output cell-output-markdown">

Property Appraisal Report

Property Overview: The subject property is a contemporary, two-story residential home situated in a tranquil, suburban neighborhood in Melbourne, Australia. Constructed in 2015, this \[PROPERTY_AGE\]-year-old home offers 4 bedrooms, 2 bathrooms, and an open-plan living area. The house, measuring approximately 180 sq. m., is positioned on a generous 600 sq. m. lot that features a well-maintained landscaped garden, a patio, and a single-car garage.

Exterior: The home boasts a striking, modern architectural design with clean lines and a blend of materials, including wood, brick, and glass. The exterior showcases warm, earthy tones, complemented by expansive windows that allow ample natural light to flood the interior spaces. The landscaped garden is meticulously maintained, offering a serene and inviting outdoor environment. The patio, accessible from the living area, provides an ideal space for outdoor entertaining and relaxation. The single-car garage offers secure parking and additional storage space.

Interior: The open-plan living area is the heart of the home, seamlessly connecting the kitchen, dining, and living spaces. This layout creates a sense of spaciousness and facilitates a smooth flow between the various functional areas. The interior features a contemporary, neutral color palette, with high-quality finishes and modern fixtures throughout.

The kitchen is well-appointed with sleek, modern cabinetry, premium appliances, and ample counter space, making it ideal for both everyday cooking and entertaining. The living room is designed to maximize comfort and style, with large windows that offer picturesque views of the surrounding landscape.

The home features 4 bedrooms, providing comfortable accommodation for a family or guests. The master bedroom likely includes an en-suite bathroom and built-in wardrobes, offering a private retreat for the homeowners. The remaining bedrooms are well-proportioned and can easily accommodate various furniture configurations.

The 2 bathrooms in the home are expected to feature contemporary tiling, modern fixtures, and ample storage space, ensuring both functionality and style.

Location: The property’s location in a quiet, suburban neighborhood in Melbourne is a significant asset. Melbourne, being one of Australia’s most livable cities, offers a wide range of amenities, including excellent schools, shopping centers, recreational facilities, and public transportation. The home’s proximity to these amenities, combined with its peaceful setting, makes it an attractive option for families and professionals alike.

Market Analysis: The Melbourne property market has demonstrated resilience and consistent growth over the past several years. Despite the challenges posed by the COVID-19 pandemic, the market has remained stable, with a steady demand for quality housing. The median house price in Melbourne as of \[CURRENT_DATE\] is approximately \[MEDIAN_HOUSE_PRICE\], indicating a healthy market conditions.

Properties similar to the subject home, featuring modern architecture, open-plan living, and a desirable location, have been in high demand. Comparable sales in the area range from \[COMPARABLE_SALE_RANGE\], depending on the specific location, lot size, and condition of the property.

Valuation: Based on the property’s features, location, and current market conditions, the estimated value of the subject property is \[ESTIMATED_VALUE\]. This valuation takes into account the home’s modern design, spacious living areas, desirable location, and the overall demand for similar properties in the Melbourne market.

Conclusion: The subject property presents an excellent opportunity for homebuyers seeking a modern, well-appointed home in a sought-after Melbourne neighborhood. Its contemporary design, open-plan living, and attractive outdoor spaces make it well-suited for a range of buyers, from families to professionals. With the Melbourne property market demonstrating consistent growth and demand, this home is expected to maintain its value and provide a solid investment opportunity for prospective buyers.

</div>

[](#table-drafts) compares the two drafts. The photos changed the part about the outside of the house. This draft is also more careful in places: the en-suite bathroom is only “likely”. But both photos have a pool, and the draft doesn’t mention it. The photos also seem to show two different houses, one clad in wood and one built of brick. The draft describes them as one, with “wood, brick, and glass”.

| | From the description | With the two photos |
| --- | --- | --- |
| Outside | “a combination of brick and rendered finishes” | “a blend of materials, including wood, brick, and glass” |
| Main bedroom | “includes a private en-suite bathroom” | “likely includes an en-suite bathroom” |
| Similar houses | three, with made-up sizes | one placeholder for the price range |
| Length | about 800 words | about 580 words |

*Table: The two drafts shown above. Each is a single run, so another one could turn out differently. {#table-drafts}*

## A newsletter for an event <span id="project-3-creating-newsletters-with-property-details-for-events"></span>

The third function takes the name of an event and a list of properties, each with one line of description. The prompt asks for a slogan and about 300 words for each property, and `system` turns Claude into a marketing assistant.

```python
import anthropic
from dotenv import load_dotenv
from IPython.display import Markdown

# Load API keys from .env file
load_dotenv()
anthropic.api_key = os.getenv("ANTHROPIC_API_KEY")

def create_event_newsletter(event, properties):
    # Construct the prompt with event and property details
    prompt = f"Create a newsletter for the {event} event, featuring the following properties:\n\n"
    for i, (name, description) in enumerate(properties, start=1):
        prompt += f"Property {i}: {name}\nDescription: {description}\n\n"
    
    prompt += f"For each property, generate a catchy marketing slogan related to the {event} event. The newsletter should be engaging and highlight the unique features of each property in relation to the event., aim 300 words for each property"

    # Generate newsletter using Claude model
    response = anthropic.Anthropic().messages.create(
        model="claude-3-opus-20240229",
        system="You are a creative marketing assistant specializing in real estate. Your goal is to write engaging newsletters featuring properties for specific events, including catchy marketing slogans.",
        max_tokens=4000,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

# Example usage
event = "Summer Festival"
properties = [
    ("123 Main St", "A beautiful, spacious property with a large backyard, perfect for summer gatherings and outdoor activities."),
    ("456 Oak Ave", "A charming, intimate property ideal for a quiet summer retreat with loved ones."),
    ("789 Elm Rd", "A luxurious property with stunning views, offering a serene setting for an unforgettable summer celebration.")
]

newsletter = create_event_newsletter(event, properties)

# Display the newsletter in markdown format
display(Markdown(newsletter))
```

<div class="cell-output cell-output-markdown">

🌞🏡 Summer Festival Special: Discover Your Dream Home! 🏡🌞

Welcome to our Summer Festival newsletter, where we showcase three incredible properties that will make your summer unforgettable. Whether you’re looking for the perfect venue for a lively gathering or a tranquil retreat, we have the ideal home for you. Get ready to fall in love with these stunning properties and imagine the endless possibilities for your summer celebrations!

🌿 Property 1: 123 Main St - Your Backyard Oasis Awaits! 🌿 Slogan: “Where Summer Memories Bloom: 123 Main St”

Step into a world of endless summer fun at 123 Main St! This beautiful and spacious property boasts a large backyard that’s perfect for hosting unforgettable summer gatherings and engaging in exciting outdoor activities. Imagine the laughter and joy as your friends and family come together for a sizzling barbecue, a refreshing pool party, or a friendly game of volleyball on the lush lawn. The expansive outdoor space offers ample room for setting up tents, creating cozy seating areas, and even organizing a mini summer festival right in your own backyard. Inside, the property features a bright and airy layout, with plenty of space for your guests to mingle and relax. The well-appointed kitchen is perfect for preparing delicious summer treats, while the comfortable bedrooms provide a peaceful retreat after a day filled with fun in the sun. Don’t miss the opportunity to make 123 Main St the backdrop for your most memorable summer moments!

🌼 Property 2: 456 Oak Ave - Your Intimate Summer Sanctuary 🌼 Slogan: “Where Serenity Meets Summer: 456 Oak Ave”

Discover a charming and intimate summer retreat at 456 Oak Ave. This delightful property is the perfect escape for those seeking a peaceful and relaxing summer getaway with their loved ones. Nestled in a quiet neighborhood, surrounded by mature oak trees, this home offers a serene atmosphere that will instantly put you at ease. The cozy interior features a warm and inviting living room, where you can gather with your nearest and dearest for heartfelt conversations and cherished moments. The well-equipped kitchen is ideal for preparing intimate summer dinners, while the inviting bedrooms provide a restful haven after a day of gentle summer activities. Step outside and you’ll find a lovely garden, complete with a charming patio where you can savor your morning coffee, enjoy a good book, or simply bask in the peace and tranquility of your surroundings. 456 Oak Ave is the perfect choice for those who want to create intimate and lasting summer memories in a serene and welcoming setting.

🌺 Property 3: 789 Elm Rd - Where Luxury Meets Summer Splendor 🌺 Slogan: “Elevate Your Summer at 789 Elm Rd: Where Celebrations Shine!”

Indulge in the epitome of luxury and sophistication at 789 Elm Rd, a property that promises an unforgettable summer celebration. This stunning home offers breathtaking views that will leave you in awe, providing the perfect backdrop for your summer festivities. The expansive living areas are designed for entertaining, with elegant furnishings, high ceilings, and abundant natural light that creates an atmosphere of grandeur and opulence. The gourmet kitchen is a chef’s dream, equipped with top-of-the-line appliances and ample space for crafting sumptuous summer dishes. Step outside onto the sprawling terrace and you’ll be greeted by a panoramic vista that stretches as far as the eye can see. This is the ideal setting for hosting lavish summer soirées, where your guests can mingle, dance, and raise a toast to the beauty of the season. The luxurious bedrooms offer a haven of comfort and style, ensuring that you and your guests can retreat in ultimate comfort after a night of celebration. 789 Elm Rd is the epitome of summer luxury, offering an unparalleled setting for creating memories that will shine brightly for years to come.

Don’t wait – make this Summer Festival one to remember by choosing one of these incredible properties as your dream home or event venue. Contact us today to schedule a viewing and let us help you turn your summer dreams into reality!

</div>

Every property got a slogan and a tie to the summer. The texts are shorter than we asked for, with 155 to 183 words each. And since one line says little about a house, Claude added the rest: 456 Oak Ave is “surrounded by mature oak trees”, and 789 Elm Rd has “high ceilings” and a “sprawling terrace”. Check these before you send anything out, or put more facts into the descriptions.

## One app for all three <span id="streamlit-app"></span>

Streamlit turns the functions into a web page with fields and a button, so nobody has to edit code to use them. [](#fig-app) shows which call draws which part of it. Streamlit [runs the file again from top to bottom](https://docs.streamlit.io/get-started/fundamentals/main-concepts) whenever someone uses a field or a button, and `if st.button(…)` makes sure that Claude is only called after a click.

<figure class="figure" id="fig-app" data-draw="real-estate/app">
<figcaption>The page with the second project selected, simplified. The other two have the same frame with different fields.</figcaption>
</figure>

Save the Python code below as `app.py` and start it with this command:

```bash
streamlit run app.py
```

The first half has the three functions again, with a few words of the prompts changed. Then `main()` builds the page. The upload field takes PNG and JPEG files, so the two `.webp` photos from above need converting first.

```python
import streamlit as st
import anthropic
from dotenv import load_dotenv
import os
import base64
from PIL import Image as PILImage
import io

# Load API keys from .env file
load_dotenv()
anthropic.api_key = os.getenv("ANTHROPIC_API_KEY")


def summarize_text(text):
    import anthropic

   
    prompt = f"Please provide a detailed ( approx 1000 words) and comprehensive property appraisal suitable for the Australian market based on the following information, use placeholders for the values :\n\n{text}"
    # Generate a summary using Claude model
    response = anthropic.Anthropic().messages.create(
        model="claude-3-opus-20240229",
        system="You are an intelligent property appraiser with expertise in the Australian real estate market. Your goal is to write detailed and comprehensive property appraisals.",
        max_tokens=4000,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    # Assuming the response structure contains a 'text' field with the summary
    return response


def appraise_property(description, image_paths):
    # Read and encode the images
    encoded_images = []
    for path in image_paths:
        with open(path, "rb") as image_file:
            image = PILImage.open(image_file)

            # Convert the image to PNG format
            png_image = io.BytesIO()
            image.save(png_image, format="PNG")
            png_image.seek(0)
            encoded_image = base64.b64encode(png_image.read()).decode("utf-8")

            encoded_images.append(encoded_image)
    # Construct the prompt with description and images
    prompt = f"Please provide a detailed (approx 1000 words), use placeholders for the values, and comprehensive property appraisal suitable for the Australian market based on the following information and images:\n\nDescription:\n{description}\n\n"

    # Create the content array with text and image blocks
    content = [{"type": "text", "text": prompt}]
    for i, encoded_image in enumerate(encoded_images, start=1):
        content.append({"type": "text", "text": f"Image {i}:"})
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": encoded_image,
                },
            }
        )

    # Generate appraisal using Claude model
    response = anthropic.Anthropic().messages.create(
        model="claude-3-opus-20240229",
        system="You are an intelligent property appraiser with expertise in the Australian real estate market. Your goal is to write detailed and comprehensive property appraisals.",
        max_tokens=4000,
        temperature=0.7,
        messages=[{"role": "user", "content": content}],
    )
    return response.content[0].text


def create_event_newsletter(event, properties):
    # Construct the prompt with event and property details
    prompt = f"Create a newsletter for the {event} event, featuring the following properties:\n\n"
    for i, (name, description) in enumerate(properties, start=1):
        prompt += f"Property {i}: {name}\nDescription: {description}\n\n"

    prompt += f"For each property, generate a catchy marketing slogan related to the {event} event. The newsletter should be engaging and highlight the unique features of each property in relation to the event., aim 300 words for each property"

    # Generate newsletter using Claude model
    response = anthropic.Anthropic().messages.create(
        model="claude-3-opus-20240229",
        system="You are a creative marketing assistant specializing in real estate. Your goal is to write engaging newsletters featuring properties for specific events, including catchy marketing slogans.",
        max_tokens=4000,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def main():
    st.set_page_config(layout="wide")

    st.title("Property Appraisal and Newsletter Generator")

    project = st.radio(
        "Select a project",
        ("Property Appraisal", "Property Appraisal with Images", "Event Newsletter"),
    )

    proj1_val = """This property is a residential home located in a neighborhood. 
It features bedrooms, bathrooms, and a living area.
The house sits on a lot with a garden, a deck, and a garage."""

    proj3_val = """("Property 1", "A spacious property with a large backyard, perfect for family gatherings."),
        ("Property 2", "An intimate property ideal for a quiet retreat with loved ones."),
        ("Property 3", "A luxurious property with stunning views, offering a serene setting for an unforgettable celebration.")
    ]"""

    if project == "Property Appraisal":
        st.header("Project 1: Property Appraisal")
        property_description = st.text_area("Enter property description", value=proj1_val)
        if st.button("Generate Appraisal"):
            appraisal = summarize_text(property_description)
            st.markdown(appraisal.content[0].text)

    elif project == "Property Appraisal with Images":
        st.header("Project 2: Property Appraisal with Images")
        property_description = st.text_area("Enter property description", value=proj1_val)
        uploaded_images = st.file_uploader(
            "Upload property images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if st.button("Generate Appraisal"):
            if uploaded_images:
                image_paths = []
                for uploaded_image in uploaded_images:
                    image = PILImage.open(uploaded_image)
                    image_path = f"{uploaded_image.name}"
                    image.save(image_path)
                    image_paths.append(image_path)
                    st.image(image, caption=uploaded_image.name, use_column_width=True)
                appraisal = appraise_property(property_description, image_paths)
                st.markdown(appraisal)
            else:
                st.warning("Please upload at least one image.")

    elif project == "Event Newsletter":
        st.header("Project 3: Event Newsletter")
        event = st.text_input("Enter event name", value="Summer Festival")
        num_properties = st.number_input(
            "Number of properties", min_value=1, max_value=10, value=3, step=1
        )
        properties = []
        for i in range(num_properties):
            st.subheader(f"Property {i+1}")
            name = st.text_input(f"Enter property name {i+1}", value=f"Property {i+1}")
            description = st.text_area(f"Enter property description {i+1}", value=f"A beautiful property perfect for the {event}.")
            properties.append((name, description))
        if st.button("Generate Newsletter"):
            newsletter = create_event_newsletter(event, properties)
            st.markdown(newsletter)


if __name__ == "__main__":
    main()
```
