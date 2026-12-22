---
title: "Python Script to download geeksforgeeks blog posts as PDF"
description: "A Python script that crawls geeksforgeeks.org, keeps the pages with amazon in the address, mostly interview experiences, and saves each one as a PDF with pdfcrowd. One run found 168 pages."
date: 2014-12-29T02:59:00Z
topic: python
cover:
  idea: "Web pages go in, PDF files come out"
  motif: machine
tags: ["Projects", "BeautifulSoup", "pdfcrowd", "web scraping", "Python 2"]
note: "Python 2 code. In Python 3, urllib2 was split into urllib.request and urllib.error, and print is a function."
---

Output:

<div class="cell-output cell-output-stdout">

```text
http://www.geeksforgeeks.org/amazon-interview-questions-set-147/
http://www.geeksforgeeks.org/amazon-interview-experience-set-135-campus-sde/
http://www.geeksforgeeks.org/amazon-interview-experience-set-148/
http://www.geeksforgeeks.org/amazon-interview-experience-set-149-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-experience-set-150-sde1-1-year-experienced/
http://www.geeksforgeeks.org/amazon-interview-experience-set-151-sde/
http://www.geeksforgeeks.org/amazon-interview-experience-set-152/
http://www.geeksforgeeks.org/amazon-interview-set-75-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-120-campus-internship/
http://www.geeksforgeeks.org/google-facebook-amazon-walmart-pocketgems-all-fighting-for-prasoon-mishra/
http://www.geeksforgeeks.org/amazon-interview-experience-set-152-kindle-team-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-153-sde1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-156-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-154-sde2/
http://www.geeksforgeeks.org/amazon-interview-experience-set-155-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-158-off-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-157-campus/
http://www.geeksforgeeks.org/amazon-interview-set-4-3/
http://www.geeksforgeeks.org/amazon-interview-set-10/
http://www.geeksforgeeks.org/amazon-interview-experience-set-159-off-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-160-sde-2/
http://www.geeksforgeeks.org/amazon-interview-experience-set-161-off-campus-sde-1-banglore/
http://www.geeksforgeeks.org/amazon-interview-questions-set-146/
http://www.geeksforgeeks.org/amazon-interview-experience-set-142-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-143-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-144-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-145-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-140-experienced-sde/
http://www.geeksforgeeks.org/amazon-interview-experience-set-141-sde1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-137-assessment-test-sde/
http://www.geeksforgeeks.org/amazon-interview-experience-set-138-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-139/
http://www.geeksforgeeks.org/amazon-interview-set-35/
http://www.geeksforgeeks.org/amazon-interview-experience-set-136-sde-t/
http://www.geeksforgeeks.org/amazon-interview-experience-set-130-sdet-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-131-sdet-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-132-for-sde-intern/
http://www.geeksforgeeks.org/amazon-interview-experience-set-133/
http://www.geeksforgeeks.org/amazon-interview-experience-set-134-campus-sde/
http://www.geeksforgeeks.org/amazon-interview-experience-set-128-sdet/
http://www.geeksforgeeks.org/amazon-interview-experience-set-130-sde-1-campus/
http://www.geeksforgeeks.org/amazon-interview-experience-set-126-sde-1/
http://www.geeksforgeeks.org/amazon-interview-experience-set-126-internship/
http://www.geeksforgeeks.org/amazon-telephonic-interview-questions-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-124-campus/
http://www.geeksforgeeks.org/amazon-interview-set-125-on-campus-for-internship/
http://www.geeksforgeeks.org/toptalent-exclusive-interview-vivek-ruparel-got-amazon/
http://www.geeksforgeeks.org/amazon-interview-set-121-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-122-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-123-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-118-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-114-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-119-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-110-campus/
http://www.geeksforgeeks.org/amazon-interview-set-115-on-campus/
http://www.geeksforgeeks.org/amazon-interview-set-116-on-campus/
http://www.geeksforgeeks.org/amazon-interview-set-117-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-107/
http://www.geeksforgeeks.org/amazon-interview-set-108-campus/
http://www.geeksforgeeks.org/amazon-interview-set-109-campus/
http://www.geeksforgeeks.org/amazon-interview-set-111-campus/
http://www.geeksforgeeks.org/amazon-interview-set-112-campus/
http://www.geeksforgeeks.org/amazon-interview-set-113-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-101-campus/
http://www.geeksforgeeks.org/amazon-interview-set-102/
http://www.geeksforgeeks.org/amazon-interview-set-103-campus/
http://www.geeksforgeeks.org/amazon-interview-set-104/
http://www.geeksforgeeks.org/amazon-interview-set-105-campus/
http://www.geeksforgeeks.org/amazon-interview-set-106-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-96-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-97-campus-sde1/
http://www.geeksforgeeks.org/amazon-interview-set-98-campus/
http://www.geeksforgeeks.org/amazon-interview-set-99-campus/
http://www.geeksforgeeks.org/amazon-interview-set-100-campus/
http://www.geeksforgeeks.org/amazon-interview-set-93/
http://www.geeksforgeeks.org/amazon-interview-set-95-sde/
http://www.geeksforgeeks.org/amazon-interview-set-89/
http://www.geeksforgeeks.org/amazon-interview-set-90/
http://www.geeksforgeeks.org/amazon-interview-set-91/
http://www.geeksforgeeks.org/amazon-interview-set-88/
http://www.geeksforgeeks.org/amazon-interview-set-85/
http://www.geeksforgeeks.org/amazon-interview-set-86/
http://www.geeksforgeeks.org/amazon-interview-set-86-sde/
http://www.geeksforgeeks.org/amazon-interview-set-80/
http://www.geeksforgeeks.org/amazon-interview-set-81-for-sde-i/
http://www.geeksforgeeks.org/amazon-interview-set-82-for-sde-2/
http://www.geeksforgeeks.org/amazon-interview-set-83/
http://www.geeksforgeeks.org/amazon-interview-set-84/
http://www.geeksforgeeks.org/amazon-interview-set-79-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-78-fresher-internship/
http://www.geeksforgeeks.org/amazon-interview-set-72-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-73-for-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-74/
http://www.geeksforgeeks.org/amazon-interview-set-76-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-77-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-69-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-70-on-campus/
http://www.geeksforgeeks.org/amazon-interview-set-71-sde-2/
http://www.geeksforgeeks.org/amazon-interview-set-63-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-64-campus-sde/
http://www.geeksforgeeks.org/amazon-interview-set-65-off-campus-for-sde-2amazon-interview-set-65-campus-sde/
http://www.geeksforgeeks.org/amazon-interview-set-66-for-sde/
http://www.geeksforgeeks.org/amazon-interview-set-67-for-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-68-for-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-58-campus-software-development-engineer/
http://www.geeksforgeeks.org/amazon-interview-set-59-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-60-internship/
http://www.geeksforgeeks.org/amazon-interview-set-61-internship/
http://www.geeksforgeeks.org/amazon-interview-set-62-for-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-56-campus/
http://www.geeksforgeeks.org/amazon-interview-set-57/
http://www.geeksforgeeks.org/amazon-interview-set-54-on-campus-for-sde/
http://www.geeksforgeeks.org/amazon-interview-set-54-off-campus-for-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-55-on-campus/
http://www.geeksforgeeks.org/amazon-interview-set-52-internship/
http://www.geeksforgeeks.org/amazon-interview-set-53-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-54-internship/
http://www.geeksforgeeks.org/amazon-interview-set-48-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-49-campus-sde-1/
http://www.geeksforgeeks.org/amazon-interview-set-50-campus-sde/
http://www.geeksforgeeks.org/amazon-interview-set-51-campus-sdet/
http://www.geeksforgeeks.org/amazon-interview-set-43-campus/
http://www.geeksforgeeks.org/amazon-interview-set-44-for-internship/
http://www.geeksforgeeks.org/amazon-interview-set-45-internship/
http://www.geeksforgeeks.org/amazon-interview-set-46-campus-internship/
http://www.geeksforgeeks.org/amazon-interview-set-47-off-campus-for-sde-1/
http://www.geeksforgeeks.org/interview-pradeep-verma-nit-trichy-talks-internship-amazon/
http://www.geeksforgeeks.org/amazon-interview-set-40-campus-round-1/
http://www.geeksforgeeks.org/amazon-interview-set-41-campus/
http://www.geeksforgeeks.org/amazon-interview-set-42-on-campus/
http://www.geeksforgeeks.org/amazon-interview-set-39/
http://www.geeksforgeeks.org/amazon-interview-set-36/
http://www.geeksforgeeks.org/amazon-interview-set-37/
http://www.geeksforgeeks.org/amazon-interview-set-38/
http://www.geeksforgeeks.org/amazon-interview-set-34/
http://www.geeksforgeeks.org/amazon-interview-set-33-2/
http://www.geeksforgeeks.org/interview-with-manpreet-who-got-offers-from-amazon-hoppr-browserstack-reliance-via-toptalent-in/
http://www.geeksforgeeks.org/amazon-interview-set-31/
http://www.geeksforgeeks.org/amazon-interview-set-32/
http://www.geeksforgeeks.org/amazon-interview-3/
http://www.geeksforgeeks.org/amazon-interview-set-29/
http://www.geeksforgeeks.org/amazon-interview-set-30/
http://www.geeksforgeeks.org/amazon-interview-set-24/
http://www.geeksforgeeks.org/amazon-interview-set-25/
http://www.geeksforgeeks.org/amazon-interview-set-26/
http://www.geeksforgeeks.org/amazon-interview-set-27/
http://www.geeksforgeeks.org/amazon-interview-set-23/
http://www.geeksforgeeks.org/amazon-interview-set-22/
http://www.geeksforgeeks.org/amazon-interview-set-20/
http://www.geeksforgeeks.org/amazon-interview-set-21/
http://www.geeksforgeeks.org/amazon-interview-set-17/
http://www.geeksforgeeks.org/amazon-interview-set-18/
http://www.geeksforgeeks.org/amazon-interview-set-19/
http://www.geeksforgeeks.org/amazon-interview-set-13/
http://www.geeksforgeeks.org/amazon-interview-set-14-2/
http://www.geeksforgeeks.org/amazon-interview-set-13-2/
http://www.geeksforgeeks.org/amazon-interview-set-16/
http://www.geeksforgeeks.org/amazon-interview-set-12/
http://www.geeksforgeeks.org/amazon-interview-set-8-2/
http://www.geeksforgeeks.org/amazon-interview-set-9-answers/
http://www.geeksforgeeks.org/amazon-interview-set-11/
http://www.geeksforgeeks.org/amazon-interview-set-8/
http://www.geeksforgeeks.org/amazon-interview-2/
http://www.geeksforgeeks.org/amazon-interview-set-4-2/
http://www.geeksforgeeks.org/amazon-interview-set-2/
http://www.geeksforgeeks.org/amazon-interview-set-3/
http://www.geeksforgeeks.org/amazon-interview/
http://www.geeksforgeeks.org/amazon-interview-experience-set-162/
Finished
168
```

</div>

![Folder window named amazon with 168 items, amazon0.pdf to amazon25.pdf in view, most of them around 100 KB](./python-script-to-download-geeksforgeeks-as-pdf/1.png)

```python
import httplib2
import pdfcrowd
from bs4 import BeautifulSoup, SoupStrainer

http = httplib2.Http()
s= 'http://www.geeksforgeeks.org/'
to_crawl=[]
crawled=[]
i=0
to_crawl.append(s)
status, response = http.request(s)
to_crawl=[]
crawled=[]
crawled.append(s)


for link in BeautifulSoup(response, parse_only=SoupStrainer('a')):
        if link.has_attr('href'):
            li=link['href']
            #print li
            if li.find('http://www.geeksforgeeks.org')==0 and li not in crawled and li.find('forums')<0:
                to_crawl.append(li)
            

#print to_crawl
print len(to_crawl)
count=0

def get_page(page):
    import urllib2
    source=urllib2.urlopen(page)
    return source.read()


def save_as_pdf(s):
    global i
    try:
        client = pdfcrowd.Client("your-user-name", "your-api-key")
        output_file = open('amazon'+str(i)+'.pdf', 'wb')
        i=i+1
        html=get_page(s)
        client.convertHtml(html, output_file)
        output_file.close()
    except pdfcrowd.Error,why:
        print 'Failed:', why


while len(to_crawl):
    b=to_crawl.pop()
    if b.find('http://www.geeksforgeeks.org')==0 and b not in crawled and b.find('forums')<0:
        count=count+1
        print count
        crawled.append(b)
        status, response = http.request(b)
        for link in BeautifulSoup(response, parse_only=SoupStrainer('a')):
            if link.has_attr('href'):
                li=link['href']
                if b.find('http://www.geeksforgeeks.org')==0 and li not in crawled:
                    to_crawl.append(li)
                    
                



amazon=[]

for st in crawled:
    if st.find('amazon')>=0 and st.find('#')<0 and st.find('tag')<0 and st.find('forum')<0:
        print st
        amazon.append(st)



print "Finished"
print len(amazon)
        
  
for page in amazon:
    save_as_pdf(page)
```

[This code on GitHub](https://gist.github.com/arunslb123/f87b7a9ac9bd6213f1cd)
