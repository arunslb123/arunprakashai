---
title: "Web crawler in Python"
description: "A first web crawler in about 45 lines of plain Python: it reads a page, collects the links in it, then visits each link that has not been crawled yet."
date: 2014-12-23T03:32:00Z
topic: python
cover:
  idea: "Keep every link, visit each once"
  motif: crawler
tags: ["Projects", "web crawler", "urllib2", "Python 2"]
note: "Python 2 code. In Python 3, urllib2 was split into urllib.request and urllib.error, and print is a function."
---

After taking few online courses on python, I built my first web crawler for understanding those concepts. This is the simple web crawler, which crawls the page and collects if their any link present in those page.

```python
def get_page(page):
    import urllib2
    source=urllib2.urlopen(page)
    return source.read()

def print_link(page2):
    start_quote_find=page2.find('<a href=')
    if start_quote_find<0:
        return None,0
    start_quote=start_quote_find+8
    end_quote=page2.find('"',start_quote+1)
    url,end_quote=page2[start_quote+1:end_quote],end_quote+1
    return url,end_quote

def get_alllink(single_url):
    page2 = get_page(single_url)
    start=0
    url_list=[]
    url,start=print_link(page2[start:])
    while(True):
        url,start=print_link(page2)
        if url:
            url_list.append(url)
            page2=page2[start+1:]
        else:
            break
    return url_list

def crawl_web():
    to_crawl=[]
    crawled=[]
    
    li=get_alllink('https://www.arunprakash.me')
    for e in li:
        to_crawl.append(e)
    while len(to_crawl):
        link=to_crawl.pop()
        if link not in crawled:
            li2=get_alllink(link)
            crawled.append(link)
            for e in li2:
                to_crawl.append(e)
    return crawled
cr=crawl_web()
print cr
```

[This code on GitHub](https://gist.github.com/arunslb123/76c6fb0cf784d624d35f)
