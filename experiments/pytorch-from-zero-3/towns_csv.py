"""Makes public/data/pytorch/towns.csv from GeoNames (through the Python package geonamescache 3.0)."""
import csv
import random
import re
import unicodedata
from collections import Counter, defaultdict

import geonamescache

from shared import PUBLIC

COUNTRIES = dict(BR="Brazil", DE="Germany", ES="Spain", FR="France", GB="Britain",
                 IN="India", IT="Italy", JP="Japan", PL="Poland", TR="Turkey")
EACH, TRAIN, CHOOSE = 1900, 1520, 190           # names for each country; the other 190 are the test
LEAVE_OUT = {"IN.12", "IN.41", "IN.30", "ES.CE", "ES.ML"}
SPELL = str.maketrans({"ł": "l", "Ł": "L", "ı": "i", "ß": "ss", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe",
                       "Œ": "Oe", "’": "'", "‘": "'", "`": "'"})
ALLOWED = re.compile(r"[a-z]+(?:[ '-]+[a-z]+)*'?")


def plain(name):
    name = unicodedata.normalize("NFKD", name.translate(SPELL))
    return "".join(c for c in name if not unicodedata.combining(c)).lower()


def words(name): return {w for w in re.split("[ '-]+", name) if len(w) >= 5}


def key(name): return re.sub("[^a-z]", "", name)   # "nishi-nippori" and "nishinippori" are the same town


def read():
    found = defaultdict(dict)                    # letters only -> country -> name
    for city in geonamescache.GeonamesCache(min_city_population=500).get_cities().values():
        country = city["countrycode"]
        if country not in COUNTRIES or f"{country}.{city['admin1code']}" in LEAVE_OUT: continue
        name = plain(city["name"])
        if ALLOWED.fullmatch(name) and 3 <= len(name) <= 20:
            old = found[key(name)].get(country)
            found[key(name)][country] = min(filter(None, (old, name)))
    alone = defaultdict(list)
    for spellings in found.values():
        if len(spellings) == 1:
            (country, name), = spellings.items()
            alone[country].append(name)
    return {c: sorted(names) for c, names in alone.items()}


def northern_irish():
    return {key(plain(c["name"])) for c in geonamescache.GeonamesCache(min_city_population=500).get_cities().values()
            if c["countrycode"] == "GB" and c["admin1code"] == "NIR"}


def in_britain(rows, names):
    """Britain is England, Scotland and Wales. A name from Northern Ireland makes room for a British one, at the same place."""
    northern = northern_irish()
    used = set().union(*(words(name) for name, country in rows if country == "Britain")) | {name for name, _ in rows}
    spare = [name for name in names if key(name) not in northern and name not in used and not words(name) & used]
    random.Random(2).shuffle(spare)                                  # they share no long word with a name that is there
    return [(spare.pop(), country) if country == "Britain" and key(name) in northern else (name, country) for name, country in rows]


def families(names, most=3):
    """Names that share a rare word of five letters or more ("frankfurt am main", "frankfurt an der oder") go together."""
    with_word = defaultdict(list)
    for name in names:
        for word in sorted(words(name)): with_word[word].append(name)
    parent = {name: name for name in names}
    def top(name):
        while parent[name] != name: name = parent[name]
        return name
    for same in with_word.values():
        if 2 <= len(same) <= most:
            for name in same[1:]: parent[top(name)] = top(same[0])
    groups = defaultdict(list)
    for name in names: groups[top(name)].append(name)
    return list(groups.values())


def split(r, names, rooms):
    """Deals the names out to parts of these sizes. A family stays together."""
    groups, parts = families(names), [[] for _ in rooms]
    r.shuffle(groups)
    for group in sorted(groups, key=len, reverse=True):              # big families first: they fit into the training part
        fits = [i for i in range(len(rooms)) if rooms[i] >= len(group)]
        i = r.choices(fits, [rooms[i] for i in fits])[0]
        rooms[i] -= len(group)
        parts[i] += group
    return groups, rooms, parts


def main():
    r = random.Random(1)
    alone = read()
    print("names that belong to one country only:", {c: len(v) for c, v in alone.items()})
    parts = [[], [], []]
    for country in COUNTRIES:
        names = r.sample(alone[country], EACH)
        groups, rooms, of_country = split(r, names, [TRAIN, CHOOSE, EACH - TRAIN - CHOOSE])
        for part, some in zip(parts, of_country): part += [(name, COUNTRIES[country]) for name in some]
        print(country, "families of more than one name:", sum(len(g) > 1 for g in groups), "biggest", max(map(len, groups)), rooms)
    for part in parts: r.shuffle(part)
    rows = in_britain(sum(parts, []), alone["GB"])
    with open(PUBLIC / "towns.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["name", "country"])
        out.writerows(rows)
    print(len(rows), "rows;", [len(p) for p in parts], [sorted(Counter(c for _, c in p).values()) for p in parts][1:])
    print("odd names for pandas:", [n for n, _ in rows if n in ("nan", "null", "none", "na", "true", "false")])


if __name__ == "__main__":
    main()
