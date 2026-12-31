import json
K={'birds':'sparrow robin eagle hawk owl crow raven pigeon dove swan goose duck penguin ostrich parrot falcon heron stork gull pelican finch wren magpie kingfisher woodpecker hummingbird flamingo peacock turkey quail vulture albatross',
'fruits':'apple pear banana mango peach plum cherry grape lemon lime melon papaya pineapple strawberry raspberry blueberry blackberry apricot fig kiwi coconut guava lychee pomegranate orange grapefruit tangerine cranberry nectarine watermelon persimmon passionfruit',
'tools':'hammer saw drill wrench pliers chisel screwdriver shovel rake axe ladder clamp file mallet crowbar spanner hoe trowel pickaxe sander plane lathe vise level tongs scissors spade sickle hacksaw soldering-iron paintbrush stapler',
'cities':'Paris London Tokyo Madrid Rome Berlin Cairo Lagos Lima Oslo Vienna Prague Dublin Athens Mumbai Delhi Seoul Beijing Moscow Toronto Chicago Boston Sydney Melbourne Nairobi Lisbon Warsaw Helsinki Bangkok Jakarta Istanbul Havana',
'instruments':'piano guitar violin cello flute clarinet trumpet trombone drum harp oboe bassoon saxophone tuba banjo mandolin ukulele accordion harmonica xylophone organ viola lute bagpipes tambourine cymbals recorder sitar harpsichord triangle keyboard marimba',
'clothes':'shirt trousers jacket coat hat scarf gloves socks skirt dress sweater jeans shorts vest belt tie boots shoes sandals pyjamas cardigan hoodie blouse suit raincoat cap mittens tights leggings swimsuit apron slippers',
'vehicles':'car bus truck train tram bicycle motorcycle scooter van taxi ambulance tractor helicopter airplane ship ferry yacht canoe submarine rocket sled wagon limousine bulldozer skateboard kayak hovercraft tricycle minibus lorry jeep glider',
'vegetables':'carrot potato onion cabbage spinach broccoli cauliflower pea bean lettuce celery leek radish turnip beetroot pumpkin courgette aubergine asparagus kale garlic cucumber parsnip artichoke zucchini eggplant okra fennel chard sprout yam shallot'}
K={k:v.split() for k,v in K.items()}
for k,v in K.items(): assert len(v)==32==len(set(v)),(k,len(v),len(set(v)))
json.dump(K,open('kinds.json','w'))
