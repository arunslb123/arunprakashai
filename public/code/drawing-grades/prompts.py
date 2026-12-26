"""What the model is asked to draw. None of the 48 held-out requests is in the training list. A few share an object with a training request (cherries, a cup)."""
TRAIN = """a red apple with a green leaf|a sliced orange|a yellow school bus|a blue bicycle|a green frog on a lily pad|a snail with a spiral shell|a brown teddy bear|a red fire engine
a white rabbit with long ears|a purple grape bunch|a wooden chair|a sailing boat on the sea|a hot air balloon with stripes|a cactus in a pot|a pink pig|a ladybird on a leaf
an open umbrella|a green dinosaur|a rocket flying in space|a slice of pizza|an ice cream cone with two scoops|a cup of hot tea|a birthday cake with three candles|a watermelon slice
a yellow duck in water|a red mushroom with white dots|a tall pine tree with snow|a palm tree on an island|a sunflower|a red tulip in a vase|a blue butterfly|a bee near a flower
a grey elephant|a giraffe eating leaves|a crocodile|a striped tiger|a panda with bamboo|a penguin on ice|a seal with a ball|a blue whale spouting water
a red crab on the beach|an octopus|a starfish|a jellyfish|a green turtle|a swan on a lake|a rooster|a sheep in a field
a black and white cow|a horse standing on grass|a camel in the desert|a kangaroo|a hedgehog|a squirrel with a nut|a bat at night|a spider in its web
a green tractor|a yellow digger|a red double-decker bus|a train with two carriages|a helicopter|an aeroplane above the clouds|a scooter|a canoe with a paddle
a stone castle with two towers|a small cottage with a chimney|a tent in the woods|a bridge over a river|a wooden barn|a snowy mountain|a volcano erupting|a rainbow over green hills
a moon and stars at night|a sun behind a cloud|a rain cloud with drops|a snowflake|a campfire|a street lamp|a mailbox|a park bench
a guitar|a drum with two sticks|a trumpet|a grand piano|a violin|a pair of headphones|a microphone on a stand|an old radio
a table lamp|a teapot|a frying pan with an egg|a kettle|a toaster with two slices|a bowl of soup|a jar of honey|a loaf of bread
a carrot|a corn cob|a red chilli pepper|a broccoli|a bunch of bananas|a pineapple|a pear|two cherries on a stem
a hamburger|a hot dog|a doughnut with pink icing|a cupcake|a pretzel|a taco|a bowl of noodles with chopsticks|a glass of orange juice with a straw
a football|a basketball|a tennis racket and a ball|a skateboard|a pair of skis|a roller skate|a bow and arrow|a kite with a long tail
a pair of glasses|a wristwatch|a baseball cap|a red scarf|a pair of blue jeans|a green T-shirt|a rain boot|a winter glove
a backpack|a suitcase|a treasure map|a compass|a telescope|a magnifying glass|a flashlight|a camera
a pencil and an eraser|an open book|a pair of scissors|a paintbrush and a palette|a globe on a stand|a blackboard|a ruler|a paper plane
a robot with square eyes|a smiling ghost|a pirate ship|a wizard hat with stars|a crown with red jewels|a magic wand|a treasure chest|a dragon breathing fire
a laptop|a desktop computer|a game controller|a mobile phone|a television|a washing machine|a refrigerator|an electric fan
a hammer|a wrench|a screwdriver|a ladder|a paint bucket|a garden shovel|a watering can|a wheelbarrow
a cat sleeping on a cushion|a dog with a bone|a mouse with a piece of cheese|a goldfish in a bowl|a parrot on a branch|a hamster in a wheel|a bird in a nest with eggs|a fish jumping out of water
a red car on a road|a white ambulance|a blue delivery van|a motorbike|a police car|a cement truck|a tram|a submarine under water
a chess board|a pair of dice|a yo-yo|a spinning top|a jigsaw piece|a toy train|a rocking horse|a snow globe
a gift box with a ribbon|a string of coloured lights|a candle in a holder|a bell with a bow|a pumpkin with a carved face|a basket of eggs|a wreath with red berries|a stocking with stripes
a girl flying a kite|a boy riding a bicycle|a chef holding a pan|an astronaut on the moon|a snowman with a hat|a scarecrow in a field|a clown face|a knight with a shield""".replace('\n', '|').split('|')
HELD = """a red fox sitting on snow|an owl on a branch at night|a lion with a big mane|a pink flamingo standing in water|a yellow lemon cut in half|a strawberry|a lighthouse on a rock|a windmill in a field of flowers
a green parachute with a person|a blue teacup on a saucer|a peacock with its tail open|a koala on a tree|a zebra|a shark under the water|a dolphin jumping over a wave|a seahorse
a caterpillar on a branch|a dragonfly|a red maple leaf|an acorn|a rose with a green stem|a garden gate between two bushes|a water well with a bucket|a pagoda with three roofs
an igloo with a penguin next to it|a pyramid in the desert under the sun|a cable car above mountains|a steamroller|a rowing boat with two oars|a sledge on a snowy hill|a harp|an accordion
a banjo|a bowl of cherries|a sandwich with lettuce and tomato|a stack of pancakes with syrup|an avocado cut in half|an aubergine|a bottle of milk and a glass|a pair of red shoes
a top hat with a white band|an armchair next to a floor lamp|a bookshelf with coloured books|a typewriter|a hairdryer|a birdhouse on a post|a mermaid on a rock|a unicorn with a rainbow mane""".replace('\n', '|').split('|')
assert len(TRAIN) == 208 and len(HELD) == 48 and not set(TRAIN) & set(HELD), (len(TRAIN), len(HELD))

ASK = """Draw this as an SVG picture: {}

Rules:
- Start with <svg viewBox="0 0 256 256"> and end with </svg>. Reply with the SVG code only.
- Use path, circle, ellipse, rect, polygon and line, with flat colours. At most 40 shapes.
- No text, no scripts, no images, no animation.
- Fill most of the canvas. The drawing should be easy to recognise and pleasant to look at."""
