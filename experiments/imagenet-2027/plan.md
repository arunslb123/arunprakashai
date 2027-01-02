# ImageNet in 2012 and in 2027: the plan

Written on 2 January 2027, before any run on ImageNet. Changes are added at the end with their date.

## The question

In 2012 AlexNet learned to sort ImageNet's 1.2 million pictures into 1,000 kinds in five to six days on two graphics cards. What does the same score cost on one Google Colab card in January 2027, in time, money and arithmetic? And how much of the gain comes from better cards, how much from better recipes?

The idea of two curves, old and new, over total compute comes from Wenhao Chai's post on AlphaGo Zero, "Go Up and Down".

## The two sides

1. **2012, run again.** AlexNet as the paper describes it: same layers (also the split in two halves), same starting values, batches of 128, learning rate 0.01 divided by ten three times, 90 passes, the same crops, mirror images and colour jitter, dropout. What differs: one modern card, PyTorch, 16-bit numbers in the forward pass, fixed moments for the three drops (after passes 30, 60 and 80; the paper waited until the error stopped falling).
   - Check: the single network in the paper gets 40.7% top-1 and 18.2% top-5 errors on the 2012 validation pictures, averaged over ten crops. If ours is more than 1.5 points away, we look for the mistake before anything else.
   - Also with 30, 10 and 3 passes, with the same shape of schedule, to draw the old curve.
2. **2027.** A small ResNet with today's recipe: small pictures that grow during training, a rising and then falling learning rate, the Muon optimiser, label smoothing. Runs of several lengths draw the new curve.

## Targets

| Target | Where it comes from | Top-1 | Top-5 |
| --- | --- | --- | --- |
| One AlexNet | paper, Table 2, validation, ten crops | 59.3% | 81.8% |
| The winning entry of 2012, seven networks | paper, Table 2 | 63.3% | 84.6% |
| ResNet-50 of 2015 | its paper, one crop | about 75% to 76% | about 93% |
| One person | Karpathy, 2014 | | 94.9% |

A target counts as reached when the top-5 **and** the top-1 share are at or above it, where both are known.

## Rules

- 20,000 training pictures are set aside (`dev`). All settings are chosen on them. The 50,000 validation pictures are used only for the final runs, which train on all training pictures.
- The shortest run that reaches a target is repeated with three seeds. We report the middle one and show all three. All three must reach the target, otherwise the next longer run counts.
- The training clock runs from the first to the last training step, with loading and changing pictures included. Preparing the files, compiling and measuring are reported on their own, and once all together.
- Arithmetic: 3 times the forward pass for each picture (one forward, about two for the way back), a multiplication and an addition counted as two operations. The same rule for both sides.
- Money: Colab units per hour for the card we got, at the price of a pack of units. For 2012: the price of two cards, and, as an estimate, renting the nearest cloud machine of the time.
- Scores: one crop from the middle, and the mean of the picture and its mirror image. AlexNet with the ten crops of the paper and with one crop.

## What gets the credit

- **Cards:** the 2012 recipe on the 2027 card against five to six days.
- **Recipe:** the 2027 recipe against the 2012 recipe, both on the 2027 card.
- **A ladder:** starting from a plain network, one idea is added at a time with the same number of passes, to see which idea matters.

## What could fool us

- Fifteen years of papers have tuned these recipes on the same validation pictures. Our own search is counted (number of trial runs, hours, units) and reported.
- The mean over two views is a small help that we count for both sides.
- A pretrained model gets a better score with no training on our side. That is a different question, and gets its own short test with the cost of its earlier training named.

## Changes

- 2 January 2027, before any run. We found Krizhevsky's own 2012 code and run notes (computerhistory/AlexNet-Source-Code on GitHub). Where they differ from the paper we follow the code: starting values of 0.03 in the third, fourth and fifth layers, twice the learning rate and no weight decay for the biases, the brightness normalisation divided by its window of five, and the three drops of the learning rate at passes 25, 51 and 79 of 91 (we use the same shares of our 90, 30, 10 and 3 passes). Not copied: an extra normalisation after the second layer, freezing the first layer near the end, colour jitter off for the last quarter, and one crop position shared by 32 pictures.
- The same day. Colab gave us an A100 with 40 GB and 83 GB of main memory. The modern runs read packed pictures of 176 x 176 pixels from main memory. AlexNet reads the JPEG files (short side 256) and the card unpacks them.
- 2 January 2027, 02:40 UTC, while the settings are being chosen on the set-aside pictures. The ladder goes from the 2012 recipe to the 2027 recipe, three passes at each step: (a) AlexNet as in 2012, (b) its learning rate falls smoothly, (c) ResNet-18 instead of AlexNet, with the same pictures of 224 x 224, (d) small pictures that grow, cut out as random windows, (e) label smoothing, (f) Muon. Learning rates are chosen on the set-aside pictures for each step. All steps are then trained on all training pictures and scored in the same way: middle crop and its mirror image, on the 50,000 validation pictures.
- The same day. The brightness normalisation is written differently, so that the card needs less time for it. It does the same sums as PyTorch's own version (largest difference 0.00002 on numbers around 50).
- The same day. The test size of the modern network is chosen on the set-aside pictures among the training size and sizes 32 pixels apart.
- 2 January 2027, 03:25 UTC. The first run on all training pictures (three passes) got 58.3% and 81.6% on the validation pictures. The same settings had 60.2% and 82.9% on the set-aside training pictures. So three passes are not enough, and we go on with four. One difference between the two tests is ours: the set-aside pictures come from our 176 x 176 copy, like the training pictures, and the validation pictures came from a 256 x 256 copy. From here on both come from the 176 x 176 copy. We report both ways for the first runs.
- 2 January 2027, 03:38 UTC. How the exam pictures are prepared made no difference at the same size (59.58% and 59.59% for the first run with four passes). But a 256 x 256 copy allows larger exam pictures without blowing them up, and that changes the score. So we prepare the 20,000 set-aside pictures at 256 x 256 as well, train once more without them, and choose the copy and the size there. The choice is then used for every modern run on the validation pictures.
- 2 January 2027, 04:00 UTC. The set-aside pictures prefer the 256 x 256 copy and an exam size of 160 after training at 128 (62.3%, against 61.8% at 128 from the 176 x 176 copy). So every modern run takes the exam with pictures from the 256 x 256 copy that are 32 dots larger than its last training pictures. With the first choice the three runs of four passes reach the target as well (59.6%, 59.8%, 59.8%).
- The same day. All steps of the ladder, and the shortest run of the 2012 recipe, get four passes instead of three, so that the last step is the run that reaches the target.
- 2 January 2027, 05:50 UTC. The first two AlexNet runs on all training pictures broke off during their first pass (the loss was not a number). At first we blamed our 16-bit numbers, because a test with 32-bit numbers went well for 8,000 corrections. That was wrong: the second run used 32-bit numbers and broke as well. The reason was a mistake of ours in the unpacking. The card unpacks the JPEG files while it trains, both drew on the same memory, and now and then the unpacker wrote over numbers that the training still needed. Now each has its own. With that, 16-bit and 32-bit numbers learn equally well over 4,000 corrections (loss 5.93 and 5.89), so AlexNet keeps the 16-bit numbers of the plan, like the modern network. The modern runs never unpack JPEG files, so none of them is affected. The speed tests of AlexNet are, and we don't use them.
- 2 January 2027, 06:30 UTC. Step (b) of the ladder, AlexNet with a learning rate that falls in a straight line: we tried the highest rates 0.02 and 0.04 on the set-aside pictures (39.3% and 33.0%). The best one lay at the edge, so we also try 0.01. The best of the three goes into the final run. Two runs of 30 passes (AlexNet) and of ResNet-50 are left out, to save time and units. In their place the modern recipe gets one run with 16 passes, with the settings of the run with eight.
- 2 January 2027, 07:00 UTC. The rate 0.01 was the best of the three on the set-aside pictures (41.3%). It is also the rate that the 2012 recipe starts with, so step (b) changes only the way in which it falls. We didn't look for a lower one.
- 2 January 2027, 08:30 UTC. We read our AlexNet against the 2012 code once more, and found three mistakes of ours. (1) Dropout sat one layer too early, before the two large layers, as in PyTorch's own AlexNet, and not behind them, as in the paper. We had also left PyTorch's doubling of the kept outputs in training, where 2012 halves all outputs in the exam. (2) Our colour jitter was too weak, half as strong in brightness and 7 to 15 times weaker in colour. The three numbers that everyone copies are variances, and the 2012 code takes their roots. (3) The learning rate of the biases fell with that of the weights. In the 2012 code it stayed at 0.02. All three are repaired, and every training with the pictures of 2012 is done again: the recipe with 4, 10 and 90 passes, and steps (b) and (c) of the ladder. The first versions got 25.0%, 39.5% (10 passes), 39.7% (b) and 63.1% (c) with two looks. The training with 90 passes was stopped after 13. Step (b) keeps its learning rate of 0.01, which we chose with the earlier version.
- The same day. What still differs from the 2012 code, besides the four things in the first entry: in the first layer the numbers below zero are cut before the brightness normalisation, as in the paper (the code does it after); the normalisation sees neighbours across the cut between the two halves; one mean for each colour instead of a mean picture; no division by 1.1 while the colour jitter is on; the padding of the first layer; PyTorch's way to write momentum, which differs for some steps after each drop. And our photos are a public copy that was made smaller and saved as JPEG a second time. We expect little from each, but have not measured it.
- The same day. The power draw of the card is now read only while the training clock runs, no longer during the exams between two passes. The modern runs have no such exams.
- 2 January 2027, 10:20 UTC. With the three repairs the recipe of 2012 learns faster at the start: 29.2% after four passes (25.0% before) and 42.6% after ten (39.5% before), step (b) gets 41.5% (39.7% before) and step (c) 63.1% as before, all with two looks. The training with 90 passes started at 10:18 UTC. We also gave the small notebook a fairer comparison without Muon: of the learning rates 0.25, 0.5, 1, 2 and 4 the one it already had, 2, is the best (70.8%).
