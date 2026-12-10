# Voiceover script (about 4 minutes, one section per slide)

**1 Title (10 s)** Assalamualaikum. I'm Maham, and this is Part B of our Deep Learning project: comparing a basic RNN and an LSTM on the same sequence dataset.

**2 Problem (25 s)** Recurrent networks read a sequence step by step and keep a hidden state. Basic RNNs struggle with long memory because gradients vanish. LSTMs add gates and a memory cell to fix that. My question: does that actually help on a real dataset?

**3 Dataset (30 s)** I used daily minimum temperatures in Melbourne from 1981 to 1990, 3,650 days. The task is to look at the last 30 days and predict tomorrow. I split chronologically, 70, 15 and 15 percent, and scaled using training data only.

**4 Models (35 s)** Both models have one recurrent layer with 32 units and a dense output layer, trained with Adam, MSE and early stopping. The only difference is the cell. The RNN has 1,121 parameters; the LSTM has 4,385, because of its three gates.

**5 Results (45 s)** On the test set the naive baseline gets an MAE of 2.04 degrees. The RNN gets 1.81 and the LSTM 1.83, so both clearly learn something useful, and in this single run they are practically tied.

**6 Window study (45 s)** To test the long-memory idea I tried windows of 7, 30 and 90 days, with three seeds each. The RNN wins at 7 days. The LSTM is slightly better at 30 and 90 days, with lower variance, but the gap is only about 0.03 degrees, and it trains up to twice as slowly.

**7 Demo (30 s)** Here is the live site on Vercel. I pick a test date, press predict, and both networks run in the browser using the weights I trained. You can see each prediction next to the actual temperature.

**8 Conclusion (20 s)** LSTMs give a small, more stable gain on longer windows, but for short-memory tasks a basic RNN is competitive and cheaper. The code, weights, report and demo links are on my GitHub. Thank you.
