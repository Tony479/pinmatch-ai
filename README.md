# PinMatch AI

PinMatch recommends images. It learns a person's taste from what they have
interacted with, retrieves similar images with CLIP and FAISS, then reorders
them with a small neural network.

## Results

Test window: the last 10% of MicroLens-50K by date, 19,857 users. Every method
ranks the full catalogue of 19,220 items, minus what the user has already seen.

| Method | Recall@10 | Recall@20 | Precision@10 | NDCG@20 | Recall@20, new items |
|---|---|---|---|---|---|
| Popularity, last 7 days | 0.0090 | 0.0116 | 0.0016 | 0.0053 | 0 |
| Item-item collaborative filtering | 0.0123 | 0.0220 | 0.0020 | 0.0096 | 0 |
| CLIP, one taste vector | 0.0120 | 0.0193 | 0.0017 | 0.0090 | 0.0197 |
| CLIP, several interests per user | 0.0133 | 0.0206 | 0.0020 | 0.0097 | 0.0221 |
| Random new items | 0.0053 | 0.0106 | 0.0008 | 0.0042 | 0.0192 |
| CLIP, new items only | 0.0452 | 0.0668 | 0.0069 | 0.0340 | 0.1182 |
| Ranker without image features | 0.0316 | 0.0406 | 0.0053 | 0.0243 | 0.0051 |
| **Ranker** | **0.0538** | **0.0837** | **0.0083** | **0.0416** | 0.1034 |

Ranker rows are averages over three seeds. The ranker's NDCG@20 was between
0.0414 and 0.0417 on every seed.

What this shows:

- 54% of test interactions are with items nobody had touched before the cutoff.
  Collaborative filtering can't recommend those at all. Matching their covers to
  a user's taste finds 6 times as many as picking new items at random.
- The ranker beats the best single method by 0.0074 NDCG@20 (95% interval
  0.0057 to 0.0091). Taking the images away costs it 42% of its score.
- The ranker gives up a little on new items, and on known items the version
  without images does better (Recall@20 of 0.088 against 0.059). It spends more
  of its 20 slots on new items, which is where most interactions are.

The absolute numbers are low because each user has one or two right answers
among 19,220 items, and the data is sparse: about 7 interactions per user.

**Search speed.** Looking up 100 neighbours on one CPU thread takes 3.8 ms with
exact search and 0.4 ms with an HNSW index, which still finds 96% of the true
neighbours. At this catalogue size exact search is fast enough, so the demo uses
it. The gap would matter with millions of images.

## How it works

1. **Split by date.** Everything before a cutoff is history, everything after is
   what to predict. The ranker trains on one window, settings are chosen on the
   next, and the last is used once for the table above.
2. **Embed.** CLIP ViT-B/32 turns each cover into 512 numbers.
3. **Model taste.** Recent interactions count more (14-day half-life). A user's
   history is also clustered into up to 5 interests, so someone who likes games
   and cooking doesn't get the average of the two.
4. **Retrieve.** Five sources suggest up to 100 items each: recent popularity,
   collaborative filtering, CLIP with one vector, CLIP with several, and CLIP
   over new items only.
5. **Rank.** A network with two hidden layers scores the candidates from nine
   features, trained with a softmax loss over each user's list.

## Limits

- The dataset records one kind of interaction (public comments). The demo treats
  likes and saves differently, but those weights are my choice, not learned.
- "New items" are those that get their first interaction during the window. Items
  nobody ever interacted with aren't in the dataset, so real cold-start is harder.
- The demo uses CLIP similarity only. The ranker needs live popularity data.
- These are offline results. They don't show what real users would do.

## Run it

Needs Python 3.12 and about 2 GB of disk space. From this folder:

```
pip install -r requirements.txt
python -m pinmatch.scripts.download_data    # 680 MB
python -m pinmatch.embed                    # about 25 minutes on a laptop CPU
python -m pinmatch.evaluate tune
python -m pinmatch.evaluate test            # writes pinmatch/results/test_results.json
streamlit run pinmatch/app.py
python -m pytest
```

Data goes to `~/ml-work`; set `ML_WORK_DIR` to change that.

Data: Ni et al., "A Content-Driven Micro-Video Recommendation Dataset at Scale"
(MicroLens), https://arxiv.org/abs/2309.15379. The images aren't included here.

Built with help from Claude Code.
