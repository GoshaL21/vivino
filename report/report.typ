// Build: .venv312/bin/python -c "import typst; typst.compile('report/report.typ', output='report/report.pdf')"
#set document(title: "Predicting wine ratings from Vivino reviews")
#set page(paper: "a4", margin: (x: 2.1cm, top: 2.0cm, bottom: 2.2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.58em, spacing: 0.9em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.3em, below: 0.7em, text(size: 13pt, it))
#show heading.where(level: 2): it => block(above: 1.0em, below: 0.55em, text(size: 11pt, it))
#show figure.caption: set text(size: 9pt)
#show figure: set block(spacing: 1.1em)
#show table.cell: set text(size: 8.5pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none }, inset: (x: 4pt, y: 2.6pt))
#show raw: set text(size: 8.5pt)

#let note(body) = text(size: 9pt, fill: rgb("#555555"), body)

#align(center)[
  #text(size: 17pt, weight: "bold")[Predicting wine ratings from Vivino reviews]
  #v(0.2em)
  #text(size: 11pt)[What the words, the reviewer and the wine each tell us about a star rating]
  #v(0.6em)
  #text(size: 10pt)[Martyna Czerniak, Szymon Majdak, Heorhii Lutsiv · Advanced Data Mining · December 2026]
  #v(0.1em)
  #text(size: 9pt)[Repository: `github.com/GoshaL21/vivino` (branch `report`) · data distributed separately (Appendix B)]
]

#v(0.5em)
#block(inset: (x: 1.2em))[
  #text(size: 9.5pt)[
    *Abstract.* We collected 105,610 reviews of 1,000 wines from Vivino, cleaned them down to 72,534 English reviews of 994 wines, and predicted each review's 1–5 star rating from its text, both as a three-band classification (low below 3, medium 3 to under 4, high 4 and above) and as regression. The data are heavily skewed: 82.5% of reviews are high and only 0.94% low. Text-only TF-IDF models explain about 23% of the rating variance ($R^2 = 0.23$) and reach macro F1 0.52, which is barely above a careful baseline once uncertainty is measured with a wine-level bootstrap. A fine-tuned DistilRoBERTa raises text-only $R^2$ to 0.31 and low-band F1 from 0.26 to 0.36. Adding how the reviewer usually rates and how the wine is rated elsewhere raises $R^2$ to 0.46, which shows that a large part of a rating is personal scale rather than what the review says. Rare low ratings remain the main failure: many are neutral tasting notes or hedged comments whose text carries no verdict. Along the way two leakage problems, an accuracy trap and two diverging datasets forced changes in method; we describe each decision and its effect.
  ]
]

= Introduction <intro>

Course projects in previous years predicted rum ratings from scraped user opinions. We wanted the same kind of problem with a larger and messier dataset that we would build ourselves. Wine reviews suit this: every review on Vivino has a star rating chosen by the same person who wrote the text, so the label comes for free, and the language is specialised (tasting notes, grape names, faults) rather than generic sentiment.

The project asks three questions. *(Q1)* How much of a star rating can be predicted from the review text alone? *(Q2)* Why do models fail on the rare low ratings, which are the most useful to detect? *(Q3)* How much do information about the reviewer and the wine, and a pretrained language model, add?

The report follows the project in time. @sec-source to @sec-data describe how the data were chosen, collected and cleaned. @sec-text covers the text-only models and the change in evaluation method they forced. @sec-context and @sec-transformer add reviewer and wine context and a fine-tuned transformer. @sec-errors analyses the errors, and @sec-conclusions draws conclusions. Appendix A lists every experiment in one table.

= Choosing a data source (October) <sec-source>

We first tried albumoftheyear.org and Discogs, and a few other review sites. Automated access to them was blocked, so we did not continue with any of them. Vivino was the first source where we could read reviews at a slow, fixed rate, and it has three properties we wanted: a numeric rating on every review, a mostly English community with many non-English reviews mixed in, and wine metadata (winery, region, vintage averages) that we later used as context.

Two constraints shaped the rest of the project. First, Vivino's `robots.txt` disallows the `/reviews/` and `/users` pages; the review API path we used is not listed there, and we did not confirm the Terms of Service. We therefore kept the collection small, slow and one-off, stored no usernames, user IDs or avatars in any output, and do not redistribute the raw data. Second, whatever list of wines we chose would bias everything downstream, so the wine selection is the first limitation we report (@sec-limitations).

= Data collection (milestone 1, 18 October) <sec-collection>

The pipeline is shown in @fig-pipeline. A Bun (JavaScript) script driven by Playwright first opened one Vivino *Explore* search result and followed its own "Next" links, collecting 1,000 wine IDs. A second script opened the Vivino home page in a visible Chromium window and, from inside that page, requested `/api/wines/<id>/reviews` for each wine: 50 reviews per request, `language=en`, one request every 1.5 s, a pause on HTTP 429 and 5xx (the server's `Retry-After` value, otherwise 30 s and then 60 s), and a hard stop on 401 or 403. Each finished wine was appended to an NDJSON checkpoint so that a crash never lost work.

We capped collection at 120 reviews per wine. Popular wines have tens of thousands of ratings, and without a cap a handful of them would dominate the data. The cap has a cost we come back to: the 120 reviews are the ones the endpoint returned first, not a random sample. The collection produced 105,610 reviews of 1,000 wines in one snapshot.

#figure(
  {
    let stage(title, body) = box(stroke: 0.6pt + rgb("#3366aa"), inset: (x: 4pt, y: 5pt), radius: 3pt, width: 100%, height: 4.2em)[
      #set par(justify: false)
      #align(center + horizon)[#text(size: 8.5pt, weight: "bold", title) \ #text(size: 7.5pt, body)]]
    let arrow = align(center + horizon, text(size: 11pt, sym.arrow.r))
    grid(columns: (1fr, 0.16fr, 1fr, 0.16fr, 1fr, 0.16fr, 1fr, 0.16fr, 1fr), align: horizon,
      stage[Discover][1,000 wine IDs], arrow,
      stage[Scrape][105,610 reviews], arrow,
      stage[Clean][72,534 reviews \ 994 wines], arrow,
      stage[Split][by wine group \ 60 / 20 / 20], arrow,
      stage[Model][text, context, \ bootstrap CIs])
  },
  caption: [Project pipeline. Each box is a script in the repository; the numbers are row counts after the step.],
) <fig-pipeline>

= Building the dataset (milestones 2–3, 2–23 November) <sec-data>

== A first version, and why we replaced it

The first dataset builder kept reviews whose Vivino `language` field was `en` (88,405 reviews) and labelled them with *tertiles*: a third of the reviews per class, which put the class boundaries at 4.0 and 4.2 stars. We dropped the tertile labels for two reasons. A 4.0-star review is a positive review on Vivino's scale, yet tertiles called it "low"; and 37% of all reviews sit at exactly 4.0, so a boundary there splits identical ratings into different classes. We switched to fixed, interpretable bands: *low* below 3 stars, *medium* 3 to under 4, *high* 4 and above. Ratings were never rescaled: they run from 1 to 5 in 0.1 steps.

At the same time, two team members had built different cleaned files (one with emojis converted to words, one without) and the first experiments ran on different data and splits. Results from the two could not be compared. On 25 November we declared one dataset official (the one described below), documented it in a data card, and reran every model on it.

== Cleaning <sec-cleaning>

The official cleaning script applies the steps in @fig-cleaning in order; a review is counted at the first step that removes it.

#figure(image("figures/cleaning.svg", width: 100%),
  caption: [(a) How 105,610 raw reviews became 72,534. (b) The languages most often detected among removed reviews.]) <fig-cleaning>

- *Normalisation* (before any filter): HTML entities and markup, URLs and invisible characters are removed, line breaks and repeated whitespace collapsed, and Unicode normalised to NFC. Case, punctuation and numbers are kept because they carry tone ("TOO sweet!!").
- *Emoji.* Reviews containing any emoji were dropped (7,105). Reviewers often use nose and tongue emojis as section markers for aroma and palate, and an earlier attempt to convert them to words mixed those markers with real words. Dropping them was the simpler choice; we checked that it does not bias the target (dropped reviews: mean 4.12 and 0.35% low; kept: 4.10 and 0.94% low).
- *Language.* Although we requested `language=en`, the endpoint returned many non-English reviews (@fig-cleaning b). We detected the language with Lingua over all of its languages, keeping only reviews it classified as English with a minimum relative distance of 0.05; 14,925 were another language and 4,115 uncertain.
- *Length.* Reviews with fewer than five words (6,432) such as "Nice", "Good value" carry almost no information and were removed.
- *Duplicates.* Identical normalised text with the same rating inside the same wine (5 cases).

The script records the SHA-256 of its input and every count, and rerunning it on the raw file reproduces the official file byte for byte.

== What the data look like

@fig-ratings shows the target. The skew is the defining property of the dataset: 82.5% of reviews are high, 16.5% medium and 0.94% (682 reviews) low, with 52.8% of all reviews at exactly 4.0 or 4.5. No wine has a mean review rating below 3, so low ratings are individual reviewers' disappointments spread over many wines (409 low training reviews come from 240 different wines), not a set of bad wines.

#figure(image("figures/ratings.svg", width: 100%),
  caption: [Distribution of the 72,534 review ratings, coloured by band. Ratings cluster at whole and half stars.]) <fig-ratings>

== Splitting without leakage <sec-split>

Reviews of the same wine share vocabulary (grape, region, the wine's name), so a random review-level split would let a model recognise wines instead of reading opinions. We split by wine. We also found 40 groups of wines that share at least one identical review text (one group links 22 wines, apparently the same reviewer pasting the same note); wines are joined into one group whenever they share a text, so no text can appear on both sides of a split. The 924 resulting groups were divided with a stratified group 5-fold split (seed 42): three folds for training, one for validation and one for test. @tab-split shows that every split has the same 0.94% low rate.

#figure(
  table(columns: (auto, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
    [*Split*], [*Reviews*], [*Wines*], [*Low*], [*Medium*], [*High*], [*Wines with a low review*],
    [Train], [43,521], [599], [409], [7,190], [35,922], [240],
    [Validation], [14,508], [197], [137], [2,396], [11,975], [81],
    [Test], [14,505], [198], [136], [2,397], [11,972], [87]),
  caption: [Reviews per band and split. With 136 low test reviews, one extra correct low prediction moves low recall by 0.7 points.]) <tab-split>

= Text-only models (milestones 4–5, 24–25 November) <sec-text>

== First baselines and the accuracy trap

The first benchmark compared six classifiers on TF-IDF features (logistic regression, linear SVM, multinomial naive Bayes, histogram gradient boosting and random forest on SVD-reduced TF-IDF, and a majority-class dummy) and Ridge regression for the numeric rating. Its accuracy table was misleading: the best model by macro F1, class-weighted logistic regression, had accuracy 0.741, *below* the 0.825 that the dummy gets by always answering "high", while random forest and naive Bayes scored 0.83 accuracy by doing almost exactly that. From this point we stopped reporting accuracy and used macro F1 with per-class precision, recall and F1 for bands, and MAE, MAE per band, $R^2$ and Spearman correlation for the rating.

== Feature and imbalance experiments

A grouped 4-fold cross-validation on train + validation then compared 42 configurations (Appendix A, stages S2–S4), each chosen without looking at the test split:

- *Character n-grams* (3–5 characters) next to word unigrams and bigrams, because reviews are full of misspellings ("descent", "furity") and compounds.
- *Softer class weights.* Full inverse-frequency weights make the model predict "low" too often; square-root weights were better.
- *Contraction expansion and score masking.* 1,829 reviews state a score in the text ("4/5", "90 points"). We masked these with a placeholder token so the model cannot simply read the answer.
- *NB-SVM* [1], a strong classic baseline for sentiment.
- *Frozen MiniLM sentence embeddings* [2] as a cheap semantic representation.
- *Robust regression* (linear SVR with absolute loss) to reduce the pull of outliers.

== One evaluation for everything <sec-unified>

The first comparisons reported single numbers such as MAE 0.266 vs 0.264, and we could not tell whether such differences were real. We rewrote the evaluation so that every model passes through one function with the same metrics, then added two kinds of uncertainty. A *wine-level bootstrap* resamples whole wine groups 2,000 times (reviews of one wine are correlated, so resampling single reviews would give intervals that are too narrow) and computes paired differences between models on the same resamples. *Repeated splits* rerun the full protocol on five split seeds. Hyperparameters stayed those chosen by cross-validation; each model is fitted on train, scored on validation, refitted on train + validation, and scored once on test.

#figure(image("figures/textonly.svg", width: 100%),
  caption: [Text-only models on the test split: point estimate with 95% wine-bootstrap interval (black = baseline), and the test value on four other split seeds (grey dots).]) <fig-textonly>

@fig-textonly changed several conclusions. Only one classifier, logistic regression on word + character TF-IDF with softer weights, beats the baseline beyond noise (macro F1 0.532 vs 0.498, paired difference +0.035 [+0.019, +0.052]). Linear SVM and MiniLM are indistinguishable from the baseline. Among regressors, Ridge and SVR differ by 0.001 stars, which is smaller than the 0.003 the split seed alone causes; we report them as tied.

The earlier "best low-rating model", Ridge on MiniLM embeddings with class weights, also had to be taken apart. @fig-tradeoff separates the two ingredients: embeddings alone make the overall MAE worse (0.279 vs 0.266) and leave low-band MAE unchanged, and almost all of the gain on low reviews comes from the sample weighting, which lowers low-band MAE from 1.72 to 1.05 while doubling the overall MAE. Weighting moves a model along a trade-off; it does not make it better.

#figure(image("figures/tradeoff.svg", width: 88%),
  caption: [Overall MAE against MAE on low reviews (test). The two weighted models (bottom right) buy low-band accuracy with overall accuracy; adding context or a fine-tuned transformer (squares, diamonds) improves both.]) <fig-tradeoff>

*Intermediate conclusion.* Text-only bag-of-words models plateau at $R^2 approx 0.2$ and macro F1 about 0.5, and low recall stays around 0.3 at best. Either the text does not contain the information, or these models cannot read it. The next two milestones test each explanation.

= Beyond the words: reviewer and wine context (milestone 6, 6 December) <sec-context>

A star rating mixes what the reviewer thought of this bottle with how they use the scale: some people give 3.5 to a wine they liked, others 4.5. The raw API responses include each reviewer's lifetime number and sum of ratings and each vintage's rating count and average. We joined them to the official file (it carries no review ID, so we recovered it by matching text and rating in order within each wine; all 72,534 rows matched) and built two feature groups. The *reviewer* group is the reviewer's usual score (mean of their *other* ratings, shrunk toward the training mean), the log number of other ratings, and a flag for reviewers with fewer than five. The *wine* group is the vintage average without the review, and its log count.

*Two leakage problems.* Both totals include the review being predicted, so every feature first removes it (leave-one-out). Without that step, for reviewers with at most four ratings, the "usual score" correlates 0.68 with the target; after it, 0.18. The second problem was subtler. A gradient-boosting model on the leave-one-out wine average reached validation $R^2 = 0.82$, against 0.07 for Ridge. Within one vintage, the leave-one-out average differs between reviews only by the removed rating divided by the count, so trees can decode the target from the offset. Shuffling the values within each vintage dropped the boosted model to $R^2 = -0.43$ and left Ridge unchanged, which confirmed the diagnosis. For tree models we use the vintage's displayed average instead, which is constant within a vintage (Vivino hides averages below 25 ratings, so one review contributes at most 4% of it).

#figure(image("figures/r2_ladder.svg", width: 100%),
  caption: [Test $R^2$ for all model families (95% wine-bootstrap intervals). Blue: text only. Brown: with reviewer and/or wine context. Rows A–G are linear (Ridge); G-HGB and I–K are gradient-boosting stacks.]) <fig-r2>

@fig-r2 answers *Q3* for context. The reviewer's habits alone explain 14% of the variance, and adding them to text raises $R^2$ from 0.230 to 0.331 (+0.101 [+0.090, +0.113]); the wine adds a further 0.030. A boosted stack of out-of-fold text predictions and context reaches 0.388. Macro F1 rises only modestly (0.516 to 0.543), because the gain is concentrated in the medium band (medium MAE 0.396 to 0.349), while low-band F1 stays at 0.26–0.27: knowing that someone usually rates 3.8 says little about the rare bottle they rate 1.5.

We also tried predicting the *deviation* from the reviewer's usual score from text and adding the usual score back. It was worse ($R^2$ 0.277 vs 0.331), probably because fixing the weight of the usual score at 1 over-trusts it; the linear model in E learns that weight instead.

#figure(image("figures/reviewer_buckets.svg", width: 55%),
  caption: [Gain in test $R^2$ from adding reviewer features, by how many other ratings the reviewer has. Small buckets have wide intervals.]) <fig-buckets>

@fig-buckets shows that the gain is largest for reviewers with very little history. For those with no other ratings the usual score falls back to the training mean, so the gain comes from the "new reviewer" flag: new reviewers rate higher on average (4.40 vs 4.07).

These features are *metadata*: they are known at prediction time for an existing reviewer and wine, but they are not text, and the reviewer statistics are a snapshot from October 2026 rather than the reviewer's history at the time of the review. 58% of test reviews are by reviewers who also have a training review (the split is by wine, not by reviewer). We therefore report context models separately from text-only models throughout.

= A fine-tuned transformer (milestone 7, 6 December) <sec-transformer>

Frozen MiniLM embeddings had not helped (@sec-unified), but they were trained for sentence similarity, not for the intensity of an opinion. Bag-of-words models, for their part, cannot tell "not bad" from "bad". We therefore fine-tuned DistilRoBERTa [3, 4], small enough to train on a laptop, with a single regression output on the standardised rating and mean squared error loss. The 99th percentile of review length is 128 tokens, so we truncated at 160 (0.02% of reviews affected). Training ran on an Apple M3 GPU (PyTorch MPS backend).

#figure(image("figures/learning_curves.svg", width: 100%),
  caption: [Validation MAE and low-band F1 for three learning rates over three epochs (model trained on the training split).]) <fig-lc>

@fig-lc shows the tuning. The three best settings were within 0.002 validation MAE; we broke the tie by validation low-band F1 and chose $2 times 10^(-5)$ for two epochs (the setting chosen by MAE alone would have been $3 times 10^(-5)$). Thermal throttling slowed epochs from 7 to 13 minutes, which limited the grid to three learning rates and three epochs.

To combine the transformer with context without leakage, we retrained it five times in a 5-fold split of train + validation grouped by wine. Every development review then has a prediction from a model that never saw its wine, and those out-of-fold predictions train the gradient-boosting stackers. Test predictions are the mean of the five fold models.

#figure(
  table(columns: (auto, 1fr, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right),
    [*ID*], [*Model*], [*$R^2$ [95% CI]*], [*MAE*], [*Low MAE*], [*Macro F1*], [*Low F1*],
    [A], [Dummy (mean / majority)], [−0.002], [0.295], [1.98], [0.301], [0.00],
    [B], [Word + char TF-IDF (Ridge / LogReg)], [0.230 [0.211, 0.244]], [0.267], [1.62], [0.516], [0.26],
    [E], [B + reviewer], [0.331 [0.310, 0.349]], [0.250], [1.53], [0.543], [0.27],
    [G-HGB], [B + reviewer + wine, boosted stack], [0.388 [0.365, 0.408]], [0.232], [1.41], [0.550], [0.27],
    [H], [Fine-tuned DistilRoBERTa (text only)], [0.312 [0.287, 0.334]], [0.255], [1.29], [0.560], [0.36],
    [I], [H + reviewer (boosted stack)], [0.409 [0.386, 0.428]], [0.236], [1.21], [0.598], [0.39],
    [J], [H + reviewer + wine], [*0.456* [0.433, 0.474]], [*0.221*], [*1.19*], [0.596], [0.36],
    [K], [J + TF-IDF prediction], [0.455 [0.431, 0.472]], [0.221], [1.20], [*0.600*], [0.37]),
  caption: [Main results on the test split (14,505 reviews, scored once). Macro F1 and low F1 come from the band classifier of each row (LogReg for B and E, gradient boosting for the stacks). All rows are in Appendix A.]) <tab-main>

@tab-main answers *Q1* and the second half of *Q3*. Text alone, read by a fine-tuned transformer, explains 31% of the variance instead of 23% (+0.082 [+0.066, +0.098] over B), and low-band F1 rises from 0.26 to 0.36. Context adds more on top of the transformer than on top of TF-IDF (J − E = +0.125 $R^2$). Once the transformer is in the model, TF-IDF adds nothing (K = J). A control shuffled the transformer predictions within each wine on validation; the stacks' $R^2$ fell by 0.29–0.49, so they rely on per-review text rather than on the wine.

= Where and why the models fail <sec-errors>

== Confusions between bands

#figure(image("figures/confusion.svg", width: 100%),
  caption: [Row-normalised confusion matrices on the test split (counts in brackets).]) <fig-confusion>

@fig-confusion shows the same pattern for every model. High reviews are recognised (recall 0.89–0.91). Medium is the confusion zone: a 3.8-star review and a 4.0-star review are written in the same words, and 45–59% of medium reviews are predicted high. Low reviews are split three ways: the TF-IDF classifier finds 29% of them, the context stack 42% (at the price of many medium reviews called low), and the transformer 33%.

== Regression to the middle, and choosing the cut points

#figure(image("figures/ordinal.svg", width: 100%),
  caption: [(a) The transformer's predictions for each true band, with the fixed cuts (dashed) and the cuts chosen on development data (blue). (b) Macro F1 when a regression output is turned into bands with the fixed or the chosen cuts; intervals are 95% wine-bootstrap.]) <fig-ordinal>

Regression models trained with squared error on a skewed target predict values close to the mean: the transformer's test predictions have a standard deviation of 0.25 stars against 0.43 for the true ratings, and only 100 of 14,505 predictions fall below 3 (@fig-ordinal a). Cutting such predictions at the nominal 3 and 4 labels almost nothing as low. For this report we tested an *ordinal* view: treat the predicted number as a ranking, and choose the two cut points that maximise macro F1 on data the test never touches (validation predictions for the Ridge models, out-of-fold development predictions for the transformer), then apply them once to test.

#figure(
  table(columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    [*Model (regression output)*], [*Cuts chosen*], [*Macro F1, cut at 3/4*], [*Macro F1, chosen cuts [95% CI]*], [*Low P / R*], [*Low F1*],
    [B TF-IDF Ridge], [3.56 / 3.92], [0.433], [0.496 [0.474, 0.520]], [0.19 / 0.29], [0.23],
    [E TF-IDF + reviewer Ridge], [3.42 / 3.92], [0.455], [0.530 [0.506, 0.555]], [0.25 / 0.24], [0.24],
    [G-HGB stack], [3.34 / 3.94], [0.499], [0.526 [0.503, 0.551]], [0.19 / 0.30], [0.23],
    [H fine-tuned transformer], [3.08 / 3.96], [0.565], [0.566 [0.541, 0.588]], [0.37 / 0.33], [0.35]),
  caption: [Ordinal cut points chosen before test. Low precision and recall are for the low band under the chosen cuts.]) <tab-ordinal>

@tab-ordinal shows that the cut points matter for the compressed linear models: Ridge on TF-IDF goes from 0.433 to 0.496 macro F1 and becomes as good as a dedicated classifier, at the cost of medium-band F1 (0.435 to 0.366). The transformer's predictions are already spread enough that 3/4 is close to optimal (0.565 vs 0.566). The low-band cut is also a *low-versus-rest detector*: the transformer flags 123 test reviews below 3.08 stars, of which 37% are truly low, and finds 33% of all low reviews. @fig-pr shows the full precision-recall trade-off. Average precision is 0.29 for the transformer against 0.19–0.20 for TF-IDF and the context stack, and 0.009 for random guessing; ranking by the model puts low reviews near the top about 30 times more often than chance, but most flagged reviews are still not low.

#grid(columns: (1fr, 1fr), gutter: 1em,
  [#figure(image("figures/pr_low.svg", width: 100%),
    caption: [Precision-recall curves for finding low reviews on the test split.]) <fig-pr>],
  [#figure(
    table(columns: (auto, 1fr), align: (right, left),
      [*Rating*], [*Review text (prediction of H)*],
      [1.0], [chocolate oak vanilla plum leather blackcurrant jam coffee tobacco smoke (4.21)],
      [1.0], [Malbec creates a soil like aftertaste (4.08)],
      [1.0], [A descent version of this favorite grape. Quite salty, mineral and rocky. … Quite refreshing! (4.05)],
      [1.0], [Not had a dessert wine before but way to sweet for me. Others in our group loved it however (3.55)],
      [1.0], [I remember this wine better at expo, something may have been wrong with this bottle (3.50)],
      [2.0], [Fruity, easy drinking with hot weather and salads (4.09)]),
    caption: [Low-rated test reviews that the transformer misses badly.]) <tab-examples>]
)

== Reading the errors

We read the 30 largest test errors of the transformer and the 20 worst-missed low reviews (examples in @tab-examples). 29 of the 30 largest errors are low ratings predicted far too high. They fall into five groups:

+ *Neutral tasting notes* rated 1–2.5, such as a list of aromas. The text contains no verdict, so the model predicts a typical rating.
+ *Off-topic or anecdotal text* with no judgement of the wine.
+ *Hedged negatives* ("way too sweet for me, others loved it"). The model moves in the right direction but stops at 3.1–3.7.
+ *Positive wording with a low rating* ("Quite refreshing!" at 1 star). These look like slips of the rating scale or sarcasm; no text model can recover them.
+ *Suspected faulty bottles*, where the reviewer rates the bottle and not the wine.

The reviewers behind the worst misses are somewhat harsher than average (usual score 3.73 vs 3.88), and their reviews are barely shorter (22.6 vs 25.2 words), so short text is not the main cause. @fig-words shows what the TF-IDF classifier relies on. The strongest evidence for a low rating is sensible ("disappointing", "unpleasant", "rubbery", "flat", "sour", "horrible"), but further down the list come phrases such as "strawberry earthy" and "albarino", a sign of fitting noise with only 409 low training reviews.

#figure(image("figures/words.svg", width: 100%),
  caption: [Largest logistic-regression coefficients for the low and high bands (word unigrams and bigrams, fitted on the training split).]) <fig-words>

== What the errors say about the data, and what we did about it

The errors point at the labels and the information available, not at a model that could simply be trained harder. A large share of low ratings is not expressed in the text at all, and some are likely mistakes. The dataset is also extremely imbalanced, so the rare class has few examples and wide uncertainty. During the project we addressed this in four ways, each measured against the baseline: class weighting (moves along a trade-off, @fig-tradeoff), reviewer and wine context (helps the medium band, not the low band), a fine-tuned transformer (the only change that clearly improved low-band F1), and chosen cut points (fix the compression of linear regressors). Remaining ideas are listed in @sec-future.

= Conclusions <sec-conclusions>

== Intermediate conclusions: decisions and their results

#table(columns: (1fr, 1.25fr), align: (left, left), stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { (bottom: 0.2pt + rgb("#dddddd")) },
  [*Decision (why)*], [*Result*],
  [Fixed bands instead of tertiles (tertiles called a 4-star review "low")], [Interpretable classes; low becomes a 0.94% minority, which shaped all later work.],
  [Lingua instead of the API language flag (the flag let non-English through)], [18% of raw reviews removed as non-English or uncertain; byte-reproducible cleaning.],
  [Wine-level grouped split (wine names and pasted notes would leak)], [No wine or identical text in two splits; slightly lower but honest scores.],
  [Macro F1 instead of accuracy (dummy reaches 0.825)], [The model with the lowest accuracy (0.741) had the best macro F1; accuracy had rewarded answering "high".],
  [Wine bootstrap and five split seeds (differences of 0.002 looked meaningful)], [Ridge vs SVR and MiniLM vs baseline became ties; one classifier remained a real gain.],
  [Separating MiniLM from weighting], [The low-rating gain came from weighting, which costs overall accuracy.],
  [Leave-one-out context and a permutation test (totals include the target)], [Two leaks found and removed; context adds +0.10 to +0.13 $R^2$.],
  [Fine-tuned transformer with out-of-fold stacking], [Best text-only model ($R^2$ 0.31, low F1 0.35) and best overall ($R^2$ 0.46).],
  [Ordinal cut points chosen on development data], [+0.06 to +0.08 macro F1 for linear regressors; no change for the transformer.])

== Final conclusions

*About the data.* A star rating on Vivino is only partly a statement about the wine. Words, reviewer habits and the wine together explain at most 46% of its variance; the remaining half is rating noise, 0.1-step rounding, mood, and information the review does not contain. The rating scale is used very unevenly (half of all ratings are 4.0 or 4.5), and low ratings are rare, personal and often not reflected in the text. Several of the most confident "errors" are probably label errors.

*About the approaches.* Classical TF-IDF models are strong baselines and cheap; tuning them further gave gains that disappeared under proper uncertainty estimates. The one representation change that mattered was a fine-tuned transformer, which reads negation and hedging better and is the only text model that finds a third of the low reviews. Information about the reviewer helps more than any text model change, which says that the task, as posed, mixes text understanding with modelling people. Finally, the evaluation itself was where most of our decisions came from: an accuracy trap, two leaks and several "improvements" that were noise would each have produced a wrong conclusion.

== Limitations <sec-limitations>

The wines come from one Explore query, so they are not representative of Vivino; the reviews are the first 120 the endpoint returned, not a random sample; everything is one snapshot from October 2026. Emoji and very short reviews are excluded, so the results do not cover them. With 136 low test reviews, low-band metrics have intervals of about ±0.07. The transformer was trained with one seed, and its confidence intervals cover test sampling but not training variance. The context features are metadata, and reviewers appear on both sides of the wine-level split. We did not confirm Vivino's Terms of Service and do not redistribute the raw responses.

== Future work <sec-future>

- *Use the reviews we removed.* 19,040 non-English or uncertain reviews were dropped; a multilingual transformer could use them and would add low-rated examples where they are scarcest.
- *Model the reviewer properly.* Use the reviewer's history *before* each review instead of a snapshot, and test a reviewer-level split to measure performance on unseen people.
- *Ordinal training objectives* for the transformer (for example cumulative-link heads), instead of choosing cut points after training.
- *Aspect structure.* The emoji section markers (aroma, palate) that we removed could split reviews into aspects, together with topic modelling of tasting notes.
- *Label noise.* Flag reviews whose text and rating disagree strongly (group 4 in the error analysis), for manual checking or down-weighting.
- *Several training seeds* for the transformer, and a larger model if compute allows.

#v(0.6em)
#text(size: 11pt, weight: "bold")[References]
#set text(size: 9pt)
#block[
  #set par(hanging-indent: 1.2em, spacing: 0.5em)
  [1] S. Wang, C. D. Manning. Baselines and bigrams: simple, good sentiment and topic classification. ACL 2012. \
  [2] N. Reimers, I. Gurevych. Sentence-BERT: sentence embeddings using Siamese BERT-networks. EMNLP 2019. \
  [3] V. Sanh, L. Debut, J. Chaumond, T. Wolf. DistilBERT, a distilled version of BERT. arXiv:1910.01108, 2019. \
  [4] Y. Liu et al. RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692, 2019. \
  [5] B. Efron, R. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993. \
  [6] P. Stahl. Lingua: natural language detection library. github.com/pemistahl/lingua-py. \
  [7] F. Pedregosa et al. Scikit-learn: machine learning in Python. JMLR 12, 2011.
]

#set text(size: 10.5pt)
#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")

= All experiments <app-all>

Every configuration run in the project, in chronological order of the stages. *Evaluated on* says which data the numbers come from: early single-split test runs (S1), development cross-validation means that were used only for selection (S2–S4), or the official test split (S5–S8). Macro F1 and low F1 refer to the band classifier, or for S5 regression rows to the rating cut at 3 and 4. Empty cells: metric not applicable or not recorded. Row-level numbers come from `report/tables/all_experiments.csv`, generated by `report/make_figures.py` from the result files.

#{
  let data = csv("tables/all_experiments.csv")
  set text(size: 6.6pt)
  show table.cell: set text(size: 6.6pt)
  table(
    columns: (auto, 1.4fr, 1.2fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, left, left, left, right, right, right, right, right),
    inset: (x: 3pt, y: 1.6pt),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { (bottom: 0.15pt + rgb("#e0e0e0")) },
    table.header([*Stage*], [*Model*], [*Features*], [*Target*], [*Evaluated on*], [*Macro F1*], [*Low F1*], [*MAE*], [*Low MAE*], [*R²*]),
    ..data.slice(1).flatten(),
  )
}

= Reproducing the results <app-repro>

*Data.* The repository contains no data (`data/` is ignored). The raw file `wines_with_reviews.jsonl` (SHA-256 `000f3ba0…`) and the context file `review_context.csv` are distributed separately. Place them in `data/` and `data/context/`.

*Environment.* Python 3.12 on macOS (Apple M3); `requirements-lock.txt` pins every package for cleaning and classical models, `requirements-finetune.txt` for the transformer.

#set par(justify: false)
#table(columns: (1.15fr, 1fr), align: (left, left), stroke: none, inset: (x: 3pt, y: 2pt),
  [`clean_reviews.py`, `converter.py`], [raw file → official cleaned and flattened dataset; `data/cleaning_report.json`],
  [`audit_split.py`], [split checks and counts (@tab-split)],
  [`run_experiments.py`, `train_models.py`], [stages S1–S4],
  [`run_evaluation.py fit`, `report`], [stage S5: unified evaluation, bootstrap, five seeds],
  [`join_context.py`, `run_context_experiments.py`], [stage S6: reviewer and wine context],
  [`finetune_transformer.py tune`, `folds`; `run_finetune_experiments.py`], [stage S7: transformer and stacking],
  [`report/make_figures.py`], [stage S8, all figures and Appendix A],
  [`DATA_CARD.md`], [collection, cleaning and split, with counts])
