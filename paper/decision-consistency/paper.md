# A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions

**feierbuqiu**

*Independent Researcher*

---

## Abstract

Players of riichi mahjong increasingly review their games with AI programs and tend to treat a decision that differs from the program's recommendation as an error. This practice assumes that a program judges the same position consistently. We test the assumption with two kinds of equivalent positions.

In the first test, characters and circles are interchanged throughout a game. The rules treat the original and the transformed game alike, so that a program whose clear preferences in the two do not correspond contradicts itself. We call such a contradiction a decision hallucination; neither an expert nor a stronger program is needed to establish it. Of 5,000 positions from human games, the interchange changed the recommendation of three public programs, Miai, Mortal and PXR, in 281, 188 and 16 respectively. In 68 positions, Miai contradicted itself with a margin of at least ten percentage points on each side. Over 10,000 positions, its recommendation changed in 52% of the cases with a margin below one point and in 0.7% of those with a margin of at least fifty.

In the second test, all three opponents have declared riichi, and the tiles just discarded by two of them are exchanged; every hand and every wait remains the same. The correct probability that an opponent can win on a tile may still change, because the hands are hidden, and we prove a limit for this change. In human games in which a further copy of each exchanged tile is visible, the largest legitimate change is estimated to average at most 0.7 points. The largest change in the danger values averages 3.0 points for Mortal, 2.4 for Miai, 1.9 for PXR and 0.9 for our own tile-reading model; Mortal and Miai exceed the limit even after a common calibration. The danger values of Miai also depend on which player discarded a related tile: in games not used to find this effect, all 108 differences of five points or more have the same direction.

The main results recur in 6,712 public pairs of positions from games between programs, except that the excess of Miai over the limit is no longer distinguishable from zero after calibration. The code and these positions are released for use with any riichi mahjong program.

**Keywords:** riichi mahjong; consistency checks; metamorphic testing; hallucination; symmetry; imperfect-information games; evaluation of game AI

---

## 1 Introduction

### 1.1 Motivation

The strongest riichi mahjong programs have surpassed the great majority of human players (Li et al., 2020), and reviewing games with such programs has become common practice. In a review, the program compares each decision of the player with its own first choice and reports how far apart it rates the two moves, for example as a difference in probability. The difference is often only a few percentage points, yet it is easily read as an error. This reading is justified only if the ratings express a stable judgement about the position.

Programs are usually assessed by the results of their play or by comparison with stronger programs. One requirement is more basic and needs no stronger reference: when the same position is described in a different way, the program's judgement should stay the same. Suppose, for example, that every character tile in a game is rewritten as the circle tile of the same number, and every circle tile as a character tile. Nothing of substance has changed. If the program's first choice changes nevertheless, its preference depends on the description, and the few percentage points that it reported do not show which move is better.

### 1.2 Decision hallucination

In research on text generation, *hallucination* denotes content that is not supported by the source (Maynez et al., 2020). For a game-playing program the concept can be made exact, because two positions can be constructed that are described differently and are the same under the rules. Both descriptions give the program the same information, and two preferences that do not correspond cannot both be supported by it. We define a *decision hallucination* as follows: in each of two such positions the program clearly prefers one move, with the margin specified in Section 2.3, and the two preferred moves do not correspond to each other. The definition does not say which of the two is better, and it does not need to.

We call the test based on the interchange of two suits a *gold standard*. The term is taken from medicine, where it denotes the most reliable test available for a condition and does not imply that the test is perfect. Evaluating the judgement of a strong program normally requires a reliable reference, and such references are hard to find once a program plays better than people. Here the reference is the rules of mahjong themselves. As long as the opponents do not treat the two suits differently, which Section 2.1 examines, a contradiction found by the test is certain. The test detects one kind of fault, namely the dependence of a judgement on the names of the suits.

### 1.3 Contributions

1. Two ways of changing a position while its substance stays the same, with the conditions under which the positions are equivalent, the cases that must be excluded and, for the second, a proven bound on the change of a correct danger value (Section 2).
2. Measurements on three public programs and on our own tile-reading model. The interchange of suits is repeated on a second set of human games that was fixed in advance, and both tests are repeated on public games between programs (Sections 4 and 6).
3. For Miai and Mortal, the relation between the margin of a recommendation and the rate at which it changes under the interchange of suits, which gives players a practical criterion for the interpretation of a review (Section 4.2).
4. A systematic difference in the danger values of Miai, which was found with the second test, formulated as a hypothesis, and confirmed twice on games that had not been used to find it (Sections 4.4 and 6).
5. An open-source program and 6,712 public pairs of positions with which other programs can be tested.

### 1.4 Related work

**Programs.** Research on riichi mahjong programs spans more than a decade. Mizukami and Tsuruoka (2015) based a computer player on Monte Carlo simulation and opponent models, and Suphx was rated above 99.99% of the officially ranked human players on the Tenhou platform (Li et al., 2020). These studies ask how a program can play better. The present paper asks how the judgement of a program can be tested.

**Consistency checks.** Fluri et al. (2024) proposed consistency checks for models that are stronger than their evaluators. In 200,000 chess positions without pawns, rotations and reflections of the board changed the evaluation of Leela Chess Zero, which lies between −1 and 1, by more than 0.05 in 20.2% of positions and by more than 0.25 in 0.6%. In software engineering, such tests are known as metamorphic testing (Chen et al., 1998). Méndez et al. (2023) applied the method to the chess engine Stockfish. Martin et al. (2025) reproduced the reported inconsistencies under the original conditions and found Stockfish considerably more consistent on realistic positions and at greater search depth. Hu et al. (2026) tested six large language models that evaluate chess positions. After a rotation of the board, the two evaluations lay within three pawns of each other in only 1.6% to 10.6% of the pairs, depending on the model. Eniser et al. (2022) used metamorphic relations to find faults in learned policies for tasks in which the best action is unknown.

**Symmetry of the suits in mahjong.** Permutations of the suits are an established method of data augmentation. Participants in competitions of Official International Mahjong have used them (Lu et al., 2023), and the training program of Mortal offers the interchange of characters and circles as an option (Equim, n.d.-b). Several public software projects have used permutations to examine existing riichi programs: ioannesr5 (2026) compares first choices and danger values under all six permutations of the suits; hongdp (2026) counts how often a permutation changes the first discard and groups the changes by the distance between the two best moves; twu3202 (2026) compares move values under permutations of suits and dragons; and liberscape (2026) reports for Mortal that the interchange of characters and circles changed the first discard in 3.9% of 3,000 positions with a riichi and in 4.8% of 1,435 positions without one. The present study applies one interchange, whose equivalence is exact under the standard rules, to several programs on identical positions, repeats the measurement on a second set of games that was fixed in advance, and counts separately the changes in which the program shows a clear preference on both sides. The second test, which concerns the discards of opponents in riichi, does not involve the names of the suits.

**The difference from chess.** A chess player sees the complete position, whereas a mahjong player sees one hand, the discards and the open melds and infers the remainder. Two equivalent positions must therefore correspond in what is visible and also in what can be inferred from it. Most of Section 2 concerns the second requirement.

### 1.5 Terms

English rule terms follow the riichi rulebook of the European Mahjong Association (2025). A hand is *tenpai* when one more tile completes it, and the tiles that complete it are its *waits*. A win requires at least one *yaku*, a scoring pattern; *dora*, namely the tiles named by an indicator and the red fives, are bonus tiles, each of which adds one *han* to a winning hand. A player with a concealed tenpai hand may declare *riichi*, after which the hand is fixed. To *deal in* is to discard a tile on which an opponent wins. A player in *furiten* cannot win on a discard but can still win by self-draw. Furiten arises when one of the waits is among the player's own discards. It also arises when the player lets a winning tile pass, and then lasts until the player's next turn or, after a riichi, until the end of the hand. To *claim* a discard (*naki*) is to take it for a sequence, a triplet or a quad; the completed group is an *open meld*. *Suji*, the relation between the two ends of a two-sided wait, is explained in Section 4.4.

---

## 2 Construction of equivalent positions

### 2.1 Interchange of two suits

Riichi mahjong is played with 136 tiles: three suits numbered 1 to 9, namely characters (*manzu*), circles (*pinzu*) and bamboos (*souzu*), and seven kinds of honours, with four copies of each kind. One of the four 5s in each suit is a red five. Let $`g`$ be the relabelling that maps every character tile to the circle tile of the same number and vice versa, red fives included, and leaves bamboos and honours unchanged. The relabelling is applied to all elements of a position: the hand, the draws, the discards, the open melds, the dora indicators and the list of legal moves (Figure 1a).

> **Proposition 1.** Under the standard four-player rules with one red five in each suit, $`g`$ maps every possible deal to another deal of equal probability. If the players make corresponding decisions, the legal moves correspond at every turn, and the winners and all payments are the same.

*Proof.* The wall is shuffled uniformly and $`g`$ permutes the 136 tiles, so that a wall and its image are equally likely. Apply $`g`$ to every draw and every decision of a game. Several tiles form a sequence, a triplet, a quad or a pair exactly when their images do, and two tiles are of the same kind exactly when their images are. Claims, tenpai, declarations of riichi and furiten therefore correspond at every turn. The conditions of the standard yaku refer to these groups, to the numbers on the tiles, to the distinction between number tiles and honours, to the use of a single unspecified suit or of all three suits, or to circumstances that involve no suit, such as a concealed hand, a riichi, a self-draw or the last tile of the wall. All of them are preserved by $`g`$. Only one yaku names particular number tiles of a suit: All Green (*ryūiisō*) uses the 2, 3, 4, 6 and 8 of bamboos and the green dragon, and $`g`$ leaves all of them unchanged. The value tiles and the winds of round and seat are honours and are unchanged as well. Wins therefore correspond. The fu count depends on the kinds of groups, on terminals and honours, on the shape of the wait and on the manner of winning, and the dora that follows an indicator is mapped together with it. These quantities and the dealer's seat determine the payment for a win. Payments at an exhaustive draw depend on which hands are tenpai and, for *nagashi mangan*, on terminals and honours, and correspond as well. ∎

All Green is also the reason why only this pair of suits is interchanged. The interchange of bamboos and circles would turn All Green into an ordinary hand, the two games would no longer be equivalent, and a program would have a valid reason to answer differently. Rule sets with local yaku that refer to circles or characters require the same consideration.

If the opponents play in the same way whatever the suits are called, the best moves after the interchange are the images of the best moves before it, and an opponent can win on the image of a tile with the same probability as on the tile itself. Whether players distinguish between the two suits is an empirical matter. In 1,520,345 games played between 2019 and 2024 in the two highest four-player rooms of Mahjong Soul, players discarded 173,243,663 character tiles and 173,913,873 circle tiles; characters account for 49.90% of the two. This total does not exclude a habit in particular positions. Section 6 repeats the test on games between programs, in which no human takes part.

![Figure 1. Two constructions of equivalent positions](figures/fig1_transforms.png)

*Figure 1. Two constructions of equivalent positions. (a) Characters (m) and circles (p) are interchanged throughout the game; the separate tile at the end of each suit row is the red five. Bamboos (s), winds (E, S, W, N) and dragons (P, F, C: white, green, red) are unchanged. (b) After three riichi, the tiles drawn and discarded in the same round of turns by the player to the right and the player across are exchanged. Every concealed hand, the remaining wall and the scores are unchanged; only the discard rows that contain the two tiles, and their order, differ.*

### 2.2 Exchange of two forced discards

A declaration of riichi fixes the hand. Every tile drawn afterwards must be discarded unless it wins; the only exception is a concealed quad, which is allowed only if it leaves the waits unchanged. Suppose that all three opponents of the player under examination, called the *observer* below, have declared riichi. In the next round of turns, the player to the right draws and discards a tile $`x`$, the player across draws and discards $`y`$, and the player to the left draws and discards $`z`$. The observer then draws a tile and chooses a move. We exchange $`x`$ and $`y`$ in the wall, so that the player to the right discards $`y`$ and the player across discards $`x`$ (Figure 1b).

At the observer's turn, the three concealed hands are the same as before, as are the observer's hand, the remaining wall, the points and the set of visible tiles. In an admissible exchange, as defined below, every opponent who can win on one of the observer's tiles in the first version can win on it in the second, and conversely. The only differences are the discard rows in which $`x`$ and $`y`$ lie and the order in which the two tiles were discarded. The third discard is left in place, because the observer could claim it for a sequence, which is possible only for discards of the player to the left.

The exchange is not admissible in every case, and a rule engine is required to identify the exceptions. A player who receives a different tile may gain an option that did not exist before. The most instructive case is furiten: a player who has discarded one of their own waiting tiles cannot win on the discards of others but can still win by self-draw. Suppose that the player to the right waits for 6 and 9 of circles and has already discarded a 9 of circles, and that the player across now draws and discards another 9. After the exchange, the player to the right draws this 9 and can win by self-draw, so that the pair is excluded. Both versions are therefore replayed in full, and a pair is retained only if, in both, no player has any choice before the observer's turn. Table 1 reports the selection.

*Table 1. Selection of admissible pairs from the human games.*

| Step | Number |
|---|---:|
| Positions with three opponents in riichi and two discards of different kinds to exchange | 5,518 |
| of which the observer has no choice during the round of turns | 4,087 |
| Excluded: an opponent could win or declare a quad in at least one version | 43 |
| Excluded: the exchange could affect the payment for *nagashi mangan* | 8 |
| Admissible pairs | 4,036 |
| Games of origin | 2,270 |

*Nagashi mangan* is a payment made at an exhaustive draw to a player who has discarded only terminals and honours, none of which has been claimed.

**The limit of a legitimate change.** The *danger value* of a tile with respect to an opponent, as stated by a program, is read in this paper as the probability that the opponent can win on the tile at that moment under the rules. Whether the opponent would accept the win is a separate question. The danger value is *correct* if it equals this probability in the population of games from which the position is taken, given everything that the observer sees. Under the interchange of suits, a correct danger value stays exactly the same, provided that the players do not distinguish between the two suits (Section 2.1). Under the exchange of two discards it may change, although on average only slightly. The observer does not see the concealed hands, and the two versions exclude different combinations of them. A player in furiten, for example, cannot win on a waiting tile that another player discards, but could have won on drawing it. The effect of such combinations is limited.

> **Proposition 2.** Suppose that the observer has no choice during the round of turns in either version. Let $`a`$ be the probability, given everything the observer sees in one version, that before the observer's turn an opponent has an option to win or to declare a quad in at least one of the two versions, and let $`b`$ be the same probability given what the observer sees in the other version. The correct danger value of a tile with respect to an opponent then differs between the two versions by at most $`\max(a,b)`$.

*Proof.* If $`a`$ or $`b`$ equals 1, there is nothing to prove. Otherwise consider the arrangements of the unseen tiles in which no opponent has such an option in either version. The opponents' discards are then forced in both. The wall is shuffled uniformly, all earlier decisions were based on the same information, and the two versions differ only by the exchange of two tiles in the wall. These arrangements therefore have the same relative probabilities in both versions. The hands and the waits are the same, and so is the furiten status, because in both versions every opponent has discarded or let pass the same three tiles. Let $`r`$ be the probability within this common part that the opponent can win on the tile, and let $`u`$ and $`v`$ be the corresponding probabilities in the remaining part of each version. The two values are $`(1-a)r+au`$ and $`(1-b)r+bv`$, and their difference is $`a(u-r)-b(v-r)`$. Since $`u`$ and $`v`$ lie between 0 and 1, the difference is at most $`a(1-r)+br`$ and at least $`-(ar+b(1-r))`$. The upper bound and the magnitude of the lower bound are weighted averages of $`a`$ and $`b`$, which do not exceed $`\max(a,b)`$. ∎

The bound is the same for every tile and every opponent. It therefore also applies to the largest change in a position, which is thus at most $`\max(a,b)`$ and hence at most $`a+b`$. For a single position, $`a`$ and $`b`$ are unknown, and they can be large when few arrangements remain possible. Their averages can be estimated, because the complete deals of the recorded games are known. Among the positions in which the observer has no choice during the round of turns, let $`p`$ be the share in which an opponent has an option in at least one version, and let $`q`$ be the share that is admissible. Averaged over the admissible positions, the largest legitimate change is at most $`2p(1-p)/q`$ (Appendix A).

In the human games, an opponent had an option in 43 of the 4,087 positions, and 4,036 are admissible (Table 1). This gives an estimated limit of 2.1 points for the average of the largest legitimate change (99% interval 1.3 to 3.0). The limit is much lower when a further copy of each of the two exchanged tiles is visible to the observer, partly because nobody can then hold three copies of either and declare a quad. Of the 2,957 positions of this kind, an opponent had an option in 11, and 2,941 are admissible, which gives a limit of 0.7 points (0.3 to 1.4).

A position is counted below as *changed* when at least one danger value changes by five points or more. The threshold is used to compare programs on the same positions, and a single change of this size can be legitimate. For the average of the largest change, the limits above provide a standard.

### 2.3 Switches, margins and contradictions

Every answer is translated back to the original names before it is compared. *Points* denote percentage points throughout, except in the payments of the game. Discards are compared by kind: a red five counts as an ordinary five, and it is irrelevant whether the tile had just been drawn. A declaration of riichi counts as one answer, whichever tile is discarded with it, and where a program rates these discards separately, the highest rating is used.

A *switch* is a change of the first choice of the program. The *margin* is the difference between the ratings of its first and its second choice. Miai reports a probability for each move, and its margin is expressed in points. The ratings of the other two programs are not probabilities. The margins of Mortal are examined separately at the end of Section 4.2, and PXR switches only between moves with practically identical ratings (Section 4.1). A switch between two moves that the program itself rates almost equally is of little significance. A *contradiction* is a switch in which the first choice has a margin of at least ten points in each of the two versions. A contradiction under the interchange of suits is a decision hallucination in the sense of Section 1.2. The threshold of ten points was fixed before the second set of positions was examined; Section 4.2 gives the counts for two others.

---

## 3 Programs and positions

*Table 2. Programs examined.*

| Program | Version | Training as described by the authors | Output examined |
|---|---|---|---|
| Miai (Fan et al., 2026) | v2612, standard weights, bot C | Self-play from scratch | Probability of each move; danger of each tile |
| Mortal (program: Equim, n.d.-b; weights: hhim8826, 2026) | Third version of the network, weights *mortal3-b40c192* | 191,132 games from the Phoenix room of Tenhou, without augmentation | Value of each move; danger of each tile, from an auxiliary network published with the weights |
| PXR (Minami, 2026) | 7M v1.2 | Games from RiichiLab, an arena for programs (Section 6), followed by self-play | Recommended move; danger of each tile, from its hand-reading component |
| Our model | Weights released with this paper | Human games from Mahjong Soul, with the suits permuted at random during training | Danger of each tile; it does not select moves |

The results for Mortal refer to these weights only.

**Our model.** Our model is a neural network with 20.8 million parameters. It reads the public events of a hand in sequence and returns, for each opponent and each kind of tile, the probability that the opponent can win on it. It was trained on 410,280 human games. In each training step, the three suits of every hand were permuted at random. Its weights are released with the code.

**Danger values.** The programs state danger in different forms, and all of them are evaluated here as estimates of one quantity, the probability that the opponent can win on the tile at that moment. Miai gives the probability that a tile deals in to an opponent, and our model the probability that the opponent can win on it. The auxiliary network of Mortal gives three probabilities, namely that the opponent is tenpai, that the tile is among the waits of a tenpai hand, and that the opponent is in furiten. We use the product of the first, the second and the complement of the third. PXR gives the probability that a tile is among the waits, without regard to furiten. All opponents in the second test are in riichi and therefore tenpai, so that this probability is used as the danger value. A player in riichi may still be in furiten; Proposition 2 holds for the probability of a wait as well, because the waits are the same in both versions. On other human games, the probabilities stated by PXR had proved too extreme. A calibration was therefore fixed before its danger values were tested: a logistic curve, fitted on 1,510 positions from 350 further games of the Throne Room, which replaces the log-odds $`\ell`$ of a stated probability by $`0.569\,\ell-0.774`$. Results are given for the probabilities as stated and after this calibration. Section 4.3 also reports the results when all programs are calibrated in the same way, with the actual outcome, namely whether the opponent could win on the tile, as the target.

**Positions.** The positions are taken from human games played between 2019 and 2024 in the Throne Room of Mahjong Soul, the highest four-player room of the platform. For our own model, the Jade Room, one level below, was examined as well. The published descriptions of the three programs name other sources of training data, and our model was not trained on any game from which a position is taken. In the first test, a position is a moment at which a player who has not declared riichi has drawn a tile and is about to discard. No further condition applies to the stage of the hand, the seat or the open melds, and all positions offer at least two moves. In the second test, the positions are those of Section 2.2. One position per game was selected by a hash function, so that no game is counted twice. Games are treated as independent, and exact binomial intervals are used (Clopper & Pearson, 1934). All intervals in this paper are 99% intervals.

We test the interchange of suits on two sets of 5,000 games that have no game in common. Before any program had answered a position from the second set, we specified in writing the set, five quantities to be compared and the criterion of replication: a quantity counts as replicated if it lies within the 99% interval of the first set, or if the 99% interval of the difference between the two sets includes zero. For the exchange of two discards we use 1,024 of the 2,270 games in Table 1, chosen by the hash function, and keep the other 1,246 for Section 4.4.

---

## 4 Results

### 4.1 Interchange of two suits

*Table 3. The five quantities compared between the two sets of 5,000 positions under the interchange of characters and circles. The first four rows give the count, the rate and its 99% interval, the last row the difference of two rates.*

| Quantity | First set | Second set |
|---|---|---|
| Switches of Miai | 256 (5.12%; 4.35 to 5.98) | 281 (5.62%; 4.81 to 6.51) |
| Switches of Mortal | 184 (3.68%; 3.03 to 4.42) | 188 (3.76%; 3.10 to 4.51) |
| Switches of PXR | 16 (0.32%; 0.15 to 0.59) | 16 (0.32%; 0.15 to 0.59) |
| Contradictions of Miai | 69 (1.38%; 0.99 to 1.86) | 68 (1.36%; 0.97 to 1.84) |
| Switch rate of Miai minus that of Mortal (points) | 1.44 (0.39 to 2.49) | 1.86 (0.78 to 2.94) |

As Table 3 shows, Miai changes its recommendation in about one position in eighteen and Mortal in about one in twenty-seven (Figure 2a). All five quantities were replicated: each value in the second set lies within the 99% interval of the first.

The two programs switch mostly on different positions. In the second set, only 15 positions caused both of them to switch, compared with 11 expected under independence. If the switches were due mainly to positions that are ambiguous by nature, the two programs would often switch on the same positions. The positions on which a program switches are thus largely specific to that program.

PXR differs from the other two. All 32 of its switches over the two sets occur between two of the three dragon tiles, which the interchange does not affect. In the second set the two dragons were equally visible in every case, each was held once, and the raw scores assigned to them differed by less than 0.000003. PXR processes the three suits with the same parameters, and in these positions its first choice changed only between moves with practically identical ratings. This is the result to be expected of a program that passes the test.

The danger values give a second measure. Under this interchange a correct danger value does not change at all. The examination comprises 15,000 positions, namely the two sets and a further 5,000 from the Throne Room. At least one danger value changed by five points or more in 639 of them for Mortal, in 41 for Miai and in 18 for our model. For PXR, whose network treats the three suits alike, a sample of 256 positions was examined; its values differed by less than 0.0001 points.

![Figure 2. Results of the two tests](figures/fig2_results.png)

*Figure 2. Results of the two tests on human games and on public games between programs (Section 6), with 99% intervals and the underlying counts. (a) Share of positions in which the interchange of two suits changes the first choice (human games: second set). (b) Share of positions in which the exchange of two forced discards changes at least one danger value by five points or more; the calibration of PXR is the one fixed beforehand. (c) Switch rate of Miai by the margin in the original position, with the classes of Table 4 (human games: both sets, 10,000 positions).*

### 4.2 Margin and stability of a recommendation

The two sets together, 10,000 positions, permit an estimate of the stability of a recommendation. Table 4 groups the recommendations of Miai by their margin in the original position.

*Table 4. Switch rate of Miai by the margin of its first choice over its second. Each class includes its lower and excludes its upper bound; the last class includes 100.*

| Margin (points) | Positions | Switches | Rate (99% interval) |
|---|---:|---:|---|
| 0 to 1 | 188 | 97 | 51.6% (42.0 to 61.1) |
| 1 to 5 | 540 | 131 | 24.3% (19.7 to 29.3) |
| 5 to 10 | 519 | 86 | 16.6% (12.6 to 21.2) |
| 10 to 25 | 1,037 | 107 | 10.3% (8.0 to 13.0) |
| 25 to 50 | 1,316 | 72 | 5.5% (4.0 to 7.3) |
| 50 to 90 | 2,114 | 35 | 1.7% (1.0 to 2.5) |
| 90 to 100 | 4,286 | 9 | 0.2% (0.1 to 0.5) |

The rate decreases at every step (Figure 2c). With a margin below one point, the recommendation changes in about half of the positions. Below ten points, 314 of 1,247 recommendations change, one in four; from ten points upwards, 223 of 8,753 change, one in thirty-nine.

A review compares the player's move with the first choice of the program. Suppose that Miai rates the player's move about three points below its first choice. The two sets contain 359 moves that are rated between two and four points below the first choice, whether or not the player chose them. After the interchange of suits, 69 of them, or 19%, are rated above the former first choice. A difference of this size alone does not show that the player made an error.

Most switches of Miai occur in close decisions: in 400 of 537, at least one of the two versions shows a margin below ten points. The remaining 137 are contradictions, in which the program clearly prefers one move and, after the interchange, clearly prefers another. In 126 of them the two moves are different discards; in 11 at least one is a declaration of riichi. With a threshold of five points instead of ten, the number of contradictions is 225, and with twenty-five points it is 50. We regard 137 in 10,000, or one position in 73, as the rate of decision hallucination of Miai under this test at the ten-point threshold. It is one quarter of the raw switch rate, which would overstate the defect if quoted alone.

**Margins of Mortal.** Mortal gives values for the moves instead of probabilities. The review program *mjai-reviewer* displays them as percentages, which it obtains from a softmax with a default temperature of 0.1 (Equim, n.d.-a). The percentages depend on this temperature and cannot be read on the scale of Miai. With a displayed margin of 10 to 25 points, 73 of 165 recommendations change after the interchange of suits (44%); with 25 to 50 points, 89 of 303 (29%); with 50 to 90 points, 111 of 807 (14%); and from 90 points upwards, 42 of 8,620 (0.5%). A displayed margin of 50 to 90 points is thus about as stable as a margin of 10 to 25 points of Miai, with switch rates of 14% and 10%. The number of contradictions in points depends on the temperature as well: of the 372 switches of Mortal, 267 are contradictions with a temperature of 0.1 and 12 with a temperature of 1. The two programs are therefore compared here by the rank of their margins; for Mortal, the margin is then simply the difference between the two highest values. In the 1,247 positions with the smallest margins of Mortal, 317 of its recommendations change. This is almost the same number as for Miai, for which 314 change in the 1,247 positions with a margin below ten points. In the remaining 8,753 positions, 223 recommendations of Miai change and only 55 of Mortal. Both versions show a margin above this threshold in 137 switches of Miai and in 9 of Mortal. Under the interchange of suits, Mortal thus changes its recommendation almost only in the decisions that it rates closest, whereas Miai also does so when its preference is clear.

### 4.3 Exchange of two forced discards

*Table 5. Results for the same 1,024 positions after three riichi, before and after the exchange. The last three columns give the average, in points, of the largest change among the tiles compared (Appendix A) and all opponents: for all positions; for the 724 positions in which a further copy of each exchanged tile is visible; and for the same 724 positions after all programs have been calibrated in the same way. These averages refer to all admissible positions of the games, and each position is weighted accordingly (Appendix A). The bottom row gives the limits of Section 2.2.*

| Program | First choice changed | A danger value changed by five points or more | Largest change, all positions | Largest change, 724 positions | Largest change, 724 positions, all calibrated |
|---|---|---|---|---|---|
| Mortal | 15 (1.5%; 0.7 to 2.7) | 244 (23.8%; 20.5 to 27.4) | 3.45 (3.20 to 3.71) | 3.02 (2.74 to 3.31) | 2.83 (2.51 to 3.17) |
| Miai | 52 (5.1%; 3.5 to 7.1) | 112 (10.9%; 8.6 to 13.7) | 2.59 (2.40 to 2.81) | 2.40 (2.18 to 2.63) | 2.22 (1.95 to 2.52) |
| PXR | 24 (2.3%; 1.3 to 3.9) | 58 (5.7%; 4.0 to 7.8) | 2.02 (1.86 to 2.18) | 1.88 (1.71 to 2.07) | 1.22 (1.09 to 1.36) |
| PXR, calibrated beforehand | not applicable | 6 (0.6%; 0.2 to 1.5) | 1.13 (1.06 to 1.22) | 1.07 (0.98 to 1.16) | not applicable |
| Our model | not applicable | 6 (0.6%; 0.2 to 1.5) | 0.99 (0.92 to 1.07) | 0.88 (0.80 to 0.97) | 0.82 (0.72 to 0.93) |
| Limit of a legitimate change | not applicable | not applicable | 2.11 (1.32 to 2.99) | 0.75 (0.26 to 1.38) | 0.75 (0.26 to 1.38) |

In the 724 positions in which a further copy of each exchanged tile is visible, the rules leave little room for a change: the estimated limit is 0.7 points. The largest change averages 3.0 points for Mortal, 2.4 for Miai and 1.9 for PXR. The limit applies to correct probabilities, and a program that states too extreme ones will exceed it more easily. Calibration reduces this effect of the scale, and the averages of Mortal and Miai remain at 2.8 and 2.2 points. They then exceed the limit by 2.1 points (1.4 to 2.7) and by 1.5 points (0.8 to 2.1). Read as probabilities that the opponent can win on the tile, the danger values of these two programs therefore depend on which player discarded which tile, or on the order of the two discards, to a degree that the rules do not justify. As stated, PXR also exceeds the limit, by 1.1 points (0.5 to 1.7). After the common calibration its average is 1.2 points and that of our model 0.8; the excess of PXR, 0.5 points (−0.2 to 1.0), and that of our model, 0.1 points (−0.6 to 0.6), cannot be distinguished from zero. Over all 1,024 positions, where the limit is higher, only Mortal exceeds it clearly, by 1.1 points after calibration (0.2 to 2.0).

The number of positions with a change of five points or more depends on the scale of the stated values as well. The calibration of PXR that was fixed beforehand compresses high values and reduces this number from 58 to 6.

Table 5 also shows that a program with stable recommendations does not necessarily have stable danger values. Mortal changes few recommendations in this test and has the least stable danger values: in almost one position out of four, a danger value changes by five points or more (Figure 2b). Its recommendations and its danger values come from two separate networks, and the stability of one does not guarantee that of the other.

A changed recommendation is not a fault in itself here, because a close decision may legitimately follow a small change of the danger. Of the 52 switches of Miai, 11 are contradictions with a margin of at least ten points on both sides, and 36 occur between two tiles that are already safe against all three opponents. PXR, which passed the first test, changes 24 recommendations. A symmetry that is built into a network guarantees consistency under that symmetry only.

### 4.4 A systematic difference on suji tiles

Random variation averages out over many hands, whereas a systematic difference does not. The second test identified such a difference in Miai.

It concerns *suji*, the relation between the two ends of a two-sided wait. A player waiting for 4 and 7 of circles can win on either. In the positions examined, all three opponents are in riichi, and one of them is considered. The 7 was either drawn and discarded by this opponent, or discarded by another player without this opponent winning on it. If the 7 had been among this opponent's waits, the opponent would now be in furiten in either case, after discarding the tile or after letting it pass, and could not win on a discarded 4. The two-sided wait on 4 and 7 is thus ruled out as a way of winning on the 4, whichever player discarded the 7. Other waits on the 4, such as the wait on 1 and 4, remain possible in both cases.

Miai does not treat the two events alike. The difference was first seen in the 1,024 games of Table 5. Of 90 changes of five points or more in the danger values of suji tiles, 89 had the same direction: the value was higher when another player had discarded the counterpart. The comparison was then specified in writing and repeated on the other 1,246 games. In 636 of these, the observer holds a tile for which exactly one of the two exchanged tiles is a suji counterpart, which yields 1,576 comparisons, each for one tile and one opponent. Every such tile is compared for both the player to the right and the player across, so that each order of the two discards occurs equally often. Averages are taken first within each game and then over the games. The danger value of Miai is on average 1.09 points higher (0.90 to 1.27) when the counterpart was discarded by a player other than the opponent concerned. The two values differ by five points or more in 108 comparisons from 95 games, and in all 108 the direction is the same (Figure 3a). The difference is similar, 1.00 points (0.78 to 1.23), in the positions in which a further copy of each exchanged tile is visible, so that the exchange cannot give either of the two players a concealed quad.

![Figure 3. Systematic difference in the danger values of Miai](figures/fig3_direction.png)

*Figure 3. Danger value stated by Miai for a tile with respect to one opponent: value when another player discarded the suji counterpart, minus value when that opponent discarded it. (a) Human games not used to find the effect. (b) Public games between programs (Section 6). Each bar covers one point, and the vertical axis is logarithmic. Coloured bars and dotted lines mark differences of five points or more; the dashed line marks the average over the games and the shaded band its 99% interval. Every difference of five points or more lies on the positive side.*

Table 6 compares all four programs on the positions that all of them have answered. Mortal shows the same tendency to a smaller degree. PXR shows less than a tenth of the difference of Miai, and our model a small one in the opposite direction.

*Table 6. Danger value of a suji tile when another player discarded the counterpart, minus its value when the opponent concerned discarded it, in points. The upper part uses the 1,024 human positions of Table 5, in which the difference of Miai was found, and the public positions of Section 6; a position enters if the observer holds a tile for which exactly one of the two exchanged tiles is a suji counterpart. The lower part gives the result for Miai on the games not used to find it and the corresponding difference between recorded deal-in rates.*

| | Human games | Public games between programs |
|---|---|---|
| **Danger values** | 1,378 comparisons, 550 games | 2,176 comparisons, 881 games |
| Miai | +1.28 (1.07 to 1.48) | +1.21 (1.04 to 1.37) |
| Mortal | +0.73 (0.63 to 0.83) | +0.69 (0.62 to 0.77) |
| PXR | +0.08 (0.01 to 0.16) | +0.10 (0.04 to 0.16) |
| PXR, calibrated beforehand | +0.08 (0.03 to 0.13) | +0.10 (0.07 to 0.14) |
| Our model | −0.14 (−0.17 to −0.10) | −0.15 (−0.18 to −0.11) |
| **Miai on the other 1,246 games** | 1,576 comparisons, 636 games: +1.09 (0.90 to 1.27) | |
| **Recorded deal-in rates of players in riichi** | 243,392 comparisons, 237,095 discards: −0.10 (−0.38 to 0.17) | not computed |

**Comparison with recorded games.** Human games show how often the two kinds of tile, those whose counterpart the opponent discarded and those whose counterpart another player discarded, deal in on average. A player in riichi must discard every drawn tile that does not win, unless it completes a concealed quad, however dangerous the tile is. The deal-in rates of these discards are therefore hardly affected by the choice of the player. We took the discards of suji tiles by players in riichi while another player was also in riichi, and compared the deal-in rates to this other player according to who had discarded the counterpart after that player's riichi. Tiles whose counterpart the other player had discarded before the riichi or with the declaration are left out. The two groups were matched by the position of the tile in its suit, by the stage of the hand and by the number of turns since the riichi (Appendix A). In the Throne Room the matched rate was 6.35% when the other riichi player had discarded the counterpart and 6.27% when someone else had (57,985 and 67,345 comparisons, each for one discard and one opponent). In the Jade Room it was 6.32% and 6.19% (53,723 and 64,339 comparisons). Over both rooms together the difference is −0.10 points (−0.38 to 0.17). In the hands with at least three players in riichi, which are closest to the positions of the test, it is +0.05 points (−0.76 to 0.86). The average differences stated by Miai, 1.28 points in the games of Table 5 and 1.09 points in the others, lie outside both intervals. The comparison is observational: it is made between different hands, in which the remaining waits need not be equally frequent, and the player who had discarded the counterpart was often not in riichi and had chosen the tile. It does not measure the effect of an exchange within one position.

**Origin of the difference.** The input of Miai contains the current state of the table and the five preceding states, from the discard of the player to the right to that of the player to the left. We exchanged only a part of this input, which does not occur in a game but shows which part matters. When the exchange was applied only to the five preceding states, the average difference was 1.09 points (0.90 to 1.27), the same as for the complete exchange. When it was applied only to the current state, the average difference was smaller than 0.001 points in absolute value. The average difference can thus be traced to the recorded course of the round of turns. The comparisons do not show which of the two values is nearer to the truth: measured against whether the opponent could in fact win on the tile, their squared errors do not differ measurably.

### 4.5 Removing the dependence on the names of the suits

The following three methods concern the first test. None of them removes the changes found by the second.

**Symmetry by construction.** A network can be built so that every layer respects a given symmetry, and its output then does so for every input (Cohen & Welling, 2016). The interchange of suits can therefore be made harmless by design. PXR processes the three suits with the same parameters, and the only switches left under the interchange of suits are between moves with practically identical ratings.

**Training with interchanged suits.** Training may also help. Our model was trained with permuted suits. The interchange changed one of its danger values by five points or more in 18 of 15,000 positions (0.12%; 0.06 to 0.21). For an earlier network of ours, trained without permutations, the number was 172 (1.15%; 0.93 to 1.39). The earlier network was also much smaller and had less training, and the improvement cannot be attributed to the permutations alone. In the Jade Room, our model had 4 such positions among 5,000.

As our model selects no moves, the nearest counterpart of a switch is a change of the tile with the highest danger, summed over the three opponents. This occurred in 1,204 of the 15,000 positions; in all but 9 of them, at least one version rated the two tiles less than one point apart.

**External correction.** A finished program can be corrected from outside. The position is submitted under both descriptions, the second answer is translated back, and the two probabilities of each move are averaged. The result no longer depends on the description, at twice the computing cost. For Miai and the second set, averaging changes the first choice in 151 of the 5,000 positions; in 2 of them the new first choice is a move that neither version had preferred. A less expensive procedure rewrites every position by a rule that yields the same description whichever of the two it receives. The measured switch rate then falls to zero, but the defect persists: a copy of the program that uses the opposite rule still disagrees with it. For Miai and the second set, the disagreements are by construction the 281 positions found before.

---

## 5 Recommendations

**For players.** The margin of a recommendation should be considered before the recommended move. For Miai, one recommendation in four changes after the interchange of suits when the margin is below ten points, and when it is below one point, one in two on human games and one in three on public games. A move that the program rates only a few points below its first choice deserves further examination, and the difference alone does not show that the player has made an error. The percentages displayed for Mortal require larger margins: one of 50 to 90 points is about as stable as one of 10 to 25 points for Miai. A large margin does not guarantee stability either, as the contradictions show. For an important position, characters and circles can be interchanged and the position submitted again; advice that changes with the names of the suits should not be used to judge the player's move. Danger values are a separate output and require a separate check.

**For developers.** Both tests should be run before each release, in the manner of unit tests. For 5,000 positions, Miai required twenty minutes on one consumer graphics card, and Mortal and PXR together fifteen minutes on the processor of the same computer. The report should contain switches, contradictions, changed danger values, the average of the largest change in comparison with the limit of Section 2.2, and any common direction of the changes. For a network that treats the suits alike by design, the first test reveals only near-ties, and the second is the more informative one.

**For comparisons between programs.** The switch rate should be reported together with the margins. Of two programs with the same switch rate, the one whose switches are mostly contradictions has the more serious defect. This comparison requires margins on a common scale or, where there is none, their ranks (Section 4.2).

---

## 6 Replication on public games

The positions used so far come from human games that cannot be redistributed. To allow others to reproduce the tests, we repeated them on public games. RiichiLab (2026) is an open arena in which programs play each other. We use games played between 21 and 24 December 2026, after all three programs had been published, so that none of the three was trained on them; our own model was trained on human games only. The records of these games are published under CC BY 4.0. Only four-player games without disconnections or penalties are used. The rules of sampling and counting were fixed in writing before any program had answered. In both tests, positions after a quad were left out, as were those in which the observer could win, declare a quad or abort the hand. For the interchange of suits we drew 5,000 positions from 4,000 games, one position from each of 3,000 games and two from each of the other 1,000. For the exchange of two discards we searched all 52,761 such games of these four days. Of 4,241 candidate positions, 2,949 were admissible; one was taken from each game, which gives 1,712. Where a game contributes more than one position, intervals are computed with the game as the unit. The players of these games also discard the two suits about equally often: in a separate systematic sample of 17,839 four-player games from the same archives, characters account for 50.07% of the two. Table 7 compares the results with those on human games.

*Table 7. Results on human games and on public games between programs. Intervals refer to the public games. For human games, the interchange of suits is that of the second set. The last row counts the comparisons in which Miai rates the tile as more dangerous when another player discarded the suji counterpart, among all those with a difference of five points or more; for human games it refers to the 1,246 games not used to find the difference. The averages of the largest change are weighted as in Table 5.*

| | Human games | Public games between programs |
|---|---|---|
| **Interchange of two suits: first choice changed** | of 5,000 | of 5,000 |
| Miai | 281 (5.6%) | 252 (5.0%; 4.2 to 5.8) |
| Mortal | 188 (3.8%) | 173 (3.5%; 2.8 to 4.1) |
| PXR | 16 (0.3%), all between dragons | 14 (0.3%; 0.1 to 0.5), all between honours |
| Contradictions of Miai | 68 (1.4%) | 67 (1.3%; 0.9 to 1.8) |
| **Exchange of two discards: first choice changed** | of 1,024 | of 1,712 |
| Mortal | 15 (1.5%) | 23 (1.3%; 0.7 to 2.2) |
| Miai | 52 (5.1%) | 72 (4.2%; 3.1 to 5.6) |
| PXR | 24 (2.3%) | 56 (3.3%; 2.3 to 4.5) |
| **Exchange of two discards: a danger value changed by five points or more** | of 1,024 | of 1,712 |
| Mortal | 244 (23.8%) | 366 (21.4%; 18.9 to 24.0) |
| Miai | 112 (10.9%) | 187 (10.9%; 9.1 to 13.0) |
| PXR | 58 (5.7%) | 79 (4.6%; 3.4 to 6.1) |
| PXR, calibrated beforehand | 6 (0.6%) | 6 (0.4%; 0.1 to 0.9) |
| Our model | 6 (0.6%) | 5 (0.3%; 0.1 to 0.8) |
| **Exchange of two discards: average of the largest change per position, in points** | | |
| Mortal | 3.45 | 3.36 (3.17 to 3.56) |
| Miai | 2.59 | 2.60 (2.44 to 2.78) |
| PXR | 2.02 | 1.96 (1.84 to 2.08) |
| PXR, calibrated beforehand | 1.13 | 1.10 (1.05 to 1.16) |
| Our model | 0.99 | 1.06 (1.00 to 1.13) |
| **Miai on suji tiles: differences of five points or more in the common direction** | 108 of 108 | 147 of 147 |

The main results are reproduced. Miai and Mortal switch slightly less often, the averages of the largest change differ by less than 0.1 points, and the order of the programs by switch rate and by the largest change is the same. Under the interchange of suits, the switches of PXR again occur only between honours with practically identical ratings. The relation between margin and stability also holds: 150 of the 588 recommendations with a margin below ten points change after the interchange, one in four, and 102 of the other 4,412, or 2.3%. The clearest exception is the lowest class of margins. Below one point, 34 of 101 recommendations change, about one third instead of one half (Figure 2c). Mortal again changes its recommendation mainly in close decisions: with the threshold set by rank as in Section 4.2, both versions show a margin above it in 3 of its 173 switches, compared with 67 of the 252 switches of Miai.

The limits of Section 2.2 are higher for these games. An opponent had an option in at least one version in 58 of the 3,080 positions in which the observer had no choice, and in 14 of the 2,233 in which a further copy of each exchanged tile is visible; 2,949 and 2,171 are admissible. This gives limits of 3.9 points (2.6 to 5.2) and 1.3 points (0.5 to 2.3). In the positions of the second kind, 1,255 of which are in the test, the largest change averages 2.99 points for Mortal, 2.38 for Miai, 1.85 for PXR and 0.98 for our model. Mortal and Miai again exceed the limit, by 1.7 points (0.7 to 2.6) and 1.1 points (0.06 to 2.0). After calibration the averages are 2.54 and 1.90 points; the excess of Mortal remains, at 1.3 points (0.2 to 2.1), whereas that of Miai, 0.6 points (−0.4 to 1.5), is no longer distinguishable from zero. Over all positions, no program exceeds the limit.

Because the public games contain no human players, the last row of Table 7 shows that the tendency of Miai does not depend on positions reached by human players. Among 2,176 comparisons from 881 games, its danger value is 1.21 points higher on average (1.04 to 1.37) when another player discarded the suji counterpart. The two values differ by five points or more in 147 comparisons from 121 games, always in the same direction (Figure 3b).

The largest difference occurs in position 803 of the set for the second test. All four copies of the 4 of circles are visible there, three in the observer's hand and one among the discards, and the player to the right had discarded the 1 of circles before declaring riichi. The 7 of circles was discarded after the riichi, by this player in one version and by the player across in the other, and this player did not win on it. In either version the player to the right can therefore win on the 4 of circles only by holding 3 and 5, a closed wait. Miai states a danger of 10.9% when this player has discarded the 7 and of 37.5% when the player across has. The actual wait was 5 and 8 of characters.

The 6,712 pairs of positions are included in the repository, each with the position in the mjai event format, the equivalent position, the legal moves and the concealed waits. A script scores the answers of any program and, from the stored answers of our model, reproduces its results in Table 7.

---

## 7 Limitations

Consistency is distinct from strength. A program that always discards the tile it has just drawn and states the same danger for every tile would pass both tests and yet play very badly. The tests detect contradictions; which of two contradictory moves is better must be determined by other means. The first test covers one interchange of suits, and the margins of different programs can be compared only by rank. The results describe the versions listed in Table 2, and each new release requires a new test. The second test applies to positions with three riichi, which are rare: in the public games there was about one candidate position in twelve games. They were chosen because, in the admissible ones, every opponent must discard the tile just drawn.

---

## 8 Conclusion

The tests compare the answers of a program to two equivalent forms of the same position. This procedure requires no external reference. The rules determine which positions are equivalent, and they limit how far a correct danger value may change. Of the three public programs, two change their recommendation in a few per cent of positions when two suits are interchanged. Mortal does so almost only in the decisions that it rates closest, and Miai in most cases as well. In one of every 73 positions, however, Miai clearly prefers two moves that do not correspond, and this is a decision hallucination. The third program shows that the defect can be avoided by design. When two forced discards are exchanged and a further copy of each is visible, the largest change in the danger values of Mortal and Miai is on average greater than the rules allow for the probability of a win. After a common calibration, the 99% interval of the excess lies above zero for both programs in the human games and for Mortal alone in the public games. The values of Miai also depend systematically on which player discarded a tile. For players, the practical consequence is that the margin of a recommendation should be read before the recommendation itself.

---

## Data and code availability

The code that constructs the equivalent positions, checks the rules, scores the answers and draws the figures is available in the repository `riichiaudit` (https://github.com/feierbuqiu/riichiaudit) under the MIT licence, together with the 6,712 public pairs of positions of Section 6, which derive from RiichiLab games and are released under CC BY 4.0. Aggregated results for every table are included. The weights of our model are released there under a separate licence that excludes analysis during live games. The human games are not redistributed. The other programs examined are available from their authors.

## Ethics statement

The study uses records of finished games. For human games it reports aggregate counts only; the single positions that are shown or released come from public games between programs. It contains no account names and no statement about any individual player. The tools are intended for research, for training and for the review of finished games. They should not be used for assistance during play, and the licence of the weights forbids it.

## Use of AI tools

This work was directed by the author and carried out with extensive use of large language models from Anthropic, OpenAI and Google, employed side by side. The models wrote most of the code, ran the analyses, searched the literature, and drafted the text and the figures. The author posed the research questions, set the standards of evidence, decided which results to report and which to withdraw, and reviewed the results and the manuscript. The rules of every confirmatory test were fixed in writing before the data concerned were examined; the principal results were computed twice, by programs that share no code; and the manuscript was examined by AI reviewers that had taken no part in writing it, whose objections were checked against the data, the programs or the cited sources. The author takes responsibility for the entire content of the paper.

## References

Chen, T. Y., Cheung, S. C., & Yiu, S. M. (1998). *Metamorphic testing: A new approach for generating next test cases* (Technical Report HKUST-CS98-01). Hong Kong University of Science and Technology. https://arxiv.org/abs/2002.12543

Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404–413. https://doi.org/10.1093/biomet/26.4.404

Cohen, T. S., & Welling, M. (2016). Group equivariant convolutional networks. *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, PMLR 48, 2990–2999. https://proceedings.mlr.press/v48/cohenc16.html

Eniser, H. F., Gros, T. P., Wüstholz, V., Hoffmann, J., & Christakis, M. (2022). Metamorphic relations via relaxations: An approach to obtain oracles for action-policy testing. *Proceedings of the 31st ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA)*, 52–63. https://doi.org/10.1145/3533767.3534392

Equim. (n.d.-a). *mjai-reviewer: Review mahjong game log with mjai-compatible mahjong AI* [Computer software]. GitHub. https://github.com/Equim-chan/mjai-reviewer

Equim. (n.d.-b). *Mortal: A fast and strong AI for riichi mahjong* (third version of the network) [Computer software]. GitHub. https://github.com/Equim-chan/Mortal

European Mahjong Association. (2025). *Riichi: Rules for Japanese mahjong* (2025 ed.). http://mahjong-europe.org/portal/images/docs/Riichi-rules-2025-EN.pdf

Fan, Z., Chang, L., & Farina, G. (2026). *Riichi Mahjong AI Miai* (model v2612) [Computer software]. GitHub. https://github.com/nanomena/mikiri

Fluri, L., Paleka, D., & Tramèr, F. (2024). Evaluating superhuman models with consistency checks. *2024 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)*, 194–232. https://doi.org/10.1109/SaTML59370.2024.00017

hhim8826. (2026). *mortal3-b40c192* [Model weights; training completed in March 2023]. Hugging Face. https://huggingface.co/hhim8826/mortal3-b40c192

hongdp. (2026). *LLM_Mahjong* (experiment 61, commit 568928d) [Computer software]. GitHub. https://github.com/hongdp/LLM_Mahjong

Hu, Q., Cao, R., Wang, W., Li, S., & Song, X. (2026). *Beyond accuracy: A geometric stability analysis of large language models in chess evaluation*. https://arxiv.org/abs/2512.15033

ioannesr5. (2026). *mahjong-ai-assistant* (commit 3cc5f74) [Computer software]. GitHub. https://github.com/ioannesr5/mahjong-ai-assistant

Li, J., Koyamada, S., Ye, Q., Liu, G., Wang, C., Yang, R., Zhao, L., Qin, T., Liu, T.-Y., & Hon, H.-W. (2020). *Suphx: Mastering Mahjong with deep reinforcement learning*. https://arxiv.org/abs/2003.13590

liberscape. (2026). *WhyDiscard* (v0.1.0) [Computer software]. GitHub. https://github.com/liberscape/whydiscard

Lu, Y., Li, W., & Li, W. (2023). Official International Mahjong: A new playground for AI research. *Algorithms, 16*(5), 235. https://doi.org/10.3390/a16050235

Martin, A., Khelladi, D. E., Matricon, T., & Acher, M. (2025). Re-evaluating metamorphic testing of chess engines: A replication study. *Information and Software Technology, 181*, 107679. https://doi.org/10.1016/j.infsof.2025.107679

Maynez, J., Narayan, S., Bohnet, B., & McDonald, R. (2020). On faithfulness and factuality in abstractive summarization. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 1906–1919. https://doi.org/10.18653/v1/2020.acl-main.173

Méndez, M., Benito-Parejo, M., Ibias, A., & Núñez, M. (2023). Metamorphic testing of chess engines. *Information and Software Technology, 162*, 107263. https://doi.org/10.1016/j.infsof.2023.107263

Minami, S. (2026). *pxr-mahjong* (package 1.0.1, weights 7M v1.2) [Computer software]. GitHub. https://github.com/ShintaroMinami/pxr-mahjong

Mizukami, N., & Tsuruoka, Y. (2015). Building a computer Mahjong player based on Monte Carlo simulation and opponent models. *2015 IEEE Conference on Computational Intelligence and Games (CIG)*, 275–283. https://doi.org/10.1109/CIG.2015.7317929

RiichiLab. (2026). *An open arena for riichi mahjong AI* [Game records of 21 to 24 December 2026, CC BY 4.0]. https://riichi.dev

twu3202. (2026). *TanyaoDojo* (commit 22c1931) [Computer software]. GitHub. https://github.com/twu3202/TanyaoDojo

---

## Appendix A. Verification of the runs

**Equivalence of the two versions.** In all 5,000 pairs of the second set, the lists of legal moves on the two sides are identical after translation, and a double application of the interchange returns the original game. For the exchange of two discards, both versions of every pair were replayed with the full wall, and in all pairs each opponent was able to win on the same tiles of the observer's hand in both versions.

**Exclusion of artefacts.** Every switch of Miai was confirmed on both sides with the single-position code of its authors on the processor. All near-ties of PXR were recomputed with its own single-position interface. Repeated inputs gave the same first choice for every program.

**Tiles included in the danger comparison.** Danger values are compared for every kind of tile in the observer's hand and for all three opponents. A five that the observer holds only as a red five is left out, because some programs rate the red five separately from the ordinary one. This concerns 430 of the 1,712 public positions. When these tiles are included, the number of positions with a change of five points or more rises from 187 to 197 for Miai, from 366 to 374 for Mortal and from 79 to 80 for PXR, and stays at 6 for the PXR values calibrated beforehand and at 5 for our model.

**Average of the legitimate change.** Consider all positions in which the observer has no choice during the round of turns, each occurrence counted once. We assume that the inclusion of a game in the records does not depend on the order of the two tiles. Let $`S`$ be the event that no opponent has an option to win or to declare a quad in either version, and let $`T`$ be the event that the position is admissible. $`T`$ implies $`S`$; it requires in addition that the observer has no choice in the exchanged version either, that the payment for *nagashi mangan* cannot be affected and, for the public games, that the observer can only discard or declare riichi. Within $`T`$ the discards of the round are forced in both versions, and the wall is shuffled uniformly. The exchange therefore maps the positions of $`T`$ onto each other and preserves their probabilities. The quantities $`a`$ and $`b`$ of Proposition 2, the probability that $`S`$ fails given what the observer sees in the first and in the second version, therefore have the same average over $`T`$. With $`p=\mathbb{E}[a]`$, the probability that $`S`$ fails, and $`q=\Pr(T)`$,

```math
\mathbb{E}[a\,\mathbf{1}_T] \;\le\; \mathbb{E}[a\,\mathbf{1}_S] \;=\; \mathbb{E}[a(1-a)] \;\le\; p(1-p).
```

The largest change in a position is at most $`a+b`$, so that its average over $`T`$ is at most $`2p(1-p)/q`$. The same argument applies within the positions in which a further copy of each exchanged tile is visible, because this condition depends only on what the observer sees and is not affected by the exchange.

**Comparison with the limit.** The limit refers to averages over positions, whereas the test contains one position from each game. For the averages of the largest change in Tables 5 and 7, every position is therefore weighted by the number of admissible positions in its game (at most eight), which is the inverse of its probability of being selected within the game when the hash function is regarded as a random draw. The positions in which a further copy of each exchanged tile is visible keep the same weights. Without these weights no average would differ by more than 0.06 points. The intervals of the limits, of the averages and of the differences between them were obtained by resampling whole games about 20,000 times, with the calibration repeated in every resample. Each interval refers to its own quantity, without a correction for the number of comparisons. Unlike the counts of changed positions, this comparison was not specified before the programs had answered.

**Calibration of all programs.** The positions were divided into two halves by the parity of their number: in the list of candidates for the human games (488 and 536 positions), in the published set for the public games (856 and 856). For each program a logistic curve with two parameters was fitted on one half, to all compared tiles and opponents of both versions, and applied to the other half, and vice versa. The target is whether the opponent could in fact win on the tile at that moment. The weights described above enter only the averages of the largest change. The last column of Table 5 gives the result for the human games. On the 1,712 public positions, a danger value then changes by five points or more in 243 positions for Mortal, 113 for Miai, 6 for PXR and 2 for our model. In the public positions in which a further copy of each exchanged tile is visible, the largest change then averages 2.54 points for Mortal, 1.90 for Miai, 1.11 for PXR and 0.74 for our model.

**Deal-in rates in recorded games.** The comparison in Section 4.4 uses 294,394 games from the Throne Room and 291,540 from the Jade Room. Tiles that are already safe against the opponent are left out, and a 4, 5 or 6 enters only if exactly one of its two counterparts has been discarded. If both the opponent and another player had discarded the counterpart after the riichi, the tile belongs to the group of the opponent. The two groups are compared within cells of equal position of the tile in its suit (for 4, 5 and 6 also of the side on which the counterpart lies), equal stage of the hand (the first six, the next five and the later discards of the player) and equal number of discards made by the opponent since the riichi (none or one, two to four, five or more), and the cells are combined with Mantel–Haenszel weights. The rates in the text are the weighted ones. A discard made while two other players were in riichi is compared for each of them, so that the 243,392 comparisons come from 237,095 discards. The intervals treat the game as the unit, and the two rooms are combined with weights inverse to their variances.

**Intervals.** Rates of positions on the human games have exact binomial intervals; the deal-in rates have those described in the preceding paragraph. On the public games, a rate to which some games contribute two positions has an interval with the game as the unit. The averages in Table 6 are averages over games and have intervals from the normal approximation. Two details of presentation were decided after the public results had been seen: the intervals of rates are cut off at 0 and 100%, and a count of zero receives an exact binomial interval. No count was affected.

**Independent recount.** The counts in Tables 1 and 3 to 7, those behind the limits of Section 2.2 and those for the margins of Mortal in Section 4.2 were produced by one program and recounted from the stored records and answers by a second one that shares no code with it.

## Appendix B. Reproduction map

The human game records are not redistributed, and figures counted on them are provided as aggregated results. The public pairs of positions and the answers of our model to them are contained in `consistency/`.

| Item | Program or file in `riichiaudit` | Reproducibility |
|---|---|---|
| Figure 1. Two constructions of equivalent positions | `paper/decision-consistency/figure-data/make_figures.py` (diagram) | Reproducible from the repository |
| Table 1. Selection of admissible pairs | `consistency/results/summary.json` | Aggregated results only |
| Table 2. Programs examined | description | Not applicable |
| Table 3. Interchange of two suits | `consistency/results/summary.json` | Aggregated results only |
| Table 4. Switch rate by margin | `consistency/results/summary.json` | Aggregated results only |
| Margins of Mortal (Sections 4.2 and 6) | `consistency/results/summary.json` | Aggregated results only |
| Limit of a legitimate change, human games (Section 2.2) | `consistency/results/summary.json` | Aggregated results only |
| Limit of a legitimate change, public games (Section 6) | `riichiaudit.consistency.score` (with `consistency/problems/riichi_swap_counts.json`; the last digit of the intervals varies with the resampling) | Reproducible from the repository |
| Table 5. Exchange of two forced discards | `consistency/results/summary.json` | Aggregated results only |
| Table 6, public games | `riichiaudit.consistency.score`, `consistency/answers/`, `consistency/results/summary.json` (our model from its stored answers; Miai, Mortal and PXR as aggregated results) | Partly reproducible; remainder as aggregated results |
| Table 6, human games and recorded deal-in rates | `consistency/results/summary.json` | Aggregated results only |
| Table 7, public games | `riichiaudit.consistency.score`, `consistency/answers/`, `consistency/results/summary.json` (our model from its stored answers; Miai, Mortal and PXR as aggregated results) | Partly reproducible; remainder as aggregated results |
| Table 7, human games | `consistency/results/summary.json` | Aggregated results only |
| Figures 2 and 3 | `paper/decision-consistency/figure-data/make_figures.py` (with `fig2.csv` and `fig3.csv`) | Redrawn from the aggregated data in the repository |
| Selection of the public positions and counts behind their limit (Section 6) | `riichiaudit.consistency.build` (with the RiichiLab records, downloaded from riichi.dev) | Reproducible with the public RiichiLab records |
| Discards of characters and circles in public games (Section 6) | `riichiaudit.consistency.suit_balance` (with the RiichiLab records, downloaded from riichi.dev) | Reproducible with the public RiichiLab records |
