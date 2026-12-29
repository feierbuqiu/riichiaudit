# Tile Reading in Riichi Mahjong: An Evidence-Based Method, Eight Dimensions, and a Theoretical Limit

**feierbuqiu**

*Independent Researcher*

---

## Abstract

Strategic knowledge of riichi mahjong rests largely on the authority of strong players, books and artificial intelligence (AI) systems, which alone cannot show where it is wrong. This paper proposes an evidence-based method for testing such knowledge and applies it to tile reading, the inference of hidden tiles and intentions from what can be seen. Consequences of the rules are proved or enumerated, human behaviour is measured on recorded games, and decisions are compared by playing out both choices on the same wall, here called matched replays.

Reading is decomposed into eight dimensions and measured on 1.52 million games. Of 12,869 fine-grained rules established in one half of the games, 96.2% are established again in the other half. Against a riichi, the danger of a tile, the probability that it deals in, is approximately proportional to the summed weights of the wait patterns that it completes; the weight of a pattern depends on its usual frequency and the combinations left for it, corrected for the discards and other visible clues. A model built on this principle alone recovers 85% of the information that our neural network provides beyond the safe tiles and the general situation.

Reading has a provable limit. At a simplified table with known habits, two methods put the best possible hit rate in naming a waiting tile at the moment of riichi at 15.3% and 15.9%. Among four copies of a strong AI, a seat whose estimates of the opponents' hands are shifted towards what suji, kabe and visible copies alone would give loses 10.1 rank points per game (at the rank of Saint 1), against 3.4 for a control in which they are shifted towards other estimates that carry, beyond these three items, about four fifths of the original information. With one opponent in riichi, the hand one step from tenpai and a safe tile available, pushing, that is, discarding a dangerous tile to continue the attack, is better on average than stepping back with a safe tile up to a danger of about 7%; two steps from tenpai, only up to about 1%. One step from tenpai, when the present discard is decided by mental arithmetic with thresholds of 5% for ordinary and 10% for good hands, and a separate rule for dora, and the same AI plays on, the result cannot be distinguished from that of the players' own choices (a difference of −13 points, 99% interval −44 to 18).

The method extends beyond reading: in the 429 of 1,296 cells of a published push/fold table that have sufficient data, replays support in both halves 297 of the 415 that favour a chasing riichi and none of the 14 that favour folding, and no cell is clearly reversed in both. Code, models and a public benchmark are released.

**Keywords:** riichi mahjong; tile reading; imperfect-information games; opponent modelling; evidence-based methods; prior specification; matched replay; interpretability; game AI

---

## 1 Introduction

### 1.1 The problem of evidence in riichi strategy

Strategic claims about riichi mahjong are usually justified by reference to an authority. A decision is considered right because a strong player says so, because a book says so, or because an AI system ranks it first. Such authorities are often right, but their verdict alone does not show when it is wrong.

Other fields have faced the same situation. Clinical practice long relied mainly on individual experience. Evidence-based medicine requires that this experience be combined with the best available evidence from systematic research (Sackett et al., 1996), and its practice begins with a well-built question that names the patients, the intervention, the comparison and the outcome (Richardson et al., 1995). The conditions for a similar transition in riichi mahjong are favourable. The rules are exact, online platforms record games tile by tile, and several strong programs can play out any position as often as required. Two elements have been missing: a procedure that turns a strategic claim into a testable statement, and the practice of publishing the claims that fail.

This paper supplies such a procedure and applies it to a part of the game that has long resisted explicit description, tile reading.

### 1.2 Tile reading as an inference problem

A player sees their own tiles and the public record of the hand: the discards, the open melds, the declarations, the dora indicators and the scores. The wall, the concealed tiles of the opponents and the intentions of the opponents are hidden. *Tile reading* (*yomi*) denotes the inference of this hidden information from what the player can see. Experienced players describe it as intuition, books offer rules of thumb with exceptions, and AI systems usually return probabilities without reasons.

Tile reading can nevertheless be organised into eight measurable quantities. The hidden information of a hand has three components, namely the wall, the opponents' tiles and the opponents' intentions, and a tile can be drawn, discarded, claimed or won on. Arranging the two classifications in a table, and adding the change after a tile has passed, yields eight dimensions (Section 3). Each is a probability or an amount, each can be estimated from recorded games, and all eight are estimated here from a collection of 1.52 million games played in two rooms of the platform Mahjong Soul.

### 1.3 Contributions

1. **An evidence-based method for strategic claims** (Section 2). The method fixes six elements of every claim, matches the type of evidence to the type of question, fixes the rules of confirmatory tests beforehand, marks analyses added after the results were seen, recomputes the principal figures with a second program, and maintains a public list of withdrawn claims. The replication of the reading rules between two halves of the data and between two platforms is documented systematically.
2. **A systematic map of tile reading in eight dimensions** (Sections 3 to 5). For each dimension the paper gives the base rate, the principal rules and their probable explanation, the conditions under which they cease to hold, the extent to which the quantity can be read, and the practical implication.
3. **A unifying principle of tile danger, and a measurement of how much it explains** (Section 4). Within one position, the danger of a tile is approximately proportional to the sum of the weights of the wait patterns that it completes, and the weight of a pattern depends on how often it occurs and on the number of ways in which it can still be formed. Scoring danger by counting combinations is not new (Section 1.4); what is measured here is how far it goes. Against a riichi, the combinations alone, then the usual frequencies of the patterns, and finally the clues given by the discards recover 47%, 64% and 85% of the information that our model extracts. From a simpler starting point, applied alike to human games and to games between AI systems, the complete model recovers 85.7% and 84.6% (Section 4.7). The principle also explains why the danger of a tile without suji is roughly inversely proportional to the number of suji that remain. Clues act selectively on wait patterns: of the 51 clues with a clear effect (24 against riichi and 27 against open hands), 29 have a clear effect on only one of the two groups, two-sided or gukei waits, and the principal effects are of similar size for riichi and open hands and in both rooms.
4. **A theoretical limit of reading** (Section 6): a proof that in a given setting no method can exceed a certain hit rate, estimates of this limit for the waiting tile at a simplified table with known habits and for several other dimensions at a table of four copies of one program, and the best hit rates measured against human players.
5. **A valuation of reading and of its use** (Section 7). The gain from reading is measured on three separate scales, and six sets of matched replays translate the estimated probabilities into decisions: they give the threshold between attack and defence one and two steps from tenpai and a way of choosing between two waits. For two widely discussed factors, karagiri and the past games of an opponent, the measured effects were very small.
6. **Applications beyond reading** (Section 8): tile efficiency, push/fold decisions, the choice between riichi and dama, differences between human players and a strong AI, and the self-consistency of AI systems. Section 8.6 summarises earlier work on the measurement of player strength.

Section 9 lists seven open problems. Readers mainly interested in play may begin with the table of rules in Section 10 and consult the sections named there for conditions and data.

### 1.4 Related work

Computational work on tile reading spans more than a decade. Nemoto et al. (2012) estimated concealed hands with a conditional random field. Agatsuma et al. (2014) estimated the danger of discards by support vector regression. Mizukami and Tsuruoka (2015) trained separate models for tenpai, waiting tiles and hand value and based a computer player on them. Kurita and Hoki (2017) first predicted the hand or the waiting tiles of an opponent and derived the deal-in rate of each tile from the prediction; their later mahjong program (Kurita & Hoki, 2021) likewise decomposes the deal-in probability according to whether the opponent is tenpai; the first two factors of Section 3.2 are similar, except that an opponent is assumed to win whenever possible. Matsuda and Ito (2020) predicted waiting tiles from the order of discards with a neural network, and Hijioka and Ueno (2025) predicted them with a Transformer from the sequence of actions and the state of the table. A publicly available program by GanjinZero (2019) predicts the waits of the first riichi of a hand with a recurrent network. Sasaki (2023) generated complete concealed hands with a diffusion model. Among playing systems, Suphx was rated above 99.99% of the officially ranked human players on the Tenhou platform, according to Li et al. (2020), and several strong programs, among them Mortal, PXR and Miai, are publicly available and run on a consumer computer.

A second line of work originates in the statistical tradition among mahjong players. *Statistical Mahjong Tactics* (「統計学」のマージャン戦術; Miinin, 2017) and *New Scientific Mahjong* (新 科学する麻雀; Totsugeki Tohoku, 2021) introduced tables of deal-in rates and simulated expected values. Miinin (2018) also describes how the danger of a tile is counted: every kind of tile in the hand is included, discarded or not, and each kind once. Liansuo (2022) discusses a table in which Miinin lists deal-in rates by the number of suji that have passed, and observes that this number accounts for changes in the deal-in rate more directly than the turn does. Totsugeki Tohoku and the research collaborator nisi (2021) examine why the two books differ considerably in the comparison of a first riichi with dama. They name three factors as the largest: the two books define a first riichi differently, and, as they infer from simulations, *Statistical Mahjong Tactics* may have counted neither the riichi bets of opponents who declare a chasing riichi nor the additional points of wins on a red five. The present study is indebted to all of these, and Sections 2.4, 4.1, 8.2 and 8.3 compare their central tables with new data.

Estimating danger from the number of tile combinations behind each wait is known among Japanese players as combination theory (*konbo riron*). Uchū Jin (2024) sets out these numbers for two-sided, closed, edge, triplet and pair waits and proposes to correct them by reading the discards. Mahjong Sūri Kenkyūkai (2026), who found the theory in a book by Horiuchi Masato, compares the numbers with danger rates measured in recorded games. Kobayashi (2021) gives every wait pattern a fixed score in his mahjong program and adds the scores of the patterns that are still possible. On more than 180,000 games from Tenhou he later concluded that the number of combinations cannot be used as it stands; of the methods that he compared, one that combines the scores with the combinations was the most accurate directly after a riichi (Kobayashi, 2025). Mahjong Sūri Kenkyūkai (2025) lists deal-in rates, for every kind of tile that a player holds, by the number of remaining suji, the turns since the riichi and the kind of tile. Estimates by mental arithmetic from the number of remaining suji have a precedent as well: Takita (2024) divides 140, 100, 90 and 80 by this number to obtain the deal-in rate of tiles without suji of rank 4 to 6, 3 and 7, 2 and 8, and 1 and 9 (as cited by Hane, 2025). Section 4 follows the same line of thought. It fits the weights of the wait patterns to human games, measures how much the combinations, the usual frequencies of the patterns and the clues of the discards each explain, and tests the same parameters on games between AI systems. On push/fold decisions, Mahjong Sūri Kenkyūkai (2021) simulated hands two steps from tenpai against a riichi. The simulation fixed in advance that, from the next turn onwards, the hand is given up when a tile with a danger of at least 3% (two steps from tenpai) or 10% (one step) would have to be discarded. Section 7.4 asks instead about the present discard: at what danger of the tile pushing ceases to pay on average.

Research on other games offers useful parallels. In poker, the inference of an opponent's cards and strategy is known as opponent modelling. Southey et al. (2005) separate the randomness of the game from the uncertainty about the opponent's strategy, infer the strategy from recorded hands by Bayesian methods, and choose a response to it. Section 6.2 proceeds in a similar way: discarding habits are estimated from the records, and the concealed hand is then inferred backwards from the discards. Results in such games depend heavily on luck, and Burch et al. (2018) developed an evaluation method that reduces the variance without changing the expected value. In the present paper the two branches of a position start from the same hands and the same wall, which reduces the part of the difference that is due to luck. Kobayashi (2020) points out that a fixed wall does not suffice for a comparison of two programs, because a single claim changes the later draws of every player, and therefore fixes the draws of each player as well. Here the consequences of a single decision are compared, and the changes that follow from a claim belong to them; only the wall is fixed. In chess, McIlroy-Young et al. (2020) found that programs far stronger than humans predict human moves poorly, whereas a model trained on human games predicts them much better. A similar observation is made here: in games between humans, a model that has learned only from human games extracts more information than a strong AI does, as measured by the logarithmic score (Section 4.5).

With regard to method, fixing the test rules in advance serves the same purpose as preregistration in psychology and medicine: it separates the generation of hypotheses from their test (Nosek et al., 2018). The rules used here were written down and archived within the project; they were not registered with a public body. Probability estimates are evaluated by the logarithmic score. This is a strictly proper scoring rule: the best expected score is obtained only by stating the probabilities that one actually holds to be true (Gneiting & Raftery, 2007). Rudin (2019) argues that, for high-stakes decisions, models that are interpretable in themselves are preferable to black boxes explained after the fact; the wait-pattern counting model of Section 4.1 is interpretable in this sense.

To our knowledge, neither the computational studies nor the statistical works on mahjong have treated tile reading as a single subject, derived the quantities it comprises, estimated all of them on one collection of games under the same standard of evidence, and examined what the estimates have in common. This is the aim of the present paper.

### 1.5 Terminology

English rule terms follow the riichi rulebook of the European Mahjong Association (2025); definitions that it does not contain are taken from the World Riichi Championship Rules (2022). Terms that neither rulebook defines are given in English where an English term is in use and in Japanese otherwise; they are explained at first use or in Appendix G.

A player whose hand has no open meld and needs one more tile to win may declare *riichi*, after which the hand can no longer be changed, apart from certain concealed quads. A hand can win only with at least one *yaku*, a recognised scoring element. The value of a hand is counted in *han*, and large hands are paid at fixed levels, among them *mangan*, *haneman* and *baiman*. *Ippatsu* is an additional han for a win within the first uninterrupted set of turns after the riichi, up to and including the riichi player's next draw. *Kabe* is the exclusion of a sequence because all four copies of a tile that it requires are visible.

To *claim* a discard (*naki*) is to take it for a sequence (*chii*), a triplet (*pon*) or a quad (*kan*). The group completed in this way is an *open meld*. A hand with at least one open meld is an *open hand*, and a hand without any is a *concealed hand*. A hand is *tenpai* when one more tile completes it, whether or not it has a yaku, and the tiles that complete it are its *waiting tiles*. Whether a player can win on a waiting tile that is discarded depends in addition on yaku and furiten. To *deal in* is to discard a tile on which an opponent wins. As in the rulebooks, a *hand* also denotes one deal of the game (*kyoku*); a *game* is a *hanchan*. Appendix G lists the main terms with their Japanese equivalents and sources.

---

## 2 An evidence-based method

The method has two parts. *Formalisation* rewrites a strategic claim as a statement precise enough to be proved, estimated or refuted. *Evidence* is understood in the sense of evidence-based medicine: the type of question determines which evidence is adequate, and the test is fixed before its result is known. Neither part is new. Applied jointly and systematically to a game of skill and chance, they convert a body of opinion into a body of knowledge that can be corrected.

### 2.1 Formalisation of a claim

Two number tiles of the same suit that lie three ranks apart, such as 2 and 5, are the two ends of a two-sided wait. Each is the *suji* counterpart of the other, and a common claim holds that a tile is safe once its suji counterpart has been discarded (for 4, 5 and 6, both counterparts). In this form the claim can be neither confirmed nor refuted, because it does not state against whom the tile is safe, at which moment, or compared with what. A claim is therefore rewritten until it specifies six elements:

1. **Observer**: the player who asks and the information available to that player.
2. **Moment**: the point in the hand to which the claim refers.
3. **Quantity**: a probability or an amount.
4. **Comparison**: the alternative with which the quantity is compared.
5. **Refutation**: the result that would refute the claim.
6. **Scope**: the rooms, players and rules to which the answer extends.

In this form the claim separates into several statements with different answers. Consider an outer tile (1, 2, 3, 7, 8 or 9) discarded in the Jade Room against a single riichi. Its deal-in rate is about 3% if the declarer had discarded the suji counterpart before or after the declaration, or another player had discarded it after the riichi. The rate is 5.1% if the counterpart is the declaration tile itself, 8.6% if it had been discarded only by other players and only before the riichi, and 7.8% if no player had discarded it. Taken to mean that such a tile is safer than one without suji, the claim holds in the first case and fails in the third. Section 4.3 gives the complete classification and its explanation. Figure 1 summarises the procedure applied to every claim in this paper.

![Figure 1. Procedure for evaluating a strategic claim](figures/fig01_procedure.png)

*Figure 1. Complete procedure for evaluating a strategic claim. The claim is formalised by specifying six elements. The type of question determines the type of evidence. Definitions are chosen on one part of the data and the test rules are then frozen; the test data are examined once, a second program recounts the result, and an AI reviewer not involved in the analysis attempts to refute it. Each result is reported as confirmed, confirmed under conditions, refuted or undetermined. A result later found wrong is withdrawn and listed. Analyses added after the results were known, and tests repeated under the original rules after an error in the program had been corrected, are marked as such in the text.*

### 2.2 Correspondence between question and evidence

Many disputes about strategy arise from evidence of the wrong type. No number of games settles a question of arithmetic, and arithmetic does not describe human behaviour. Three types of evidence are used here, and the question determines the choice (Table 1).

*Table 1. Types of question and corresponding evidence.*

| Type of question | Evidence | Example | Outside its scope |
|---|---|---|---|
| Consequence of the rules | Proof, or enumeration of all cases | Tile acceptance of a perfect 1-shanten hand (Section 8.1) | Human behaviour |
| Human behaviour | Frequencies in recorded games, fitted on one set of games and tested on another | Probability that a player who can claim a discard that makes the hand tenpai does so | Which decision is better |
| Comparison of decisions | Matched replays: the same hand on the same wall, played to its end once for each decision | Riichi or dama for a given hand | Size of the gain against other opponents |

The third type requires comment, because it is where frequencies mislead most often. Suppose that players who declared riichi are compared with players who remained dama on similar hands, and that the first group scored more points. The difference cannot be attributed to the declaration, since the hands of the two groups were similar but not the same, and those who did not declare had reasons for not doing so. A matched replay takes a single recorded position, keeps the concealed hands and the wall fixed, and plays the hand to its end twice, once with the declaration and once without. Any systematic difference between the two results is caused by the declaration. The two runs share the hands and the wall, so that luck often affects both in the same direction and part of it cancels in the difference. If each decision were played on a set of unrelated positions, the variance of the difference would equal the sum of the two variances; in the six sets of replays of Section 7.4, the matched variance, computed directly from the results of the positions without weights, is 19 to 46% smaller than this sum. Whatever the declaration sets in motion, such as folds or claims by the opponents, counts among its consequences. The only external element is the program that makes the remaining decisions, so that the difference holds for play continued by that program.

A matched replay fixes the wall first and then plays both plans on it, whereas arguments about probability often treat each draw as a random choice among the tiles left in the wall. The two views do not conflict. If the shuffle is uniform and the players cannot see the tiles that have not been turned up, a wall arranged in advance and a random choice at each draw give every course of a hand the same probability (Appendix A.3), just as tossing one coin three times and tossing three numbered coins once give every outcome the same probability. A comparison of two plans on the same wall therefore has the same expected difference as a comparison with a new shuffle for each run. The random error depends on whether the two results rise and fall together. On a shared wall the difference varies less if one plan usually scores well when the other does, as in all six sets of Section 7.4; it would vary more if one tended to score well when the other scored badly.

### 2.3 Quality control

The test of a claim passes through four stages: answerability, prior specification, independent recount and adversarial review. A claim that is not supported is reported as refuted or undetermined; a statement that had been recorded as a result and was later refuted is withdrawn in public. Analyses added after the results were known are marked as such. Intervals given in parentheses are 99% intervals throughout, unless stated otherwise (Appendix C).

**Answerability.** Some questions cannot be answered from the available records, whatever their number. Suppose that a player who holds a 5 of bamboos draws another and discards one of the two. If the records do not show which copy was discarded, no statistical method can tell whether the discard came from the hand. Such questions are excluded at the outset.

**Prior specification.** The definitions, the sample, the comparison and the interpretation of every possible outcome are written down and time-stamped before the test data are examined. Rules found on one set of games are tested on another.

**Independent recount.** A second program recomputes the principal figures. Depending on the analysis, it samples the raw records anew, or it starts from prepared tables, from stored readings or from the stored results of the replays. Up to the step at which the recount begins, the two programs use the same material. For this paper, the main figures of seven of the eight dimensions were recounted once more, on a smaller sample of the same games, by a program written from the definitions alone; the differences, all small, are listed in Appendix F. The central table of the remaining dimension, the danger of a tile, was recomputed by a different method (Table D12).

**Adversarial review.** An AI reviewer that took no part in the analysis attempts to refute the result and checks, sentence by sentence, whether the numbers support the wording.

**Published withdrawal.** Statements that had been made in working reports and were later refuted are listed together with the reason for their withdrawal (Appendix E).

### 2.4 Application to established claims

Table 2 applies the method to ten common claims and to the reading tables of one book.

*Table 2. Established claims and their status after testing.*

| Claim | Evidence | Result |
|---|---|---|
| The value of a wait is its number of tiles multiplied by its points | Exact calculation | Refuted. For eight tiles at 2,700 points against four tiles at 5,200, the product favours the first (21,600 against 20,800). For a hand that can win only by self-draw in eighteen draws, with a fixed payment for each win, the exact expectation favours the second by 500 points |
| Discarding terminals and honours first worsens the later draws | Proof (Appendix A.3), checked by playing both openings on the same wall, without claims or quads, on 100,000 walls with 11 draws each | Refuted. On a given wall the draws are identical tile for tile; if each draw is regarded as a random choice, the probability of drawing each tile does not depend on the first discards either |
| A claim shifts the wall and makes the later draws better or worse | Proof (Appendix A.3), checked on 10.3 million draws of recorded games | Refuted. A claim changes which tile of the wall each player draws, but before the draw the probability of each remaining tile is unchanged. Players at least one step from tenpai came closer to it in 26.57% of their first draws after a claim by another player; equal probabilities for all remaining tiles give 26.58% |
| A perfect 1-shanten hand accepts 20 tiles | Enumeration of all 16,903,767 such hands | True for 57.9% of the distinct hands. The range is 11 to 28 |
| *Karagiri*, the discard from the hand of a tile identical to the one just drawn, misleads the opponents | 7.06 million opportunities | No material effect on the one outcome measured, the first tile that each opponent discards afterwards. In the Jade Room, for an open hand without any riichi, this tile was certain to be safe against the player who had made the discard slightly more often after karagiri than after the discard of the drawn copy (by 0.35 percentage points, 0.03 to 0.68, from 27.0%). In the Throne Room no difference was found (Section 7.5) |
| Suji is safe | Frequencies in the Jade Room, by the player and the time of the counterpart's discard | True in part. For a 1, 2, 3, 7, 8 or 9 discarded against a single riichi, the deal-in rate is 7.8% without suji, 3.1% if the declarer had discarded the counterpart before the riichi, 2.8% if another player discarded it after the riichi, and 8.6% if only other players had discarded it and only before the riichi |
| Tiles near an earlier discard are safe | Frequencies, with separate estimates for two-sided and gukei shapes | True in part. After an opponent has discarded a tile and later another from the hand, gukei waits on the adjacent tiles fall to about one third, whereas two-sided waits on them change much less on average (hardly at all by one method, by 9 to 17% by the other), because the inner and the outer neighbour are affected in opposite ways; tiles four ranks away become more dangerous, with about one fifth more two-sided waits (Section 4.2) |
| The more tiles have passed after a riichi, the safer are the remaining ones | Frequencies in the Jade Room | Refuted. The average danger of the remaining tiles is 7.2% when one new kind of tile has passed and 9.3% when eight have (Section 5.7) |
| Against a riichi and without a safe tile, pairs should be discarded first in order to prepare for the next turn | Games of the Jade Room, two successive discards in the recorded course of play | Not supported. Planning the two discards together, which mostly selects pairs, deals in at 3.09%, discarding the safest tile each time at 2.71% (Section 5.7) |
| The attack should be given up when an opponent is probably tenpai | Matched replays, one and two steps from tenpai against one open hand without riichi | Refuted for a hand one step from tenpai: when our model puts the probability of tenpai above 60%, pushing still gains 286 points on average (143 to 430). Two steps from tenpai, no such gain is found once this probability exceeds 30%. What matters is the distance from tenpai, the danger of the tile to be discarded, and the dora that the opponent shows (Section 7.4) |
| The fifteen reading tables of *Statistical Mahjong Tactics* | 1,130 cells recounted on Mahjong Soul | Largely confirmed. In seven of the tables, 428 cells show whether a clue raises or lowers the danger. Following the approach that the author describes (Miinin, 2018), with every kind of tile in the hand counted once, discarded or not, 400 of them have the same direction as in the book. On Mahjong Soul the direction is established in 360 cells; it agrees with the book in 353 (98%) and is opposite in 7 |

The first row illustrates how a plausible heuristic fails. Consider a non-dealer who is tenpai from the first turn, has eighteen draws left, can win only by self-draw and is not interrupted by a win or a quad of another player; every win pays the same amount, and the special scores for a win on the first or the last draw are disregarded. With 122 unseen tiles, the probability of drawing one particular tile at least once in these eighteen draws is 14.8%. Multiplied by eight this gives 118%, which is not a probability. The exact values are 47.6% for four tiles and 73.2% for eight, because most deals in which the eighth tile is drawn are deals in which one of the first seven is drawn as well, and a hand can be won only once. The product of tiles and points treats every additional tile as if it were the first and therefore overvalues wide, inexpensive waits.

The second and the third row rest on the same misconception. Since the wall is fixed, many players believe that the order of their discards or a claim changes their luck, and speak of shifting the wall. Seen afterwards, the tiles drawn with and without a claim often differ. Before the draw, however, nobody knows the order of the wall. Every remaining tile is equally likely to lie at any position, and drawing from another position changes no probability. What a claim does change is the hand and its melds, the number of draws of each player, the order of play and the information that the others receive, and these should decide whether to claim.

The last row is equally informative. Although both the players and the platform are different, the direction agrees with that of the book in about forty-nine of every fifty cells in which the data of Mahjong Soul establish one. The sizes of the effects are close as well. For each cell we take the difference between the danger under the clue and that of all tiles in the same column of the same table. With the differences of the book on the horizontal axis and those of Mahjong Soul on the vertical axis, the 428 cells lie near a straight line, whose slope through the origin is 1.00 at a correlation of 0.97, and the median absolute difference between the two is 0.21 percentage points. The count of the tiles held was adopted after the description of the author had been read and is therefore supplementary; whether the tile could legally be discarded at that moment was not examined further. Two other ways of counting lead to much the same result. When every kind of number tile is counted, held or not, the direction agrees in 389 of the 428 cells, and in 345 of the 362 (95%) in which it is established; when only the tiles actually discarded are counted, with the wins that the riichi player in fact declared on them, it agrees in 373 of the 428 cells, and in 205 of the 213 (96%) in which it is established. The three ways establish the direction in different cells, so that these percentages cannot be used to rank them. The book gives no margins of error; the word *established* refers to those of Mahjong Soul alone.

### 2.5 Data and models

The data comprise 1,520,345 four-player games with 16,008,589 hands, played on Mahjong Soul between 2019 and 2024. About half were played in the Throne Room and half in the Jade Room, one level below. The Throne Room was the highest room of the platform in this period; Heavens Beyond, a room open only to players of the Celestial rank, was added in December 2026 and is not covered here. The Jade Room admits a wider range of players and serves as the principal room; figures for the Throne Room are given where they differ. The games were divided into two halves. Rules for the eight dimensions were derived from the first half, and most results of Section 5 are counted on the second. Several tables of Section 4, the replays of Section 7.4 and the scores of the reading models use parts of the first half that were not used for training; Appendix B states the games used for each table. Four dimensions use the whole of the second half and four an evenly spaced selection of about a quarter of it, some 200,000 games (Appendix B). *Points* denote the points exchanged at the table. *Rank points* denote the points by which the platform changes a player's rank after a game; they are calculated throughout for a player at the rank of Saint 1.

Three programs serve as opponents, evaluators and subjects: Mortal (program by Equim, n.d.; weights by hhim8826, 2026), PXR (Minami, 2026a) and Miai (Fan et al., 2026). The versions used are given in the list of references. According to the publishers, these weights of Mortal were trained on Tenhou games; PXR was trained on games from RiichiLab and then improved by self-play; and Miai, of which the ordinary version is used here, was trained from scratch by self-play alone. None of the three has therefore used the human games studied here. We also trained reading models of our own. The principal one, referred to below as *our model*, has 20.8 million parameters and was trained on 410,280 of the human games; it is evaluated only on other games. It processes the events of a hand in sequence as seen by one player, including that player's own tiles, and returns, for each opponent and each tile, the probability that the opponent can win on it.

The *danger* of a tile denotes the probability, given what the discarding player can see, that a particular opponent can win on it at the moment of its discard. The *deal-in rate* is the corresponding observed frequency; it is stated in each case whether it refers to the tiles that players actually discarded or to every tile that they could have discarded. The timing of events within a hand is given by the number of discards that the player concerned has made.

### 2.6 Replication of the rules

A second program can recompute a figure, but the reliability of a rule also depends on whether it holds in other games. We divided the reading rules into their smallest cells. Each cell concerns one clue and one kind of tile, for example a 2 without suji after a 3 of the same suit had been discarded from the hand before the riichi, and it is compared with tiles or positions that agree in all other conditions but lack the clue. The cells were tested twice (Table 3).

*Table 3. Replication of the reading rules between the two halves of the data and between two platforms. A difference from the comparison is called established if its 99% interval excludes zero. The fifth column counts the cells for which both platforms provide enough data, whether or not they are established in the first half. The last two columns compare directions. For the last three groups they require that the difference is established on both platforms. For the first group only point estimates are available from Tenhou; the difference has to be established on Mahjong Soul, and the sign of the Tenhou estimate is compared with it. The two criteria differ and are not added up. For several tables on the content of the wall, only 95% intervals had been stored for Tenhou; they were widened to 99% by the normal approximation.*

| Rules | Cells established in the first half | Same direction in the second half | Established again | Cells comparable with Tenhou | Same direction on both platforms | Opposite direction |
|---|---:|---:|---:|---:|---:|---:|
| Discards of the riichi player, suji, kabe, dora and danger | 3,243 | 3,241 | 3,142 | 3,730 | 3,148 | 90 |
| Number of remaining suji, passed tiles, last two discards from the hand | 2,073 | 2,072 | 1,936 | 2,682 | 1,351 | 1 |
| Wall content and tenpai status | 3,491 | 3,489 | 3,427 | 3,546 | 3,031 | 5 |
| Hand value | 4,062 | 4,051 | 3,875 | 3,577 | 2,590 | 0 |
| Last three groups | 9,626 | 9,612 | 9,238 | 9,805 | 6,972 | 6 |
| All four groups | 12,869 | 12,853 | 12,380 | 13,535 | — | — |

The first test was carried out within Mahjong Soul. In the first half of the data, 12,869 differences are established. When the same program was applied once to the second half, 12,853 of them (99.9%) had the same direction, 12,380 (96.2%) were established again, and only 16 had the opposite direction. The second test compared platforms, since the same counts had once been made on games from Tenhou. For the last three groups, intervals exist on both platforms. Of their 9,805 comparable cells, 6,972 are established on both platforms with the same direction and only 6 with opposite directions; in the remaining 2,827 the data of at least one platform, mostly the smaller collection from Tenhou, do not suffice. For the first group, Tenhou supplies only point estimates. Of the 3,238 cells established on Mahjong Soul, the Tenhou estimate has the same sign in 3,148 and the opposite sign in 90. The base rates also agree closely: over 27,219 common cells, the average danger of a tile against a riichi is 5.68% on Mahjong Soul and 5.65% on Tenhou.

The size of the differences agrees as well. Figure 2 shows every cell that is established in the first half as one point. Between the two halves, the regression slope for the four groups of rules lies between 0.98 and 1.00 and the correlation exceeds 0.98. Between the two rooms the slopes range from 0.89 to 1.00, and between Mahjong Soul and Tenhou from 0.95 to 1.01, in both cases with correlations above 0.94.

![Figure 2. Size of the reading rules in different data](figures/fig02_replication.png)

*Figure 2. Size of the reading rules in the two halves of the data, in the two rooms and on the two platforms. Each point is one cell of Table 3 that is established in the first half; the coordinates give its difference from the comparison, and the diagonal marks equality. (a) Danger, remaining suji, wall and tenpai, first and second half. (b) Hand value, first and second half. (c) Jade Room and Throne Room, and (d) second half of the Mahjong Soul data and Tenhou, both for those cells of the three groups of (a) that have a value on both sides; the corresponding comparisons of hand value are not drawn but are included in the ranges of slopes given in the text. The axes are linear near zero and logarithmic beyond. The slopes in the text belong to lines through the origin with equal weight for every cell.*

Two conclusions follow. First, most reading rules persist from one half of the games to the other, from room to room and from platform to platform. They are therefore unlikely to be mere habits of a particular group of players and are probably due mainly to the way in which hands are composed, for reasons given in Section 4. The cells overlap, however, and should not be regarded as more than ten thousand independent findings. Second, the sizes are similar but not identical. Between the two rooms, a difference in size is established in about one sixth of the cells (2,348 of 14,530), although most of these differences are small. The direction of a rule is therefore stated below without reference to the room, whereas figures are given for a specified room.

---

## 3 Eight dimensions of tile reading

### 3.1 Hidden components and fates of a tile

At any moment of a hand, three things are hidden from a player: the tiles left in the wall, the tiles held by the opponents, and the intentions of the opponents. Four things can happen to a tile: it is drawn, it is discarded, it is claimed, or a player wins on it.

For a tile about to be discarded, four quantities are relevant with respect to each opponent: the probability that the opponent is tenpai, the probability that the tile is among the waiting tiles, the expected loss in points, and the probability that the tile is claimed if it does not end the hand.

Further quantities concern the following turns. The tiles that a player needs are either in the wall (dead wall included) or in an opponent's hand, so that both the content of the wall and the probability that an opponent releases a held tile are relevant. The latter, as well as the danger to come, depends on whether the opponent continues to attack. Finally, every tile that passes without a win changes the probabilities of the remaining tiles.

Table 4 relates the three hidden components to these four events and shows the position of each dimension. Other quantities that players discuss enter through these eight. The distance of a hand from tenpai, the yaku pursued and the intention to declare riichi all serve to estimate tenpai status, waiting tiles or hand value. No quantity concerning hidden tiles has been found that requires a ninth dimension. Figure 3 shows one principal result for each dimension.

*Table 4. The eight dimensions, arranged by hidden component and by what happens to a tile.*

| Hidden component | Tile drawn | Tile discarded | Tile claimed | Tile won on |
|---|---|---|---|---|
| Wall | 5 Wall content | | | (wins by self-draw also depend on 5) |
| Opponents' tiles | (a tile held by an opponent cannot be drawn; see 5) | 6 Release probability | 4 Claim probability | 1 Tenpai status; 2 Deal-in probability; 3 Deal-in cost |
| Opponents' intentions | | 7 Push/fold stance | (contained in 4) | (no separate quantity: a player who can win is assumed to do so) |
| All components after a tile has passed | 8 Updating after a safe passage | 8 | 8 | 8 |

![Figure 3. Eight dimensions of tile reading](figures/fig03_eight_dimensions.png)

*Figure 3. Eight dimensions of tile reading, each with one principal result for the Jade Room (blue) and the Throne Room (orange). Upper row: quantities relevant to the present discard. Lower row: quantities relevant to the following turns. In (a) the player has one open meld and is at the 10th to 12th discard of the hand, with another player already in riichi. (b) shows discards of 1, 2, 3, 7, 8 and 9 against a single riichi, (c) the cost of a discard against a non-dealer with an open hand, (d) the claim rate for tiles that can be claimed only for a sequence and would make the hand tenpai, and (e) tiles of rank 3 to 7 in suits from which all three opponents have discarded. (f) shows the share of held tiles that are discarded within five turns after another player's riichi; honours that are not yet visible (51%) are not plotted. (g) shows players with one open meld at the discard numbers of (a), after another player's riichi; the middle tiles are those without suji. (h) shows, against a riichi, the danger of a suji counterpart and of number tiles of other suits before and after a tile has passed. In the panels that show percentages, most values of the two rooms differ by less than two percentage points; the largest difference, about three and a half points, occurs in (g). Every effect has the same direction in both rooms.*

### 3.2 Relations among the dimensions

Three dimensions determine the expected immediate cost of a discard, that is, of dealing in with it. For a tile $`t`$ and opponents $`j`$,

```math
\text{expected cost}(t) \;=\; \sum_{j} \Pr(\text{tenpai}_j)\;\Pr(t \in W_j \mid \text{tenpai}_j)\;\mathbb{E}\!\left[\text{payment}_j \mid t \in W_j\right],
```

where $`W_j`$ is the set of tiles on which opponent $`j`$ can win. The factors are, in order, the probability that the opponent is tenpai, the probability that a tenpai opponent can win on the tile, and the points paid. It is assumed that a player who can win does so and that several winners are paid separately. The first factor corresponds to dimension 1, the product of the first two, the danger of the tile, to dimension 2, and the product of all three to dimension 3. Dimensions 5 and 6 both bear on the chance that a wait is completed, since a waiting tile is obtained either from the wall or from an opponent who releases it. Dimension 4 measures the help that a discard gives to an opponent, dimension 7 asks which opponents are still attacking, and dimension 8 updates all these estimates as tiles pass. Dimension 7 is measured here through the tenpai status that the discards after a riichi reveal.

Inference of the hand type is not a separate dimension. The knowledge that an opponent is building a one-suit hand, or a hand of triplets, informs several dimensions at once, and Section 4.4 shows that it obeys the same principle as the other clues.

### 3.3 Definitions and denominators

Table 5 specifies what is counted. The denominators are essential, because the same clue yields different figures when different things are counted. A *visible copy* of a tile lies in the discards, the open melds or the dora indicators; the reading models and the counts of Sections 4.2 and 4.3 also include the copies in the observer's own hand.

*Table 5. Observation, denominator and principal result for each dimension. The figures are for the Jade Room unless stated otherwise.*

| Dimension | Observation | Denominator | Principal result |
|---|---|---|---|
| 1 Tenpai status | Each discard by a player with an open hand | Discards under the stated conditions, converted to a common mix of discard numbers | One open meld, another player in riichi, 10th to 12th discard: tenpai in 19% of cases after a discard from the hand and in 62% after four or more consecutive discards of the drawn tile |
| 2 Deal-in probability | Each discard | Every kind of tile in the hand that is not certain to be safe | Counting wait patterns recovers 85% of what our model adds, against a riichi, to a knowledge of the safe tiles and of the general situation (mean of the two rooms) |
| 3 Deal-in cost | After each discard of a player with an open hand | Every kind of tile that this player has not discarded and of which a copy is unseen | 76, 132, 203 and 268 points per tile against a non-dealer with 0, 1, 2 and 3 or more dora in the open melds |
| 4 Claim probability | Each discard that another player could claim to reach tenpai | Players able to claim it | Tiles that can be claimed only for a sequence: claimed in 18.8% of cases with a concealed hand and in 80.9% with one open meld |
| 5 Wall content | The observer's ninth discard, in suits from which all three opponents have discarded | Each unseen copy of the ranks 3 to 7 | 42.8% are in the wall (dead wall included) if the opponents have discarded none of the four neighbouring ranks (two on either side), 64.1% if they have discarded all four |
| 6 Release probability | Immediately before a player's first discard after another player's riichi | Kinds of tile held by that player, dora excluded | Discarded within five discards, counting this one: 79.3% of the honours already visible, 61.3% of the safe tiles |
| 7 Push/fold stance | Each discard after another player's riichi | All such discards | 10th to 12th discard, one open meld: 70.7% are tenpai after discarding a drawn 4, 5 or 6 without suji, 9.1% after discarding a safe tile from the hand; with a concealed hand 23.1% and 1.6% |
| 8 Updating after a safe passage | The moment of the first riichi of a hand | Combinations of two kinds that the riichi player has not discarded and of which copies are unseen | For two kinds of one suit three ranks apart, the danger of the second falls from 9.0% to 3.8% on average once it is known that the riichi player cannot win on the first |

---

## 4 A unifying principle of tile danger

### 4.1 The wait-pattern counting principle

A tile is dangerous because an opponent may be waiting for it, and every wait has one of a small number of forms. A *wait pattern* is the part of a tenpai hand that the waiting tile completes. A 6 can complete 4-5 or 7-8 (*two-sided* waits, *ryanmen*), 5-7 (a *closed* wait, *kanchan*), a single 6 (a *pair* wait, *tanki*) or a pair of 6s (a *triplet* wait, *shanpon*). An *edge* wait (*penchan*), such as 1-2 waiting for 3, exists only near the ends of a suit. All waits other than two-sided ones are referred to as *gukei* waits. Counted over all tiles, 113 wait patterns are distinguished here; special hands such as Thirteen Orphans are not listed separately.

The danger of a tile is therefore modelled as a sum over the wait patterns that it completes. Within one position and for one opponent,

```math
\text{danger}(t) \;\propto\; \sum_{p \,\to\, t} n(p)^{g(p)}\,\lambda(p),
```

where $`n(p)`$ is the number of ways in which pattern $`p`$ can still be composed of unseen tiles, and the frequency factor $`\lambda(p)`$ expresses how often the pattern occurs, given its form, the stage of the hand, the dora and the public events. The first factor is combinatorial. If three of the four 5s are visible, a 4-5 can be composed in a quarter as many ways as before. The exponent $`g(p)`$ has one fitted value for each of the five types of wait. Against a riichi it is 1 for triplet waits and lies between 0.37 and 0.87 for the other four, so that, other things being equal, the terms of these patterns lose less than in proportion when fewer combinations remain (Appendix H). The product of the two is referred to below as the *weight* of the pattern. The frequency factor carries the information contained in the public events, above all in the opponent's discards. A player who discarded a 4 early is much less likely to hold a 4-5. In hands that have declared riichi, two-sided patterns that contain a tile discarded in the first six turns occur at 0.5 to 0.7 times their usual frequency, and closed patterns at only 0.2 to 0.25 times, after allowance for the copy that has left the hand.

The principle can be stated as follows: *within one position, the danger of a tile is approximately proportional to the sum of the weights of the wait patterns that it completes, and the weight of a pattern depends on how often players keep it and on the number of ways in which unseen tiles can still form it.* The factor of proportionality differs between positions. A tenpai hand must wait for some tile, so that the exclusion of one pattern raises the share of all others, and an open hand need not be tenpai at all. The sum also neglects that one hand can wait for a tile in two ways, as the shape 2-3-4-5-6 can take a 4 either with 2-3 or with 5-6.

To measure how much this principle explains, we built a model that contains nothing else: no neural network, only 1,040 parameters for a riichi and 1,206 for an open hand, all fitted to the actual waits of human players (Appendix H). On unseen games it recovers, against a riichi, 85% of the information that our network adds to the starting model of Section 4.5, which knows only the safe tiles and the general situation (mean of the two rooms). Counting combinations alone, with every frequency factor and exponent set to 1, recovers 47%. One factor for each of the five types of wait raises the share to 58%. The complete set of base frequencies, which distinguishes the ranks, the stage of the hand, the value tiles and the unseen copies of the waiting tile, raises it to 64%. The opponent's discards and the other public events contribute the last 20 percentage points or so. An open hand is more difficult, because its tenpai status must be inferred first and no count of wait patterns determines it. Against a late open hand, that is, one that has made at least seven discards, the counting model recovers 49% on its own, and its base frequencies alone recover 22%. When one further number is added, an estimate of how dangerous the opponent's hand is as a whole, calculated from named clues and again without a neural network, it recovers 68%, an increase of 18.4 percentage points (15.6 to 21.2). Against a riichi the same number adds only 0.25 percentage points (−0.07 to 0.57), because the declaration itself shows that the hand is tenpai.

**A form suited to mental arithmetic.** No player can evaluate 113 wait patterns at the table, but the principle can be reduced to a form that requires only counting. Japanese players have long estimated deal-in rates from the number of remaining suji (Section 1.4); the counting principle explains why this works. The three suits contain 18 suji, six in each: 1-4, 2-5, 3-6, 4-7, 5-8 and 6-9. After a riichi, a two-sided wait on a suji cannot win by a discard if either end is certain to be safe against the riichi player, and it cannot exist if all four copies of one of the two tiles between the ends are visible. In either case the suji is excluded. The exclusion of a suji removes one two-sided wait and does not make the tiles on it safe. After the riichi player has discarded the 7 of characters, a hand can no longer win on the 4 with 5-6, but the 4 may still be the waiting tile of the two-sided shape 2-3 or of the closed shape 3-5. If the two-sided waits are spread about evenly over the suji that remain, then with $`K`$ suji left the danger attached to each should be roughly proportional to $`1/K`$.

Table 6 tests this inference. A 4 or 6 without suji lies on two suji that are not excluded. While the number of remaining suji falls from 16 to 7, its deal-in rate rises from 9.2% to 20.3%, and the product of the rate and the number of suji stays between 142% and 153%. A 1 or 9 without suji lies on one such suji, and the product stays between 79% and 85%. Against a riichi, the danger of a 4 or 6 without suji is thus approximately 150% divided by the number of remaining suji, and that of a 1 or 9 without suji approximately 80% divided by the same number. Other tiles without suji can be estimated in the same way (Table D21). A 5 is about as dangerous as a 4 or 6. A 2, 3, 7 or 8 also lies on one suji only, but a 2 or 8 can in addition be the waiting tile of a closed wait, and a 3 or 7 that of a closed or an edge wait; with seven to twelve suji left, its danger is approximately 90% divided by the number of suji for a 2 or 8 and 100% for a 3 or 7. For a 4, 5 or 6 with suji on one side only it is about 80% divided by that number, and for an honour about 50% if only the copy in the hand is visible and about 25% if two copies are visible, that in the hand included. The four constants of Takita (2024), cited in Section 1.4, are 140, 100, 90 and 80; those obtained here from human games are 150, 100, 90 and 80 and differ only for the ranks 4 to 6 (the two sources may not count the remaining suji in exactly the same way). When few suji remain, gukei waits account for a larger share, and the estimates become too high: with four suji left, a 4 or 6 without suji has a rate of 30.2% instead of 37.5%, and a 1 or 9 one of 17.9% instead of 20.0%. The rule does not apply when no suji remains.

*Table 6. Deal-in rate (%) of tiles without suji by the number of remaining suji. The count is made when a riichi takes effect and after every later discard of the riichi player. Every riichi player is considered separately, whether or not another player has declared riichi, and every kind of tile held by the other three players is counted, discarded or not. Both rooms, second half of the data. The second and fourth rows give the results of the arithmetic rule. The last two rows were obtained by Miinin from games in the Tenhou Houou room between 2009 and 2015 (cited in Liansuo, 2022). They are listed there by the number of suji that had actually passed, without regard to* kabe, *and are converted here to the number of remaining suji.*

| Remaining suji | 16 | 14 | 12 | 11 | 10 | 8 | 7 | 6 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 and 6 without suji | 9.2 | 10.8 | 12.7 | 13.8 | 15.1 | 18.3 | 20.3 | 22.9 | 30.2 |
| 150 divided by the number | 9.4 | 10.7 | 12.5 | 13.6 | 15.0 | 18.8 | 21.4 | 25.0 | 37.5 |
| 1 and 9 without suji | 4.9 | 5.8 | 7.0 | 7.7 | 8.5 | 10.6 | 11.9 | 13.5 | 17.9 |
| 80 divided by the number | 5.0 | 5.7 | 6.7 | 7.3 | 8.0 | 10.0 | 11.4 | 13.3 | 20.0 |
| 4 and 6 without suji, Tenhou | 8.8 | 10.6 | 12.5 | 13.6 | 14.8 | 17.9 | 19.8 | 22.1 | 28.6 |
| 1 and 9 without suji, Tenhou | 4.7 | 5.6 | 6.8 | 7.5 | 8.3 | 10.3 | 11.5 | 12.9 | 17.0 |

The relation between the deal-in rate and the number of remaining suji holds on another platform and in another decade. The last two rows of Table 6 come from Tenhou games of 2009 to 2015. While at least six suji remain, they differ from ours by at most 0.8 percentage points; with four suji left, by 1.6 and 0.9 points. The two sources do not count the suji in quite the same way, nor at the same moments. We therefore repeated the count on Mahjong Soul in the manner of Miinin: before every discard of a player not in riichi, and separately against each riichi player. A suji counts as passed if one of its ends has been discarded by the riichi player, before or at the riichi included, or has passed since the riichi; *kabe* is disregarded. For the five classes of tiles without suji (5; 4 and 6; 3 and 7; 2 and 8; 1 and 9), and with 0 to 14 suji passed, 75 cells can be compared; the mean absolute difference is 0.16 percentage points and the largest about 0.5.

The rule also accounts for much of the role of the turn. Late in the hand fewer suji remain, and more of the danger falls on each tile without suji. Consider the number tiles in the Jade Room that are not certain to be safe and of which at least one suji is not excluded, including a 4, 5 or 6 with suji on one side. Without regard to the number of remaining suji, their deal-in rate is 2.0 times as high when at most 17 tiles are left in the wall as when at least 42 are left. At similar numbers of remaining suji the ratio is much smaller, 1.40 with 7 or 8 suji left, 1.32 with 9 or 10 and 1.22 with 11 or 12, but it still exceeds 1.

Against an open hand two steps are required: the probability of tenpai is estimated as in Section 5.1 and multiplied by the danger of the tile given tenpai. The second factor again depends mainly on suji. Each remaining suji is given a weight, the number of combinations left for its two-sided shape; for the suji 1-4 this is the number of unseen 2s multiplied by the number of unseen 3s. The share of a tile is the weight of the remaining suji on which it lies, added up if there are two, divided by the sum of all weights. Figure 4b shows that the deal-in rate rises steeply with this share. Against a riichi it rises from 7.5% for shares below 10%, a share of zero not included, to 30.6% for shares of 60% or more; against an open hand that is tenpai it rises from 5.8% to 26.8%. The two curves have the same form, and that of the open hand lies slightly lower. The product of the two factors mostly agrees with the directly counted deal-in rate to within one fifth. Tables D21 to D23 in Appendix D list the deal-in rates of twelve classes of tiles by the number of remaining suji against a riichi, against one open meld and against two or more, for use in the review of games.

![Figure 4. Remaining suji and danger](figures/fig04_remaining_suji.png)

*Figure 4. Remaining suji and danger. (a) Deal-in rate of tiles without suji against a riichi by the number of remaining suji. Dots are observed rates, curves are 150% and 80% divided by the number of suji, which apply mainly while 7 to 16 suji remain, and crosses are the figures of Miinin for Tenhou games, converted from the number of suji that had actually passed (cited in Liansuo, 2022). (b) Deal-in rate by the share of a tile in all remaining suji, against a riichi and against an open hand that is tenpai; tiles with a share of zero are not shown. Both rooms.*

### 4.2 Selective effects of clues on wait patterns

If a clue bears on how particular shapes are built, it should act on particular patterns instead of reducing danger uniformly. The same clue may then be informative for one tile and uninformative for the next. To test this, we fitted 33 clues against riichi and 31 against open hands that had made at least seven discards (Table D19), on the part of the first half of the games reserved for fitting. Each set of clues entered one regression, in which the effect of every clue on two-sided and on gukei waits was estimated separately. Against a riichi, 24 clues have an effect that is clear in both rooms, that is, a factor at least 5% away from 1 whose interval excludes 1: 15 have a clear effect on one type of wait only, 5 affect the two types in opposite directions, and 4 affect both in the same direction. Against open hands, 27 clues are clear, and the corresponding numbers are 14, 1 and 12. The difference has a structural reason. A riichi establishes that the hand is tenpai, so that a clue cannot act through the chance of tenpai; it acts through the place and the number of the waits. With an open hand, a clue may also indicate that the hand is nearer to or further from tenpai, which affects all patterns at once.

Table 7 and Figure 5 present seven clues that can be observed directly during play. A clue here comprises what is observed and the tile that it concerns, so that the discard of a 5 is one clue for the 4 and the 6 and another for the 3 and the 7. In the following, an *earlier* discard is one that was followed by at least one further discard from the hand of the same opponent, at whatever turn it was made. The tiles compared fall into the same classes of rank, suji, visible copies, possible two-sided patterns and the other characteristics listed in Appendix C.

*Table 7. Effect of seven clues on two-sided and on gukei waits. Each entry is the factor by which the observation multiplies the frequency with which the opponent waits on the tile with a wait of the stated type, relative to otherwise comparable tiles; 1 denotes no effect. Each cell gives the Jade Room and the Throne Room. Open hands are included from seven discards onwards. Mirror ranks are pooled, so that the row for a dora 2 also contains the 7 when the dora is an 8. A discarded red five counts only if the opponent discarded it, for a riichi player no later than the riichi declaration. One rank away, the factor for two-sided waits averages the inner and the outer neighbour, which are affected in opposite ways (see below). Bold marks the type of wait with the larger effect in the row. First half of the data.*

| Observation | Tile considered | Two-sided, riichi | Two-sided, open hand | Gukei, riichi | Gukei, open hand |
|---|---|---|---|---|---|
| Earlier discard, e.g. of a 5 | one rank away: 4 or 6 | 1.02, 1.04 | 1.01, 1.04 | **0.33, 0.32** | **0.33, 0.32** |
| Earlier discard, e.g. of a 5 | two ranks away: 3 or 7 | 0.89, 0.91 | 0.85, 0.88 | **0.66, 0.66** | **0.67, 0.67** |
| Earlier discard, e.g. of a 5 | four ranks away: 1 or 9 | **1.23, 1.25** | **1.18, 1.19** | 1.06, 1.08 | 1.03, 1.01 |
| Dora is a 2 | 3 of that suit | 0.97, 1.03 | 1.03, 0.99 | **1.84, 1.73** | **1.77, 1.74** |
| Dora is a 1 | 2 or 3 of that suit | 0.98, 1.01 | 0.99, 0.95 | **1.50, 1.44** | **1.42, 1.31** |
| Red five discarded | 3 or 7 of that suit | **0.01, 0.05** | **0.01, 0.07** | 0.99, 1.20 | 0.94, 1.03 |
| Red five discarded | 1 or 9 of that suit | **1.38, 1.40** | **1.45, 1.56** | 0.85, 0.73 | 0.99, 0.98 |

![Figure 5. Selective effects of seven clues](figures/fig05_clue_effects.png)

*Figure 5. Effect of seven clues on two-sided and on gukei waits, with 99% intervals, estimated separately for riichi and open hands (seven or more discards) and for the two rooms. Each clue acts mainly on one type of wait.*

Two regularities are apparent. First, within each row one type of wait carries most of the effect, while the other remains much closer to 1, though not always unchanged. Two ranks away, two-sided waits decrease by about one tenth as well. After a discarded red five, gukei waits of riichi hands on 1 and 9 lie below 1, but the 99% interval for the Jade Room includes 1, and the method of Table D12 gives 1.00 and 0.91. Second, the entries in bold are close to each other in the four samples. Riichi players in the Throne Room and players with open hands in the Jade Room differ in habits, speed and hand composition, yet an earlier discard reduces the gukei waits on adjacent tiles to about one third in all four cases. The effects thus appear to reflect mainly the construction of hands, and not the habits of a particular group. A second estimate, obtained from all candidate tiles by a different method, agrees in direction for every entry in bold, though not always in size (Table D12). For tiles one and two ranks away it finds two-sided waits reduced by 9 to 30% as well, so that two ranks away the two types of wait differ less than Table 7 suggests.

Most of the effects have a direct explanation.

- **One rank away.** A player who has discarded a 2 and continued to change the hand rarely holds 1-2 or 2-4, so that the edge and closed waits on 3 are largely excluded. For other ranks it is the closed wait containing the discarded tile that is largely excluded. Pair and triplet waits do not use these shapes and are less affected, which is why about one third of the gukei waits remains. The two-sided wait on 3 is 4-5, for which two effects offset each other. After a discarded 2, 4-5 occurs about one and a half times as often as usual, a common path being a hand of 2-4-5 that discards the 2 and keeps 4-5. After a discarded 4, it occurs only about half as often. Averaged over all tiles, the two effects nearly cancel in the estimates of Table 7; by the second method, two-sided waits decrease slightly.
- **Four ranks away.** A player who breaks up 2-3-5 by discarding the 5, for example, retains 2-3, which waits for 1 and 4. The earlier discard of a 5 therefore makes the 1, four ranks away, more dangerous.
- **Dora near the edge.** Players are reluctant to discard a dora 2, so that 1-2 and 2-4 persist longer than usual. Both wait for 3, and gukei waits on 3 become more frequent.
- **Red five.** A red five is seldom discarded while it is useful. After its discard, hands that are tenpai with 4-5 or 5-6 are very rare, and the two-sided waits on 3 and 7 practically vanish. The waits on 1 and 9 arise from 2-3 and 7-8, which do not require a five, and their share increases accordingly.

One consequence concerns the use of clues. If every two-sided wait on a tile is excluded, only gukei waits remain. The usual means of excluding them are *kabe* (Section 4.4) and suji. Suji is needed on one side for 1, 2, 3, 7, 8 and 9 and on both sides for 4, 5 and 6, and it must be reliable: it must originate from the opponent's own discards, which holds for riichi and open hands alike, or from tiles discarded by any player after the riichi (Table 8). Against an open hand, tiles that have passed since its last change can also be used, but only after the yaku that the open melds indicate have been considered (Section 5.7). In this situation, clues about two-sided waits carry no information, and clues about gukei waits carry all of it. For a tile without suji, most of the danger lies in the two-sided waits, and the clues about these matter most. The state of the two-sided waits thus determines which clues are relevant. One further condition applies. These clues presuppose that a player discards in order to build a hand. Once a player turns to defence, the same discard has a different meaning, as Section 5.6 will show.

### 4.3 Rules with large effects

**Safety of passed tiles.** The concealed tiles of an opponent with an open hand remain the same until the opponent claims a tile, declares a quad or discards a tile from the hand. If another player discards a tile during this period and the opponent does not win on it, the same tile remains safe for the rest of the period, apart from rare exceptions. Of 455,838 such tiles, the opponent was able to win on 129, about three in ten thousand; Appendix A.4 explains how these exceptions arise. The rule applies to the tile itself. Whether the two-sided waits on its suji can be excluded as well, at least approximately, depends on the yaku that the open melds indicate (Section 5.7).

**Origin of the suji.** Table 8 separates the claim that suji is safe into six cases. If the riichi player has discarded one end of a suji, a present two-sided wait on that suji puts the whole hand in furiten. If another player discarded it after the riichi and the declarer could have won on it but did not, the hand is in furiten from then on. In either case the declarer can no longer win by a discard with a two-sided wait on that suji, and the deal-in rate of the other end falls to about 3%. The suji of the riichi declaration tile is an exception, which is discussed below. A tile discarded by another player only *before* the riichi excludes nothing, because the hand was still changing.

Table 8 counts tiles that players chose to discard, and such a choice may distort a comparison. Table D15 therefore examines, at the moment of riichi, every outer tile that the declarer has not discarded, whether or not anybody holds it. Compared with tiles without suji of equal rank and visible copies, at an equal number of discards by the declarer and with the number of remaining suji in the same class (counted here from the safe tiles alone), a tile whose counterpart only another player had discarded is waited for 1.03 times as often in the Jade Room (1.03 to 1.04) and 1.03 times in the Throne Room (1.03 to 1.03). For the outer tiles, suji of this origin thus shows no protective effect in either room.

*Table 8. Deal-in rate of outer tiles discarded against a single riichi, by the player and the time of the suji counterpart's discard. The tiles are those that players chose to discard. The discarding player is neither in riichi nor declaring it; the other two have not declared riichi and have fewer than three melds each, concealed quads included; tiles that the riichi player had already made safe are left out. If a suji fits several rows, the riichi player's own discards take precedence, followed by discards of others after the riichi; if the player had already discarded a tile of the same kind as the declaration tile, the suji belongs to the row for discards before the riichi. First half of the data: Jade Room, 291,540 games; Throne Room, 294,394 games, in parentheses. The classes were defined for the Throne Room and applied unchanged to the Jade Room.*

| Discard of the suji counterpart | All | 1, 9 | 2, 8 | 3, 7 |
|---|---|---:|---:|---:|
| By no player (no suji) | 7.8% (7.5%) | 6.8% | 8.1% | 9.5% |
| By the riichi player before the riichi | 3.1% (3.2%) | 1.8% | 3.0% | 4.8% |
| By the riichi player as the riichi declaration tile | 5.1% (4.6%) | 1.7% | 5.7% | 9.1% |
| By the riichi player after the riichi | 2.9% (2.7%) | 1.5% | 2.9% | 4.4% |
| By another player after the riichi | 2.8% (2.8%) | 1.5% | 2.9% | 4.2% |
| By another player only before the riichi | 8.6% (8.2%) | 7.4% | 8.7% | 10.4% |

**The riichi declaration tile.** An earlier discard indicates that the adjacent tiles are not needed. A declaration tile that comes from the hand, in contrast, often leaves a closed wait on its suji counterpart: a player who declares riichi by discarding the 6 from 2-4-6 waits for 3. The third row of Table 8 reflects this effect. The suji of the riichi declaration tile is as safe as any other suji for 1 and 9, which cannot be the waiting tile of a closed or edge wait. For 2 and 8 its deal-in rate is 5.7%, about twice that of other suji, and for 3 and 7 it is 9.1%, only slightly below the rate without suji. These figures refer to tiles that players chose to discard. Over all 3s and 7s that are suji of the declaration tile, discarded or not, and with regard to the shape of the hand alone, not to furiten, the declarer is waiting for the tile in 6.9% of cases, against 8.3% for 3s and 7s without suji, which is a small reduction.

A stronger signal, which Table 8 includes in the row for discards before the riichi, arises when the riichi declaration tile is a 5 discarded from the hand and the discards immediately before it were all drawn tiles, one of them another 5 of the same suit. The earlier 5 was of no use, whereas the one in the hand was retained to the end and was therefore probably part of some shape. Such riichi hands are rare: the test games contain 171 in the Jade Room and 191 in the Throne Room (Table D16). Counted tile by tile, 14.4% of the 2s and 8s are then waiting tiles, against 4.9% when the hand also ended in a run of drawn tiles but no 5 of the suit had been discarded before. Other declaration tiles show the same effect. With a 4 as the declaration tile the hand waits for the 7 (or with a 6 for the 3) in 12.2% of cases against 7.3%; with a 3 it waits for the 6 (or with a 7 for the 4) in 11.8% against 6.6%. When the declaration tile is a 1 or 9, or a 2 or 8, the differences are smaller. The four estimates, two classes in two rooms, lie between 1.2 and 3.8 percentage points, and only that for 1 and 9 in the Throne Room is distinguishable from zero (Table D16). If a tile was discarded from the hand between the earlier copy and the declaration tile, the difference is smaller, most clearly when the declaration tile is a 5: in the Jade Room the two probabilities are then 6.4% and 4.6%. When it is a 3 (for the 6) or a 7 (for the 4) they are 9.4% and 6.3%. The comparison here is with all riichi declared from the hand before which no tile of the kind had been discarded, and thus not the one used above.

**Differences within a class of tiles.** Tiles that agree in rank, suji and number of remaining suji can be distinguished further by five features (Table 9). The first two correspond to the two factors of the principle. One is the number of ways in which the two-sided shape that waits for the tile can still be composed, that is, the product of the unseen copies of its two tiles. The other is whether the riichi player has discarded a tile of that shape, which reflects how often the shape is retained. When the number of ways falls from 16 to three or fewer, the deal-in rate falls from 1.26 to 0.74 times the average of the class. A reduction to less than one fifth of the combinations thus lowers the danger by only about four tenths, in agreement with the exponents below 1 in Section 4.1. The earlier a tile of the shape was discarded, the stronger the clue: the factor is 0.67 if one of the two was discarded from the fifth discard onwards, and 0.49 if one was among the first four discards or if both have been discarded.

*Table 9. Five differences within a class of tiles against a riichi. Each figure is a ratio: the number of tiles of the kind described that could be won on, divided by the number expected from all the other features when this one is disregarded; 1 denotes no difference. The classes used for the expectation are finer than those of Table D21 and also distinguish the visible copies of the tile and the number of tiles left in the wall, so that these ratios cannot be multiplied directly with the figures of Table D21. The declaration tile itself is not counted in the second feature, and only declaration tiles from the hand are considered. Games of the first half that had not served to define the classes.*

| Feature | Case | Jade Room | Throne Room |
|---|---|---:|---:|
| Ways to compose the two-sided shape (tiles on one remaining suji) | 3 or fewer | 0.74 | 0.73 |
| | 4 to 7 | 0.91 | 0.91 |
| | 8 to 11 | 1.04 | 1.03 |
| | 12 to 15 | 1.16 | 1.14 |
| | 16 | 1.26 | 1.26 |
| Tiles of the two-sided shape | None discarded by the riichi player | 1.05 | 1.03 |
| | One discarded, from the fifth discard onwards | 0.67 | 0.69 |
| | One among the first four discards, or both | 0.49 | 0.53 |
| Ways to compose closed and edge shapes (suji tiles from 2 to 8) | None left | 0.47 | 0.46 |
| | 1 to 3 | 0.73 | 0.73 |
| | 4 to 7 | 0.90 | 0.96 |
| | 8 to 11 | 1.08 | 1.16 |
| | 12 to 15 | 1.34 | 1.37 |
| | 16 or more | 1.61 | 1.63 |
| Suji of the declaration tile | 7 after a 4, 2 and 8 after a 5, 3 after a 6 | 1.90 | 1.89 |
| | 6 after a 3, 4 after a 7 | 1.32 | 1.33 |
| Dora | Number tile | 1.27 | 1.31 |
| | Honour | 1.39 | 1.22 |

The third feature shows that suji tiles are not all alike. Suji excludes the two-sided waits, and the remaining danger comes from gukei waits. If closed and edge shapes can no longer be composed, a suji tile from 2 to 8 has about half the deal-in rate of its class. If 16 or more combinations remain, the factor is 1.6, and such a tile can hardly be called safe. A 1 or 9 cannot be the waiting tile of a closed or edge wait and requires no such distinction.

### 4.4 Hand-type inference as a special case

Open melds sometimes reveal the type of a hand. Inference from the hand type appears to be a different form of reading, but it amounts to the same count with certain wait patterns removed.

A player with three or more open triplets or quads (concealed quads not counted) and no open sequence often pursues All Triplets (*toitoi*), which allows only triplet waits and pair waits. On average, visible copies lower the danger against open hands, and most steeply against such a player (Table D11). Over all kinds of tile that the opponent has not discarded, whether or not the observer holds them, the danger is 9.3% when no copy is visible on the table, 4.9% when one is, 1.6% when two are and 0.8% when three are. In practice a player has to judge the tiles actually held. For these, with the copies in the hand counted as visible, the danger is 8.7% when one copy is visible, 5.5% when two are, 2.7% when three are and 1.3% when all four are. Suji and *kabe*, the exclusion of the sequence shapes that would need a further copy of a tile of which all four are visible, retain some value, since not all of these players are building All Triplets: when they are tenpai, about one in four has a two-sided wait.

A player whose open melds contain only simples and who has discarded at least three terminals or honours often pursues All Simples (*tanyao*), which cannot be won on a terminal or an honour; players who also appear to build a one-suit hand are assigned to the next type. Terminals and non-value winds are safer than simples against open hands in general, so that the comparison has to be made with other open hands. Against an open hand that shows a terminal or an honour in its melds, the danger is 1.86% for terminals and 1.35% for honours, once the two groups have been aligned by classes of the number of melds and discards. Against the hands considered here it is 0.34% and 1.05%, whereas simples are about equally dangerous (3.2% against 3.0%). The danger of terminals is thus less than one fifth of that in the comparison group, whereas honours retain almost eight tenths of it, because some of these players hold a pair of value honours and intend to win with a triplet of them.

A player whose open melds contain number tiles, all of one suit, and who has discarded at most one tile of that suit and at least six number tiles of the other two, is often building a hand in that suit (*honitsu* or *chinitsu*). The proportion of such players who actually do so rises with the number of open melds; it is measured at the end of this section under a stricter condition. The danger is 4.3% for tiles of that suit and 1.7% for number tiles of the other two. For comparison, against open hands aligned in the same way whose melded number tiles are also in one suit and whose melds include a terminal or an honour, but whose discards do not meet these conditions, it is 2.9% and 3.3%. When the opponent can win on a tile of the suit, the hand is worth 6,650 points on average, against 5,900 for the comparison hands. *Honitsu* also uses honours, which therefore call for caution as well against such a player.

In all three cases the open melds, and in two of them the discards as well, make certain wait patterns unlikely, and the tiles that depend on those patterns are considerably safer.

**Source of the yaku.** A player with an open hand has not declared riichi and needs another yaku to win, which offers a further basis for inference. Table 10 separates the deal-in rate into three factors: the share of opponents who are tenpai, the share of tenpai opponents waiting for the tile, and the share of these who can win on it. A player whose open melds contain only simples relies mostly on All Simples. Against such a player the deal-in rate of a 1 or 9 is 0.32%, for two reasons. Only 2.6% of the tenpai hands wait for the tile, and only 39% of those that wait for it can win on it, the others mostly having no yaku. Against a player whose melds contain a terminal or an honour but no triplet of value honours, value honours are the chief danger. When such a hand is tenpai, the value honour considered is a waiting tile in 12.6% of cases, more than three times as many as among players who already have a triplet of value honours, because the hand still lacks its yaku. The deal-in rate of value honours against such a player is 2.36%, higher than that of any other kind of tile.

*Table 10. Three factors of the deal-in rate against open hands (%), by the source of the opponent's yaku and the tile considered. Every kind of tile held by the player is counted, discarded or not. No player has declared riichi. Jade Room; the last column gives the deal-in rate in the Throne Room. Games of the first half that had not served to define the classes.*

| Open melds | Tile considered | Opponent tenpai | Waiting for the tile, if tenpai | Able to win | Deal-in rate | Throne Room |
|---|---|---:|---:|---:|---:|---:|
| Triplet of value honours | 2 to 8 | 27.8 | 8.9 | 99.6 | 2.45 | 2.53 |
| Triplet of value honours | 1, 9 | 26.0 | 5.6 | 99.7 | 1.45 | 1.56 |
| Triplet of value honours | Value honour | 24.2 | 3.7 | 99.9 | 0.90 | 0.84 |
| Triplet of value honours | Non-value wind | 26.0 | 2.7 | 99.8 | 0.70 | 0.62 |
| Simples only | 2 to 8 | 32.8 | 10.1 | 91.9 | 3.04 | 3.06 |
| Simples only | 1, 9 | 31.8 | 2.6 | 39.2 | 0.32 | 0.34 |
| Simples only | Value honour | 30.5 | 4.9 | 95.1 | 1.42 | 1.43 |
| Simples only | Non-value wind | 32.3 | 0.9 | 74.5 | 0.22 | 0.16 |
| Terminal or honour, no triplet of value honours | 2 to 8 | 22.7 | 6.9 | 80.4 | 1.25 | 1.27 |
| Terminal or honour, no triplet of value honours | 1, 9 | 20.5 | 5.8 | 83.7 | 0.99 | 0.95 |
| Terminal or honour, no triplet of value honours | Value honour | 19.2 | 12.6 | 97.6 | 2.36 | 2.22 |
| Terminal or honour, no triplet of value honours | Non-value wind | 20.3 | 4.4 | 88.8 | 0.80 | 0.76 |

**Genuine and apparent one-suit hands.** A player who appears to build a one-suit hand does not always do so. A stricter condition than above is used here. Consider open hands whose melded number tiles are all in one suit, of which no tile has yet been discarded, while at least six tiles of the other two suits have been. The hand is counted as a genuine one-suit hand if the removal of all number tiles of the other two suits would not take it further from tenpai. By this criterion, 55% of such hands with one open meld are genuine in the Jade Room, 76% with two and 89% with three or more. The order of the discards separates them further. Among players who discarded at least two tiles from 3 to 7 of the other suits before their first honour, thus breaking up middle tiles while retaining honours, 79% of the hands with one open meld are genuine. Among players who discarded an honour before any such tile, the usual order of an ordinary hand, 33% are. When a player who appears to build a one-suit hand releases the first tile of that suit, this is a warning: the tenpai rate is then 52%, against 27% for such players who have made the same number of discards without releasing one.

### 4.5 Accuracy of danger estimation

Several methods were evaluated on the same recorded positions. Table 11 concerns the moment at which the least information is available: immediately after a riichi, the next player to act, who sees the public record and their own hand, must name one kind of tile for which the declarer is waiting. A tile counts as a hit if it completes the declarer's hand and the declarer has not discarded it.

*Table 11. Identification of one waiting tile at the moment of riichi. 7,650 riichi hands of human players, no quad having been declared before the riichi, both rooms, each weighted by the number of decision points that it represents; where several tiles tie for the highest value, their hits are averaged. Without weights the last four rows are lower by about 0.7 percentage points.*

| Information used | Hit rate (99% interval) |
|---|---|
| Average frequencies only | 9.7% (8.7 to 10.6) |
| Suji, kabe and visible copies | 11.8% (10.9 to 12.7) |
| Remaining suji and the five features of Table 9 added | 13.5% (12.5 to 14.5) |
| Our model | 15.3% (14.2 to 16.4) |
| PXR | 15.6% (14.4 to 16.7) |
| Backward-inference program | 15.9% (14.7 to 17.0) |
| Four models combined | 16.3% (15.1 to 17.4) |

The best hit rate measured is about one in six. The clues that can be applied by counting at the table, namely suji, kabe, visible copies, the number of remaining suji and the five features of Table 9, reach 13.5%, covering about half of the distance from suji, kabe and visible copies to our model. The highest figure for a single method, 15.9%, is that of the backward-inference program. On the same riichi hands it exceeds our model by 0.58 percentage points (−0.60 to 1.76) and PXR by 0.33 (−0.97 to 1.62), and PXR exceeds our model by 0.26 (−1.00 to 1.51). All three intervals include zero, so that the three cannot be ranked. The combination is a weighted sum of the logarithms of four readings, log-odds for the first three and log-probabilities for the last: those of our model, of PXR, of our earlier combined model (a smaller network combined with decision trees on the visible clues) and of the backward-inference program, which weighs concealed hands by the probability that an average player would have produced the observed discards from them; the weights were fitted on separate games, and that of the earlier combined model is close to zero. Defence, however, does not require the identification of the wait. It requires the safest available tile, and for this task the gain is large. When tiles that are certain to be safe are set aside, a random choice among the remaining kinds in the hand has a deal-in rate of 9.3% against a riichi. The choice of our model has a deal-in rate of 2.4%. These figures cover positions in which at least two kinds of tile remain in the hand after the safe tiles have been set aside, whether or not the hand also contains a safe tile.

The hit rate considers only the tile regarded as most likely. A more complete measure uses the whole distribution over the tiles and expresses it as a number of equally dangerous kinds. At the moment of riichi 26 kinds on average are not certain to be safe, and an observer who knew nothing would consider them equally dangerous. The average danger of each kind of tile reduces the uncertainty to the equivalent of 24.4 kinds; suji, kabe and visible copies reduce it to 23.3, the number of remaining suji and the five features of Table 9 to 22.5, the earlier combined model mentioned above to 21.6, and its combination with the backward-inference program to 21.2 (Jade Room; 24.5, 23.6, 22.8, 21.9 and 21.5 in the Throne Room). With the present methods, reading at the moment of riichi therefore separates safer tiles from more dangerous ones; it does not narrow the wait to a few kinds.

Figure 6 shows which clues provide this information. Named clues are added one at a time to a starting model, which knows only the tiles that are certain to be safe and the general situation: the number of discards, the number of tiles left in the wall, whether the opponent or the observer is the dealer, the number of the opponent's open melds, the number of players with open melds, and the number of tiles that others have discarded since the riichi. The distance from this model to our network defines 100%, here and in Section 4.1.

![Figure 6. Contribution of successive clues](figures/fig06_ladder.png)

*Figure 6. Contribution of successive clues against a riichi, a late open hand (seven or more discards) and an early open hand. (a) Share of the information of our model recovered as clues are added. On the right, the counting model of Section 4.1, the same model with the opponent's overall level of danger supplied, and three networks. (b) Deal-in rate of the tile rated safest among those not certain to be safe, on a logarithmic scale.*

Against a riichi, tile type alone recovers 16% of the information, tile type and suji together 43%, and kabe and visible copies raise the share to 60%. The number of remaining suji and of copies left for each pattern raises it to 70%, and the opponent's own discards and their order to 79%. All named clues together reach 83%. Against a late open hand the classical clues are considerably weaker: tile type, suji, kabe and visible copies reach 26%. The opponent's open melds raise the share to 36%, passed tiles to 45%, the number of remaining suji and of copies left for each pattern to 51%, and the opponent's discards and their order to 65%. All named clues together reach 67%.

On the same positions, the probabilities stated by our model carry more information than those derived from suji, kabe and visible copies, by 133 bits per 10,000 tiles against a riichi and by 240 against a late open hand. The measure is defined in Appendix C; the probabilities of every model were first calibrated by the same procedure on separate games. They also carry more than those of PXR, by 29 and 37 bits. PXR states the probability that a tile is among the waits of a tenpai hand; against open hands it was multiplied by the probability of tenpai that PXR states. When the task is reduced to ranking two tiles from the same hand, our model and PXR cannot be distinguished; the advantage that can be established lies in more accurate probabilities, and no difference was found in the ranking.

The implication for players concerns priorities. Against a riichi, the addition of suji raises the share from 16% to 43%, a larger step than any that follows in this order of learning. Against a late open hand, the classical clues recover only a quarter of what our model extracts, and attention is better directed to the opponent's open melds, to passed tiles and to the order of the discards.

**Choice without a safe tile.** Defence is simple while the hand contains a tile that is certain to be safe; reading is needed when it contains none. For positions with exactly one riichi and no safe tile in the hand, 28,891 in the Jade Room and 30,375 in the Throne Room, several methods each selected the tile that they considered safest, and the deal-in rates of the selections were counted. In the Jade Room, a selection by suji, kabe and visible copies alone has a deal-in rate of 3.13%. The addition of the number of remaining suji and of the five features of Table 9 lowers it to 2.58%, a reduction of 0.55 percentage points (0.31 to 0.79), and the selection of our model has a rate of 2.06%. In the Throne Room the three figures are 3.07%, 2.50% and 2.16%. The tiles that human players actually discarded at these moments have deal-in rates of 4.89% and 4.59%; the comparison is not like for like, because these players also had their own hands to consider. The clues of Sections 4.1 and 4.3 that can be counted at the table thus yield, without a neural network, between one half and somewhat more than six tenths of the improvement that our model achieves.

### 4.6 Automated search for rules

To determine whether informative clues remain unnamed, a program combined the public events of a hand into 14,152 candidate statements and ranked them, first by the readings of our model and then by the actual waits, in one set of games. From the statements at the top of the list, 18 rules were formulated (Table D18) and tested on other games. A single evaluation had been planned; after it, the program was found to treat concealed quads incorrectly, and the evaluation was repeated once with this corrected and with the rules and the predicted factors unchanged (Appendix C). After a correction for 14,152 comparisons, all 18 hold for the two rooms combined and 16 of them in each room separately. All 18 can be interpreted as statements about wait patterns. Seventeen correspond to clues of Table D19, and about half to rows of Table 7, clues for riichi and for open hands being counted separately. Apart from red fives and dora near the edge, two groups of rules deserve separate mention.

The factors given below compare the relative danger of tiles within the same hand; the calculation is described in Appendix C.

**Earlier discards and the last discard from the hand.** The two have opposite meanings. An earlier discard is here any discard of an open hand, drawn or from the hand, after which the hand has changed again. Tiles one or two ranks away from it have 0.81 times the danger indicated by the previously known clues (those that are also one or two ranks away from the last discard from the hand are left out), whereas tiles one or two ranks away from the last discard from the hand have 1.21 times and the suji of that discard 1.18 times. An earlier discard shows that the tiles around it are of no use. The last discard from the hand, in contrast, is often the one that made the hand tenpai: a player who discards the 6 from 2-4-6 waits for 3 with 2-4, and a player who discards the 6 from 4-4-6 retains a pair of 4s that may wait for a third. Against an open hand, the last discard from the hand should therefore be considered separately.

**Riichi declared with the tile just drawn.** Except on the first turn or after a quad since the previous discard, such a hand was already tenpai after its previous discard and did not declare riichi then. Tiles that others discarded between its last discard from the hand and the riichi, and on which it did not win, are therefore less likely to be waiting tiles, although a hand without a yaku could not have won on them; for number tiles, the danger is 0.46 times that indicated by the previously known clues. The suji of the declaration tile, in contrast, has 1.86 times the danger. A possible reason is that a player who draws the suji counterpart of the waiting tile declares riichi while discarding it, in the expectation that opponents will then regard the waiting tile as safe. The waits differ as well. Compared with otherwise similar hands that declare riichi with a tile from the hand, two-sided waits then occur less than 0.6 times as often and gukei waits 1.7 times as often. In direct counts, 61.5% of such riichi hands in the Jade Room and 59.2% in the Throne Room have a gukei wait, against 38.3% and 39.1% when the tile came from the hand.

Neither the named clues nor the counting model is exhaustive. Of what our network adds to a knowledge of the safe tiles and the general situation, the better of the two leaves about 15% unaccounted for against a riichi, and about one third against a late open hand. This remainder has not yet been expressed as explicit rules.

### 4.7 A public benchmark

RiichiLab (2026) is an open arena in which AI programs play each other and publish their games. From 4,000 of these games we extracted 56,381 positions in which a player has just drawn a tile, removed all information not visible to that player, and derived from the concealed hands, as the solution, whether each tile could be won on by each opponent. The games were played after the weights of PXR and Miai used here had been published, so that neither was trained on them. A model states the danger of each tile in the hand with respect to each opponent. The scoring program, which is included, calibrates the probabilities of every model by the same procedure on the games of the first day and scores them on the games of the following three days (Appendix C). It runs in seconds. Table 12 reports the results obtained so far.

*Table 12. Results on the public benchmark. Hands of opponents that are themselves versions of PXR or Miai are not scored.*

| | Riichi | Open hand, early | Open hand, late |
|---|---|---|---|
| **Information gained relative to suji, kabe and visible copies** (bits per 10,000 tiles, 99% interval) | | | |
| Our model | 115.6 (102.3 to 128.9) | 62.6 (53.5 to 71.6) | 244.2 (225.0 to 263.4) |
| PXR | 118.8 (101.9 to 135.8) | 63.0 (53.4 to 72.6) | 241.8 (220.3 to 263.2) |
| Miai | 107.1 (93.4 to 120.9) | 59.6 (51.0 to 68.3) | 237.8 (218.6 to 256.9) |
| **Rate at which a tile that deals in is rated more dangerous than one that does not, within the same hand** | | | |
| Suji, kabe and visible copies | 61.5% | 61.0% | 63.8% |
| Our model | 65.7% | 69.5% | 74.7% |
| PXR | 66.3% | 71.9% | 76.0% |
| Miai | 65.7% | 69.1% | 74.9% |

The parameters of our model were trained on human games only, without any games between programs (only the calibration curve uses those of the first day), whereas PXR began its training on earlier games of this arena. The two nevertheless obtain comparable scores, with PXR slightly ahead in the second measure. Patterns learned from human discards therefore transfer to the discards of programs, although the advantage of our model over PXR on human games (Section 4.5) does not appear here.

**The counting principle among programs.** The benchmark allows anyone to examine the principle of Section 4.1. We applied the wait-pattern counting model with its own parameters unchanged; all of them come from human games. As for every model, only the calibration curve was fitted, on the program games of the first day. The starting point is the simplest possible one, a single probability for all tiles that are not certain to be safe. From this point, the counting model recovers 84.6% (81.4 to 87.9) of the information that our model extracts against a riichi and 60.2% (56.6 to 63.8) against a late open hand. On human games, the shares from the same starting point are 85.7% (82.4 to 88.9) and 56.8% (53.7 to 60.3) (Table D14). The two shares in human games exceed those of Section 4.1 because the starting model there already knew the stage of the hand and the number of open melds. Against a riichi and against a late open hand alike, the principle thus holds for programs to much the same extent as for human players. It appears to describe mainly how hands are built, and not merely the habits of one group of players. Against an early open hand, for which no parameters had been fitted and no comparison with human games is available, the model recovers 38.7%. The parameters are part of the repository, and one command repeats the calculation.

---

## 5 The remaining seven dimensions

Sections 5.1 to 5.7 treat the remaining dimensions in turn. Each begins with the base rate, continues with the principal rules, their explanation and the conditions under which they hold, and ends with the practical implication and the issue that remains open. Section 5.8 adds an inference from one opponent to another, and Section 5.9 measures on a common scale how much can be read in each dimension. Appendix B defines the counts. Figure 7 contains one panel for each dimension. Unless stated otherwise, the figures refer to the Jade Room. Percentages for the Throne Room mostly lie within two percentage points of these; many of them are listed in Appendix D.

![Figure 7. Principal results for seven dimensions](figures/fig07_seven_dimensions.png)

*Figure 7. Principal results for the remaining seven dimensions, Jade Room. (a) Tenpai rate of hands with one open meld by the number of consecutive discards of the drawn tile; within each panel all values are converted to the same mix of discard numbers. (b) Expected cost of a discard against an open hand by the number of visible dora. (c) Claim rate for tiles that can bring the hand to tenpai, by the number of open melds and by whether the tile can be claimed only for a sequence or also for a triplet. (d) Share of the unseen copies of ranks 3 to 7 that are in the wall at the observer's ninth discard, by the number of neighbouring ranks discarded and by the number of opponents without a discard in the suit. (e) Share of held tiles discarded within five turns after a riichi. (f) Tenpai rate of players who discard a 4, 5 or 6 without suji after another player's riichi, by open melds, origin of the tile and discard number. (g) Danger of a second kind of tile before and after a first kind is known not to be a wait.*

### 5.1 Tenpai status

**Open melds, discard number and consecutive discards of the drawn tile.** The tenpai status of an open hand can be estimated from three facts: the number of open melds, the number of discards made, and the number of consecutive discards of the drawn tile (*tsumogiri*) since the last discard from the hand (*tedashi*). Table 13 combines them. With one open meld and fewer than six discards the tenpai rate is only 4 to 6%, whether or not the last discards were drawn tiles. After sixteen or more discards it is 29% immediately after a discard from the hand and 84% after five or more consecutive discards of the drawn tile. Hands with three or more open melds are mostly tenpai in any case, and the clue adds much less.

*Table 13. Tenpai rate of open hands by the number of open melds, the number of discards made and the number of drawn tiles discarded in succession. Tenpai refers to the shape of the hand alone, with or without a yaku and in furiten or not; the discard that follows a claim counts as one from the hand. Both rooms, second half of the data.*

| Open melds | Discards made | Last discard from the hand | 1 to 2 drawn tiles | 3 to 4 drawn tiles | 5 or more drawn tiles |
|---|---|---:|---:|---:|---:|
| One | 5 or fewer | 4% | 6% | 6% | — |
| One | 6 to 11 | 20% | 27% | 35% | 43% |
| One | 12 to 15 | 29% | 47% | 62% | 69% |
| One | 16 or more | 29% | 54% | 74% | 84% |
| Two | 5 or fewer | 18% | 20% | 18% | — |
| Two | 6 to 11 | 40% | 49% | 57% | 63% |
| Two | 12 to 15 | 46% | 65% | 75% | 80% |
| Two | 16 or more | 41% | 65% | 82% | 89% |
| Three or more | 5 or fewer | 56% | 56% | — | — |
| Three or more | 6 to 11 | 76% | 81% | 84% | 85% |
| Three or more | 12 to 15 | 75% | 86% | 91% | 92% |
| Three or more | 16 or more | 65% | 82% | 92% | 96% |

The table contains a further rule that is easily overlooked. The tenpai rate of players who discard drawn tiles mostly keeps rising as the hand proceeds. That of players who have just discarded from the hand rises only into the middle of the hand. From the sixteenth discard it no longer rises, and it falls from 46% to 41% with two open melds and from 75% to 65% with three or more. Late in the hand a tenpai hand seldom has a tile left to exchange; of the players who still discard from the hand, some are not yet tenpai and others have turned to defence.

A riichi by another player sharpens the signal. With one open meld and ten to twelve discards made, 33% of players are tenpai after a discard from the hand and 47% after four or more consecutive discards of the drawn tile if no riichi has been declared; if another player has declared riichi, the figures are 19% and 62%. A plausible explanation is that players who are not tenpai then begin to dismantle their hands, so that a discard from the hand often indicates retreat.

**Distance from tenpai.** From the sixth discard onwards, most open hands that are not yet tenpai lack only one step. While no player has declared riichi, 32.9% of the players with one open meld and nine to eleven discards are tenpai and 47.6% are one step away; with two open melds the figures are 53.8% and 40.4%. Of the players with a concealed hand and as many discards, only 6.5% are tenpai, but 54.0% are one step away (Table D34). Even an opponent who is judged not to be tenpai should therefore not be regarded as far from it.

**Discards from the hand since the last claim.** At the observer's ninth discard, a player with two open melds who has discarded nothing from the hand since the last claim, apart from the discard that must follow it, is tenpai in 54% of cases. After one further discard from the hand the rate is 40%, and after two or more 34%. With three open melds the three figures are 83%, 65% and 55%. The last claim is often the one that made the hand tenpai, after which no further change is needed, whereas continued discards from the hand show that it is still being arranged.

Discards before a claim are informative as well. Over all stages of the hand combined, players who had not discarded a drawn tile immediately before the claim (including those who had not yet discarded at all) are tenpai after it in 24.2% of cases, and players who had discarded five or more drawn tiles in succession in 66.6%. The two kinds of claim occur at very different times. If those of the first kind had the same composition as those of the second, by the ordinal number of the claim and the number of discards made before it, 51.4% of these players would be tenpai, and the difference would shrink from 42 to 15 percentage points. With the number of discards held fixed, the figures for a first claim are 33.8% and 40.9% after nine discards, 41.1% and 56.6% after twelve, and 46.3% and 84.5% after sixteen. The hands before the claim differ as well: 70.8% of the second group are already 1-shanten, against 29.4% of the first. Almost all of the additional tenpai hands are formed by the claim itself: of the players who claimed after five or more consecutive discards of the drawn tile, 62.6% advanced from 1-shanten to tenpai by the claim, and only 4.0% were tenpai both before and after it.

**Concealed hands without riichi.** Few of these hands are tenpai: 3.9% at the observer's ninth discard, 7.2% at the twelfth and 10.4% at the fifteenth. These counts include positions after another player's riichi, when many players are defending, and are therefore lower than those of Table D34. Consecutive discards of the drawn tile raise the rate here too, but only up to a point. At the fifteenth discard it is 6.8% after a discard from the hand, 12.9% after one drawn tile, 17.3% after two and 21.2% after four, and it falls to 16.0% after six or more. A concealed hand usually declares riichi when it becomes tenpai, and among players who discard drawn tiles for a long time without a declaration, a considerable part are probably defending and simply discard every safe tile that they draw.

Players who do not declare riichi when a concealed hand becomes tenpai mostly do not declare it before another player does. Of the players whose concealed hand becomes tenpai, 64% declare riichi at once. Of the others, only 21% declare it later, before another player's riichi. The share is higher the earlier the hand became tenpai: 37% up to the sixth discard and only 8% from the twelfth. Early in the hand, an opponent with a concealed hand may therefore declare riichi at any time; late in the hand, a concealed hand that is tenpai and has not been declared will mostly not be declared before another riichi.

**Discards of the drawn tile and superfluous tiles.** The discard of a useless tile just drawn does not show that the hand contains no other superfluous tile. When a tile already in the hand and the tile just drawn are equally useless, players discard the tile just drawn in 72% of cases; if this happens several times in succession, the share rises to 81% and 85% at the second and third time. This is why such discards carry almost no information early in the hand, when every hand still contains superfluous tiles. Only later, as these become fewer, does the discard of the drawn tile increasingly show that the hand no longer changes.

**Discarded tiles from 3 to 7.** Players usually discard terminals and honours first and tiles nearer the middle later, so that the number of tiles from 3 to 7 that a player has discarded also shows how far the hand has been arranged. In the middle of the hand, 13% of the players with one open meld are tenpai if they have discarded no such tile, 25% after one and 37% after two or three; four or more raise it only to 41% (Table D26). The reason is not merely that these players have made more discards. With the number of discards and the number of tiles in the wall held fixed, the tenpai rate still differs by 21.5 percentage points (20.3 to 22.7) between none and two to three. With three or more open melds most players are tenpai in any case, and the clue adds less: the rate is 71% if no such tile has been discarded and about 86% after two or more.

*Practical implication.* The number of consecutive discards of drawn tiles since the last discard from the hand is worth tracking, above all late in the hand and after a riichi; before the sixth discard it says almost nothing. That an opponent is probably tenpai does not, however, mean that the hand should be given up. In the matched replays of Section 7.4, with no player in riichi and one step from tenpai, pushing gains 286 points on average over stepping back (143 to 430) even when the opponent is tenpai with a probability above 60%; the decision depends on the danger of the tile to be discarded and on how many dora the opponent shows. *Open issue.* For open hands with seven or more discards, our model removes 18.3% of the uncertainty about tenpai status and PXR 16.8%. Most of it remains. Nearly half of the positions on which these figures were measured come from games that had also served to decide when the training of our model should stop.

### 5.2 Deal-in cost

**Type of opponent.** The payment depends first on whether the opponent has declared riichi or has an open hand, and on whether the opponent is the dealer. At the moment of riichi, the hand of a non-dealer is worth about 4,630 points on average on a win by ron and that of a dealer about 6,500, without ippatsu, ura dora and counters. The hand of a non-dealer who is tenpai with one open meld and no dora in it averages 3,307 points, counting only waiting tiles on which it can win by ron, which is clearly less than after a riichi.

**Visible dora.** The expected cost of a discard rises steeply with the number of dora visible in the open melds. In this section dora include red fives and are counted by the han that they add, so that a red five that is also indicated as a dora counts as two. Against a non-dealer it is 76 points per tile with no visible dora, 132 with one, 203 with two and 268 with three or more; against the dealer the figures are 127, 206, 329 and 436. These are averages over tenpai and noten hands and over every kind of tile that the opponent has not discarded and of which a copy is unseen, so that they include the probability of dealing in. The value of the hand alone, that is, of a tenpai hand that can win by ron (averaged first over those of its waiting tiles on which it can win), is 3,307, 4,453, 6,133 and 8,400 points for a non-dealer with one open meld and 0, 1, 2 and 3 or more visible dora, and 4,703, 4,832, 5,875 and 9,302 for a non-dealer with three or more open melds. The first two values of the second series differ by only about 3%. A possible explanation is that some players with three or more open melds and no visible dora have completed yaku of high value.

**Dora in view and the value of a riichi.** The value of a riichi lies in the concealed tiles, but it can be inferred indirectly: dora, red fives included, that are visible on the table or held by the observer are not in the hand of the riichi player. If the observer sees none, the riichi of a non-dealer is worth 5,105 points on average and reaches mangan in 23.7% of cases. With three or more on the table and two or more in the observer's own hand, the figures are 3,443 points and 6.9% (Table 14). The two rooms show the same change, and so do the riichi of dealers (Table D28).

*Table 14. Average value of a non-dealer's riichi in points, and in parentheses the share worth at least mangan, by the number of dora (red fives included) visible on the table, that is, among the discards and the open melds, and held by the observer. Values are those of a win by ron, averaged over the waiting tiles, without ippatsu, ura dora and counters; riichi hands in furiten are left out. Hands in which a quad had been declared before the riichi are left out. Jade Room, second half of the data.*

| Dora on the table | None held | 1 held | 2 or more held |
|---|---:|---:|---:|
| 0 | 5,105 (23.7%) | 4,820 (19.9%) | 4,435 (15.1%) |
| 1 | 4,837 (20.4%) | 4,536 (16.8%) | 4,195 (12.8%) |
| 2 | 4,494 (15.7%) | 4,183 (12.7%) | 3,870 (9.9%) |
| 3 or more | 4,142 (11.4%) | 3,795 (8.7%) | 3,443 (6.9%) |

**The manner of the riichi and its value.** The manner in which a riichi is declared also indicates its value (Table 15). A riichi declared with the tile just drawn is worth considerably more: for a non-dealer about 5,510 points on average, with 31.2% worth at least mangan, against about 4,580 points and 17.1% when the declaration tile comes from the hand. For non-dealers again, a riichi declared after another riichi is worth 700 points more on average than the first one, and a riichi from the twelfth discard about 870 points more than one within the first six. If the riichi player has previously discarded a dora, the value is lower by more than 500 points. A player who declares with the drawn tile had almost always been tenpai before (Section 4.6), and hands that were not declared at that time could more often win without a riichi: dealers and non-dealers combined, 65.4% of the hands declared with the drawn tile have another yaku on every waiting tile, against 52.5% of those declared with a tile from the hand. The higher value of riichi after another riichi or late in the hand may be due to the fact that hands of low value are then seldom declared.

*Table 15. Average value of a riichi in points and share worth at least mangan, by the manner of the declaration. At the moment of riichi, for a win by ron and with the definitions of Table 14; dora include red fives. Each feature is counted separately, without allowance for the others. The 99% intervals extend by at most 60 points and 0.8 percentage points to either side for non-dealers, and by at most 120 points and 1.2 percentage points for dealers. Jade Room, second half of the data.*

| Feature | Case | Non-dealer, average value | Non-dealer, mangan or more | Dealer, average value | Dealer, mangan or more |
|---|---|---:|---:|---:|---:|
| Discard number of the riichi | 1st to 6th | 4,245 | 14.1% | 6,035 | 12.3% |
|  | 7th to 11th | 4,607 | 17.3% | 6,453 | 14.6% |
|  | 12th or later | 5,114 | 23.2% | 7,058 | 19.3% |
| Declaration tile | from the hand | 4,583 | 17.1% | 6,417 | 14.4% |
|  | just drawn | 5,508 | 31.2% | 8,145 | 30.5% |
| Order | first riichi of the hand | 4,501 | 16.2% | 6,340 | 13.9% |
|  | after another riichi | 5,201 | 24.8% | 7,266 | 21.5% |
| Dora discarded before the riichi | none | 4,692 | 18.5% | 6,617 | 16.0% |
|  | one | 4,166 | 12.4% | 5,762 | 9.9% |
|  | two or more | 4,037 | 11.3% | 5,492 | 8.0% |

**Hand type and the discarded tile.** The suit of the open melds is informative too. A non-dealer with two open melds averages 5,117 points if both consist of number tiles of the same suit and 3,964 otherwise. With three or more open melds the averages are 7,528 points if all of them consist of number tiles of the same suit and 4,887 otherwise. The tile itself matters as well. When an open hand can win on several kinds of tile, a win on a dora is worth 2,401 points more on average than one on an ordinary tile, whereas a win on a neighbour of the dora differs from one on an ordinary tile by less than 100 points. Ordinary tiles exclude dora, their neighbours and any five whose red copy has not appeared.

**Predictability.** The predictability of the payment differs sharply between the two types of opponent. An estimate that always states the average for the same dealer status and number of open melds leaves a certain error. Against an open hand, PXR and Miai remove about four tenths of it, 41.3% and 42.3%, a difference too small to rank them. Against a riichi they remove 11.0% and 5.1%. The error is the squared error of the logarithm of the payment (Appendix C). Much of the value of an open hand is visible on the table, whereas the value of a riichi is concealed. Ippatsu and ura dora are not included in this error. Whether ippatsu is still possible can be seen at the table, but the ura dora cannot be known in advance, and the payment actually due is therefore still harder to predict. Consider, in the Jade Room, riichi hands of a non-dealer that won by a discard and were worth two han before ippatsu and ura dora. Without ippatsu, they are worth 2,494 points on average before ura dora are counted, and the payment actually made averages 3,598. With ippatsu, the two figures are 2,476 and 6,032.

*Practical implication.* A considerable part of the payment to an open hand can be read from the table, above all from the visible dora and the suit of the melds. Against a riichi, the estimate can be lowered as more dora are visible or held, and should be raised for a riichi declared with the tile just drawn, after another riichi, or late in the hand; these features often occur together, and the differences in Table 15 cannot be added up. Ippatsu and ura dora raise the actual payment further, above all in the ippatsu turn. The discard of a dora often carries two costs: against a riichi it is more dangerous than other tiles of its class (Table 9), and against an open hand it costs over two thousand points more on average when it deals in. *Open issue.* Our model does not yet estimate payments.

### 5.3 Claim probability

**The first open meld.** A player who has already made a claim claims far more readily than a player with a concealed hand. Consider players who are not yet tenpai and whom the discarded tile would make tenpai. When they can claim it only for a sequence, 18.8% of the players with a concealed hand do so, and 80.9% of those with one open meld. When they can claim it for a triplet (some of them also for a sequence), the figures are 31.1% and 84.6%. With two open melds the rates, 82.6% and 86.4%, are hardly higher. The same difference is found one step earlier. When a claim would advance the hand without making it tenpai, players with a concealed hand claim in 10% of the cases in which only a sequence is possible and in 25% of those in which a triplet is, and players with one open meld in 62% and 73% (Table D3).

**The shape used for the claim.** The readiness to claim a sequence depends strongly on the two tiles used for it. Table 16 is restricted to hands that can claim the tile in one way only. When the claim brings a concealed hand one step closer to tenpai without reaching it, it is made in 15.6% of cases with a closed shape, in 10.7% with an edge shape and in only 7.3% with a two-sided shape. The difference is largest early in the hand: the rate for a closed shape is 2.9 times that for a two-sided one up to the sixth discard, 1.9 times from the seventh to the twelfth and 1.2 times thereafter (Table D27); for open hands it is only 1.1 to 1.2 times at every stage. The two shapes are not equally valuable. In a sample of hands, a claim with a two-sided shape reduces the tile acceptance by 15.3 tiles on average and a claim with a closed shape by 11.5, and in 28% of the latter cases a hand that would otherwise have had to retain a *gukei* shape no longer has to do so. A discard that fits a closed shape of the opponent is therefore more likely to be claimed, and a claim with a two-sided shape indicates that the player values speed.

*Table 16. Share of possible claims for a sequence that are made (%), by the shape used, the effect of the claim and the state of the hand. Hands that can claim the tile in one way only, both rooms, second half of the data.*

| Hand | Effect of the claim | Closed shape | Edge shape | Two-sided shape |
|---|---|---:|---:|---:|
| Concealed | Tenpai | 26.0 | 18.2 | 16.0 |
| Concealed | One step, not yet tenpai | 15.6 | 10.7 | 7.3 |
| Open | Tenpai | 87.2 | 83.9 | 79.8 |
| Open | One step, not yet tenpai | 69.2 | 65.9 | 56.7 |

**The share of discards that are claimed.** For the player who discards, the more direct question is how likely a tile is to be claimed. Table 17 covers 19.05 million discards made without any riichi. Number tiles from 2 to 8 are claimed in 4 to 6% of cases on average. While all opponents have concealed hands, number tiles are rarely claimed early and more often later in the hand. As soon as one opponent has an open meld, the early share of number tiles other than dora is more than twice as high. From the twelfth discard this difference has disappeared, and tiles from 2 to 8 are even claimed slightly less often, possibly because many of the open hands are tenpai by then. The tiles claimed most often are dragons and the round wind of which no copy is visible, and the later such a tile is discarded, the more often it is claimed: 11.6% up to the sixth discard and 29.3% from the twelfth, if all opponents have concealed hands. A player who holds a single value honour has usually discarded it early, so that a value honour which nobody has discarded late in the hand is often held as a pair. Once one copy is visible the share falls sharply, to 1.6% up to the sixth discard.

*Table 17. Share of discards that are claimed (%), by kind of tile, discard number and presence of an opponent with an open hand. Claims for a sequence, a triplet or a quad; no riichi on the table, discards that no player won on. The seat winds exclude the round wind, and dora are listed separately and excluded from the other rows. The 99% intervals extend by less than 1 percentage point to either side for number tiles, by at most 1.1 for honours up to the eleventh discard, and by at most 3.2 for honours from the twelfth. Jade Room, second half of the data.*

| Tile discarded | 1st to 6th discard | 7th to 11th | 12th or later | 1st to 6th, open hand present | 7th to 11th, open hand present | 12th or later, open hand present |
|---|---:|---:|---:|---:|---:|---:|
| Dragons and round wind, none visible | 11.6 | 24.8 | 29.3 | 17.5 | 29.4 | 31.9 |
| Dragons and round wind, one visible | 1.6 | 3.5 | 7.0 | 1.6 | 3.3 | 5.5 |
| Seat wind of an opponent, none visible | 4.2 | 10.7 | 14.3 | 10.4 | 16.6 | 19.2 |
| Own seat wind, none visible | 2.1 | 3.4 | 9.0 | 7.7 | 10.3 | 11.3 |
| 1, 9 | 0.9 | 1.1 | 2.0 | 3.8 | 2.8 | 2.1 |
| 2, 8 | 2.4 | 3.6 | 5.9 | 6.8 | 6.1 | 5.0 |
| 3, 7 | 3.8 | 5.1 | 7.5 | 9.0 | 8.2 | 6.6 |
| 4, 5, 6 | 3.4 | 5.3 | 8.6 | 8.9 | 8.7 | 7.5 |
| Dora (number tile) | 8.3 | 10.9 | 11.9 | 13.2 | 12.8 | 9.8 |

**Kind of tile.** Whether a tile can be claimed depends on the opponent's hand. Tiles of the suit of a one-suit hand are especially likely to help its owner: counted as if this opponent were the next player, who may also claim a sequence, about one in ten of them would bring the player to tenpai if claimed, compared with about three in a hundred tiles for players who show no sign of such a hand. If the discarded tile is a dora, the claim rate for a sequence is 12.8 percentage points higher under otherwise equal conditions. A frequency table over a few public facts (the type of claim, the number of open melds, the stage of the hand, the kind of tile, its visible copies and the signs of the hand type) removes 25.0% of the uncertainty about whether a player who can claim a tile will do so.

**The cost of a claimed tile.** How much a player loses when the discarded tile is claimed has to be measured by matched replays. We took 23,273 claims for a sequence or a triplet that players had actually made before they were tenpai and played each hand to its end twice on the same wall, once with the claim and once without (Section 7.4). If the claim makes the opponent tenpai, it costs the discarder 292 points on average (169 to 415), compared with letting the tile pass. Concealed and open opponents hardly differ (296 and 288 points), nor do the two rooms (283 and 301). If the opponent's melds, this claim included, show two or more dora, the loss rises to 823 points (195 to 1,452). If the claim only brings the opponent one step closer, the discarder loses 37 points on average, and the 99% interval includes zero; claims that do not advance the hand show no cost either. The gain of the opponent is far more distinct. A claim that makes the hand tenpai is worth 650 points to the claimant and raises the win rate by 15 percentage points. The other two players together lose 294 points (the four results do not add up to zero because of the riichi bets on the table), so that the discarder bears about twice as much as each of them.

The average loss of 292 points, multiplied by the share of discards that make an opponent tenpai, gives an estimate of the average cost of a discard that arises from helping an opponent. It is highest for dragons and the round wind of which no copy is visible, from the twelfth discard: when an opponent has an open hand, 19.1% of these discards make an opponent tenpai, and the average cost is 56 points. For number tiles from 2 to 8, dora excluded, it stays below 14 points at every stage, with or without an open hand on the table. The uniform loss of 292 points per claim makes these figures an indication of magnitude only. The same holds for a comparison with the expected cost of dealing in of Table D2, 76 to 436 points, which refers to other moments and other tiles.

*Practical implication.* After the first claim, an opponent will mostly claim every tile that advances the hand. On average, however, this cost is below 14 points for a number tile from 2 to 8, which is seldom a reason to withhold it. Three situations deserve special consideration: a value honour of which no copy has appeared, discarded late in the hand; an opponent who already shows two or more dora; and a tile of the suit that the player on the right appears to be collecting. *Open issue.* All later decisions in the replays are made by PXR; human players may play differently once they are tenpai, and the cost may differ accordingly. How this cost should be weighed against the loss to one's own hand has not been measured.

### 5.4 Wall content

**Base rate.** An unseen copy of a tile is either in the wall or in the hand of an opponent. The wall shrinks as the hand proceeds, and so does the share of unseen copies that it contains. At the observer's ninth discard, 53.8% of the copies of 1 and 9 are in the wall, the dead wall included, if no copy is visible on the table or in the observer's hand, but only 47.2% of the copies of 5; the other ranks lie between them. Tiles near the middle are useful to every player and are therefore retained more often.

**Tiles that have been discarded.** Once a copy has been discarded by another player, the remaining copies are more likely to be in the wall, and this holds above all for honours. At the ninth discard, 78.2% of the unseen copies of a dragon are in the wall if one copy is visible, and 92.5% if two are; for the 5 the figures are 54.1% and 58.4% (Table 18). Honours form only pairs and triplets. A player who holds one has usually discarded it early, and a player who holds two sometimes claims the third, so that few copies remain in the opponents' hands. Number tiles also combine with their neighbours, and the discard of one copy reveals much less about the others.

*Table 18. Share of unseen copies that are in the wall (%) at the observer's ninth discard, by kind of tile and number of copies visible on the table. The observer holds no copy, and all visible copies were discarded by other players, in the last column by two different opponents. Jade Room, second half of the data.*

| Tile | None visible | One visible | Two visible |
|---|---:|---:|---:|
| 1, 9 | 53.8 | 66.5 | 78.8 |
| 2, 8 | 50.0 | 60.3 | 68.8 |
| 3, 7 | 48.6 | 55.7 | 60.1 |
| 4, 6 | 47.8 | 54.6 | 59.0 |
| 5 | 47.2 | 54.1 | 58.4 |
| Dragons | 53.1 | 78.2 | 92.5 |
| Non-value winds | 56.0 | 74.9 | 90.0 |

**Discarded neighbours.** For number tiles the neighbouring ranks are decisive. Consider again the observer's ninth discard and a tile of rank 3 to 7 with unseen copies, in a suit from which all three opponents have discarded. If none of the four neighbouring ranks (two on either side) has been discarded by an opponent, 42.8% of the unseen copies are in the wall. If all four have been discarded, the share is 64.1%. The intermediate values rise evenly: 48%, 54% and 59%. The five values for the Throne Room agree with these to within 0.2 percentage points. When two of the opponents have discarded no tile of the suit, the effect falls from 21 to 9 percentage points (Table D4), since such players may be collecting it.

This result is the principle of Section 4 viewed from the other side. A 5 is retained because it combines with 3, 4, 6 or 7. A player who has discarded several of these has less use for a 5 and is therefore less likely to hold one.

**Predictability.** Compared with simple averages, our model reduces the squared error in the number of copies left in the wall by 16.4%, and PXR by 13.4%, on the positions used in Section 5.1, which slightly favour our model for the reason given there. Section 6.4 will show that, at a table where the limit can be computed, the wall is read almost as well as possible in the early part of the hand.

*Practical implication.* When a wait is chosen, equal numbers of unseen copies do not imply equal chances of drawing one. For a wait on 3 to 7, the remaining copies are the more likely to be in the wall the more of the neighbouring tiles have been discarded. For a pair wait on an honour, one visible copy makes a win more likely although it leaves one waiting tile fewer, mainly because the two remaining copies are released more readily by opponents (Section 5.5). Section 7.4 tests the difference by matched replays: of two waits with equal numbers of unseen tiles and similar values, the one that our model expects to have more copies in the wall gains 381 points on average over the other (232 to 529). The number of discarded neighbours alone is not sufficient, however, because copies that remain in the wall cannot be released by the other players. It is better to consider the wall and the other players together, as Table 19 in Section 5.5 does. *Open issue.* How much further the wall can be read in human games is unknown.

### 5.5 Release probability

**Rates of release.** After a riichi, the tiles most likely to be released are honours that are already visible on the table but not yet safe, followed by safe tiles. We started from the tiles held immediately before a player's first discard after another player's riichi and counted whether each kind was discarded within five discards, this one included; dora are treated separately. Of the honours with a visible copy, 79.3% are, and of the tiles that are safe against the riichi, 61.3%. An honour with a visible copy is close to safe and useless to most hands, whereas a safe tile may be retained as a reserve or may be part of a group.

The remaining categories follow in this order: honours without a visible copy 51%, suji tiles 34%, 1, 2, 8 and 9 without suji 28%, 3 and 7 without suji 15%, and 4, 5 and 6 without suji 11.4% (Table D5). If the tile is a dora, each of these five values falls by half or more, to 17%, 12%, 11%, 6% and 5.0%.

Without a riichi, honours are discarded first, and number tiles later the closer they are to the middle. Measured from the fourth, seventh, tenth and thirteenth discard of the dealer (Appendix B), within five turns 51% of value honours are discarded, 39% of 1s and 9s, 27% of 2s and 8s, 19% of 3s and 7s, 15% of middle tiles and 6% of middle dora (Table D6). Some hands end within the five turns. Throughout this section these are treated as censored observations, and the rates are obtained with the Kaplan–Meier estimator of survival analysis (Kaplan & Meier, 1958). They refer to a hand that continues throughout, and they presuppose that, within a class of tiles, those lost from observation by an early end of the hand would have been discarded at the same rate as those still observed. The shares counted directly are lower, for example, after a riichi, 69.9% for honours with a visible copy and 51.3% for safe tiles.

**The fate of a waiting tile after a riichi.** The content of the wall and the release probability together determine how soon a copy of a waiting tile appears. The moment at which a riichi is accepted is taken as the starting point. For every copy that is neither on the table nor in the hand of the riichi player, we determined whether it appears within the next five turns, that is, whether the riichi player draws it or another player discards it. Kinds for which the riichi player was waiting were excluded, because their appearance ends the hand; the other tiles of the same class serve as an approximate substitute for the waiting tiles, and the difference between the two is given below. Table 19 gives the result.

*Table 19. Probability that an unseen copy appears within five turns after a riichi (%), by the safety of the tile against the riichi player. Only kinds for which the riichi player was not waiting are counted. Suji is determined by the riichi player's own discards. Jade Room, second half of the data; the last column refers to the Throne Room. Hands that end earlier are corrected by the Kaplan–Meier estimator, so that the figures refer to a hand that continues throughout.*

| Tile | In the wall at the riichi | Drawn by the riichi player | Discarded by others | Total | Total, Throne Room |
|---|---:|---:|---:|---:|---:|
| Honour, none visible | 59.2 | 5.1 | 25.6 | 30.7 | 30.5 |
| Honour, 1 visible | 76.7 | 7.0 | 29.8 | 36.8 | 36.0 |
| Honour, 2 visible | 89.5 | 8.7 | 31.1 | 39.8 | 39.1 |
| 1, 9 with suji | 63.9 | 6.3 | 31.4 | 37.7 | 38.2 |
| 2, 8 with suji | 55.2 | 5.5 | 22.6 | 28.1 | 27.5 |
| 3, 7 with suji | 50.9 | 5.2 | 16.9 | 22.1 | 21.7 |
| 4, 5, 6 with suji on both sides | 47.1 | 5.2 | 14.9 | 20.1 | 21.1 |
| 1, 9 without suji | 66.2 | 6.0 | 19.5 | 25.5 | 25.0 |
| 2, 8 without suji | 57.3 | 5.3 | 13.1 | 18.4 | 18.3 |
| 3, 7 without suji | 53.2 | 5.0 | 9.4 | 14.4 | 14.5 |
| 4, 5, 6 with suji on one side | 49.8 | 5.0 | 8.8 | 13.7 | 14.0 |
| 4, 5, 6 without suji | 52.4 | 4.8 | 6.4 | 11.2 | 11.2 |
| Dora (number tile) | 49.2 | 4.7 | 5.1 | 9.8 | 10.5 |

The classes differ widely. A copy of a 1 or 9 with suji appears within five turns in 37.7% of cases, a copy of a 4, 5 or 6 without suji in only 11.2%, less than one third as often. The difference is due to the other players: the probability of drawing the copy lies between 4.7 and 8.7% for every class, whereas the probability that another player discards it ranges from 5 to 31%. Each remaining copy of an honour is also easier to obtain once one or two copies are visible than when none is.

The actual waiting tiles were counted as well. Under otherwise equal conditions, the probability that at least one copy of an actual waiting tile appears within five turns is 2.5 percentage points lower than for other number tiles of the same class (3.1 in the Throne Room), and the whole deficit is due to fewer discards by the other players. One possible explanation is their reading: although the wait is hidden, they retain some of the waiting tiles. The clues in the discards may also differ between the waiting tiles and other tiles of the same class; the two explanations were not separated.

**A comparison of complete waits.** For the choice of a wait, the wait has to be considered as a whole. We took the first riichi of every hand in the second half of the data, provided that the declarer was not in furiten and no quad had been declared before, about 4.34 million in the two rooms together, and classified them by the form of the wait, its suji and the number of unseen waiting tiles. Table 20 lists the 24 classes without a dora among the waiting tiles, about 1.44 million riichi hands in all, and gives for each the probability that a waiting tile appears within five turns and the final win rate. Since different waits are declared at different stages of the hand, the figures of each room are converted to the mix of three stages (1st to 6th, 7th to 11th and 12th or later discard) at which riichi is declared in that room.

*Table 20. Appearance of a waiting tile and win rate after a riichi (%), by the form of the wait. The first riichi of each hand; no waiting tile is a dora. A waiting tile appears if at least one copy is drawn by the riichi player or discarded by another player within five turns, corrected for hands that end earlier or in which a quad is declared later (Kaplan–Meier); the win rate refers to the final outcome of the hand and is not corrected in this way. The last two columns refer to the Throne Room, the others to the Jade Room. The 99% intervals extend by at most 3.4 percentage points to either side, and by 3.8 in the row for an honour with two visible copies.*

| Wait | Unseen tiles | Appears within five turns | Drawn | Discarded by others | Win rate | Within five turns, Throne Room | Win rate, Throne Room |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three or more kinds | 11 | 67.5 | 33.8 | 33.7 | 75.9 | 66.9 | 73.9 |
| Three or more kinds | 9 | 65.7 | 31.7 | 34.0 | 71.8 | 63.7 | 69.9 |
| Two-sided, 1-4 or 6-9 without suji | 8 | 60.3 | 27.5 | 32.8 | 68.5 | 58.5 | 66.2 |
| Two-sided, 2-5 or 5-8 without suji | 8 | 53.1 | 28.9 | 24.2 | 62.5 | 51.8 | 61.0 |
| Two-sided, 3-6 or 4-7 without suji | 8 | 50.1 | 29.3 | 20.9 | 60.4 | 49.6 | 59.3 |
| Two-sided, 3-6 or 4-7 without suji | 6 | 45.8 | 24.8 | 21.0 | 53.0 | 44.6 | 51.5 |
| Two-sided, 3-6 or 4-7 without suji | 4 | 39.2 | 19.5 | 19.7 | 42.7 | 37.0 | 41.6 |
| Extended pair wait (*nobetan*), e.g. 2-3-4-5 | 6 | 45.0 | 23.6 | 21.4 | 55.0 | 44.9 | 54.8 |
| Triplet wait, two honours | 4 | 61.1 | 17.5 | 43.6 | 66.1 | 56.6 | 61.2 |
| Triplet wait, one honour | 4 | 53.9 | 17.2 | 36.7 | 60.8 | 53.5 | 59.9 |
| Triplet wait, two number tiles | 4 | 43.3 | 17.4 | 25.9 | 52.3 | 43.1 | 51.8 |
| Closed, 2 or 8 with suji | 4 | 55.9 | 13.7 | 42.2 | 60.9 | 51.5 | 56.9 |
| Closed, 3 or 7 with suji | 4 | 46.4 | 14.9 | 31.5 | 54.1 | 46.2 | 52.8 |
| Closed, 4, 5 or 6 with suji on both sides | 4 | 45.4 | 15.0 | 30.4 | 51.0 | 44.7 | 51.4 |
| Closed, 2 or 8 without suji | 4 | 38.0 | 16.8 | 21.1 | 46.9 | 36.7 | 45.9 |
| Closed, 3 or 7 without suji | 4 | 33.3 | 16.9 | 16.4 | 43.0 | 32.7 | 42.1 |
| Closed, 4, 5 or 6 without suji | 4 | 27.9 | 17.1 | 10.8 | 37.1 | 27.3 | 36.5 |
| Edge, 3 or 7 with suji | 4 | 48.3 | 15.1 | 33.2 | 54.9 | 47.3 | 53.4 |
| Edge, 3 or 7 without suji | 4 | 33.6 | 16.6 | 17.0 | 43.0 | 34.3 | 43.6 |
| Pair wait, honour, none visible | 3 | 48.2 | 12.6 | 35.6 | 52.9 | 48.3 | 53.1 |
| Pair wait, honour, 1 visible | 2 | 55.4 | 13.3 | 42.1 | 61.7 | 52.9 | 58.5 |
| Pair wait, honour, 2 visible | 1 | 40.0 | 8.6 | 31.4 | 48.5 | 38.9 | 46.9 |
| Pair wait, 1 or 9 with suji | 3 | 59.6 | 11.8 | 47.8 | 62.4 | 56.9 | 62.2 |
| Pair wait, 1 or 9 without suji | 3 | 45.4 | 13.5 | 32.0 | 52.6 | 45.5 | 52.4 |

![Figure 8. Comparison of complete waits after a riichi](figures/fig08_waits.png)

*Figure 8. Comparison of complete waits after a riichi, Jade Room. The bars give the probability that a waiting tile appears within five turns, the dark part for tiles drawn and the light part for tiles discarded by others, with 99% intervals and corrected for hands that end earlier (Kaplan–Meier). The diamonds give the final win rate, which is not corrected in this way, so that the two should not be subtracted. The number of unseen waiting tiles is stated in parentheses. The rows consist of different hands, and their values are not taken into account. The figures are those of Table 20.*

Figure 8 shows three things. First, the number of copies alone does not suffice to judge a wait. Among closed waits with four tiles and on the same rank, the final win rate with suji exceeds that without suji by 11 to 14 percentage points: 60.9% against 46.9% for a 2 or 8, 54.1% against 43.0% for a 3 or 7, and 51.0% against 37.1% for a 4, 5 or 6. For comparison, a reduction from eight unseen tiles to four lowers the win rate of a two-sided wait on 3-6 or 4-7 without suji by 18 points. In the Jade Room, several waits with far fewer but safer tiles therefore do at least as well in both respects as the two-sided wait on 3-6 or 4-7 without suji with eight tiles, for which a waiting tile appears within five turns in 50.1% of cases and the final win rate is 60.4%: 55.9% and 60.9% for a closed wait on a 2 or 8 with suji (four tiles), 59.6% and 62.4% for a pair wait on a 1 or 9 with suji (three), and 55.4% and 61.7% for a pair wait on an honour of which one copy is visible (two). The two-sided wait depends mainly on the player's own draws, which supply the tile in 29.3% of cases, against 20.9% for the discards of others. For the other three the relation is reversed: less than 14% come from the draw and more than 42% from the other players. In the Throne Room, a waiting tile likewise appears more often for these three waits than for the two-sided wait, and their final win rates of 56.9%, 62.2% and 58.5% lie within 3 percentage points of its 59.3%.

Second, for a wait of the same form, both probabilities fall with the number of tiles, but less than in proportion. When the unseen tiles of a two-sided wait on 3-6 or 4-7 fall from eight to four, the probability of an appearance within five turns falls from 50.1% to 39.2%, by about one fifth, and the final win rate from 60.4% to 42.7%, by about three tenths. Two reasons are possible. When many tiles are left, several of them often appear in the same hand, whereas the count asks only whether one appears; and a tile of which several copies have been discarded is of less use to the other players, who release the remaining ones more readily.

Third, among pair waits on honours, those with exactly one visible copy show the highest rate of appearance and the highest win rate. Only two waiting tiles are then left; an honour of which none is visible has three, but its figures are only 48.2% and 52.9%. An honour that has not appeared may be held as a pair by another player or withheld with care. The situation is entirely different if the waiting tile is a dora. Without conversion of the discard numbers, the probability of an appearance within five turns falls from 51.5% to 24.6% for a pair wait on an honour of which no copy is visible, and from 55.7% to 26.6% for a closed wait on a 2 or 8 with suji.

The comparison concerns only the chance of a win and does not take the value of the hands into account. It also compares different hands, declared in different positions, and therefore shows how the waits usually fare. Which of two waits should be chosen with a given hand has to be tested by matched replays (Section 7.4). Table D29 gives further figures for single kinds of tile, by turn and by the number of unseen copies.

*Practical implication.* When a wait is to be chosen, the totals of Table 19, added over all unseen copies of the waiting tiles, give the average number of copies that appear within five turns if the hand continues (slightly fewer for actual waiting tiles, as noted above). For example, the eight tiles of a two-sided wait on 3-6 without suji add up to about 1.0 tile (4 × 14.4% plus 4 × 11.2%), whereas the four tiles of a closed wait on a 2 with suji add up to 1.1 (4 × 28.1%). Such a sum compares only the chance that waiting tiles appear; it is an average number of tiles, not the probability of a win. The two-sided wait may add *pinfu* and is completed by the player's own draw twice as often, so that the sum is suited mainly to a choice between waits of similar number and value (Section 7.4). Waits on honours and suji tiles depend mainly on the discards of the other players. A wait on a dora number tile has the smallest chance: each copy appears within five turns in only 9.8% of cases, about half of them drawn and half discarded by others. *Open issue.* The figures are averages over all players, and their dependence on the score situation is unknown.

### 5.6 Push/fold stance

**Base rate.** After another player's riichi, 14.4% of the discards of players who have not declared riichi are made with a tenpai hand. The share is 5.0% for concealed hands, 29.2% for hands with one open meld and 55.3% for hands with two or more. The tile with which a chasing riichi is declared is not counted, here or in the tenpai rates below, because the declaration itself shows that the hand is tenpai. Of the tiles discarded, 63% are safe against the riichi, 9% are honours already visible, and 18% are number tiles without suji and unsafe dora, taken together. Most discards at this stage are thus safe tiles, but more than half of the players with two or more open melds are tenpai and still require attention. This section measures the push/fold stance by the tenpai rate. A player who discards a safe tile may be tenpai, and one who is not tenpai may still be attacking; the intention itself cannot be observed.

**The hand and the choice between attack and defence.** The stance of a player can be read from the discards because the choice depends on the distance of the hand from tenpai. Table 21 shows the first tile that the other players discard after the first riichi of a hand, for players who hold at least one safe tile. Of the open hands that were tenpai at the riichi, 32.8% discard a number tile without suji, against 15.3% of those one step away, 7.2% of those two steps away and 4.0% of the others. Concealed hands behave in the same way, and 16.9% of those that were tenpai declare a chasing riichi at once. Conversely, among players who are tenpai and hold a safe tile, more than four in ten discard one, either because it happens to be useless or because they give up the attack. A single safe discard therefore does not show that an opponent is not tenpai; its origin and the following discards have to be considered.

*Table 21. First discard of the other players after the first riichi of a hand (%), for players who hold a safe tile, by the distance of the hand from tenpai at the riichi. Only discards after a draw; suji is determined by the safe tiles, on both sides for a 4, 5 or 6; tiles discarded with a chasing riichi are not included in the other columns. The 99% intervals extend by at most 1.7 percentage points to either side. Jade Room, 416,565 discards in the second half of the data.*

| Hand | Distance from tenpai at the riichi | Safe tile | Honour | Suji tile | Number tile without suji | Chasing riichi |
|---|---|---:|---:|---:|---:|---:|
| Concealed | Tenpai | 41.5 | 12.0 | 6.8 | 22.9 | 16.9 |
| Concealed | One step | 57.0 | 16.2 | 6.1 | 13.7 | 7.0 |
| Concealed | Two steps | 70.5 | 16.9 | 4.6 | 8.0 | — |
| Concealed | Three or more | 76.1 | 17.0 | 2.3 | 4.5 | — |
| Open | Tenpai | 47.2 | 12.2 | 7.8 | 32.8 | — |
| Open | One step | 62.7 | 16.2 | 5.8 | 15.3 | — |
| Open | Two steps | 70.6 | 18.3 | 3.9 | 7.2 | — |
| Open | Three or more | 73.1 | 20.7 | 2.3 | 4.0 | — |

**Origin and danger of the discard.** After a riichi, a player who discards a safe tile from the hand is usually not tenpai. Between the tenth and the twelfth discard, only 1.6% of such players with a concealed hand are tenpai, 9.1% of those with one open meld and 21.8% of those with two or more. If the safe tile was the one just drawn, the figures are 5.8%, 33.2% and 58.7%.

For dangerous tiles the tenpai rate depends strongly on whether the hand is open (Figure 7f, Table D7). Consider a 4, 5 or 6 without suji. With an open hand, the drawn tile is the stronger indication at every stage: between the tenth and the twelfth discard, 70.7% of the players with one open meld are tenpai after discarding such a tile directly from the draw, and 50.6% after discarding it from the hand. With a concealed hand the rates are far lower, and the drawn tile is the stronger indication from the tenth discard onwards: the figures are 23.1% and 18.3% between the tenth and the twelfth discard, and 42.0% and 28.3% from the thirteenth. Before the tenth discard the two do not differ clearly. A plausible explanation for the low rates is that a concealed hand usually declares riichi when it becomes tenpai. A player with a concealed hand who discards a dangerous tile without declaring riichi is therefore mostly still short of tenpai. An open hand cannot declare riichi, so that a run of discarded drawn tiles is more likely to mean that it has nothing left to change. The number of discards since the riichi that were not safe against it is a further indication: with one open meld, 14.6% of the players who have discarded none are tenpai, 25.8% of those who have discarded one and 37.4% of those who have discarded two or more (Table D8).

**All discards since the riichi.** Two observations combined give a sharper result. A player with one open meld who has discarded nothing from the hand since the riichi, apart from the discard that must follow a claim, and who has discarded at least two tiles that were not safe against the riichi, is tenpai in 74% of cases. A player with one open meld who has discarded two or more tiles from the hand since the riichi, and nothing but safe tiles in that time, is tenpai in 5%. The first figure increases with the discard number, from about one half between the seventh and the ninth discard to more than eight in ten from the thirteenth (Table D17). The deal-in rates differ even more. A tile that is not certain to be safe against this player deals in at a rate of 6.4% in the first case and of 0.3% in the second. After a riichi, attention to the riichi player alone is therefore insufficient, but not every open hand requires defence; the discards since the riichi show which ones do.

**The changed meaning of discards.** The clues of Section 4 that derive from discards presuppose that players discard in order to build their hands. A player who has turned to defence selects discards mainly for their safety, with little regard to the shape of the hand, and the meaning of the same clue changes. Table 22 compares the share of hands that still contain a neighbouring tile after a discard from the hand. Without a riichi, a discard from the hand shows which tiles a player is not using: players who have discarded a 5 hold a 4 less often than other players at the same turn, by 17.0 percentage points. After another player's riichi, once the ippatsu turn has passed, a 5 that was safe against the riichi lowers the share by only 2.0 percentage points, and the relation has almost vanished. For the 1 the sign is reversed: without a riichi, the share of hands with a 2 is 9.2 percentage points lower, whereas after the discard of a safe 1 against a riichi it is 9.2 percentage points higher. The change is not confined to defensive discards. After the discard of a 5 that was not safe against the riichi, the share of hands with a 4 is lower by 6.1 percentage points, so that the clue has lost almost two thirds of its value here. Before a discard is used as evidence about a hand, it must therefore be established whether it was made before or after another player's riichi.

*Table 22. Share of hands that contain a neighbouring tile after a discard from the hand, compared with all discards at the same turn and with the same number of open melds (percentage points). Riichi denotes exactly one riichi by another player after the ippatsu turn. Tiles with which a riichi is declared are included. Both rooms, second half of the data.*

| Discard | Neighbour | No riichi | Riichi, safe discard | Riichi, unsafe discard |
|---|---|---:|---:|---:|
| 1 | 2 | −9.2 | +9.2 | +4.6 |
| 1 | 3 | −9.0 | +7.4 | +6.5 |
| 3 | 2 | −10.7 | +3.1 | −5.4 |
| 3 | 4 | −18.5 | −1.0 | −6.1 |
| 4 | 3 | −15.2 | −1.4 | −7.7 |
| 4 | 5 | −18.7 | −3.1 | −8.0 |
| 5 | 4 | −17.0 | −2.0 | −6.1 |
| 5 | 6 | −17.4 | −2.2 | −6.8 |

**Predictability.** After another player's riichi, six public facts already remove 35.3% of the uncertainty about whether a player who has not declared riichi is tenpai: the safety of the discard, whether it was the drawn tile, the number of unsafe tiles already discarded, the number of open melds, whether one of them was completed after the riichi, and the discard number. The figure comes from a frequency table over these six facts, estimated on one half of the games and tested on the other. The sample differs from the open hands with seven or more discards in Section 5.1, so that the two percentages cannot be compared.

*Practical implication.* After a riichi, the players who have not declared one also require attention. From the tenth discard onwards, a player with an open hand who discards a middle tile without suji directly from the draw is tenpai in more than seven cases out of ten. For a player with a concealed hand who does not declare riichi, the same discard means tenpai in fewer than one case out of four between the tenth and the twelfth discard, and in about four out of ten thereafter; such a tile from the hand is the weaker sign, with 18.3% and 28.3%. A player with one open meld who has discarded two or more tiles from the hand since the riichi, and nothing but safe tiles in that time, is tenpai in only 5% of cases and requires little attention. *Open issue.* These figures describe tenpai status and deal-in rates. The gain from adjusting the defence against open hands after a riichi has not been measured separately; the two sets of replays against an open hand in Section 7.4 cover only positions without a riichi in which exactly one opponent has open melds.

### 5.7 Updating after a safe passage

**Effect of one passed tile.** When one end of a two-sided wait passes without a win, the other end becomes considerably safer, and number tiles of the other suits become slightly more dangerous. Consider, at the first riichi of a hand, two kinds of one suit that lie three ranks apart and are both possible waits. Once it is known that the riichi player cannot win on one of them, for example because it has passed (on the assumption that the riichi player wins whenever possible), the danger of the other falls from 9.0% to 3.8% on average. Hands in furiten are included and count as unable to win. This average combines two cases. If the second tile is a 1, 2, 3, 7, 8 or 9, no two-sided wait on it remains, and its danger falls from 7.6% to 2.3%. If it is a 4, 5 or 6, a two-sided wait from the other side is still possible, and its danger falls only from 10.4% to 5.3% (Table D30 gives the values for each rank). For two number tiles of different suits, the danger of one rises from 7.8% to 8.4% once it is known that the riichi player cannot win on the other.

The change within the suit is due to the two-sided wait: two kinds three ranks apart are waited for together almost seven times as often as under independence. The change in the other suits follows from the fact that two number tiles of different suits are waited for together only about 6% as often as under independence (Table D9). The hand is known to be waiting, so that the exclusion of one of the two raises the probability of the other slightly on average.

**Concentration of the danger.** The effect accumulates. When one new kind of tile has passed after a riichi, the remaining candidates have an average danger of 7.2%. When eight kinds have passed, the average is 9.3% (Table D10). For reference, if the kinds that pass were drawn at random, the average would also rise, from 7.2% to 9.2%; the remaining tiles thus become more dangerous even if players do not discard the safer ones first. A series of safe discards after a riichi therefore does not show that the danger has receded; it is concentrated in the tiles that remain. The number of remaining suji in Section 4.1 describes this process. As an end of a suji, a number tile that passes can exclude up to two further suji; if it makes all four copies of its kind visible, it can exclude up to two more by kabe. The average danger attached to the remaining suji rises accordingly.

Open hands show the same effect, counted from a different starting point. Because an open hand may change at any time, the count begins at its last change. A tile that another player discards from then on, and on which the hand does not win, remains almost certainly safe until the hand changes again (the exceptions are about three in ten thousand, Section 4.3). Whether it also excludes the two-sided waits on its suji depends on the yaku that the melds indicate, because the two ends of a two-sided wait need not both have one. Suppose, for example, that an opponent has claimed 4-5-6 of bamboos and holds 4-5-6 of circles, 1-2-3 of bamboos, 4-5 of characters and a pair of 9 of circles, waiting for the 3 and the 6 of characters. The 3 completes no yaku, whereas the 6 completes a mixed triple sequence (*sanshoku doujun*). When another player discards the 3, the opponent is in temporary furiten and cannot win on the 6 either; but once the opponent has drawn and discarded a tile without changing the hand, a discarded 6 deals in.

How common such exceptions are can be counted directly. For positions without any riichi and opponents with seven or more discards, we compared suji of which one end had passed with suji of which neither end had, and determined how often both ends were waiting tiles of the opponent, who could win on the end that had not passed; most of these cases are two-sided waits on the suji. Relative to suji of which neither end had passed, this frequency is 1% after the passage of a 2 to 8 when the melds contain a triplet of value honours, 3% when they consist of simples only, and 15% when they contain a terminal or an honour but no triplet of value honours. After the passage of a 1 or 9, the three figures are 1%, 98% and 4%. A player whose melds consist of simples relies mostly on All Simples and would usually have no yaku with a 1 or 9, so that the passage of such a tile hardly reduces the two-sided waits on its suji. This does not mean that a 1 or 9 may be discarded freely against such a player: a hand with a yaku such as a mixed triple sequence can win on it (Table 10).

These percentages count only the cases in which both ends are waiting tiles and not the whole of the danger that remains at the other end, which may still be the waiting tile of a gukei wait or of a two-sided wait on its other side. With all wait patterns counted, the danger of the other end after the passage of a 2 to 8 is 63%, 73% and 81% of that when neither end has passed, for the three kinds of player in the order given above. After the passage of a 1 or 9 it is about three quarters for the first and the third kind but 141% for players whose melds consist of simples only. The last figure is due mainly to the rate of tenpai: after the passage of a 1 or 9, 50% of these players are tenpai, against 38% when neither end has passed; among tenpai hands alone the figure is 106%, almost unchanged. Against the first two kinds of player, a passed 2 to 8 can thus largely be used to exclude the two-sided waits on its suji. Against the third kind, 15% of these waits remain and the exclusion is not reliable; and when the melds consist of simples only, a passed 1 or 9 excludes nothing. Even where the exclusion holds, the other end does not become a safe tile, and the exclusion is an empirical approximation, not guaranteed by the rules as the safety of tiles against a riichi is. The remaining suji of Tables D22 and D23 are counted in this way: passed tiles exclude suji for the first two kinds (with melds of simples, only a passed 2 to 8) and not for the third. The shares of Figure 4b and Table D24 follow a simpler rule and treat the suji of every passed tile as excluded, so that they are slightly inaccurate for the third kind and for a passed 1 or 9 against melds of simples.

The degree to which the danger concentrates on the remaining suji can also be calculated. Under the same conditions, we compared hands since whose last change three or more suji have been excluded with hands for which none has been. With the other circumstances aligned by classes, tiles on suji that are not excluded are 1.72 times as dangerous in the first case in the Jade Room (1.67 to 1.77) and 1.68 times in the Throne Room (1.64 to 1.73). If the danger were simply spread over the remaining suji in proportion to their number, the factors would be 1.76 and 1.73, which is close to what is observed for the two kinds of player taken together. Taken separately, they deviate. In the Jade Room, the observed factor is 1.66 for players with a triplet of value honours, where the even spread gives 1.78, and 1.86 for players whose melds consist of simples only, where it gives 1.70. The opponents in the first case are also tenpai more often, 1.17 times in the Jade Room; the contributions of the rate of tenpai and of the shapes of the waits have not been separated here. This comparison covers only the first two kinds of player, a restriction introduced after the result had been seen; the procedure fixed in advance, which takes all three kinds together, gives 1.91 and 1.88 in the two rooms.

**Planning two discards.** The rule of always selecting the tile that is safest at the moment appears to neglect one fact: if a hand contains two copies of a tile, the second copy is certain to be safe against the riichi player once the first has passed. It seems to follow that a player who holds no safe tile and expects to defend for several turns should prefer tiles held twice. We tested this inference in two settings. The positions are the first discards after another player's riichi by players without any tile that was certain to be safe, 1,130,878 in the Jade Room, and the danger of each tile was taken from the wait-pattern counting model. One procedure selects one tile at a time, always the safest. The other plans the next two discards together and selects the pair with the smallest combined danger.

The first setting assumes that no new information arrives between the two discards. Planning is then superior: the deal-in rate over the two discards falls from 4.44% to 3.73%, by 0.71 percentage points (0.67 to 0.74). The procedures differ in one third of the positions, and in 97% of these planning selects two copies of one kind. It accepts a more dangerous first tile (a deal-in rate of 2.83% against 2.06%) in exchange for a second one that is entirely safe. In 7% of the positions the discard directly follows the player's own claim, and the selection did not exclude the tiles that may not be discarded then (*kuikae*); without these positions the rate still falls from 4.35% to 3.67%.

The second setting follows the recorded course of the hand. At the second discard, the tiles that others have discarded in the meantime and the tile drawn are visible, and both procedures select again with this information, while the other players act as recorded. In 834,406 positions, or 74%, the second discard can be reached in this way. These positions allow a direct comparison with and without the new information. Without it, the deal-in rate is 3.46% for the selection of one tile at a time and 3.13% for planning, which is better; with it, the rates fall to 2.23% and 2.65%, and planning is worse by 0.42 percentage points (0.37 to 0.47).

Of all positions, 17% end before the second discard, and a further 9% cannot be continued as recorded, for example because of a claim or a second riichi; for these only the first discard is counted. Over all positions, the deal-in rate is 2.71% for the selection of one tile at a time and 3.09% for planning, which is 0.38 percentage points higher (0.34 to 0.42). In 4% of all positions the second discard was not reached and the first tile that the player actually discarded was one on which the riichi player could win; had the tile of one of the two procedures been discarded instead, the hand might have continued. When a second discard is added for these positions as in the first setting, planning remains 0.15 percentage points worse (0.11 to 0.20). Where the two procedures differ, the player had actually discarded the tile of the first in 47.8% of cases and that of planning in only 11.7%. A comparison restricted to the positions that reach the second discard may therefore favour the selection of one tile at a time; with this addition, the estimated difference falls from 0.38 to 0.15 percentage points and keeps its direction.

Planning no longer pays primarily because of the new information. In the very same positions, those that can be followed to the second discard, the comparison is reversed merely by allowing a new choice that uses this information. At the second discard, half of the players hold another tile that is certain to be safe and no longer need the pair. In addition, about one hand in six ends before the second discard, so that the preparation is wasted; the plan examined here weighs the danger of the second tile as heavily as that of the first and makes no allowance for this possibility. The shares of these effects were not separated. The Throne Room gives the same result. Only deal-ins to the riichi player are counted here, and the other players do not react to a different discard; the comparison therefore shows how the two procedures would have fared in hands as they were actually played and is not a complete replay. The example also shows that even a plausible inference has to be tested in the actual course of play.

*Practical implication.* After a tile has passed against a riichi, further copies of it are certain to be safe against that riichi and come first. Its suji counterpart should be considered next, checking for a 4, 5 or 6 whether its other side has also been excluded; slightly greater caution is required for the other number tiles. Against an open hand without any riichi, the count begins at the last change of that hand, and the yaku indicated by the melds have to be considered. If the melds contain a triplet of value honours or consist of simples only, a passed 2 to 8 can largely be used to exclude the two-sided waits on its suji. Against melds of simples only, a passed 1 or 9 cannot be used in this way: the 4 or 6 at the other end of its suji is even more dangerous on average, at 141% of its danger when neither end has passed. Of the two procedures compared here, a player who holds no safe tile should discard the tile that is safest at the moment and should not begin with a more dangerous tile merely because it is held twice; between two tiles of equal danger, the one held twice can come first, since it leaves a safe tile for the next turn. *Open issue.* Only deal-in rates are compared here; the loss to one's own hand is not taken into account.

### 5.8 Inference across players

The dimensions have so far been treated for one opponent at a time. In some situations one opponent provides information about another. A hand can claim discards for a sequence only from the player on its left. If that player discarded a tile after the hand had been opened and the open hand did not claim it, further copies of the tile are much safer against this hand. Table 23 considers late open hands without any riichi and number tiles on which a two-sided wait is still possible. If the opponent's hand has changed once since then, by a discard from the hand or a quad, such a tile has only 0.20 times the danger of a tile that no player has discarded; after three or more changes the ratio is still only 0.43.

*Table 23. Danger of number tiles that the opponent did not claim from the player on the left (ratios), by the state of the opponent's hand at that moment and the number of its later changes; discards from the hand, including those that follow a claim, and quads count as changes. The two figures refer to the Jade Room and the Throne Room. The tiles are those held by the other three players, whose own copies are included in the visible ones; the tiles compared fall into the same classes of open melds, remaining suji, rank, visible copies and discard number. Opponents with seven or more discards, no riichi, second half of the data.*

| Opponent's hand at that moment | Later changes | Discarded by the player on the left, relative to tiles that nobody has discarded | Discarded by the other two, relative to tiles that nobody has discarded | Discarded by the player on the left, relative to the other two |
|---|---|---:|---:|---:|
| Open | One | 0.20, 0.18 | 0.78, 0.77 | 0.25, 0.23 |
| Open | Two | 0.30, 0.27 | 0.91, 0.91 | 0.33, 0.30 |
| Open | Three or more | 0.43, 0.43 | 0.90, 0.89 | 0.48, 0.49 |
| Concealed | One | 0.63, 0.61 | 1.14, 1.18 | 0.55, 0.52 |
| Concealed | Two | 0.68, 0.73 | 1.06, 1.08 | 0.65, 0.67 |
| Concealed | Three or more | 0.84, 0.82 | 0.98, 1.00 | 0.86, 0.82 |

Part of this safety could be due to the mere fact that the tile once passed without a win. The discards of the other two players, which the hand could not have claimed for a sequence, provide the control. After such a tile has passed, further copies are only moderately safer, with 0.78 to 0.91 times the danger of a tile that nobody has discarded, whereas a tile discarded by the player on the left has only 0.25 to 0.48 times the danger of these. The main difference between the two cases is the seat: the hand was entitled to claim the first tile for a sequence, but not the tiles of the other two players. The two groups of the table differ in two further respects. A tile discarded by the player on the left may also have been discarded by the other two, and some discards of the other two were claimed by somebody else. When these conditions are aligned as well, on half of the second half of the data, so that only tiles discarded by one side and claimed by nobody at their latest discard are compared, the three ratios for hands that were already open are 0.25, 0.33 and 0.51 (0.24, 0.32 and 0.50 in the Throne Room) and thus hardly change. This agrees with the explanation given above, that the additional information lies mainly in the claim that was not made. A tile discarded while the hand was still concealed provides less of it, with ratios to the other two players' tiles of 0.55 to 0.86, presumably because players with a concealed hand claim far less readily (Section 5.3).

The information persists for some time because the shape on which a player finally waits has often been in the hand for a long time. We examined open hands that were tenpai. The shape on which they were waiting was already in the hand when the player on the left discarded the tile in 88.7% of the cases with one later discard from the hand, in 82.0% with two and in 70.1% with three or more. A claim that was not made therefore makes it less likely that a two-sided, closed or edge shape for the tile was present at that time and, as long as the hand changes little, that one is present now. The information decays with every change of the hand.

### 5.9 How much can be read in each dimension

The preceding sections describe how much can be read in each dimension on different scales, which cannot be compared. This section uses one scale. For the same moments in the same games, each dimension is expressed as a question that can only be answered by yes or no, and the share of the uncertainty that a stated probability removes is measured. The uncertainty is that of the logarithmic score, and the starting point is the frequency given only the most basic facts. Table 24 and Figure 9 compare two methods, a frequency table over a few visible facts and our model. The starting points, the contents of the tables and the scoring are described in Appendix C, and Table D33 gives further figures. The frequency tables use more facts in some rows than in others, and the starting points differ as well, so that the gap between the table and our model should be read within a row and not used to rank the dimensions. Dimension 3 is a payment and not a probability and was treated in Section 5.2; dimension 8 describes how the other dimensions are updated as tiles pass. These two are therefore not scored here, which leaves eight questions on six dimensions.

*Table 24. Share of the uncertainty removed in each dimension (%), with 99% intervals in parentheses. Zero means no better than the basic facts, 100 complete certainty. Both rooms, games that had served neither for training nor for the choice of the stopping point. The rows for claims and releases come from two additional outputs that are not part of the published weights (Appendix C).*

| Dimension | Question | Average frequency | Frequency table | Our model |
|---|---|---:|---:|---:|
| 1 Tenpai status | whether an opponent is tenpai while no player is in riichi | 7.1% | 0.8 (0.5 to 1.0) | 14.7 (14.0 to 15.4) |
| 2 Deal-in probability, riichi | whether a tile in hand that is not certain to be safe would deal in | 9.6% | 3.2 (2.8 to 3.5) | 7.1 (6.4 to 7.8) |
| 2 Deal-in probability, open hand, up to 6 discards | the same | 0.5% | −0.8 (−2.4 to 0.8) | 10.0 (7.7 to 12.3) |
| 2 Deal-in probability, open hand, from 7 discards | the same | 3.5% | 2.3 (1.9 to 2.7) | 15.9 (15.0 to 16.9) |
| 4 Claim probability | whether an opponent not in riichi claims the tile that the player has just discarded | 1.4% | 9.5 (8.5 to 10.5) | 18.9 (17.5 to 20.2) |
| 5 Wall content | whether an unseen copy is in the wall or in an opponent's hand | 61.0% | 3.1 (3.1 to 3.2) | 4.8 (4.7 to 4.9) |
| 6 Release probability | whether an opponent releases a given kind of tile within the next five discards | 11.8% | 3.3 (3.2 to 3.4) | 4.4 (4.3 to 4.5) |
| 7 Push/fold stance | whether an opponent who has not declared riichi is tenpai after another player's riichi | 13.3% | 3.7 (2.7 to 4.8) | 31.3 (28.7 to 33.9) |

![Figure 9. Uncertainty removed in each dimension](figures/fig09_readability.png)

*Figure 9. Share of the uncertainty removed in eight judgements from six dimensions, with 99% intervals; a negative figure is worse than the starting point. The figures are those of Table 24.*

Three points emerge from the table. First, the dimensions differ widely in how much can be read. The largest share is reached for the push/fold stance after a riichi, measured here by whether a player who has not declared riichi is tenpai: our model removes 31.3% of the uncertainty. Claim probability (18.9%), the deal-in probability against late open hands (15.9%) and tenpai status without a riichi (14.7%) follow. For the deal-in probability against early open hands and against a riichi the figures are 10.0% and 7.1%, and for the content of the wall and the release probability they are below 5%. The reason lies in the nature of the dimensions. After another player's riichi, the choice between a dangerous and a safe discard says much about whether a player is still attacking. A riichi player, in contrast, discards every tile drawn, so that the information comes mainly from the discards before the riichi and from the tiles that have passed since; as Section 4.5 has shown, with the present methods these separate safer tiles from more dangerous ones but do not narrow the wait to a few kinds. Whether an unseen copy is in the wall or in an opponent's hand depends mainly on how many tiles each of them contains, and once this is known the discards add little.

Second, the usefulness of simple counts differs as well. For the content of the wall and the release probability, a frequency table recovers about two thirds and three quarters of what our model reads, and for claims and for the deal-in probability against a riichi about one half. Whether an opponent is tenpai or still attacking is another matter. The starting point already includes the numbers of open melds and discards and the dealer status; the table adds only the number of consecutive discards of the drawn tile and recovers about 5% and 12% of what our model reads. These two judgements also require attention to which tile was discarded and to whether it came from the hand or from the draw. Section 5.6, which asks whether the other players are tenpai after a riichi, combines six such facts in one table, among them the safety of the discard and its origin, and removes 35.3% of the uncertainty; that figure starts from the overall average and counts the number of open melds and the turn as part of what is read, so that it cannot be compared directly with the 31.3% given here. The content of the wall and the release of tiles can thus be judged largely by counting. Such a table covers almost half of what our model reads about the danger of tiles against a riichi; the rest requires the clues of Section 4. The tenpai status and the stance of an opponent have to be read from every single discard.

Third, a small share does not mean that a judgement is of little use. Our model removes only 4.8% of the uncertainty about the wall, yet when riichi can be declared on either of two waits with equal numbers of unseen tiles and similar values, the one that it expects to have more copies in the wall gains 381 points on average over the other (Section 7.4). What a judgement is worth also depends on whether it can change a decision.

**The order of the discards and their origin.** Attention at the table is limited, and it is useful to know which features of the discards should be remembered. Four sets of decision trees were trained to estimate the deal-in probability, on the same games and by the same procedure, but with different views of the discards: with both their order and the information whether each tile came from the hand or from the draw, with only one of the two, and with neither. The information read can then be divided into three parts: which tiles were discarded (regardless of their order, and including the open melds and the tiles known to be safe), the order of the discards, and their origin in the hand or in the draw. Table 25 gives the share of each part, starting from a frequency table that contains only suji, kabe and visible copies (Appendix C).

*Table 25. Shares of three kinds of facts in the information read about the deal-in probability (%). For the order and the origin of the discards, the average over the two sequences in which they can be added is given. The games scored did not enter the fit, but they also determined when the training of each set of trees stopped. The two figures of each cell refer to the Jade Room and the Throne Room.*

| Opponent | Which tiles were discarded | Order of the discards | From the hand or from the draw |
|---|---:|---:|---:|
| Riichi | 72, 72 | 23, 23 | 5, 5 |
| Open hand, no player in riichi | 81, 81 | 12, 11 | 7, 8 |
| Open hand, another player in riichi | 45, 47 | 38, 35 | 17, 18 |

Against a riichi, and against an open hand while no player is in riichi, more than seven tenths of the information lies in the set of tiles that were discarded, and only 5 to 8% in their origin. For an open hand beside a riichi the picture is different: the order and the origin together account for more than one half. The origin is most useful there in combination with the order: the knowledge of which tiles came from the hand, without the knowledge of when, contributes less than four tenths of what it contributes when the order is known. The reason is the one given in Section 5.6: after a riichi, a discard from the hand often means that the hand is being broken up in defence, whereas a series of drawn tiles often means that the hand is tenpai and no longer changes. For discards made before any riichi, it is therefore most important to remember which tiles each opponent has discarded and roughly in what order, together with the number of drawn tiles discarded in succession in the last few turns (Section 5.1); when a riichi is declared, it should also be noted whether the declaration tile came from the hand. After a riichi, the origin of every discard of the players with open hands should be observed from that turn on.

## 6 The limit of reading

### 6.1 Existence of the limit

There is a hit rate that no method of reading can exceed, whatever its means. It is the Bayes-optimal rate of statistical decision theory, and the proof is short.

> **Theorem 1.** Let four elements be fixed: the behaviour of the players and the shuffling of the wall; the positions considered; the information available to the observer, who does not influence the play; and the definition of a hit. Let $`X`$ denote the information of the observer, $`W`$ the hidden truth, and $`c = \mathbb{E}\big[\max_a \Pr(a \text{ hits } W \mid X)\big]`$. The expected hit rate of every method is at most $`c`$, and the method that always names the answer with the highest probability given $`X`$ attains $`c`$.

*Proof.* The first three elements fix the joint distribution of $`X`$ and $`W`$. A method is a rule, possibly randomised independently of $`W`$ given $`X`$, that maps $`X`$ to an answer $`a`$. Given $`X = x`$, the answer is a hit with probability at most $`m(x) = \max_a \Pr(a \text{ hits } W \mid X = x)`$, whatever the rule. Averaging over $`x`$ gives $`c = \mathbb{E}[m(X)]`$, and the rule that selects the maximiser attains it. ∎

Better networks, faster computers and larger data sets change how closely a method approaches $`c`$. They do not change $`c`$ itself. Two different concealed hands can produce the same public record, and no analysis of that record distinguishes them. If there is any chance of meeting a position in which no single answer is right for all the hands that remain possible, $`c`$ is less than 1. If, given the same public record, an opponent may be waiting either for 1p-4p or for 6s-9s, every answer can be wrong; if the two possibilities are 1p-4p and 4p-7p, the 4p is certain to be right. The theorem also identifies what does change the limit: other players, other positions, more information, or another definition of a hit. A limit stated without these four elements is not defined.

### 6.2 Value of the limit under known habits

For human players $`c`$ cannot be computed, because their behaviour is not known exactly. It can be estimated for a table at which the behaviour is known. We estimated the discarding habits of human players from the records and constructed such a table from them. The table is simplified: the player who will declare riichi discards according to these habits, the others discard at random, and no tile is claimed. The observer is given full knowledge of this design. For 600 positions, each at the moment of riichi, the concealed hand of the declarer was inferred twelve times independently from the public events. Two estimates of the best possible hit rate for one waiting tile are 15.3% and 15.9%, each with a 99% margin of 0.5 percentage points. The first tests every answer on samples that took no part in its selection and tends to be too low; the second tests it on all samples and tends to be too high (Appendix I; Figure 10b). A set of boosted decision trees trained on 180,000 riichi hands of this table, without being informed of the habits, reaches 14.4%.

Although the table is simplified, it appears to be about as difficult to read as real games. Three identical methods applied to both have similar hit rates: with the average frequency only, 9.7% on either side; with suji, kabe and visible copies together with the number of remaining suji and the five features of Table 9 (the countable clues below), 13.3% at the constructed table and 13.5% in real games; and with a reading model trained in the same way, 14.1% and 14.6%. The figures for the constructed table compare the answers with the actual waits of 42,000 riichi hands, whereas Table 26 uses far fewer positions and computes the hit rates from the inferred probabilities; the two therefore differ slightly.

The limit rises with the number of kinds that may be named, a hit on any of them being counted: 40 to 41% for three kinds and 78 to 79% for eight. With eight kinds, a method that uses only safe tiles, tile type and visible copies already reaches 69.5%. Hands that declare riichi later are easier to read. At the same table the limit is 12% for a riichi within the first five discards, 15% from the sixth to the eighth, 18% from the ninth to the eleventh and 20 to 22% from the twelfth.

**Regularity of the habits.** The limit may be low because players discard irregularly, or because the discards themselves carry little information. To separate the two explanations, the habits of the player at the constructed table were made more and more regular. An observer who saw the player's concealed tiles and knew the original habits would predict 73% of the discards correctly; this share was raised to 86%, 92% and 98%, while the habits of declaring riichi were left unchanged. The limit rose only from between 15.3 and 15.9% to between 16.5 and 18.2% (Table 26). Even if a player discarded almost entirely by fixed rules, the best possible method would thus, by these estimates, name a waiting tile at the moment of riichi in little more than one case out of six. What remains uncertain cannot be ascribed to irregular play. Even at the table with the most regular habits, forty hands sampled for a given sequence of discards contain 33 different hands and 18 different sets of waiting tiles on average.

*Table 26. Limit of the hit rate for one waiting tile, and hit rates of several methods, as the habits of the player become more regular (%). The first column gives the share of discards that an observer who saw the player's tiles and knew the habits would predict correctly (the probability of the most likely discard, averaged over all discards). The hit rates are computed from the inferred probabilities; the four rows are based on 600, 300, 300 and 300 positions, and Appendix I states how often each position was inferred and from how many sampled hands. The last two columns give the information read as a percentage of the limit, computed from the whole distribution over the tiles and starting from the average frequency; since the limit has a lower and an upper estimate, these shares also have two values. The limits of the last three rows cannot be distinguished.*

| Discards predicted correctly | Limit of the hit rate | Decision trees | Countable clues | Average frequency only | Information read by the trees | Information read by the countable clues |
|---:|---:|---:|---:|---:|---:|---:|
| 73% | 15.3 to 15.9 | 14.4 | 13.3 | 9.4 | 76 to 81 | 53 to 57 |
| 86% | 16.5 to 17.4 | 14.7 | 13.2 | 9.1 | 68 to 76 | 45 to 50 |
| 92% | 16.5 to 17.9 | 15.1 | 13.0 | 9.8 | 64 to 79 | 41 to 51 |
| 98% | 16.5 to 18.2 | 15.2 | 13.2 | 9.5 | 63 to 76 | 40 to 48 |

![Figure 10. Hit rates and their limit](figures/fig10_limits.png)

*Figure 10. Hit rates and their limit. (a) Hit rates for one waiting tile when human players declare riichi. (b) Limit of the hit rate at a table with known habits, as a function of the number of kinds named. The curve is based on the same 600 positions with six inferences each instead of twelve, so that its lower and upper estimates lie slightly further apart (15.3 to 16.4% for one kind). The two panels describe different tables, and their values cannot be subtracted from one another.*

### 6.3 Position of current models

Against human riichi the best hit rate is 16.3% (Table 11, Figure 10a). This value must not be compared with the limit of 15.3 to 15.9% for the constructed table, because the two tables have different players, and the two figures do not show that reading has reached its limit. Two statements are supported. At a table with known habits, a set of boosted trees trained on 180,000 riichi hands comes within 0.9 and 1.5 percentage points of the two estimates of the limit. Against human riichi, the combination of four different models exceeds the highest single one by only 0.37 percentage points (−0.67 to 1.41), which is not distinguishable from zero. The highest single figure is that of the backward-inference program, 15.9%; that it equals the upper estimate of the limit at the constructed table is a coincidence.

**The grading of all tiles.** The hit rate considers only the most likely tile, whereas defence requires the relative danger of all of them. At the table with known habits, computed from the whole distribution over the tiles, the countable clues read 53 to 57% of the information that the limit allows and the decision trees 76 to 81% (Table 26). Measured from the same starting point, the hit rate of the decision trees covers 77 to 84% of the distance to its limit. The two measures agree: about two tenths remain unread. Against human riichi, when the judgements of the backward-inference program are added to the earlier combined model, the hit rate does not rise measurably, but the information read increases by 17%, with 99% intervals that exclude zero in both rooms. The grading of all tiles therefore distinguishes two methods of reading better than the hit rate does.

**When close reading pays.** The later the riichi, the easier it is to read. At the table with known habits the limit is only 12% for a riichi within the first five discards, but 20 to 22% from the twelfth (Section 6.2). Against human riichi, grouped here by the number of remaining suji, the direction is the same. When 14 or more suji remain, the best method names a waiting tile in only 12% of cases, against 10.5% for suji, kabe and visible copies alone. When 5 to 7 remain, the figures are 25% and 18%, although there are only 190 such positions; the 99% interval of the 25% extends from 17 to 33%, and a difference between the two methods cannot be established. Against an early riichi a guess at the wait will mostly be wrong, and it is more important to establish the safe tiles, the suji and the number of remaining suji; against a late riichi a guess is more likely to succeed and deserves more thought.

### 6.4 Limits of the other dimensions

The other dimensions have limits as well, and these cannot be computed for human players either. We estimated the limits of ten judgements at a table of four Mortal players, because Mortal is deterministic, so that each of its decisions can be verified by replay. Starting from the actual hands of the three opponents, tiles were exchanged among the three hands and the wall, and an exchange was accepted only if Mortal, replayed from the start of the hand, made exactly the same decisions (Appendix I). The hands retained in this way are a sample of the possibilities that public information cannot distinguish. Table 27 lists the resulting limits together with the results of our model on the same positions.

*Table 27. Attainable quality (%) of ten judgements at a table of four Mortal players. "Hit rate" is the share of correct judgements; "removed" is the share of the uncertainty that remains with averages only and is removed, measured for the number of copies in the wall by the squared error and otherwise by the logarithmic score. Where the limit has two values, the first tends to be too low and the second too high. The first seven rows are based on 32 positions without a riichi or a quad in which each opponent had made at least three discards and the three together at most ten on average, of which 28 can be used for the action of the player on the right, on the assumption that the other two players neither claim nor win on the observer's discard. The two rows for claims refer to the opponent's own choice and disregard claims of other players that take precedence. The three rows marked with an asterisk are based on other positions, 100 against a riichi and 100 against an open hand, 96 of which could be won on; the observer was assumed to know the hands of the other two players as well, and only the estimate that tends to be too high is available, so that these limits are too high; their 99% intervals are 16.3 to 23.7, 36.2 to 42.3 and 55.1 to 72.4. The 3.2% in the row for the complete set of waiting tiles comes from 8,725 other riichi hands. In the positions of the row for tenpai status, 96.8% of the opponents are not tenpai. Payments exclude ippatsu, ura dora and counters, and the waiting tiles are weighted by the probability that they can be won on. A dash indicates a judgement that our model does not make. The positions are few and the 99% margins therefore wide: up to 2.5 percentage points in the three rows for the wall and the hands, up to 5 in the three rows for claims and releases, and between 8 and 15 for tenpai status.*

| Dimension | Judgement | Measure | Averages only | Our model | Limit |
|---|---|---|---:|---:|---:|
| 5 Wall content | Which of two kinds with equal numbers of unseen copies has more copies left in the wall | Hit rate | 50.0 | 64.2 | 65.1 to 66.4 |
| 5 Wall content | Number of copies of each kind left in the wall | Removed | 0 | 13.6 | 15.5 to 17.5 |
| (Hands) | All tiles held by an opponent, named one by one: share named correctly | Hit rate | 42.5 | 51.0 | 52.8 to 54.2 |
| 1 Tenpai status | Whether an opponent without riichi is tenpai | Removed | 0 | 19.6 | 28.0 to 33.7 |
| 4 Claim probability | A tile of the observer's hand that an opponent will claim | Hit rate | 1.9 | — | 5.7 to 6.8 |
| 4 Claim probability | Whether a discarded tile will be claimed | Removed | 0 | — | 12.5 to 23.6 |
| 6 Release probability | The first action of the player on the right after drawing: the kind of tile discarded, or riichi, a quad or a win | Hit rate | 3.0 | — | 10.3 to 12.1 |
| 2 Deal-in probability* | The complete set of waiting tiles of a riichi | Hit rate | 3.2 | — | 19.8 |
| 3 Deal-in cost* | The payment to a riichi | Hit rate | 20.4 | — | 39.1 |
| 3 Deal-in cost* | The payment to an open hand | Hit rate | 23.5 | — | 63.2 |

Three observations follow. The first seven rows rest on only 32 positions and the three rows with an asterisk on about 100 each, so that the comparisons hold for these positions and these estimates. First, the dimensions differ in their distance from the limit. Wall content is already close to it: where the three opponents have made up to six discards on average, our model errs by 0.61 copies per kind of tile, and the limit is also 0.61, both for estimates in whole numbers; with an average of seven to ten discards the figures are 0.58 and 0.55 copies, a difference that is not yet established. By the measures of the first two rows of Table 27, a small gap to the lower estimate remains, 0.9 percentage points (0.3 to 1.7) and 1.9 points (0.6 to 3.4). Our model was trained on human games and never on games of Mortal, so that the rules of the wall evidently hold in both. Tenpai status leaves more room, since our model removes one fifth of the uncertainty and the limit lies near three tenths. Second, within the same dimension, the limit for the payment is higher for an open hand than for a riichi: the exact amount can be named in 63.2% and 39.1% of cases, and of the squared error of the logarithm of the payment at most 70% and 35% can be removed. All of these estimates tend to be too high, but the difference between the two kinds of opponent is large. This agrees with Section 5.2, where a larger part of the value of an open hand was found to depend on what can be seen. Third, some events cannot be foretold by any reading. For the first action of the player on the right after drawing, the two estimates of the limit are only 10.3% and 12.1%. Even an observer who knew the hands of all three opponents and the number of copies of every kind left in the wall would name it in only 38.6%, because the tile that will be drawn is unknown.

These figures apply only to a table of four Mortal players and must not be taken as limits for human games. Their use lies in the comparison: at one and the same table they show in which dimensions improvement remains possible and which are already close to the limit.

---

## 7 The value of reading

### 7.1 Three scales of measurement

The value of reading depends on the horizon over which it is measured. Three horizons are used.

**Single decisions.** In a sample of 1.31 million recorded discards made against a riichi or an open hand, two models select a tile by the same decision rule, which weighs the value of each tile to the player's hand against the expected cost of dealing in. Both selections are then evaluated with the concealed hands revealed: if an opponent can win on the selected tile, its value is replaced by the average result of dealing in to such an opponent. Apart from the reading model, everything is the same for the two selections. The result is an estimated value and not points scored in play; the unit is points per player and game (Appendix J).

**The remainder of the hand.** From a recorded position, a player equipped with one model or the other plays the hand to its end on the same wall, and the points are compared. The later consequences of a decision are thus included.

**The whole game.** Games are played from the first deal to the last, and rank points are compared.

The three scales measure different quantities. They cannot be added, and no factor converts one into another. They are therefore reported side by side (Figure 11).

![Figure 11. Value of reading on three scales](figures/fig11_value.png)

*Figure 11. Value of reading on three scales, each in its own unit, with 99% intervals. (a) Single decisions. (b) The remainder of the hand: eight experiments, each identified by the player and the change of model. In the last two, the internal estimates of PXR itself are altered, so that the figures include whatever the alteration itself costs. (c) The whole game, for PXR with its internal estimates shifted towards the level of suji, kabe and visible copies, beside a control alteration of the same kind.*

### 7.2 Results

**Single decisions.** By this estimate, our model is worth 625 points per game more than suji, kabe and visible copies in the Jade Room and 558 in the Throne Room. The gain is distributed unevenly over the elements of reading. In the Jade Room, the step from recognising only safe tiles to a small model that uses the general situation, the rank of the tile, suji, kabe, visible copies and the number of remaining suji is worth 930 points, and all other named clues together add 309. Against the same small model, our model gains 557 points per game. The 625 points above refer to a table of deal-in rates by suji, kabe and visible copies, which is worth 68 points less than the small model. The elementary techniques thus account for the largest share of the value.

**The remainder of the hand.** A model that discards like a Jade Room player occupied one seat, PXR occupied the other three, and only the reading of the first was varied. The riichi decisions, claims and wins of this seat were also left to PXR (Appendix J). Suji, kabe and visible copies are the reference in the first six of the eight experiments; the last two alter PXR itself. With ten named clues added to this reference (listed in Appendix J), the player gains 146 points per game. With our earlier network, which is smaller than our model, it gains 264, and with our model 492 (422 to 563). The three figures come from the same 24,800 games. Our model thus adds 229 points (172 to 285; the two compared directly on the same hands, which differs slightly from the difference of the two figures above) to the earlier network.

Three further experiments used other players and agree in direction. For a player that follows the decision rule of the first scale, our earlier combined model, which joins this network with decision trees on the visible clues, is worth 411 points (average of the two rooms). For a model that imitates PXR, the same reading model is worth 560 points, and the estimates of PXR itself are worth 764 (both in the Throne Room).

In the last two experiments, both in the Throne Room, the internal estimates of PXR itself were altered, that is, its assessment of the opponents' hands was drawn towards an inferior one. Shifting them towards the level of suji, kabe and visible copies costs 855 points, and shifting them towards the level of the ten clues costs 649. A control alteration of the same kind, towards an estimate derived from the actual waits with added noise, costs 217 points (62 to 372). How much of each figure is due to the alteration itself cannot be determined. The eight experiments cannot all be ranked against one another, because the player and the model change together from one to another (Figure 11b).

**The whole game.** PXR occupied all four seats. In one of them, whenever a discard was required while another player was in riichi or had an open hand, the program's internal estimate of the opponents' hands was shifted towards the level of suji, kabe and visible copies, and everything else was left unchanged. The size of the shift, 1.5 times the difference between the two estimates (Appendix J), was chosen so that what PXR reads beyond suji, kabe and visible copies no longer had an appreciable influence on its choice of tile; a different size would yield a different figure. This seat loses 10.1 rank points per game (7.4 to 12.8) compared with the average of unaltered seats. Because an alteration of internal values can itself be harmful, a control seat received a shift of at least the same size towards an estimate composed of the reference table, the actual waits and random noise. This estimate contains nothing that PXR itself has read; beyond suji, kabe and visible copies it carries about four fifths as much information as PXR's own. The control loses 3.4. Both alterations were played on the same 20,044 games, and the difference between them, taken game by game, is 6.7 rank points (3.8 to 9.6). Under the rank table of the Throne Room the same games give losses of 10.3 and 3.4. The data do not show how much of the 10.1 rank points is due to lost reading and how much to the alteration itself.

For orientation, a first place instead of a fourth is worth about 387 rank points at the rank of Saint 1 in the Jade Room, 350 for the placement and some 37 for the points held (the latter from 17,877 games with a complete final settlement). A loss of 10.1 per game corresponds to a fourth place instead of a first in one game out of thirty-eight.

**Direct knowledge of the hidden information.** A further reference is obtained by giving hidden information to the same program directly. From the actual hands of the opponents we derived which tiles each of them could win on and how many copies of each kind remained in the wall, and these replaced the corresponding internal estimates of the program. With both replaced, it gains 67.7 rank points per game (58.3 to 77.2). With only the estimates of the waits replaced, it gains 61.9 (52.2 to 71.6); with only those of the wall, 7.4 (−5.3 to 20.1), which cannot be distinguished from zero. With the waits known, its deal-in rate per hand falls from 10.3 to 2.3%, and its win rate rises from 20.8 to 24.7%. Of the two, what matters for the result is thus whether an opponent is tenpai, and on which tiles, that is, dimensions 1 and 2. The small figure for the wall shows only that this program makes little use of the information when it is given in this way; Section 7.4 will show that it is valuable in the choice between two waits.

### 7.3 Decomposition of the gain

Reading an opponent comprises two tasks: estimating how dangerous the hand is, and identifying which tiles are dangerous. We divided the gain of our earlier combined model in single decisions in the Jade Room between these two tasks, after adding to the model, for open hands, five clues about passed tiles, visible copies and the last discard from the hand (Appendix J). Most of the gain belongs to the second task. Against open hands, the identification of dangerous tiles adds 183 points per game to what the table of suji, kabe and visible copies achieves, and the estimation of the overall danger adds 47. Against a riichi the values are 191 and 24, the 99% interval of the latter including zero. This is consistent with the view that the declaration of riichi already conveys most of the overall danger.

**The value of single clues.** The evaluation of single decisions also shows what each clue is worth (Table 28). Against an open hand, four observations come first: which yaku its melds indicate, whether there is a suit of which it has discarded no tile, the number of tiles from 3 to 7 that it has discarded, and whether a discard other than its last three has broken a two-sided shape that would wait for the tile in question (exact definitions in Appendix J). Together they add 92 points per game to suji, kabe and visible copies. The treatment of passed tiles as safe until the hand changes adds another 46. Beyond that, the tiles that the player on the left discarded and the hand did not claim (Section 5.8), together with the kinds already contained in its melds, add little more than ten points. These last two clues are reliable in themselves but seldom change the choice.

*Table 28. Value of single clues in points per player and game, averaged over the two rooms, with 99% intervals. Estimated on the scale of single decisions, relative to suji, kabe and visible copies. The rows for open hands give the gain as the clues are added one after another; the first five rows for a riichi give the loss when the clue is removed from the set of five. The values of 183, 47, 191 and 24 points in the text refer to the Jade Room alone and cannot be compared directly with this table.*

| Opponent | Clue | Points per game |
|---|---|---:|
| Open hand | Four observations | +92 (73 to 112) |
|  | Passed tiles added | +46 (34 to 58) |
|  | Unclaimed discards of the player on the left added | +7 (0 to 15) |
|  | Kinds contained in the open melds added | +6 (−2 to 14) |
|  | All clues together | +151 (130 to 173) |
|  | Earlier combined model with five further clues (Appendix J) | +259 (232 to 286) |
| Riichi | Ways to compose the shape | 33 (9 to 57) |
|  | Discarded tiles of the shape | 25 (6 to 44) |
|  | Suji of the declaration tile | 12 (−2 to 26) |
|  | Number of remaining suji | 8 (−13 to 29) |
|  | Dora | −1 (−10 to 8) |
|  | All five clues together | +105 (72 to 137) |
|  | Earlier combined model | +211 (174 to 247) |

Against a riichi, the number of remaining suji and the features of Table 9 are together worth 105 points per game. The contribution of each is seen when it is removed and the others are fitted again. The number of ways to compose the shape and the discarded tiles of the shape have clear effects, whereas the removal of the suji of the declaration tile, of the number of remaining suji or of the dora causes no measurable loss. The number of remaining suji is a special case. Its removal reduces the accuracy of the probabilities more than that of any other clue, by 22 bits per 10,000 tiles, and changes 3.5% of the tiles selected, also the largest share of the five, yet no loss of points is measured. One possible reason is that it describes how dangerous the situation is as a whole and affects all tiles without suji in a hand to much the same extent. The decision whether to continue the attack depends on exactly this overall danger (Section 7.4).

**Origin and order of the discards over whole games.** Section 5.9 compared the features of the discards by the information that they provide; their effect on the result of whole games was measured as well. Each game was played twice on the same walls, and only one player saw something different: once the true record, and once a record in which every discard of the others was marked as coming from the hand, or in which the order of the discards was replaced by a false one without changing which tiles were certain to be safe. The other three players were always Mortal. Compared with the altered record, the true origin of the discards changes the result per game by −0.8 rank points for Mortal (−3.1 to 1.6), +1.5 for PXR (−4.5 to 7.5) and +3.0 for Miai (−2.6 to 8.5), and the true order by −0.7 for Mortal (−3.6 to 2.1). None of the four differs measurably from zero. With the true origin, Miai, for example, deals in 0.23 times less often per game but also wins 0.08 times less often, and no difference in rank points is measured. The altered record contains false information, which is not the same as no information, so that these figures are not the gain to be had from learning a clue. They show that under these four alterations all four 99% intervals lie within nine rank points in either direction; the order of the discards was tested with Mortal only.

### 7.4 From readings to decisions

The preceding sections measure the value of reading as a whole. This section takes a single quantity that can be estimated during play, such as the danger of a tile, and determines at what value of it a decision should change. Six sets of matched replays were carried out. Four compare attack and defence, one and two steps from tenpai, against a riichi and against an open hand; one compares two waits; and one measures the cost of a discard that is claimed. The positions come from games that had not served to train our model; hands in which a quad had been declared are excluded. The two branches of a position differ only in the decision at hand. The hands of all players and the wall are the same, and PXR makes all later decisions for all four players until the hand ends. In the four sets that compare attack and defence, the two branches are defined as follows. *Pushing* means to discard a tile that does not move the hand away from tenpai but is not certain to be safe against this opponent; among several such tiles, the one that leaves the largest tile acceptance is taken, compared first by the number of accepting tiles and then by the number of their kinds, and among tiles equal in both, the one that our model rates safest. *Stepping back* means to discard a tile that is safe against this opponent, which moves the hand one step away from tenpai; among several safe tiles, the one that leaves the largest acceptance is taken. Positions in which a safe tile could be discarded without moving away from tenpai were excluded from the selection, so the two branches always differ. In these four sets, the tile that the player had actually discarded was also played out on the same wall, as a measure of the choices of the players. In 156 positions of the four sets the player declared a quad instead of discarding a tile; they are left out where the players are evaluated. Against a riichi, the tile discarded in stepping back is almost always certain to be safe. If the riichi was declared with the tile just drawn, tiles that passed between the declarer's last discard from the hand and the riichi are also admitted; this concerns 293 positions one step and 163 positions two steps from tenpai, and the thresholds given below hardly change when they are left out (Appendix C). The selection of the positions, the classes and the criteria were fixed in writing before the replays began; analyses added after the main results were known are identified as such. The two sets with hands two steps from tenpai were added after the results of the other four were known; their procedure and main analyses were likewise fixed in writing beforehand. The choice of the safest among tiles of equal acceptance, and the replays of the tiles actually discarded, were added after some of the results were known; their procedure, too, was fixed in writing before these replays (Appendix C). Some games serve in more than one set, so that the results of the six sets are not independent samples (Appendix C). Table 29 lists the main results, Figure 12 shows how they change with the quantity read, and Tables D31, D32, D35 and D36 give a finer classification.

*Table 29. Main results of the six sets of matched replays. The figures are the gain in points of one choice over the other, with 99% intervals in parentheses. The last column gives the share of the positions, the few in which the player declared a quad included, in which the player of the recorded game made this choice: for attack and defence, by discarding a tile that was not certain to be safe without moving away from tenpai, though not necessarily the tile used in the replays; for the choice between two waits, among the positions in which the player chose one of the two. The three classes of waits were sampled at different rates, so that the numbers of positions do not reflect their share.*

| Class | Positions | Both rooms | Jade Room | Throne Room | Players who made this choice |
|---|---:|---:|---:|---:|---:|
| **Against a riichi, one step from tenpai: gain of pushing over stepping back with a safe tile, by the danger of the tile** | | | | | |
| below 3% | 13,748 | +289 (+212 to +365) | +278 (+170 to +386) | +299 (+189 to +409) | 74% |
| 3 to 6% | 7,912 | +95 (−17 to +207) | +135 (−25 to +294) | +56 (−102 to +213) | 50% |
| 6 to 9% | 7,851 | −16 (−132 to +100) | +23 (−144 to +190) | −54 (−215 to +108) | 42% |
| 9 to 13% | 7,525 | −204 (−323 to −85) | −177 (−340 to −14) | −231 (−405 to −58) | 38% |
| 13% or more | 5,145 | −578 (−723 to −432) | −580 (−784 to −375) | −576 (−783 to −369) | 35% |
| **Against a riichi, two steps from tenpai: gain of pushing over stepping back with a safe tile, by the danger of the tile discarded** | | | | | |
| below 3% | 13,518 | +36 (−10 to +83) | +73 (+10 to +137) | 0 (−68 to +67) | 47% |
| 3 to 6% | 6,396 | −255 (−350 to −161) | −269 (−407 to −131) | −242 (−371 to −112) | 29% |
| 6 to 9% | 4,647 | −367 (−474 to −260) | −393 (−540 to −245) | −341 (−496 to −185) | 24% |
| 9 to 13% | 3,485 | −458 (−596 to −320) | −402 (−595 to −208) | −517 (−713 to −322) | 21% |
| 13% or more | 1,940 | −843 (−1,021 to −664) | −875 (−1,115 to −635) | −805 (−1,071 to −539) | 19% |
| **Against an open hand, one step from tenpai: gain of pushing over stepping back with a safe tile, by the tenpai probability of the open hand** | | | | | |
| below 15% | 11,614 | +654 (+524 to +783) | +762 (+580 to +944) | +545 (+360 to +729) | 94% |
| 15 to 30% | 6,503 | +562 (+409 to +715) | +548 (+332 to +764) | +576 (+358 to +794) | 94% |
| 30 to 45% | 4,574 | +484 (+314 to +654) | +464 (+226 to +702) | +505 (+262 to +747) | 94% |
| 45 to 60% | 3,240 | +497 (+301 to +693) | +548 (+267 to +830) | +448 (+174 to +721) | 92% |
| 60% or more | 5,068 | +286 (+143 to +430) | +297 (+87 to +506) | +276 (+79 to +474) | 86% |
| **The same, by the danger of the tile** | | | | | |
| below 3% | 26,732 | +578 (+502 to +654) | +632 (+524 to +739) | +525 (+417 to +632) | 94% |
| 3 to 6% | 2,429 | +443 (+198 to +688) | +495 (+132 to +858) | +395 (+64 to +725) | 88% |
| 6 to 9% | 943 | +66 (−338 to +470) | +13 (−557 to +584) | +116 (−457 to +689) | 82% |
| 9 to 13% | 496 | +64 (−457 to +586) | −187 (−947 to +573) | +289 (−427 to +1,005) | 76% |
| 13% or more | 399 | −251 (−791 to +289) | −493 (−1,340 to +354) | +2 (−657 to +661) | 75% |
| **Against an open hand, two steps from tenpai: gain of pushing over stepping back with a safe tile, by the danger of the tile discarded** | | | | | |
| below 3% | 14,316 | +236 (+145 to +326) | +243 (+116 to +369) | +229 (+99 to +359) | 93% |
| 3 to 6% | 420 | −147 (−555 to +262) | −135 (−783 to +513) | −157 (−672 to +358) | 74% |
| 6 to 9% | 153 | −773 (−1,484 to −61) | −753 (−1,671 to +165) | −794 (−1,905 to +316) | 61% |
| 9 to 13% | 68 | −596 (−2,539 to +1,347) | −12 (−913 to +888) | −1,114 (−4,706 to +2,478) | 53% |
| 13% or more | 43 | −777 (−2,850 to +1,297) | −1,248 (−4,900 to +2,405) | −235 (−1,810 to +1,340) | 58% |
| **Choice between two waits: gain of the wait that our model expects to have more copies in the wall, by the difference between the two estimates** | | | | | |
| all pairs | 34,354 | +381 (+232 to +529) | +392 (+181 to +603) | +370 (+160 to +580) | 62% |
| largest fifth | 15,143 | +842 (+677 to +1,007) | +831 (+593 to +1,068) | +852 (+623 to +1,081) | 72% |
| next three tenths | 13,607 | +489 (+311 to +667) | +623 (+365 to +881) | +362 (+116 to +608) | 65% |
| remaining half | 5,604 | +128 (−143 to +399) | +76 (−306 to +458) | +178 (−207 to +562) | 55% |
| **Claimed tiles: result of the discarder when the claim is made as in the original game, compared with letting the tile pass, by the effect of the claim** | | | | | |
| reaches tenpai, hand concealed until then | 6,000 | −296 (−468 to −125) | −248 (−482 to −14) | −345 (−595 to −94) | — |
| reaches tenpai, hand already open | 5,999 | −288 (−464 to −111) | −317 (−567 to −68) | −258 (−507 to −9) | — |
| one step closer, hand concealed until then | 4,000 | −56 (−293 to +182) | −93 (−436 to +249) | −18 (−348 to +311) | — |
| one step closer, hand already open | 3,999 | −19 (−257 to +219) | +189 (−156 to +535) | −227 (−554 to +100) | — |
| no advance, hand concealed until then | 2,000 | +171 (−179 to +520) | +204 (−291 to +698) | +138 (−356 to +632) | — |
| no advance, hand already open | 1,275 | +66 (−327 to +460) | −105 (−636 to +426) | +228 (−349 to +806) | — |

![Figure 12. Results of the six sets of matched replays](figures/fig12_replays.png)

*Figure 12. Results of the six sets of matched replays, with 99% intervals. (a) Against a riichi, one step from tenpai: gain in points of pushing over stepping back with a safe tile, by the danger of the tile discarded and the dora in the hand. (b) The same gain one and two steps from tenpai, against a riichi and against an open hand, by the danger of the tile; classes with fewer than 300 positions are not shown. (c) Gain of the discarder when the tile is claimed, compared with letting it pass, by the effect of the claim and by whether the hand was already open. (d) Gain of the wait that our model expects to have more copies in the wall over the other, by the difference between the two estimates.*

**Attack and defence against a riichi.** Exactly one player is in riichi, the player to act is one step from tenpai and can remain so only by discarding a tile that is not certain to be safe, and the hand also contains a safe tile. On average, always pushing cannot be distinguished from always stepping back with a safe discard (+2 points, −46 to 50), but this average conceals large differences. Where our model states a danger below 3%, pushing gains 289 points (212 to 365); between 3% and 9% the two choices cannot be distinguished; above 9% pushing clearly loses, at 13% or more by 578 points (432 to 723). The difference between the two choices falls almost linearly with the danger (Figure 12b): each additional percentage point costs about 53 points (44 to 62), and the difference reaches zero at 6.6% (5.2 to 8.0%). With the danger divided into ten finer classes, the average of every class agrees with this line.

This threshold can be explained by two cases. If the tile deals in to the riichi player at once, pushing yields 4,873 points less than stepping back; if it does not, pushing yields 336 points more. Both figures are differences in the result of the whole hand, not the points paid at once. In the following, a tile is said to pass if it does not deal in to this opponent. If $`G`$ is the gain when the tile passes and $`L`$ the loss when it deals in, the two balance at the danger

```math
p^{*} = \frac{G}{G+L} .
```

With $`G=336`$ and $`L=4873`$ this gives 6.4%, close to the 6.6% of the linear fit. Both calculations use the same positions, and $`G`$ and $`L`$ are treated here as averages that do not change with the danger, so that the agreement illustrates the meaning of the threshold and is not a separate test. In medicine, the decision whether to treat a patient is made in the same way: the benefits and harms of the treatment define a threshold, and treatment is given only if the probability of the disease exceeds it (Pauker & Kassirer, 1975).

The better the hand, the higher the threshold (Figure 12a). It is 4.8% without dora in the hand, 5.4% with one and 9.8% with two or more. The tile acceptance is the number of unseen tiles that bring the hand one step closer to tenpai; the threshold is 3.3% with fewer than 8 such tiles, 5.8% with 8 to 15 and 11.3% with 16 or more. The main reason is the gain when the tile passes. With none, one and two or more dora, $`G`$ is 227, 282 and 538; in the three classes of acceptance it is 154, 289 and 650; $`L`$ is close to 5,000 points throughout. For the dealer the cost of dealing in matters as well. If the player to act is the dealer, $`G`$ is 514 and $`L`$ only 3,906, and the threshold is 10.8%; if the riichi player is the dealer, $`L`$ is 6,230 and the threshold 4.4%; if neither is, the threshold is 5.8%. The turn has little influence: the threshold is 7.3% up to the eighth discard, 6.9% from the ninth to the twelfth and 5.6% thereafter. The linear fits, the thresholds and the analysis by the two cases were added after the results in Table 29 were known.

**The choices of players in the same positions.** In these positions against a riichi, the players pushed in 52.5% of cases and discarded a safe tile in 40.9%; in most of the remaining 6.6% they discarded a tile that was not safe and also moved away from tenpai. Below a danger of 3%, 74% pushed; at 13% or more, 35% still did. Where they pushed, 73.0% of their discards were the tile used in the replays, and the other 27.0% were another tile that also left the hand one step from tenpai. The more dangerous the tile of the replays, the more often another was chosen: in 10.7% of these positions at a danger below 3% and in 60.1% at 13% or more (Figure 13a).

These choices can be evaluated because the tiles that the players actually discarded were played out as well. They gain 143 points per position on average over always stepping back (105 to 182), with almost the same figure in the two rooms; in the positions in which the players pushed, the gain over stepping back is 257 points (187 to 328). Whether another tile was worth choosing depends on the danger of the tile of the replays. Where this was 13% or more, the players discarded another tile in 1,085 positions, and it gained 562 points on average over the tile of the replays (198 to 927). It left 3.3 fewer accepting tiles on average and lowered the danger from 13.0% to 7.1% by Table D21. Compared with stepping back, these tiles gain 235 points on average, which cannot be distinguished from zero (−59 to 530). In the classes of lower danger, no difference can be established between the tile chosen instead and the tile of the replays. In 719 other positions with a danger of 13% or more, the players did discard the tile of the replays, and they lost 449 points on average compared with stepping back (82 to 815). The two groups of positions were formed by the choices of the players and consist of different hands, so that they cannot be combined into a ranking of the three discards. What they do show is that the tile with the largest acceptance is not worth discarding when it is very dangerous.

**Decisions by a threshold.** Table 30 and Figure 13(b) compare several procedures for the decision. Each of them has two steps. First, the tile with the largest acceptance is selected among those that keep the hand one step from tenpai, and if several are equal in the number and the kinds of accepting tiles, the one with the lowest estimated danger. Then the danger of this tile is compared with a threshold: below it, the player pushes with this tile; at or above it, the player steps back. Both steps use the same estimate of the danger. With the estimate of our model and a single threshold, the gain over always stepping back is 114 points per position on average (80 to 149). With the hands divided into two classes and one threshold for each, it is 125 points (91 to 158); a good hand here has two or more dora in the 14 tiles before the discard or a tile acceptance of 16 or more, which is the case in 43% of the positions. The dora in the hand are counted by han and include red fives and the dora in the player's own melds. If the model is replaced by the danger listed in Table D21, again with two classes of hands, the gain is 115 points (77 to 153). Without any table, with the formulas of Section 4.1 and suji tiles taken at 2 to 5%, it is 113 points (78 to 148). The three estimates cannot be ranked. In these positions, no loss was found when the model was replaced by the table or by mental arithmetic.

With Table D21, the figures of the two rooms in each cell were averaged. The thresholds selected on the two halves of the games were 5.5% and 5% for ordinary hands and 11.75% and 10.75% for good ones with the table, and 3.5% and 4% for ordinary hands and 10.25% and 8.5% for good ones with the formulas. With our model they were 11% and 9.5% for good hands but only 1.25% and 2.25% for ordinary ones. The reason is that for ordinary hands any threshold between 1% and 6% gives nearly the same result, with a difference of little more than ten points per position, so that the value selected is not stable. At the table the thresholds can be remembered as 5% and 10%. Used directly, these two round figures gain 133 points with the model (97 to 169), 122 with the table (85 to 158) and 119 with the formulas (83 to 155). The danger equals the threshold exactly in 2,691 positions with the formulas and in 679 with the table; these are counted as stepping back.

Neither the table nor the formulas treat dora separately, although a dora is more dangerous than other tiles of its class (Table 9) and costs more when it deals in. A dora here is a tile of the kind shown by the dora indicator; a red five alone is not meant. When the tile is selected by the formulas, it is a dora in 2,617 positions, of which 2,607 have a replayed result. The formulas put its danger at 6.5% on average, but it dealt in at once in 8.8% of cases. When it deals in at once, pushing yields 7,633 points less than stepping back, against 4,752 for other tiles; when it passes, the gain is 247 points, against 354. If the player always pushed in these positions, the loss compared with stepping back would be 445 points on average (232 to 659). In 944 of them, however, the thresholds of 5% and 10% already require a step back; in the other 1,663, in which they allow a push, the loss is 256 points on average (from 516 less to 5 more).

We therefore tried a more cautious procedure. Among tiles equal in the number and the kinds of accepting tiles, one that is not a dora is preferred; if the tile selected in this way is still a dora, the player steps back instead of looking for a tile with a smaller acceptance; and the dora in the hand are counted as they remain after the discard, red fives included. With the thresholds of 5% and 10%, the gain is then 130 points with the formulas (95 to 164) and 131 with the table (96 to 166). Taken position by position where both procedures have a result, this is 9 points more than before (from 1 less to 19 more) and 8 more (from 3 less to 18 more). Of the 9 points with the formulas, 8 (1 to 15) come from the first step, the preference for a tile that is not a dora. The step back where the tile selected is still a dora concerns only 679 positions; there it gains 99 points on average, but with a wide margin of error (from 327 less to 525 more), so that its value by itself is not established. A red five that is not shown by the indicator does not need the same treatment. In the 629 positions in which the formulas select one, they put its danger at 9.3%, and it dealt in in 6.0% of cases, so that the danger is not underestimated; treating red fives like dora changes the average gain over all positions by only 1 point (from 5 less to 2 more).

Compared with the tiles that the players actually discarded, the thresholds of 5% and 10% yield 24 points less on average with the formulas (from 55 less to 8 more) and 21 points less with the table (from 52 less to 11 more). With the procedure for dora just described, the figures are 13 points less (from 44 less to 18 more) and 12 points less (from 43 less to 19 more). The four differences are taken position by position where both procedures have a result, and none of them can be distinguished from zero. The players of the Jade Room and the Throne Room are strong, whereas these procedures require only a count of the remaining suji and a look at the dora and the acceptance of the hand. Only the present discard is compared here; PXR makes all later decisions for all four players.

Table 31 converts the two thresholds into numbers of remaining suji by the formulas of Section 4.1. From an ordinary hand, the tiles that can be discarded are mainly 1, 2, 8 and 9 with suji, 4, 5 and 6 with suji on both sides, and honours that are already visible; with number tiles without suji the player should almost always step back. From a good hand, most tiles without suji that lie on one suji only can also be discarded while 9 to 11 or more suji remain. A 4, 5 or 6 without suji on either side requires 16 or more, and in Table D21 it stays above 10% throughout. The analyses of these paragraphs on thresholds were added after the results in Table 29 were known; the thresholds were selected on one half of the games and evaluated on the other, and then the reverse, and the round figures of 5% and 10% were chosen after the thresholds selected in this way were known. The procedure for dora was in turn added after the results of these two figures were known.

*Table 30. Average gain per position of several procedures over always stepping back with a safe tile, against a riichi and one step from tenpai (points, with 99% intervals). Apart from the discards of the players, every procedure first selects the tile with the largest acceptance and then decides between discarding it and stepping back; the player also steps back if the danger equals the threshold. Among tiles of equal acceptance, the rows with our model take the tile that the model rates safest; the rows with Table D21 decide by the table and then by the formulas; the rows with the formulas decide by the formulas alone; remaining ties are broken by the order of the tiles. The separate treatment of dora is described in the text. The shares of pushes refer to all 42,181 positions. The number of positions is the denominator of the average: the row for the players omits the 58 positions in which they declared a quad, and the other rows with fewer than 42,181 positions omit those in which the procedure pushes with a tile that had not been played out, whereas stepping back counts as zero. Because the denominators differ, differences between rows deviate slightly from those taken position by position in the text.*

| Procedure | Positions | Share of hands kept | Both rooms | Jade Room | Throne Room |
|---|---:|---:|---:|---:|---:|
| Always pushing | 42,181 | 100.0% | +2 (−46 to +50) | +17 (−51 to +85) | −13 (−81 to +55) |
| Actual discards of the players | 42,123 | 52.5% | +143 (+105 to +182) | +142 (+88 to +197) | +145 (+90 to +200) |
| Danger by our model, one threshold | 42,181 | 55.9% | +114 (+80 to +149) | +114 (+66 to +162) | +115 (+66 to +164) |
| Danger by our model, one threshold for each class of hand | 42,181 | 45.5% | +125 (+91 to +158) | +130 (+84 to +176) | +119 (+72 to +167) |
| Danger by Table D21, one threshold for each class of hand | 42,149 | 59.0% | +115 (+77 to +153) | +131 (+78 to +185) | +99 (+44 to +153) |
| Danger by the formulas of Section 4.1, one threshold for each class of hand | 42,143 | 50.6% | +113 (+78 to +148) | +121 (+73 to +170) | +105 (+54 to +155) |
| Danger by our model, thresholds of 5% and 10% | 42,181 | 58.0% | +133 (+97 to +169) | +143 (+92 to +194) | +123 (+72 to +174) |
| Danger by Table D21, thresholds of 5% and 10% | 42,152 | 53.6% | +122 (+85 to +158) | +133 (+81 to +184) | +111 (+59 to +163) |
| Danger by the formulas of Section 4.1, thresholds of 5% and 10% | 42,139 | 52.9% | +119 (+83 to +155) | +125 (+75 to +175) | +112 (+61 to +164) |
| Danger by our model, thresholds of 5% and 10%, dora treated separately | 42,142 | 55.3% | +134 (+99 to +170) | +145 (+95 to +194) | +124 (+74 to +174) |
| Danger by Table D21, thresholds of 5% and 10%, dora treated separately | 42,098 | 50.3% | +131 (+96 to +166) | +143 (+94 to +191) | +120 (+70 to +170) |
| Danger by the formulas of Section 4.1, thresholds of 5% and 10%, dora treated separately | 42,094 | 49.6% | +130 (+95 to +164) | +137 (+89 to +185) | +123 (+73 to +173) |

*Table 31. Smallest number of remaining suji at which the danger of the tile to be discarded, by the formulas of Section 4.1, is below the threshold; the figures do not apply if this tile is a dora shown by the indicator. Nor do those for a 2, 3, 7 or 8 with suji if the suji comes from a riichi declaration tile 4, 5 or 6 discarded from the hand (Section 4.3): in the positions in which the formulas, with the separate rule for dora, push, such a tile was discarded in 383 replays and dealt in at once in 8.9% of them, against an average estimate of 3.5%; the procedures of Table 30 do not treat these tiles separately. A dash means that it is not below the threshold even with 18 suji. The values of 17 for an ordinary hand and 16 for a good one hardly ever occur in play: of the 42,181 tiles selected by the formulas (before the separate treatment of dora), only 7 were a 1 or 9 without suji of the first kind, none a 4, 5 or 6, and only 14 were of the second kind. When 4 or fewer suji remain, even suji tiles require care: in Table D21 the average is then 6.4% for a 2 or 8 with suji and 8.1% for a 3 or 7, both above the values of the formulas.*

| Tile to be discarded | Danger by the formulas | Ordinary hand (below 5%) | Good hand (below 10%) |
|---|---|---:|---:|
| Honour, three or more copies visible | 0.3% | any | any |
| Honour, two copies visible | 25% divided by the number | 6 | 3 |
| Honour, only the copy in the hand visible | 50% divided by the number | 11 | 6 |
| 1, 2, 8, 9 with suji; 4, 5, 6 with suji on both sides | 2 to 3% | any | any |
| 3, 7 with suji | 5% | — | any |
| 1, 9 without suji; 4, 5, 6 with suji on one side only | 80% divided by the number | 17 | 9 |
| 2, 8 without suji | 90% divided by the number | — | 10 |
| 3, 7 without suji | 100% divided by the number | — | 11 |
| 4, 5, 6 without suji on either side | 150% divided by the number | — | 16 |

![Figure 13. Choices against a riichi](figures/fig13_choices.png)

*Figure 13. Choices against a riichi. (a) Choices of the players of the recorded games in the positions of the replays, one and two steps from tenpai, by the danger of the tile pushed in the replays: a push with this tile; a push with another tile; no push, a few quads included. (b) One step from tenpai: average gain per position of several procedures over always stepping back, with 99% intervals, in the order of the first six rows of Table 30.*

**Hands one step from tenpai and tenpai hands.** Section 8.2 examines hands that are already tenpai. There, the gain of a chasing riichi falls by only 650 to 700 points when the discard changes from a safe tile to a 4, 5 or 6 without suji on either side, whereas the wait and the value of the hand can change it by more than 2,000. The danger of the tile therefore seldom changes the decision. One step from tenpai, a tile that passes gains only about 340 points on average, and a danger of a few per cent is enough to reverse the decision.

**Attack and defence against an open hand.** The situation is quite different when no player is in riichi and exactly one opponent has open melds. The other conditions are the same, except that the safe tiles are those that this opponent has discarded and those that have passed since the last change of the opponent's hand, 30,999 positions in all. Pushing gains 533 points on average over stepping back (463 to 603), and the players pushed in 92.7% of cases. Even when our model puts the probability that the opponent is tenpai above 60%, pushing still gains 286 points (143 to 430). A high tenpai probability is therefore not in itself a reason to give up the attack; what counts is the danger of the tile to be discarded. The gain falls by about 50 points for every percentage point of danger (25 to 74) and reaches zero only at 12.2% (6.7 to 17.7%), above the 6.6% found against a riichi (Figure 12b), although the 99% interval of the difference, −0.4 to 11.6 percentage points, just includes zero. Two reasons are possible. Less is lost by dealing in to an open hand: if the tile deals in at once, pushing yields 3,280 points less than stepping back, against 4,873 for a riichi. And more is gained when the tile passes, 585 points on average, against 336 for a riichi. Entered into the formula above, 585 and 3,280 give 15.1%, which lies within the interval of the linear fit. If the opponent shows two or more dora in the melds, the threshold falls to 5.3% (0.1 to 10.6%). Only 972 positions are of this kind, however, and in only 13 of them did the tile deal in at once to this opponent, so that the figure is a rough guide at most.

The danger exceeds 12% in fewer than 2% of these 30,999 positions, so that it makes little difference whether the decision follows a threshold. Compared with always discarding a safe tile, always pushing gains 533 points and a threshold on the danger stated by our model (18.25% and 6.25%, selected on the two halves of the games) 531, and the two cannot be distinguished. The tiles that the players actually discarded gain 568 points on average (499 to 637), which cannot be distinguished from either procedure. Table D24 gives deal-in rates against one or two open melds after twelve or more discards. In it, rates above 12% occur only where the opponent is discarding drawn tiles in succession and the tile accounts for a fifth or more of the remaining suji. Opponents with three or more open melds, not listed there, are mostly tenpai by that time (Table 13) and require more care still. The linear fit and the analysis by cases in these two paragraphs were likewise added after the results in Table 29 were known.

**Hands two steps from tenpai.** Two further sets of replays, with 29,986 positions against a riichi and 15,000 against an open hand, cover hands two steps from tenpai under the same conditions and procedures. Such positions are not rare. Per player and game, they arise in 1.3 hands one step and 0.6 hands two steps from tenpai against a riichi, and in 1.6 and 1.0 hands against an open hand. Table 32 gives the thresholds for the different kinds of hands in all four sets, each with its 99% interval.

*Table 32. Thresholds between attack and defence for different kinds of hands. The average gain of pushing is relative to stepping back with a safe tile, in points, with 99% intervals; the next two columns give this gain when the tile passes and when it deals in at once to this opponent; the few cases in which only another player wins on it are counted as a pass. The dora in the hand are counted in the 14 tiles before the discard and include red fives. The threshold is the danger at which the gain reaches zero according to a linear fit, with its 99% interval; values below zero are written as 0 (for two steps from tenpai against a riichi of the dealer, the fitted value is −0.17%). A dash means that a fall of the gain with the danger could not be established, so that no threshold is given.*

| Situation | Positions | Average gain of pushing | When the tile passes | When it deals in at once | Threshold (%) |
|---|---:|---:|---:|---:|---:|
| **Riichi, one step from tenpai** | 42,181 | +2 (−46 to +50) | +336 | −4,873 | 6.6 (5.2 to 8.0) |
| no dora | 14,047 | −78 (−153 to −2) | +227 | −4,859 | 4.8 (2.3 to 7.2) |
| one dora | 16,147 | −59 (−135 to +18) | +282 | −5,016 | 5.4 (3.7 to 7.1) |
| two or more dora | 11,987 | +177 (+76 to +278) | +538 | −4,709 | 9.8 (7.2 to 12.5) |
| acceptance below 8 | 7,098 | −156 (−252 to −59) | +154 | −5,241 | 3.3 (1.0 to 5.6) |
| acceptance 8 to 15 | 26,821 | −34 (−93 to +24) | +289 | −4,824 | 5.8 (4.4 to 7.1) |
| acceptance 16 or more | 8,262 | +256 (+127 to +384) | +650 | −4,764 | 11.3 (7.8 to 14.9) |
| two or more dora and acceptance 16 or more | 2,270 | +559 (+275 to +843) | +962 | −4,331 | 13.1 (8.7 to 17.6) |
| player is the dealer | 10,238 | +226 (+116 to +336) | +514 | −3,906 | 10.8 (7.6 to 14.0) |
| riichi player is the dealer | 12,806 | −115 (−203 to −26) | +305 | −6,230 | 4.4 (2.1 to 6.8) |
| neither is the dealer | 19,137 | −40 (−104 to +24) | +262 | −4,484 | 5.8 (4.6 to 7.0) |
| **Riichi, two steps from tenpai** | 29,986 | −203 (−242 to −164) | +46 | −5,161 | 1.2 (0.3 to 2.1) |
| no dora | 10,623 | −247 (−306 to −188) | +1 | −5,044 | 0.5 (0.0 to 1.6) |
| one dora | 12,068 | −203 (−265 to −140) | +51 | −5,388 | 0.7 (0.0 to 2.1) |
| two or more dora | 7,295 | −138 (−224 to −52) | +104 | −4,969 | 2.9 (1.2 to 4.7) |
| acceptance up to 15 | 10,773 | −195 (−248 to −142) | +9 | −5,056 | 0.5 (0.0 to 2.0) |
| acceptance 16 to 23 | 9,231 | −204 (−275 to −133) | +52 | −5,164 | 1.9 (0.8 to 2.9) |
| acceptance 24 or more | 9,982 | −210 (−287 to −132) | +82 | −5,242 | 1.3 (0.0 to 3.4) |
| player is the dealer | 6,097 | −108 (−201 to −15) | +103 | −4,215 | 2.9 (0.8 to 5.0) |
| riichi player is the dealer | 9,938 | −302 (−375 to −229) | +27 | −6,896 | 0.0 (0.0 to 1.8) |
| neither is the dealer | 13,951 | −173 (−224 to −122) | +35 | −4,346 | 1.6 (0.5 to 2.8) |
| **Open hand, one step from tenpai** | 30,999 | +533 (+463 to +603) | +585 | −3,280 | 12.2 (6.7 to 17.7) |
| no dora in the melds | 27,388 | +545 (+470 to +621) | +591 | −2,941 | 12.8 (5.4 to 20.2) |
| one dora in the melds | 2,639 | +438 (+223 to +652) | +535 | −4,387 | — |
| two or more dora in the melds | 972 | +442 (+52 to +832) | +557 | −8,046 | 5.3 (0.1 to 10.6) |
| **Open hand, two steps from tenpai** | 15,000 | +208 (+120 to +296) | +238 | −3,870 | 3.2 (0.4 to 6.1) |
| no dora in the melds | 13,904 | +215 (+122 to +308) | +240 | −3,506 | — |
| one dora in the melds | 727 | +174 (−142 to +489) | +243 | −4,800 | — |
| two or more dora in the melds | 369 | +18 (−458 to +494) | +172 | −6,938 | — |
| acceptance up to 16 | 5,610 | −15 (−145 to +115) | +2 | −3,231 | — |
| acceptance 17 to 23 | 4,719 | +213 (+62 to +364) | +247 | −3,818 | — |
| acceptance 24 or more | 4,671 | +471 (+291 to +651) | +516 | −4,349 | 5.3 (0.8 to 9.7) |

Against a riichi, a hand two steps from tenpai is hardly ever worth a push. On average, pushing costs 203 points compared with stepping back (164 to 242). At a danger below 3% the two choices cannot be distinguished; from 3% upwards pushing clearly loses in every class, at 13% or more by 843 points (664 to 1,021). The linear fit gives a threshold of only 1.2% (0.3 to 2.1%), and of only 2.9% (1.2 to 4.7%) with two or more dora in the hand. In a finer division, pushing gains 77 points at a danger below 1% (21 to 132), and between 1% and 4% no difference can be established. The loss when the tile deals in at once is almost the same as one step from tenpai, about 5,000 points, but when the tile passes, only 46 points are gained on average (12 to 80), against 336 one step from tenpai. The difference lies mainly in the chance of winning. Where the tile passes, the player finally wins in 8.0% of cases after a push and in 2.7% after stepping back if the hand is one step from tenpai, but only in 2.2% and 0.9% if it is two steps away. Divided by the outcome of the hand, wins contribute about 414 points to the gain from pushing one step from tenpai and about 98 two steps from it; the other outcomes reduce the gain by 78 and 52 points. A large tile acceptance does not change this result: with an acceptance of 24 or more the threshold is still only 1.3%.

The players pushed in 34.6% of these positions. In 32.4% of these cases they discarded another tile that also left the hand two steps from tenpai, and in 86.2% where the danger of the tile of the replays was 13% or more. Over all positions, the tiles that they actually discarded cannot be distinguished from always stepping back (−11 points, −35 to 14), nor can they in the positions in which the players pushed (−25 points, −92 to 43). At a danger of 6 to 9%, however, players still pushed in 23.6% of cases, and in these positions they lost 370 points on average compared with stepping back (137 to 603). A threshold on the danger stated by our model gains 20 points on average over always stepping back (5 to 35) and 30 over the actual discards of the players (7 to 54); both differences are small. Against a riichi, a player who is two steps from tenpai and holds a safe tile should therefore usually discard it. On average, only tiles with a danger of up to about 1% are worth pushing, such as an honour of which three or more copies are visible, that in the hand included. For both sets of hands two steps from tenpai, the main classes and the linear fits were fixed in writing before the replays; the finer division, the comparison of procedures, and the joint analysis of danger and tile acceptance below, were added after the main results were known.

Against an open hand, pushing still gains 208 points on average (120 to 296), but this is only about four tenths of the 533 points gained one step from tenpai. The gain is 236 points at a danger below 3% (145 to 326). In the four classes above 3% the averages are negative; that of 6 to 9% is clearly so, and the other three cannot be distinguished from zero. The linear fit gives a threshold of 3.2% (0.4 to 6.1%), far below the 12.2% found one step from tenpai. The loss when the tile deals in at once does not differ much, 3,870 against 3,280 points, while the gain when the tile passes falls from 585 to 238 points. Here the tile acceptance is important: with an acceptance of 24 or more, pushing gains 471 points on average (291 to 651), with 17 to 23 it gains 213 (62 to 364), and with 16 or fewer no gain is found. Nor is a gain found once the probability that the opponent is tenpai exceeds 30%. Danger and acceptance can also be considered together. In the 8,901 positions with a danger below 3% and an acceptance of 17 or more, pushing gains 384 points on average (264 to 505), and the two rooms agree; in the 213 of these positions in which the opponent shows two or more dora, however, no gain is found (−14 points, −669 to 641). With the same danger but an acceptance of 16 or fewer, no gain is found (−9 points, −143 to 125), nor is one found at a danger of 3% or more, whatever the acceptance. If the player pushes only where both conditions are met and steps back otherwise, the average over all 15,000 positions exceeds that of always stepping back by 228 points (156 to 300); compared with a rule that considers only whether the danger is below 3%, no difference was found (+3 points, −45 to 51). The further condition that the opponent shows fewer than two dora hardly changes the average over all positions (+0.2 points, −9.1 to 9.5). A threshold on the danger stated by our model gains 224 points on average over always stepping back, which cannot be distinguished from the 208 points of always pushing. The players pushed in 91.4% of cases; the tiles that they actually discarded gain 240 points on average (153 to 327), which cannot be distinguished from either procedure.

**The choice between two waits.** In the positions considered here, no player is in riichi and a concealed hand can become tenpai with either of two waits by different discards. The two waits have equal numbers of unseen tiles, and their average riichi values, calculated as described in Appendix C, differ by no more than ten per cent. With the selection used here, such positions are uncommon; a player meets one in about eight games. In both branches riichi is declared. The wait that our model expects to have more copies in the wall gains 381 points on average over the other (232 to 529) and raises the win rate by 4.2 percentage points. In the fifth of the positions with the largest difference between the two estimates, the gain is 842 points (677 to 1,007); in the half with the smallest difference, no gain is found. On average, the estimated differences are accurate: for every copy by which the two estimates differ, the numbers actually in the wall differ by 0.98 (0.94 to 1.03).

Most of this gain can be obtained without a model. Table 19 gives the rates at which waiting tiles of the various classes appear within five turns. If these rates are added over all unseen copies of the waiting tiles and the wait with the larger total is chosen, the gain over the other wait is 351 points on average (215 to 488), and 668 points (376 to 960) when the totals differ by 0.3 tiles or more. This comparison was added after the preceding results were known, but the table comes from the other half of the games and was not adjusted for the purpose. The two procedures gain in different ways. With the table, the whole increase in the win rate comes from the discards of others: the rate of wins on a discard is 4.5 percentage points higher, and no change in the rate of self-draws is found. With the model, both rates are about 2 percentage points higher. When the two procedures agree, the gain is 609 points (425 to 794); when they disagree, neither is found to be better. Both kinds of information are thus useful: how many copies of the waiting tiles are left in the wall, and how readily the other players discard these tiles. An overly simple procedure is not enough. If the wait whose neighbouring tiles have been discarded in more kinds is simply chosen, its waiting tiles are indeed slightly more often in the wall, but no gain is found (+9 points, −167 to 186; +114 points, −72 to 301, when both waits are on number tiles). How much the discards of others matter is clearest for honours. When one of two pair waits (seven pairs included) is on an honour and the other on a number tile, the honour gains 942 points on average (397 to 1,488), almost entirely through the discards of others.

The same results show how well the players themselves chose. When they chose one of the two waits, their choice agreed with that of our model in 61.6% of cases, and in 72.4% in the fifth with the largest difference. When they agreed with it, the wait chosen gains 580 points on average over the other (373 to 786); when they did not, the choice of the model is not found to be better (124 points, −155 to 403). In 29,348 positions the player chose one of the two waits. Relative to the average of the two, the waits chosen by the players gain 154 points there (71 to 237), those of the model 202 (119 to 284) and those by the table 193 (118 to 268). The table exceeds the players by 39 points (−46 to 124), and the three cannot be ranked. Both branches of the replays declare riichi, but not all of these players did. In the 14,051 positions in which the player did declare riichi, the waits chosen by the players gain 219 points (101 to 337) and those of the model 184 (66 to 302), which again cannot be ranked. A decision by the table is thus not found to be worse than those of the players of the two rooms.

**The cost of a claimed tile.** The results of this set were discussed in Section 5.3: a claim that makes an opponent tenpai costs the discarder 292 points on average, and a claim that only advances the hand has no measurable cost.

**A worked example.** A constructed position shows how the figures of the preceding sections are combined. Tiles are written as a number followed by m (characters), p (circles) or s (bamboo); E is the east wind and P the white dragon. It is East 1, the dora is 6s (the indicator is 5s), no player is in riichi, and only the player to the right has open melds. We sit in the west seat, the player to the right in the north seat. That player first discarded 9s, 1m, P, 2p and 1s, then used 4p and the red 5p to claim (*chii*) our 3p, discarded 3m, 8p and 2s from the hand, and after that E, 2m, 1p and 9p, each just drawn, for a total of 12 discards. Among the discards of the other two opponents, those that matter for the counts below are two 1m, two 9s, one 7m and one 8m; the 7m and the 8m were discarded before the 2s, and no tile that has passed since then excludes another suji. The discards not listed, our own included, do not affect the counts below. We have just drawn 6m and hold 236m, 456p, 345788s and a pair of P, without a red five, one step from tenpai. Discarding 6m keeps the largest tile acceptance, 13 tiles: four each of 4m and 6s, two of 8s, and one each of 1m, 9s and P. A discard of 7s or 8s would also keep the hand one step from tenpai, but with an acceptance of only 8 and 10. The tiles that are certain to be safe against the player to the right are 2m, 3m and P, and discarding any of them moves the hand one step back.

The reading proceeds in four steps. The first is whether the opponent is tenpai. For one open meld, 12 discards and four consecutive discards of drawn tiles, Table 13 gives a tenpai rate of 62%. The second is how dangerous 6m is if the opponent is tenpai. The opponent's own discards have eliminated 10 suji. Eight remain: 4–7, 5–8 and 6–9 in characters, 3–6 and 4–7 in circles, and 3–6, 4–7 and 5–8 in bamboo. Scored by the unseen tiles, they count 12, 9, 9, 4, 6, 6, 8 and 12, a total of 66. Of the two suji of 6m, 3–6 has been eliminated and only 6–9 remains, so the share of 6m is 9 out of 66, about 14%. According to Figure 4(b), a tile with a share of 10 to 20% deals in at a rate of 10.3% against an open hand that is tenpai. The product of the two steps is a danger of about 6.4%; the direct count for tiles of this kind is 6.1% (Table D24). The third step is the payment. The value of such an open hand with one visible dora averages 4,453 points, so that, as a rough estimate, discarding 6m costs slightly less than 300 points on average. The fourth step is whether this risk is worth taking. Although the opponent is tenpai with a probability of more than 60%, the danger of 6m is only about 6%, below the threshold of about 12% against an open hand. For an opponent who shows one dora, Table 32 gives no threshold from a linear fit; a rough estimate from the two averages in that row is about 11%, which is still higher than the danger of 6m. In the replays, pushing gains 443 points on average at a danger of 3 to 6% (198 to 688), while at 6 to 9% no difference can be established (+66 points, −338 to 470) (Table 29). By these figures the choice here is 6m, which keeps the hand one step from tenpai. They come from different counts and together give only the order of magnitude; this hand itself was not replayed.

If the player to the right had no open meld but had declared riichi with the 2s, and no tile discarded by other players since then excluded another suji, the same 8 suji would remain and the conclusion would be reversed. The 6m then belongs to the 4, 5 and 6 with suji on one side only. The formula gives 80% divided by 8, or about 10%, and Table D21 gives about 10.5% on average over the two rooms, above the threshold of 5% for an ordinary hand, and the player should step back. A discard of 2m or 3m leaves an acceptance of 38 tiles, that of P one of 34, so that by the procedure of the replays 2m or 3m should be discarded.

*Practical implication.* For a hand one step from tenpai against a single riichi, with a safe tile to fall back on whose discard moves the hand away from tenpai, the tile with the largest acceptance among those that keep the hand one step from tenpai is considered first; if several are equal in the number and the kinds of accepting tiles, one that is not a dora is preferred, and then the safest; its danger is then estimated with the formulas of Section 4.1 or from Table D21. With an ordinary hand, the tile should be discarded only if its danger is below 5%; with a hand that retains two or more dora after the discard (red fives included) or has a tile acceptance of 16 or more, only if it is below 10%. At or above the threshold, a safe tile should be discarded; at the next turn the new position is judged in the same way. The dora meant here are those shown by the indicator; if the tile selected in this way is still one of them, the more cautious choice is a safe tile. A red five that is not shown by the indicator is judged like other tiles. When 4 or fewer suji remain, or when the suji of a 2, 3, 7 or 8 comes from a riichi declaration tile 4, 5 or 6 discarded from the hand, a suji tile should not be regarded as safe. In fits by dealer status, the average threshold is 10.8% when the player is the dealer and 4.4% when the riichi player is, against 6.6% over all positions. A dealer can thus take somewhat more risk, and against a dealer's riichi less risk is advisable, but how much has not been tested in combination with the two thresholds above. Two steps from tenpai, the threshold is only about 1%, and a safe tile should usually be discarded. When no player is in riichi, only one opponent has open melds and the hand is one step from tenpai, the threshold is about 12%, and the hand can usually be continued; if this opponent shows two or more dora, the threshold is much lower, about 5% in the replays, a figure with a wide margin of error. Two steps from tenpai, a gain from continuing the hand is found only if the danger of the discard is below 3% and the tile acceptance is 17 or more; positions in which the opponent shows two or more dora are too few for a conclusion, and caution is advisable there. For a concealed hand with no riichi on the table, when two waits have equal numbers of unseen tiles and similar values, the wait whose tiles are more likely to appear according to Table 19 should be chosen. *Open issue.* PXR makes all later decisions in the replays, and with human players the thresholds may be somewhat different. How much acceptance may be given up for safety has been examined only in the cases that players themselves chose, not systematically. Only points are considered, not the placement at the end of a game, and hands three or more steps from tenpai were not examined.

### 7.5 Two factors with very small measured effects

**Karagiri.** A player who holds a tile and draws another copy of it can discard either copy. The discard of the copy from the hand is said to mislead the opponents, because it resembles a change of the hand. We examined 7,064,956 opportunities for karagiri and recorded the first tile that each of the other three players subsequently discarded. Different hands of the same player were compared, with allowance for the visible situation. In the Jade Room, for open hands without any riichi, 27.0% of these tiles were certain to be safe against the player after the discard of the drawn copy, and 0.35 percentage points more after karagiri. In the Throne Room no difference was found. For concealed hands without any riichi, and after another player's riichi, no difference was found in either room, with estimates between −0.06 and 0.13 percentage points. On this outcome, karagiri has no material effect. Whether it distorts the opponents' estimate of the waits was not measured.

**The past games of a player.** For 61 very active accounts, nearly all from the Throne Room, a model was given the earlier games of each player. With the player's tiles visible, the model predicts the next discard from a concealed hand, without any riichi on the table, with an accuracy of 71.4% when it uses these earlier games and of 70.0% when it uses average habits only, a difference of 1.44 percentage points. With the player's hand hidden, no gain in identifying the waits was detected: in 9,150 riichi hands of these players, the tile named was a waiting tile in 14.9% of cases with their own habits and in 15.0% with average habits, a difference of −0.1 percentage points (−1.0 to 0.8). This interval still allows a small gain.

---

## 8 Applications beyond reading

The method is not specific to reading. This section applies it to five further subjects and summarises a sixth, treated in an earlier paper; Table 33 lists all six.

*Table 33. Results on six further subjects.*

| Subject | Quantity | Evidence | Result |
|---|---|---|---|
| Tile efficiency | Tile acceptance of a perfect 1-shanten hand | Enumeration of 16,903,767 hands | 11 to 28 tiles; exactly 20 in 57.9% of hands |
| Push/fold | Gain of a chasing riichi over folding, with a concealed tenpai hand against a riichi | 1,296 published cells, matched replays | Of the 429 cells with sufficient data, the book favours the riichi in 415, and the replays confirm this in 297 in both halves of the data; of the 14 that favour folding, none is confirmed in both; no cell is clearly reversed in both |
| Riichi and dama | Gain of riichi over dama, by hand value and stage | 465,322 hands, each played out both ways | For a non-dealer, the highest value at which a gain of riichi is established declines with the stage of the hand: from mangan to 3,900 points for two-sided waits, and from 3,900 points to none for gukei waits, whose late estimates up to 3,900 points are mostly positive but not distinguishable from zero |
| Human players and a strong AI | Value of each disagreement | 98,258 disagreements, each played out | The largest differences concern hand development and push/fold decisions |
| Self-consistency of AI systems | Change of the recommended move when two suits are interchanged | 5,000 positions | The recommendation changes in 5.6% of positions for Miai, 3.8% for Mortal and 0.3% for PXR |
| Strength of a player | Separation of luck from skill | A provably unbiased correction | See feierbuqiu (2026a) |

### 8.1 Tile efficiency: exact enumeration

Some quantities require no recorded games. A *perfect 1-shanten* hand (*kanzen iishanten*) is the best common form one step from tenpai: two complete sets, a pair, a two-sided pattern, and a second two-sided pattern with one of its tiles doubled, where the thirteen tiles admit no arrangement with three sets. Textbooks assign it a tile acceptance (*ukeire*) of 20. Enumeration of all 16,903,767 such hands gives a range of 11 to 28, with exactly 20 in 57.9% of cases. Copies used elsewhere in the hand reduce the number, and adjacent sets that can be rearranged increase it.

The same enumeration covers other forms of 1-shanten hands. Of the 98,521,596,000 possible hands of thirteen tiles, 2,318,256,996 (2.35%) are 1-shanten in the regular form of four sets and a pair. Table 34 considers those that consist of two complete sets, a pair, two incomplete shapes and one surplus tile and admit no arrangement with three sets, and divides them into five classes by their incomplete shapes. Together they comprise about two thirds of all 1-shanten hands.

*Table 34. Form of a 1-shanten hand and its tile acceptance (number of tiles). Complete enumeration; only the tiles in the hand itself are deducted.*

| Shape | Example (shapes in different suits) | Hands | Fewest | Median | Most | Most frequent |
|---|---|---:|---:|---:|---:|---:|
| Perfect 1-shanten: two two-sided shapes, the surplus tile doubling one of their tiles | 5-5-6 and 7-8 | 16,903,767 | 11 | 20 | 28 | 20 (57.9%) |
| Two two-sided shapes, the surplus tile unrelated to them | 5-6 and 7-8 with an isolated tile | 124,760,163 | 8 | 16 | 29 | 16 (48.6%) |
| One two-sided shape and one double closed shape | 5-6 and 3-5-7 | 6,544,575 | 12 | 16 | 23 | 16 (65.0%) |
| One closed shape and one double closed shape | 2-4 and 3-5-7 | 9,175,827 | 8 | 12 | 23 | 12 (59.6%) |
| All others, such as those with an edge shape or a second pair | 1-2 and 7-8 | 1,379,802,759 | 4 | 8 | 25 | 8 (37.9%) |

Two conclusions follow. First, the incomplete shapes determine the acceptance. If the surplus tile doubles a tile of a two-sided shape, the median rises from 16 to 20; the four additional tiles are the two remaining copies of each of two kinds, which complete a triplet instead of a sequence. If one of the two shapes is closed instead of two-sided, the median remains 16 as long as the surplus tile extends it to a double closed shape such as 3-5-7; if the other shape is closed as well, it is 12. Two ordinary closed shapes accept only about four tiles each and belong to the last row of the table. Second, the acceptance varies considerably within each class, the largest value being about two to six times the smallest. The figures of 20 and 16 given in textbooks are the most frequent values, and the tiles should still be counted for the hand at the table. By number of hands, the first four classes together make up only about one tenth of the five; for the remaining nine tenths the median is 8.

The heuristic of multiplying tiles by points (Section 2.4) belongs to the same category. Figure 14a shows how quickly the product departs from the exact probability. With at least two draws left, the product overrates every wait of more than one tile, and the error is larger for the wait with more tiles. For a hand that can win only by self-draw, when two waits differ in both size and value, the one with fewer tiles and more points is therefore better, relative to the other, than the product suggests. The difference increases with the number of draws left.

### 8.2 Push/fold decisions: examination of a published table

*New Scientific Mahjong* contains a push/fold table of 1,296 cells for a concealed tenpai hand when exactly one opponent is in riichi and the other two have closed hands without riichi, classified by dealer, turn, wait, value and the danger of the tile to be discarded. Each value is the gain in points of the chasing riichi over folding and derives from a simulator that nisi developed for the book.

For these cells we selected recorded positions that meet these conditions from both rooms and divided them into two disjoint halves. For each position the wall was completed in two ways, and on each wall the position was played out under several plans, two of which are compared here. Under the first plan, the player declares a chasing riichi and thereafter, apart from wins and the concealed quads that the rules allow, discards every tile drawn. Under the second, the player folds for the remainder of the hand by a fixed rule, discarding safe tiles and, where none is available, the tile rated safest by a danger table, but still winning when possible. This table was compiled for the present study and averages the ninth-turn danger rates of *New Scientific Mahjong* and *Statistical Mahjong Tactics*; where only one of the books gives a value, that value is used. Mortal played the other three seats. The results exclude the counters and the riichi bets left over from earlier hands. The waits are classified after the glossary, the tables and the examples of the book, and all waits on three or more kinds of tile are counted as three-sided (Appendix C); a closed wait has suji by the discards of the player who declares the chasing riichi, not by those of the first riichi player. The two halves contain 216,296 and 211,907 positions that meet these definitions.

In 429 cells there were at least one hundred positions in both halves. The book favours the chasing riichi in 415 of them and folding in 14. The 99% interval of the replays lies entirely on the side of the book in 320 cells in one half of the data and in 322 in the other. It does so in both halves in 297 cells, all of them among the 415 that favour the riichi, in only one half in 48 and in neither in 84. The 14 cells that favour folding contain few positions: in each half, the averages of 13 of them have the same sign as in the book, but no cell is established in both halves. In each half, the interval of one cell lies entirely on the opposite side, but the two cells are not the same, and with the two halves combined the intervals of both include zero. The averages of 21 cells in one half and 18 in the other have the opposite sign; apart from the two cells just mentioned, all of their intervals include zero. With the cells weighted by their numbers of positions, the line fitted to the replayed and the published values has a slope of 1.01 in one half and 0.99 in the other. In each half, the 99% interval contains the published value in 404 cells.

In points, the replayed values are 103 (55 to 151) and 121 (67 to 174) lower on average. Two conditions differ, however. The first is that the folding player sometimes wins. In the folding curves that the publisher provides for the book, the win rate is zero throughout (Hobby Japan, n.d., Theme 6), whereas in our replays the folding player wins when possible, which makes the gain of the chasing riichi smaller. If only the accounting is changed and the result of the folding player is set to zero whenever that player wins, the average differences become 26 points higher (from 20 lower to 73 higher) and 9 points higher (from 43 lower to 60 higher), and neither can be distinguished from zero. The second is the value of the hands. Each class of the book stands for a single value, whereas the hands that fall into it in these 429 cells are worth 8 to 19% more on average, which makes the gain of the chasing riichi larger. After the results were known, we therefore made the comparison in another way. Instead of the single value of each class, the published values of the two neighbouring classes were interpolated linearly at the average value of each hand and subtracted from the replayed result; hands above the highest published value (8,000 points for a non-dealer, 12,000 for the dealer), 6% of all, have no value to interpolate and are left out. In this comparison, and with the wins of the folding player set to zero, the replays lie 193 points below the book (161 to 224), 187 and 199 points in the two halves; with a cubic curve through the four published values, or with interpolation in the logarithm of the value, the figure is 212 or 219 points.

By the waiting tiles, the hands that wait on three or more kinds of tile fall into two groups. If the waiting tiles are exactly 1-4-7, 2-5-8 or 3-6-9 of one suit, the replays lie only 106 points below the book on average by linear interpolation, with a 99% interval from 212 lower to 0.2 higher that just includes zero; with the other two interpolations the figures are 142 (36 to 248) and 156 points (50 to 261), and the intervals exclude zero. Whether this group differs from the book therefore still depends on the interpolation. For the other combinations they lie, by linear interpolation as in the rest of this paragraph, 655 points below it (526 to 785): 813 points (674 to 952) for hands that wait on exactly three kinds, whereas no difference is found for those that wait on four or more (184 points higher, from 37 lower to 404 higher). The book does not say whether its three-sided wait includes the other combinations. On average, 8.1 waiting tiles are unseen in the first group and 7.3 in the second. Two-sided waits lie 204 points below the book (142 to 266), and closed waits without suji on 3 or 7 and on 4 or 6 lie 162 and 155 points below; closed waits on a 3 or 7 of which exactly two copies are visible lie 378 points below (69 to 687, from only 2,316 hands), and for triplet waits on an honour no difference can be established. The replays and the book thus agree closely in direction; after these adjustments, the gain of the chasing riichi is about two hundred points smaller on average in the replays. Recorded games can cover about one third of the table.

**The weight of each factor.** Some cells differ in one factor by a single step and agree in the other four, so that their comparison shows the effect of this factor (the two cells consist of different hands). Table 35 shows by how much each step changes the gain of the chasing riichi over folding. The wait and the value of the hand have the largest effects. A change from a two-sided wait to a triplet wait on an honour costs about 800 points, to a closed wait on 2 or 8 with suji about 1,500, and to a closed wait without suji about 2,000. When the lowest and the highest class are compared directly, an increase in value from 1,300 to 8,000 points adds 2,750 to 2,900. The danger of the tile to be discarded matters far less: from a safe tile to a 4, 5 or 6 without suji on either side, the gain falls by only 650 to 700 points. Only the tile to be discarded now is classified here; the tiles discarded later are dangerous as well, and their risk is contained in the results. The wait and the value, in contrast, affect the chance of winning and the income over the whole remainder of the hand. A player who is tenpai should therefore consider the wait and the value first and the tile second.

*Table 35. Change in the gain of a chasing riichi over folding (points) when one factor changes and the other four remain equal, with 99% intervals. Values are those of a non-dealer; for the dealer they are 2,000, 3,900, 7,700 and 12,000 points. Every cell of a pair contains at least 30 positions, and pairs are weighted by the harmonic mean of the two numbers of positions.*

| Factor | Change | First half | Second half |
|---|---|---:|---:|
| Wait | Three-sided to two-sided on 2-5 or 5-8 | −738 (−890 to −586) | −651 (−811 to −491) |
|  | Two-sided on 2-5 or 5-8 to triplet wait on an honour | −773 (−941 to −605) | −846 (−1,003 to −689) |
|  | Two-sided on 2-5 or 5-8 to closed wait on 2 or 8 with suji | −1,465 (−1,857 to −1,074) | −1,509 (−1,784 to −1,234) |
|  | Two-sided on 2-5 or 5-8 to closed wait on 3 or 7 without suji | −1,949 (−2,091 to −1,806) | −1,929 (−2,047 to −1,811) |
|  | Two-sided on 2-5 or 5-8 to closed wait on 4 or 6 without suji on either side | −2,125 (−2,260 to −1,990) | −2,138 (−2,263 to −2,013) |
|  | Closed wait on 3 or 7 without suji to closed wait on 3 or 7 with exactly two waiting tiles visible | −396 (−716 to −76) | −690 (−892 to −487) |
| Value | 1,300 to 2,600 points | +1,009 (+891 to +1,127) | +868 (+747 to +988) |
|  | 2,600 to 5,200 points | +958 (+859 to +1,058) | +1,077 (+923 to +1,231) |
|  | 5,200 to 8,000 points | +996 (+862 to +1,130) | +876 (+773 to +979) |
| Dealer | Player becomes the dealer | +1,539 (+1,422 to +1,657) | +1,509 (+1,399 to +1,619) |
|  | Riichi player becomes the dealer | −243 (−349 to −137) | −162 (−259 to −66) |
| Turn | 1st to 6th becomes 7th to 11th | −376 (−550 to −202) | −383 (−545 to −221) |
|  | 7th to 11th becomes 12th or later | −567 (−682 to −452) | −610 (−680 to −540) |
| Tile to be discarded | Safe tile to 2, 3, 7 or 8 with suji | −166 (−398 to +67) | +22 (−134 to +178) |
|  | 2, 3, 7 or 8 with suji to without | −182 (−426 to +62) | −408 (−601 to −215) |
|  | To 4, 5 or 6 without suji on either side | −340 (−453 to −226) | −324 (−445 to −204) |

**One turn of defence first.** Complete folding is not the only alternative to a chasing riichi. The player can also defend for the present turn and decide later. With a safe tile in the hand, the one rated highest by Mortal was discarded; without one, which is the case in about one position in ten, the discard was chosen by the rule for folding. We compared the chasing riichi with this third plan, in which Mortal made all further decisions of the player (Table 36). Values denote classes, each of which covers a range; the class of 3,900 points for the dealer, for example, contains hands worth 3,000 to below 6,000 (Appendix C). With a three-sided or a two-sided wait the chasing riichi is clearly better at every value, for the dealer and the non-dealer alike. With a triplet wait on an honour it is better as well, except for a non-dealer with a value of 1,300 points, where no difference can be established. With a closed wait, the position of the player and the value of the hand decide. For the closed waits on 3 or 7 and on 4 or 6 without suji taken together, a non-dealer with a value of 1,300 points does better to defend for one turn, by 559 and 501 points on average in the two halves. At 2,600 points the two plans cannot be distinguished, and at higher values the chasing riichi is better, by 296 and 316 points at 5,200 and by 443 and 539 at 8,000. For the dealer they cannot be distinguished at 2,000 points, and from the class of 3,900 points upwards the chasing riichi is better throughout, by more than 650 points on average. Closed waits on 2 or 8 with suji are less frequent; only for the dealer with the highest value is the riichi clearly better in both halves. If exactly two of the four waiting tiles of a closed wait on 3 or 7 are already visible, the chasing riichi is still less favourable. For a non-dealer with a value of 1,300 points, defending for one turn is better by 837 and 751 points, and at the three higher values no advantage of the chasing riichi can be established.

*Table 36. Gain of a chasing riichi over one turn of defence followed by free play (points), by dealer status, wait and value; waits in furiten are not included. In the turn of defence a safe tile is discarded or, if there is none, the tile chosen by the rule for folding; Mortal decides thereafter. The two figures come from two disjoint halves of the positions; an asterisk marks a 99% interval that excludes zero, and a dash fewer than 100 positions.*

| Wait | Lowest value | Second | Third | Highest value |
|---|---:|---:|---:|---:|
| **Non-dealer** | **1,300 points** | **2,600 points** | **5,200 points** | **8,000 points** |
| Three-sided | +656*, +839* | +1,635*, +1,581* | +2,308*, +2,299* | +2,906*, +2,690* |
| Two-sided, 2-5 or 5-8 | +638*, +565* | +1,180*, +1,230* | +1,821*, +1,930* | +2,229*, +2,050* |
| Triplet wait on an honour | +97, +231 | +799*, +729* | +1,302*, +1,345* | +1,876*, +1,496* |
| Closed, 2 or 8 with suji | −124, −408 | +506, +378 | +918*, +631 | +836, +1,150* |
| Closed, 3 or 7 without suji | −562*, −453* | −80, −5 | +322*, +336* | +492*, +561* |
| Closed, 4 or 6 without suji on either side | −552*, −590* | −92, −112 | +258*, +286* | +381*, +511* |
| Closed, 3 or 7, two tiles visible | −837*, −751* | −315, −956* | −190, −286 | +284, −354 |
| **Dealer** | **2,000 points** | **3,900 points** | **7,700 points** | **12,000 points** |
| Three-sided | +1,783*, +1,790* | +2,660*, +2,340* | +3,816*, +3,687* | +4,461*, +4,012* |
| Two-sided, 2-5 or 5-8 | +1,466*, +1,422* | +2,495*, +2,326* | +2,991*, +3,073* | +3,361*, +3,383* |
| Triplet wait on an honour | +1,074*, +1,213* | +1,689*, +1,527* | +2,101*, +2,362* | +2,739*, +2,612* |
| Closed, 2 or 8 with suji | +836, +428 | +1,231, +812 | +1,476, +1,889* | +2,161*, +2,881* |
| Closed, 3 or 7 without suji | +192, +380* | +777*, +770* | +1,365*, +1,070* | +1,149*, +1,231* |
| Closed, 4 or 6 without suji on either side | −272, −194 | +485*, +500* | +1,076*, +1,042* | +959*, +836* |
| Closed, 3 or 7, two tiles visible | +111, +338 | +148, +175 | +216, +979* | +1,538*, +901 |

In 26.9% of these positions the tile discarded with the chasing riichi is itself certain to be safe. The turn of defence then almost always begins with the same tile (98.1%), and at first the two plans then differ only in whether riichi is declared. In the remaining positions alone, and likewise when only positions with a safe tile in the hand are used, the statements for the closed waits on 3 or 7 and on 4 or 6 without suji taken together hold for every class of value. Among the single cells of Table 36, one more is clear in both halves in the first case, and four are no longer clear in both halves in the second.

Part of the gain of a chasing riichi thus exists only in comparison with complete folding. For a non-dealer with a closed wait on 3 or 7 without suji and a value of 2,600 points, the chasing riichi gains 459 and 525 points over folding, but compared with one turn of defence no difference can be established (−80 and −5 points). A player who first defends for one turn has not given up the hand and may still reach a better wait or win on the present one.

### 8.3 Riichi and dama: the boundary by value and stage

A concealed tenpai hand that already has a yaku can declare riichi or remain dama, that is, tenpai without a declaration. We selected 465,322 such hands, not in furiten and with a yaku on every waiting tile, at moments with no riichi and no open hand among the opponents, and played each to its end both ways on the same wall, with Mortal making the remaining decisions for all players. The same tile is discarded in both cases. In the dama branch the player may later change the wait, claim a tile or fold, but does not declare riichi in this hand. The *value of the hand in dama* is the average value of a win on a discard over the waiting tiles, weighted by their unseen copies, without ippatsu, ura dora or counters. This section distinguishes three classes. *Two-sided waits* comprise the ordinary two-sided wait, compound waits that contain one, and waits on three or more kinds of tile; *gukei waits* are those on number tiles only; *waits on an honour* comprise pair waits on an honour and triplet waits with at least one pair of honours. Tables 37 and 38 use the 183,211 hands of non-dealers that represent the situations of human games; the remaining hands are those of dealers, 807 hands of non-dealers waiting for *kokushi musou*, and those selected for the comparison with the two books.

*Table 37. Gain of riichi over dama until the end of the hand, in points, for a non-dealer. Two values separated by a comma come from two disjoint halves of the hands; the first row gives the range over the three classes of value up to 2,600 points. A mangan is worth 8,000 points, a haneman 12,000 and a baiman 16,000. An asterisk marks a 99% interval that excludes zero under both methods described in Appendix C; in the first row it means that this holds for all six values of the three classes.*

| Value of the hand in dama | Two-sided wait | Gukei wait | Wait on an honour |
|---|---|---|---|
| 2,600 or less | +1,111 to +1,853* | +487 to +1,014* | +1,712 to +2,263* |
| 2,601 to 3,900 | +1,772*, +1,760* | +672*, +1,095* | +2,319*, +2,282* |
| 3,901 to 5,200 | +1,116*, +1,029* | −144, −178 | +1,579*, +1,401* |
| 5,201 to 7,700 | +932*, +799* | +237, +206 | +1,011*, +1,078* |
| Mangan | +480*, +346* | −191, −287 | +929*, +1,250* |
| Haneman | −412, −274 | −618, −1,110* | +436, +692 |
| Baiman or more | −1,333, −1,252 | −2,294*, −1,282 | +1,050, −333 |

Table 37 averages over all stages of the hand (Figure 14b). When the stages are separated, the value up to which riichi gains starts high and declines (Table D13). Table 38 summarises the result. Our results are only 6 to 22 points higher on average than the riichi and dama tables of *Statistical Mahjong Tactics*; they run parallel to those of *New Scientific Mahjong* but lie about 730 points lower on average over dealers and non-dealers together (Table D20; Section 9).

*Table 38. Highest value of the hand in dama at which riichi shows a clear gain, by stage of the hand, for a non-dealer. A gain is called clear when it is marked in both halves of the data in Table D13.*

| Wait | 1st to 6th discard | 7th to 11th discard | From the 12th discard |
|---|---|---|---|
| Two-sided | mangan | 7,700 points | 3,900 points |
| Gukei | 3,900 points | 2,600 points | no clear gain |
| Honour | mangan | 5,200 points | no clear gain (few data) |

Table 38 gives the highest class that is clear in both halves of the data; single classes below it need not be. For gukei waits, for example, the class of 1,301 to 2,000 points is clear in only one half up to the sixth discard, and in neither from the seventh to the eleventh. Up to these values, riichi gains between roughly 450 and 2,900 points. Above them no gain can be demonstrated, which does not mean that dama is better: early in the hand the estimates for a haneman with a two-sided wait are positive, and late in the hand most estimates for gukei waits up to 3,900 points are positive as well (Table D13). Dama is clearly better late in the hand for a haneman with a two-sided or a gukei wait. All values are points until the end of the hand, with Mortal making the later decisions. Placement near the end of a game is not taken into account.

**Riichi after a turn in dama.** The dama considered so far excludes a riichi for the rest of the hand. The same hands were played out a third time with dama at this turn and all later decisions left to Mortal, a riichi included, which followed in 19.4% of the cases by the weights of Table 37. Against this plan the immediate riichi gains less. With two-sided waits the gain remains clear up to 7,700 points, at 628 to 1,466 points on average, but is not established at mangan. With waits on an honour it is clear up to 5,200 points and at mangan, at 835 to 1,745 points. With gukei waits on number tiles only the class from 2,001 to 2,600 points is clear in both halves, at 632 and 554 points; the two lower classes are not, and at haneman dama is clearly better. For a gukei wait of low value, a turn in dama with a later decision on riichi thus costs less than Table 37 suggests.

We return to the comparison of Table 37, in which a hand kept in dama never declares riichi. The averages over the same 183,211 hands show in outline why riichi is better at low values. With riichi the hand wins less often, 53.3% against 66.0%, but scores more when it wins, 7,841 points against 4,199. The deal-in rate is also higher, 10.4% against 7.7%. The declaration usually adds one han, and sometimes ippatsu and ura dora as well. At low values an additional han roughly doubles the payment. Near mangan and above, the payment rises in smaller steps and does not always compensate for the wins that are lost and the additional deal-ins.

**Completion of the hands by a second program.** The comparison was repeated with PXR instead of Mortal making the remaining decisions for all four players. The sample consists of 61,034 of the hands behind Table 37, at most 2,500 for each of 27 combinations of three types of wait and nine classes of value, three of which are combined in the first row of the table. The rules of this check were fixed in writing before any hand was played out. Riichi shows a clear gain in both halves of the original data in 18 combinations. In all 18 the average gain with PXR is positive as well, and in 14 of them its 99% interval excludes zero. There is no combination in which the two programs give clear results of opposite sign.

The size of the gain varies between the programs. For a two-sided wait up to mangan it is 1,346 points with PXR (1,196 to 1,496) and 1,400 with Mortal on the same hands (1,256 to 1,544). For a gukei wait up to 3,900 points it is 687 (426 to 949) and 883 (630 to 1,135). The programs differ most for waits on an honour: up to mangan the gain is 854 points with PXR (628 to 1,080) and 1,631 with Mortal (1,413 to 1,848), and from 5,201 points upwards the gain with PXR is no longer clear. The rates are similar to those given above. With PXR, riichi wins 52.0% of the hands and dama 63.6%, and the deal-in rates are 10.9% and 7.4%. Over all 61,034 hands together, the gain of riichi over dama is 106 points lower on average with PXR than with Mortal; the 99% interval extends from 219 lower to 7 higher, so that a difference is not established. In these 18 combinations, the finding that riichi is better on average thus does not change when another program completes the hand; how much better it is depends on the program.

![Figure 14. Two applications beyond reading](figures/fig14_beyond.png)

*Figure 14. Two applications beyond reading. (a) Probability of a win by self-draw within eighteen draws: exact value, and number of waiting tiles multiplied by the probability for one tile, not drawn where it exceeds 100%. (b) Gain of riichi over dama by the value of the hand in dama and the type of wait, for non-dealers. Lines and filled markers show the second half of the data with 99% intervals, small hollow markers the first half. The intervals shown are jackknife intervals; an asterisk in Table 37 also requires that the second interval described in Appendix C excludes zero.*

### 8.4 Human players and a strong AI

In 600 games of human players, PXR was placed in each seat in turn, and every decision at which it would have acted differently was recorded. For each of the 98,258 disagreements, the real hands of all four players were kept and the remaining wall was reshuffled, sixteen times if both choices were discards and thirty-two times if a riichi, a claim or a win was involved. On every wall the hand was completed twice, once with the decision of the player and once with that of the program. The baseline program of a public simulator (Minami, 2026b), which is fast and weaker than PXR, made the remaining decisions for all players. The riichi decisions, the claims and a sample of the discards made against a riichi were replayed with PXR making the remaining decisions; the results are listed below for thirteen situations. The discards of hand development were not repeated in this way.

Estimated decision by decision, the choices of the program in the Jade Room are together worth more than those of the players by 1,509 points per player and game in hand development, 1,136 in push/fold, 417 in claims and 263 in decisions involving riichi. *Push/fold* here comprises the discards against a riichi or an open hand for which the expected costs of the two tiles differ by at least 100 points; all other discards are counted as *hand development*. The 417 points for claims combine two kinds of disagreement, each occurring 1.4 times per game: tiles that only the program would have claimed, worth 233 points each (including a few that another player claimed or won on first), and tiles that the player claimed and the program would not have claimed, or not in the same way, worth 68 points each. When the baseline program completes hands from the players' own choices, its results can be compared with the actual results of these hands; they are higher by some 170 points on average (21 to 319) where the player claimed than where the player passed. The hands of these two groups differ, and the result that the player would have obtained with the other choice in the same position cannot be observed, so that only a trial calculation is possible. If the same bias held where the two choices disagree, the first figure would be too high and the second too low, their order might be reversed, and the total would change little. The figures therefore do not show which kind matters more. By the same comparison, the baseline program underrates the discard of an unsafe tile against a riichi by some 81 points; the 99% interval extends from 180 points underrated to 18 overrated, so that this is not established. If the amount were deducted in the same way, the 1,136 points for push/fold would become about 863. Each disagreement is evaluated separately, and the same program completes the hand in both cases. The totals serve to compare the four types of decision; they do not show what a player would gain by adopting all choices of the program, and they should not be added together. The first two cannot be ranked, since their difference may be zero and the boundary between them was drawn after the results were known. The following comparison is therefore exploratory. In hand development there are 33 disagreements per game, worth 45 points each on average, and in push/fold six, worth 180 each. Losses in hand development are numerous and small. Those in push/fold are few, and each is about four times as large, partly by construction, since push/fold comprises only discards with a large difference in expected cost.

*Table 39. Disagreements between human players and PXR, by type of decision. Points per player and game, with 99% intervals. Each disagreement is evaluated separately, and the values should not be added. The remaining decisions are made by the baseline program. A further 504 disagreements of other kinds are not listed.*

| Decision | Per game, Jade Room | Points each | Points per game | Per game, Throne Room | Points each | Points per game |
|---|---:|---:|---:|---:|---:|---:|
| Hand development | 33.2 | 45 | 1,509 (1,031 to 1,986) | 29.0 | 38 | 1,104 (682 to 1,526) |
| Push/fold | 6.3 | 180 | 1,136 (828 to 1,444) | 5.5 | 126 | 690 (391 to 989) |
| Claims (sequence, triplet or open quad) | 2.8 | 150 | 417 (250 to 584) | 2.7 | 137 | 373 (211 to 535) |
| Riichi | 1.1 | 249 | 263 (96 to 430) | 0.9 | 200 | 185 (4 to 366) |

**A finer classification.** Table 40 lists thirteen situations separately, each completed once by PXR and once by the baseline program. This classification was made after the results with the baseline program were known, so that the values may be too large, and the completion by PXR tends to favour the choices of PXR. A finding is therefore regarded as fairly reliable only if both completions agree in direction and both intervals exclude zero. In twelve of the thirteen rows the two completions agree in direction; in the other row both intervals include zero.

*Table 40. Thirteen situations in which the player and PXR chose differently. Values are the average gain in points of the choice of PXR at each occurrence, with 99% intervals, when the remaining decisions are made by PXR and by the baseline program. Occurrences are counted by discard, so that one hand can be counted at several turns. The last two rows comprise 2,580 and 2,068 occurrences in all, of which a random selection of 591 and 479 was replayed, the same ones with both programs. Tenpai refers to the shape of the hand alone, with or without a yaku and in furiten or not. The rows in which only the program would claim exclude tiles that another player claimed or won on first, and open quads. A tile is called more dangerous if its expected cost, calculated from suji, kabe and visible copies, is higher by at least 100 points. Both rooms.*

| Situation | Occurrences | Completed by PXR | Completed by the baseline program |
|---|---:|---:|---:|
| Only the program declared riichi, same tile | 979 | +559 (297 to 820) | +460 (313 to 607) |
| Only the program declared riichi, different tiles | 352 | +682 (121 to 1,244) | +723 (326 to 1,121) |
| Only the player declared riichi, same tile | 695 | −155 (−480 to 170) | −261 (−440 to −83) |
| Only the player declared riichi, different tiles | 352 | −8 (−564 to 548) | +41 (−352 to 435) |
| Only the player claimed a sequence | 1,840 | +259 (101 to 417) | +117 (40 to 195) |
| Only the player claimed a triplet | 1,357 | +67 (−129 to 262) | +4 (−90 to 99) |
| Only the program would claim a sequence | 1,238 | +104 (−85 to 293) | +184 (79 to 289) |
| Only the program would claim a triplet of value honours | 620 | +94 (−186 to 375) | +275 (152 to 398) |
| Only the program would claim another triplet | 1,138 | +364 (153 to 575) | +251 (153 to 348) |
| Against a riichi, only the choice of the program is tenpai | 374 | +861 (505 to 1,217) | +911 (552 to 1,271) |
| Against a riichi, only the choice of the player is tenpai | 381 | +299 (−233 to 831) | +166 (−324 to 656) |
| Against a riichi, one step from tenpai, the player's tile is more dangerous | 591 (of 2,580) | +56 (−232 to 344) | +124 (−44 to 293) |
| Against a riichi, two or more steps from tenpai, the player's tile is more dangerous | 479 (of 2,068) | +249 (30 to 469) | +173 (37 to 309) |

Six rows meet this condition. Two of them concern omitted riichi and are taken together, which gives five findings; of the two values quoted for each, the first comes from the completion by PXR and the second from that by the baseline program. The first concerns omitted riichi: when the player and the program discarded the same tile and only the program declared riichi, the declaration is worth 559 and 460 points more on average. The same holds when they discarded different tiles (682 and 723 points). The second concerns tiles that the player claimed for a sequence and the program would have passed; passing is worth 259 and 117 points more. The third concerns triplets other than value honours which the player passed up and the program would have claimed; the claim is worth 364 and 251 points more. The baseline program probably overrates claims, however, so that its agreement adds little, and the completion by PXR shows only that the claim pays at a table of four PXR players. The result therefore does not yet justify claiming more. The fourth arises after another player's riichi, when the player was not tenpai after the discard, whereas the choice of the program would have left the hand tenpai; that choice is worth 861 and 911 points more. In 229 of these cases the hand had been tenpai and the player gave the tenpai up, and with the completion by PXR keeping it is worth 771 points (320 to 1,221); in 145 the hand could have become tenpai with this discard, which is worth 1,004 points (410 to 1,598). The fifth arises after another player's riichi when the hand is two or more steps from tenpai and the player discards a more dangerous tile than the program, at a cost of 249 and 173 points. The classification here rests on the difference between the expected costs of the two tiles and not on the danger, as in Section 7.4, but the direction is the same: two or more steps from tenpai, taking more risk does not pay on average. The last two findings together suggest that the fault of human players after a riichi is not simply too much or too little attack: the additional risks taken while the hand is far from tenpai cost points on average, and so does giving up a tenpai hand that the program would have kept. The table does not include the disagreements in which the tile of the player was the safer one and therefore does not show whether players attack too often on balance. Nor do the results mean that tenpai should always be kept after another player's riichi. Over the 755 cases in which only one of the two choices was tenpai, that choice is worth 276 points more on average (−49 to 600), which is not distinguishable from zero.

The opposite cases do not permit a clear conclusion. Neither a riichi that only the player declared nor a tenpai that only the player kept shows a difference in points when PXR makes the remaining decisions; when the same tile was discarded, completion by the baseline program even favours the riichi of the player. Nor do the 591 replayed cases show one in which the hand was one step from tenpai against a riichi and the player discarded the more dangerous tile.

These values describe differences from a program at single decisions, with all later decisions made by a program. They indicate where the differences lie, not how much a player would gain by studying them.

### 8.5 Self-consistency of strong AI systems

An AI system used to evaluate positions should return the same answer when the same position is described differently. The companion paper (feierbuqiu, 2026b) develops this requirement into a set of tests with public positions and shows that inconsistency under the interchange of suits can be avoided by design. Two of its tests are summarised here (Table 41).

*Table 41. Results of two consistency tests. The first two rows give the number of positions in which the first choice changes. The last two rows use the 724 positions in which a further copy of both exchanged tiles is visible; the figures are the largest change of a danger value within a position, averaged over the positions, in percentage points, each position being weighted by the number of admissible positions in its game. The last column gives, in the first two rows, the number that should occur (apart from choices with exactly equal ratings) and, in the last two, an estimated upper bound on the average change that the rules permit, with a 99% interval of 0.26 to 1.38. Our model only estimates danger and does not select a move.*

| Test | Miai | Mortal | PXR | Our model | Permitted by the rules |
|---|---:|---:|---:|---:|---:|
| Interchange of characters and circles, human games, 5,000 positions | 281 (5.6%) | 188 (3.8%) | 16 (0.3%) | — | 0 |
| Interchange of characters and circles, games between programs, 5,000 positions | 252 (5.0%) | 173 (3.5%) | 14 (0.3%) | — | 0 |
| Exchange of two discards, largest change of danger | 2.40 | 3.02 | 1.88 | 0.88 | 0.75 |
| The same after calibration of all models by one procedure | 2.22 | 2.83 | 1.22 | 0.82 | 0.75 |

**Interchange of suits.** The interchange of characters and circles throughout a game changes nothing of substance, and the first choice should not change either. Miai nevertheless changes it in 281 of 5,000 positions and Mortal in 188. PXR does so in 16, all of them between two dragon tiles with practically identical scores. Over two sets of positions from human games, 10,000 in all, the first choice of Miai changes in about half of the cases in which it leads the second by less than one percentage point. On games between programs the overall rate of change is similar, so that the effect is not confined to positions from human games.

**Exchange of discards.** After three riichi, the tiles just drawn and discarded by two opponents are exchanged, which leaves every hand and every wait unchanged. If a further copy of both tiles is visible, the rules permit the correct danger values to change very little, by at most about 0.75 percentage points on average. After calibration by one procedure, the average change exceeds this bound by 2.1 percentage points for Mortal (1.4 to 2.7) and by 1.5 for Miai (0.8 to 2.1); for PXR the excess is 0.5 (−0.2 to 1.0) and not established, and the change of our model is close to the bound. When the test is repeated on games between programs, only for Mortal can an excess still be established after calibration.

Another deviation bears directly on Section 4.3. Among suji tiles whose counterpart was discarded after the riichi, Miai rates those for which another player discarded it as more dangerous than those for which the riichi player did, by 1.09 percentage points on average in the games used for confirmation (0.90 to 1.27), whereas a separate count in human games finds no difference in the actual deal-in rates (−0.10 percentage points, −0.38 to 0.17). The two counts use different positions, and the human games serve only as a reference here. When the values of an AI system are used to learn reading, a comparison with recorded games brings such deviations to light.

### 8.6 Measurement of player strength

Advice on improvement presupposes that improvement can be distinguished from luck. An earlier paper (feierbuqiu, 2026a) derives a correction for tile luck whose mean is provably zero for every strategy and which approximately halves the number of games required to measure strength in the Phoenix room of Tenhou and the Throne Room of Mahjong Soul. That paper also reports a limitation: when past records are used to predict which of two players will do better a year later, the stated confidence is too high; the observed accuracy was 4 to 7 percentage points lower on Tenhou and 10 to 12 points lower in the Throne Room. A method with the same purpose exists in poker research (Burch et al., 2018). The earlier paper follows the same standard of evidence as the present work. Together, that paper and the present one treat two sides of one subject: the measurement of a player, and the knowledge available to a player.

---

## 9 Limitations and open problems

1. **Content of the remaining information.** Neither the complete list of named clues nor the counting model recovers more than 85% of what our network adds, against a riichi, to a knowledge of the safe tiles and the general situation, or more than 68% against a late open hand. The remainder is real, since the network extracts it on unseen games, but its content has not been identified. The positions in which the network and the counting model disagree most are a natural starting point.
2. **Limit for human tables.** The limit was proved to exist, estimated for two particular tables, and complemented by hit rates against human players. Its value for human players is unknown. The procedure of Section 6.2 would apply, but it requires a model of human play accurate enough to account for the variation within a single player.
3. **Value of our best model in play.** So far this value has been measured only to the end of the hand, for one kind of player at one kind of table (Section 7.2). Whole games in which a player uses the model, and its value to a stronger player, have not been measured.
4. **Gain of human learners.** The gains in Section 7 were obtained either from hands that programs played to the end or from the average payment of a deal-in; the positions of Section 7.4 all arose in games of human players, but there, too, a program makes all later decisions. No experiment has yet taught these clues to a group of players and measured the result. Such an experiment would assign players at random to two groups, teach only one of them, and compare their progress after a correction for tile luck (Section 8.6).
5. **The value of reading in other decisions.** Section 7.4 measures the choice between attack and defence one and two steps from tenpai, the choice between two waits and the cost of a claimed tile. The withholding of a tile that an opponent could claim, and the arrangement of several defensive discards without a safe tile, have not yet been valued in points.
6. **Whole games with other programs.** The results in rank points of Section 7.2 come from one program at a table of identical programs; in Section 7.3 the seat was taken by three programs in turn, but always against three Mortal players. The value of reading against other programs or human players remains to be measured.
7. **A discrepancy of about 730 points.** Our replays of riichi against dama run parallel to the table in *New Scientific Mahjong* but lie about 730 points lower on average over its 222 cells, for dealers and for non-dealers alike; relative to the tables of *Statistical Mahjong Tactics* they are only 6 to 22 points higher on average (Table D20). Why the two books differ has been examined by Totsugeki Tohoku and nisi (2021), who name three factors as the largest. *New Scientific Mahjong* requires that none of the other three players has declared riichi or has an open meld, whereas the other book has no such condition on open melds; and the other book may have left out the riichi bets of opponents who declare a chasing riichi and the additional points of wins on a red five. On all three points the conditions used here agree with *New Scientific Mahjong*, so that these three factors alone do not suffice to explain the discrepancy with our results. The two authors also state that some parameters of the book were taken by mistake from an earlier version, mainly affecting decisions on a first riichi; they consider the effect small and left the tables unchanged. Page 49 of the book plots the income of a non-dealer who declares the first riichi on a two-sided wait of 2-5 or 5-8, which makes it possible to examine, in the 24 cells concerned and with 28,623 hands, whether the discrepancy lies on the side of riichi or of dama. The income in dama is not plotted; we derived it by subtracting the differences of Table 1-1 from the plotted income with riichi. With equal weights for the cells, our figures are 269 points lower on average for riichi (99% interval 175 to 363) and 386 points higher for dama (325 to 448), 655 points together; the intervals include only the error of the replays, not that of reading the plot. From the seventh to the eleventh turn, riichi wins 56.2% of the hands and deals in on 9.7% of them in our replays, against about 60% and 8% in the plot for the ninth turn. When an opponent declares riichi against a dama hand, the book attacks to the end in all of these cells, whereas in our replays Mortal decides turn by turn. An item-by-item account of the differences on the two sides would require the conditions of the simulations in that book. The test with PXR in Section 8.3 used another set of hands, only 15,789 of which belong to the 222 cells, so that it does not show whether another program would reduce the discrepancy.

Apart from the comparison of platforms in Section 2.6 and from figures cited from other authors, all figures on human play come from two rooms of one platform between 2019 and 2024, with three red fives and no local rules. The reading rules have similar directions and sizes on a second platform (Section 2.6), but the figures need not apply to tables with other rules or with players of a very different level.

---

## 10 Implications and conclusion

**For players.** A natural order of learning, the one followed in Figure 6, begins with the tiles that are certain to be safe and continues with the kind of tile, suji, kabe and visible copies. A count of the suji that remain then gives an approximate danger for every number tile without suji. Against open hands, the next steps are the wait patterns excluded by the open melds, the tiles that have passed, and the discards of the opponent and their order. Suji should be relied on only after its origin has been checked, and the clues in an opponent's discards only after it has been established whether the discard was made before or after another player's riichi. Behind all of these techniques lies the same consideration: which wait patterns the tile could complete, how often players keep each of them, and in how many ways each can still be formed. The danger that has been read must then be applied to a decision: one or two steps from tenpai, the thresholds of Section 7.4 can guide the decision whether to push, and most caution is needed two steps from tenpai against a riichi, where very little danger is worth accepting; and when a wait is chosen, Table 19 shows which waiting tiles are more likely to appear. Table 42 collects the rules of this paper that can be applied directly at the table.

*Table 42. Principal rules for use at the table. The gains in points of Sections 7.4 and 8 come from matched replays completed by programs; they are table points and disregard placement near the end of a game. The other figures come from counts of recorded games, describe averages and do not compare decisions, except for the row on repeated defence (Section 5.7), which is an approximate comparison of selections within games as they were actually played. The rows on attack and defence concern the one opponent named; more caution is needed when another player is in riichi or tenpai as well. Unless a row states otherwise, figures refer to the Jade Room; those of Sections 4.1, 5.1, 7.4 and 8 and the row on passed tiles combine both rooms. The rows of Section 7.4 refer to positions in which no quad has been declared; those that compare pushing with stepping back also presuppose that the hand contains a safe tile. To push means to discard a tile that does not move the hand away from tenpai but is not certain to be safe; to step back means to discard a safe tile, which moves the hand one step away from tenpai. The thresholds one step from tenpai, the gains of a choice by Table 19, and the row that combines danger and tile acceptance two steps from tenpai come from analyses added after the main results were known.*

| Situation | Rule | Figures | Source |
|---|---|---|---|
| An opponent is in riichi, and the danger of a tile without suji against that opponent is to be estimated | Count the suji that are not yet excluded | Deal-in rate of a 4 or 6 without suji about 150% divided by their number while 7 to 16 remain; of a 1 or 9 without suji about 80% divided by their number while 6 to 16 remain | Section 4.1 |
| A 1, 2, 3, 7, 8 or 9 with suji, not itself certain to be safe, is to be discarded against a single riichi | Establish who discarded the counterpart, and when | Tiles that players actually discarded: about 3% if the riichi player had discarded the counterpart (apart from the declaration tile) or another player after the riichi, with 4 to 5% for a 3 or 7; 8.6%, no safer than without suji, if only another player before the riichi | Section 4.3 |
| The riichi declaration tile is a 4, 5 or 6 from the hand | The 7 after a 4, the 2 and the 8 after a 5, and the 3 after a 6 are more dangerous than other suji tiles of their class | They can be won on 1.9 times as often as expected from all the other features; not to be multiplied with the averages of the preceding row | Section 4.3 |
| A riichi player, or an open hand with seven or more discards, discarded a tile while no other player was in riichi and has since discarded another from the hand | In the same suit, tiles next to it are much less often waited for by gukei shapes but on average not much less by two-sided ones (the neighbour nearer the middle even more often), so that without suji they are at most slightly safer; tiles four ranks away, such as the 1 and the 9 after a 5, are more dangerous | Gukei waits on adjacent tiles fall to about one third; two-sided waits on tiles four ranks away increase by about one fifth | Section 4.2 |
| No riichi; the last discard from the hand of an open hand (seven or more discards) | Tiles of that suit one or two ranks away from it, and its suji, are more dangerous than the other clues indicate | Within one hand, 1.21 and 1.18 times; tiles one or two ranks away from an earlier discard and not also from the last one, in contrast, have 0.81 times the danger. These factors should not be multiplied with the deal-in rate of a tile | Section 4.6 |
| No riichi; the player on the left of a hand that is already open (seven or more discards) discards a number tile that a two-sided shape could still wait for, and nobody claims it | Further copies of that tile are much safer against this hand | 0.20 times the danger of a tile that nobody has discarded if the open hand has changed once since, 0.43 times after three or more changes; only 0.63 to 0.84 times if the hand was still concealed when the tile was discarded | Section 5.8 |
| No riichi; an open hand (seven or more discards) has not changed | Tiles that passed in this period usually remain safe against it. If the melds contain a triplet of value honours or consist of simples only, a passed 2 to 8 can largely be used to exclude the two-sided waits on its suji, but the other end is not a safe tile. With a terminal or an honour but no triplet of value honours in the melds, this exclusion is not reliable. With melds of simples only, a passed 1 or 9 excludes nothing, and the 4 or 6 at the other end is even more dangerous | Exceptions for the passed tile in about three in ten thousand cases. After a 2 to 8 has passed, the frequency with which both ends are waiting tiles and the hand can win on the other one falls to 1% of its usual value with a triplet of value honours in the melds, to 3% with simples only, and to 15% with a terminal or an honour but no triplet of value honours; with all wait patterns counted, the danger of the other end is still 63%, 73% and 81% of its usual value; after a passed 1 or 9 against melds of simples only it rises to 141% | Sections 4.3 and 5.7 |
| The tenpai status of an open hand is to be judged | Count the consecutive discards of drawn tiles; the later in the hand, the more the count tells | One open meld, sixteen or more discards: 29% after a discard from the hand, 84% after five or more drawn tiles | Section 5.1 |
| An opponent has dora in the open melds | The expected cost of a discard rises steeply | Expected cost against a non-dealer of a kind of tile that this opponent has not discarded: 76 points without dora, 268 with three or more | Section 5.2 |
| The value of a riichi is to be estimated | The more dora are visible or held, the lower the value; a riichi declared with the tile just drawn, after another riichi or late in the hand is worth more | Riichi of a non-dealer with no quad before it, for a win by ron, without ippatsu, ura dora and counters: 5,105 points on average with no dora in view, 3,443 with three or more on the table and two or more held; about 5,510 when declared with the tile just drawn, about 4,580 with a tile from the hand | Section 5.2 |
| An opponent has one open meld and is not tenpai | The next claim comes far more readily, which is usually no reason to withhold a number tile from 2 to 8; an opponent who shows two or more dora, or a player on the right who appears to collect the suit of the discard, needs separate consideration | A tile that can be claimed only for a sequence and would make the hand tenpai is claimed in 18.8% of cases by a concealed hand and in 80.9% by a hand with one open meld; for number tiles from 2 to 8, dora excluded, the average cost of helping an opponent to tenpai stays below 14 points | Section 5.3 |
| First riichi, with a pair wait on an honour that is not a dora | An honour of which one copy is already visible wins most often | Final win rate 61.7%, against 52.9% if none is visible | Section 5.5 |
| First riichi; two waits are compared | The number of copies alone does not decide; how safe the waiting tile is for the other players matters as well | When no waiting tile is a dora, the final win rate of a closed wait on a 2 or 8 with suji (4 copies) is close to that of a two-sided wait on 3-6 or 4-7 without suji (8 copies): 60.9% and 60.4% in the Jade Room, 56.9% and 59.3% in the Throne Room. The two consist of different hands, and their values are not considered; the closed wait has no *pinfu* and is completed by the player's own draw only about half as often | Section 5.5 |
| Concealed hand, no riichi on the table, riichi to be declared with one of two waits, neither in furiten, that have equal numbers of unseen tiles and similar values | Add the rates in the column of totals of Table 19 over all unseen copies of the waiting tiles and choose the larger sum; for suji, the tile to be discarded now counts among one's own discards | 351 points on average over the other wait; 668 points if the totals differ by 0.3 tiles or more; waits on an honour that is a dora were not compared | Section 7.4 |
| After a riichi, from the tenth discard, a player with an open hand discards a drawn 4, 5 or 6 without suji | This player is probably tenpai, and the danger of a discard against this hand should be considered as well | With one open meld: 70.7% at the tenth to twelfth discard, 81.6% from the thirteenth | Section 5.6 |
| After a riichi, it is to be judged whether a player with one open meld is still attacking | A player who has discarded nothing from the hand since the riichi and at least two tiles that were not safe against it is to be treated as tenpai; a player who since the riichi has discarded two or more tiles from the hand, and nothing but tiles that were safe against it, needs no special defence. In both cases the discard that must follow a claim does not count as one from the hand | Tenpai in 74% and in 5% of cases; a tile that is not certain to be safe against this open hand deals in at 6.4% and at 0.3% | Section 5.6 |
| Against a riichi, no safe tile, and defence for several turns is expected | Discard the safest tile each time; there is no need to discard a more dangerous tile of a pair now for the sake of the next turn | Deal-in rate over two discards in the recorded course of play: 2.71%, against 3.09% with planning; where the second discard can be reached, 2.23% against 2.65% | Section 5.7 |
| Exactly one opponent is in riichi; the hand is one step from tenpai and can stay there only with a tile that is not certain to be safe | Select the tile with the largest acceptance; among tiles equal in the number and the kinds of accepting tiles, prefer one that is not a dora shown by the indicator (a red five alone does not count), then the safest; estimate its danger by the formulas or from Table D21; discard it only if the danger is below the threshold, and step back if it equals or exceeds it. If the tile selected in this way is still such a dora, stepping back is the more cautious choice. When 4 or fewer suji remain, or when the suji of a 2, 3, 7 or 8 comes from a riichi declaration tile 4, 5 or 6 discarded from the hand, do not regard a suji tile as safe | Threshold 5% for an ordinary hand, 10% if two or more dora (red fives included) remain after the discard or the tile acceptance is 16 or more. The average gain per position over always stepping back is 130 points with the formulas and 131 with the table, which cannot be distinguished from the choices of the players; Table 31 gives the numbers of suji | Section 7.4 |
| The same, by dealer status | A dealer can take somewhat more risk; against a dealer's riichi less risk is advisable | Average thresholds fitted to the danger stated by our model: 6.6% over all positions, 10.8% if the player is the dealer, 4.4% if the riichi player is; not tested in combination with the preceding row | Section 7.4 |
| Exactly one opponent is in riichi; the hand is two steps from tenpai | Usually step back; on average, only tiles with a danger of up to about 1% are worth pushing | Average threshold fitted to the danger stated by our model 1.2%, and 2.9% with two or more dora; below a danger of 1%, pushing gains 77 points (21 to 132), and in every class from 3% upwards it clearly loses points | Section 7.4 |
| No riichi, one opponent with open melds, the hand is one step from tenpai | Usually push; a high tenpai probability alone is no reason to give up the attack | Average threshold fitted to the danger stated by our model 12.2%; much lower, 5.3% (0.1 to 10.6%), if the opponent shows two or more dora, a figure with a wide margin of error; an opponent with several melds who appears to collect one suit may also hold a hand of high value (Section 5.2) | Section 7.4 |
| No riichi, one opponent with open melds, the hand is two steps from tenpai | With a danger below 3% and a tile acceptance of 17 or more, the player should rather push, with caution if the opponent shows two or more dora; in the other cases no gain was found | Danger as stated by our model. With both conditions met, a gain of 384 points on average (264 to 505); only 213 of these positions have two or more dora shown, with a wide margin of error (−14 points, −669 to 641) | Section 7.4 |
| The hand is concealed and tenpai, not in furiten, exactly one opponent is in riichi, and the other two have no open melds | For a chasing riichi, consider the wait and the value first and the tile to be discarded second; as a non-dealer with a hand worth less than 2,000 points and a closed wait on 3 or 7 without suji, on 4 or 6 without suji on either side, or on a 3 or 7 of which exactly two copies are visible, defend for one turn and decide later. The suji of a wait are judged by one's own discards | Gain of a chasing riichi over folding: about 2,000 points less with a closed wait without suji than with a two-sided wait, but only 650 to 700 points less if the discard is a 4, 5 or 6 without suji on either side against the riichi player instead of a safe tile. With the first two closed waits taken together and a non-dealer's hand in the class of 1,300 points (below 2,000), one turn of defence is better than the riichi by 559 and 501 points on average in the two halves of the data; for the dealer, no difference is found in the class of 2,000 points, and the riichi is better from the class of 3,900 points (3,000 and more) upwards. Counted separately, a wait on a 3 or 7 of which exactly two copies are visible, with and without suji combined, gives one turn of defence an advantage of 837 and 751 points for a non-dealer in the class of 1,300 points | Section 8.2 |
| The hand is concealed and tenpai, not in furiten, with a yaku on every waiting tile, and no opponent is in riichi or has an open hand | The value of the hand without riichi decides: at low values riichi is mostly right, and the highest value with a clear gain falls as the hand proceeds | Non-dealer, two-sided wait: up to mangan in the first six discards, up to 7,700 points from the seventh to the eleventh, up to 3,900 points from the twelfth; gukei waits on number tiles: 3,900 points, 2,600 points and no clear gain; waits on an honour: mangan, 5,200 points and no clear gain. These are the highest classes; not every lower class is clear by itself. Dama here excludes a later riichi; if riichi may still follow, then over all turns together a two-sided wait at mangan is no longer clear, a gain of riichi for gukei waits on number tiles remains clear only from 2,001 to 2,600 points, and at haneman dama is clearly better | Section 8.3 |

**For developers.** The results can help in training and evaluating mahjong AI in four ways. The first is evaluation by component. The final discard does not show where an error arose; the source is found by comparing the estimates of a network with what was actually the case, separately for tenpai status, deal-ins, claims, the wall and the other dimensions. The public benchmark of Section 4.7 evaluates the danger estimates of any model in seconds. The second is a simple baseline. The wait-pattern counting model has little more than a thousand parameters, yet against a riichi it recovers 85% of the information that our model provides beyond the safe tiles and the general situation. A network that does worse has not yet learned all that so simple a model can read. The danger given by the counting model can be broken down into individual wait patterns, so it can also be used to explain to a player why a tile is dangerous. The third is consistency. A first choice that changes when characters and circles are interchanged is an error that the design of a network can rule out (Section 8.5), and the corresponding tests are included in the repository `riichiaudit`. The fourth is the choice of games for evaluation. Our model has learned only from games between humans. In such games it reads 29 bits (riichi) and 37 bits (late open hands) more than PXR per ten thousand tiles; in games between AIs on the RiichiLab platform it has no such advantage (Section 4.7; earlier games of that platform had served to train PXR). The ability to read should therefore be evaluated on games of the kind of opponents that the program is meant to face.

**For critical examination.** The claims in this paper can be examined by the procedure with which they were established: specify the six elements, including the result that would refute the claim, and carry out the test on other records. Programs for many of the counts are available in the repository; for the others the procedure is described and the aggregated results are given (Appendix F). Results that are refuted will be listed in Appendix E with credit to those who refuted them.

In conclusion, tile reading can be described by eight measurable dimensions. The dimension examined in most detail is the deal-in probability, the danger of a tile. Against a riichi it can largely be explained by the wait patterns that the tile could still complete, each weighted by its frequency and by the number of ways in which it can still be formed. Against a late open hand, which need not be tenpai, the same count explains about half. The attainable accuracy has a limit that can be proved and, for tables with known habits, estimated. The value of reading can be measured on separate scales that must not be converted into one another. Applied to decisions, the danger that has been read leads to average thresholds between attack and defence: against a single riichi, with a safe tile at hand, about 7% one step from tenpai and only about 1% two steps from it. The same method extends to decisions beyond reading. Many long-standing disputes about riichi strategy can thus be tested by measurement.

---

## Data and code availability

The repository `riichiaudit` (https://github.com/feierbuqiu/riichiaudit) contains the public benchmark of 56,381 positions, the consistency tests of the companion paper, the trained reading models, the data behind every figure, and programs that repeat many of the counts on records supplied by the user. The released weights do not contain the two outputs that were trained in addition for the claim and release probabilities of Section 5.9, and for PXR and Miai only summary scores are given. Appendix F states for each table and figure what can be reproduced, and how. Code is released under the MIT licence. The models are released under a separate licence that excludes analysis during live games. The benchmark derives from games between programs on RiichiLab and is released under CC BY 4.0. The human games are not redistributed.

## Ethics statement

The study uses records of finished games and reports aggregate counts. No account is named, and no statement is made about any individual player. The tools are intended for research, for training and for the review of finished games. They should not be used for assistance during play, and the licence of the model weights prohibits such use.

## Use of AI tools

This work was directed by the author and carried out with extensive use of large language models from Anthropic, OpenAI and Google, employed side by side. The models wrote most of the code, ran the analyses, searched the literature, and drafted the text and the figures. The author posed the research questions, set the standards of evidence, decided which results to report and which to withdraw, and reviewed the results and the manuscript. The work of the models was subject to the quality control of Section 2.3: the rules of every confirmatory test were fixed in writing before the data concerned were examined; the principal results were recomputed by a second program; and the results and the manuscript were examined by AI reviewers that had taken no part in producing them, whose objections were checked against the data, the programs or the cited sources. The author takes responsibility for the entire content of the paper.

## References

Agatsuma, A., Harada, M., Morita, H., Komiya, K., & Kotani, Y. (2014). SVRを用いた麻雀における捨て牌の危険度の推定 [Estimating risk of discarded tiles in mahjong using SVR]. *IPSJ SIG Technical Report, 2014-GI-31*(12), 1–3.

Burch, N., Schmid, M., Moravčík, M., Morrill, D., & Bowling, M. (2018). AIVAT: A new variance reduction technique for agent evaluation in imperfect information games. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1), 949–956. https://doi.org/10.1609/aaai.v32i1.11481

Chiba, D. (2016). *Riichi Book I*. https://dainachiba.github.io/RiichiBooks/

Equim. (n.d.). *Mortal: A fast and strong AI for riichi mahjong* (third version of the network) [Computer software]. GitHub. https://github.com/Equim-chan/Mortal

European Mahjong Association. (2025). *Riichi: Rules for Japanese mahjong* (2025 ed.). http://mahjong-europe.org/portal/images/docs/Riichi-rules-2025-EN.pdf

Fan, Z., Chang, L., & Farina, G. (2026). *Riichi Mahjong AI Miai* (model v2612, file riichi-4p-2612.safetensors) [Computer software]. GitHub. https://github.com/nanomena/mikiri

feierbuqiu. (2026a). *Measuring skill from game records in riichi mahjong: Provably unbiased luck correction, account-level inference, and blind tests on sealed data from two online platforms*. Zenodo. https://doi.org/10.5281/zenodo.24968708

feierbuqiu. (2026b). *A gold-standard test for decision hallucinations in riichi mahjong AI: Consistency across equivalent positions*. GitHub. https://github.com/feierbuqiu/riichiaudit/blob/main/paper/decision-consistency/paper.md

GanjinZero. (2019). *Tenpai_prediction* [Computer software]. GitHub. https://github.com/GanjinZero/Tenpai_prediction

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359–378. https://doi.org/10.1198/016214506000001437

Hane (はね). (2025). 【第2回】麻雀は学習で強くなるか。 [Part 2: Whether study makes a stronger mahjong player]. *note*. https://note.com/hane1500/n/nd3bed7a0f934

hhim8826. (2026). *mortal3-b40c192* [Model weights; training completed in March 2023]. Hugging Face. https://huggingface.co/hhim8826/mortal3-b40c192

Hijioka, T., & Ueno, A. (2025). 深層学習による麻雀の待ち牌予測 [Predicting waiting tiles in mahjong with deep learning]. *Proceedings of the 87th National Convention of IPSJ*, 2D-02. https://www.ipsj.or.jp/event/taikai/87/WEB/data/pdf/2D-02.html

Hobby Japan. (n.d.). *『新 科学する麻雀』データ集* [Data for *New Scientific Mahjong*]. https://hobbyjapan.co.jp/mahjong/data.html

Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association, 53*(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452

Kobayashi, S. (2020). デュプリケート麻雀の実装 [Implementation of duplicate mahjong]. *koba::blog*. https://blog.kobalab.net/entry/2020/12/19/075529

Kobayashi, S. (2021). 牌の危険度計算アルゴリズム(1) [Algorithms for computing the danger of a tile (1)]. *koba::blog*. https://blog.kobalab.net/entry/2021/01/22/204805

Kobayashi, S. (2025). 牌の危険度決定アルゴリズムを評価する [Evaluating the algorithms that determine the danger of a tile]. *koba::blog*. https://blog.kobalab.net/entry/2025/06/15/101229

Kurita, M., & Hoki, K. (2017). 麻雀における他家の手牌と待ちの予測に基づく放銃確率推定 [Estimating the probability of dealing in from predictions of the hands and waits of other players in mahjong]. *IPSJ SIG Technical Report, 2017-GI-38*(5), 1–8. https://ipsj.ixsq.nii.ac.jp/records/182499

Kurita, M., & Hoki, K. (2021). Method for constructing artificial intelligence player with abstractions to Markov decision processes in multiplayer game of Mahjong. *IEEE Transactions on Games, 13*(1), 99–110. https://doi.org/10.1109/TG.2020.3036471

Li, J., Koyamada, S., Ye, Q., Liu, G., Wang, C., Yang, R., Zhao, L., Qin, T., Liu, T.-Y., & Hon, H.-W. (2020). *Suphx: Mastering Mahjong with deep reinforcement learning*. https://arxiv.org/abs/2003.13590

Liansuo (連鎖). (2022). 『铳率原理』一、无筋数牌总体 [Principles of the deal-in rate, 1: Number tiles without suji in general]. *Bilibili*. https://www.bilibili.com/read/cv15208430

Mahjong Sūri Kenkyūkai (麻雀数理研究会). (2021). 二向聴からの対リーチ押し引き [Push/fold decisions against a riichi from two steps before tenpai]. *note*. https://note.com/mahjong_math/n/nde9ccdf45b39

Mahjong Sūri Kenkyūkai (麻雀数理研究会). (2025). リーチ経過巡とスジ本数と牌の危険度 [Turns since the riichi, number of suji and danger of a tile]. *note*. https://note.com/mahjong_math/n/n21eac10979f6

Mahjong Sūri Kenkyūkai (麻雀数理研究会). (2026). コンボ理論と牌の危険度実測値の関係 [The relation between combination theory and the measured danger of tiles]. *note*. https://note.com/mahjong_math/n/n09b076ba6363

Matsuda, S., & Ito, E. (2020). 麻雀における他家の待ち牌推測 [Estimating the waiting tiles of other players in mahjong]. *IPSJ SIG Technical Report, 2020-MPS-130*(4), 1–6. https://ipsj.ixsq.nii.ac.jp/records/206878

McIlroy-Young, R., Sen, S., Kleinberg, J., & Anderson, A. (2020). Aligning superhuman AI with human behavior: Chess as a model system. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 1677–1687). https://doi.org/10.1145/3394486.3403219

Miinin (みーにん). (2017). *「統計学」のマージャン戦術* [Statistical mahjong tactics]. Takeshobo. (The figures used here were taken from the Chinese translation published by the group Hongcha on Bilibili, 2019–2020, https://www.bilibili.com/read/readlist/rl97988; the reference for each table is its own row of totals.)

Miinin (みーにん). (2018). 「牌の危険度」の求め方 [How the danger of a tile is obtained]. *note*. https://note.com/meaningless777/n/n737ed0940f90

Minami, S. (2026a). *pxr-mahjong* (package 1.0.1, weights 7M v1.2) [Computer software]. GitHub. https://github.com/ShintaroMinami/pxr-mahjong

Minami, S. (2026b). *yamawake-mahjong-arena* (v0.21.1) [Computer software]. GitHub. https://github.com/ShintaroMinami/yamawake-mahjong-arena

Mitzenmacher, M., & Upfal, E. (2005). *Probability and computing: Randomized algorithms and probabilistic analysis*. Cambridge University Press.

Mizukami, N., & Tsuruoka, Y. (2015). Building a computer Mahjong player based on Monte Carlo simulation and opponent models. In *2015 IEEE Conference on Computational Intelligence and Games (CIG)* (pp. 275–283). https://doi.org/10.1109/CIG.2015.7317929

Nemoto, Y., Komiya, K., & Kotani, Y. (2012). CRFを用いた麻雀の不完全情報推定 [Estimation of imperfect information using CRF in mahjong]. *Proceedings of the Game Programming Workshop 2012, 2012*(6), 155–158. https://ipsj.ixsq.nii.ac.jp/records/91363

Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences, 115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114

Pauker, S. G., & Kassirer, J. P. (1975). Therapeutic decision making: A cost-benefit analysis. *New England Journal of Medicine, 293*(5), 229–234. https://doi.org/10.1056/NEJM197507312930505

Richardson, W. S., Wilson, M. C., Nishikawa, J., & Hayward, R. S. (1995). The well-built clinical question: A key to evidence-based decisions. *ACP Journal Club, 123*(3), A12–A13. https://doi.org/10.7326/ACPJC-1995-123-3-A12

RiichiLab. (2026). *An open arena for riichi mahjong AI* [Game records of 21 to 24 December 2026, CC BY 4.0]. https://riichi.dev

Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence, 1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x

Sackett, D. L., Rosenberg, W. M. C., Gray, J. A. M., Haynes, R. B., & Richardson, W. S. (1996). Evidence based medicine: What it is and what it isn't. *BMJ, 312*(7023), 71–72. https://doi.org/10.1136/bmj.312.7023.71

Sasaki, K. (2023). *Hand generation in mahjong using diffusion process model*. Dwango Media Village. https://dmv.nico/en/casestudy/mahjong_tehai_generation/

Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N., Billings, D., & Rayner, C. (2005). Bayes' bluff: Opponent modelling in poker. In *Proceedings of the Twenty-First Conference on Uncertainty in Artificial Intelligence* (pp. 550–558). https://arxiv.org/abs/1207.1411

Takita, S. (2024). *人工知能は人間を超える――麻雀AI「NAGA」の鉄戦術* [Artificial intelligence surpasses humans: Iron-clad tactics of the mahjong AI NAGA]. Tetsujinsha. https://tetsujinsya.co.jp/5697/

Totsugeki Tohoku (とつげき東北). (2021). *新 科学する麻雀* [New scientific mahjong]. Hobby Japan.

Totsugeki Tohoku (とつげき東北), & nisi. (2021). 『新 科学する麻雀』のデータの「誤り」に関する調査結果について [On the results of an investigation into "errors" in the data of New Scientific Mahjong]. Hobby Japan. https://hobbyjapan.co.jp/mahjong/explanation.html

Uchū Jin (宇宙ジン). (2024). 【麻雀】コンボ理論について [On combination theory in mahjong]. *note*. https://note.com/_uchu_jin_/n/ne1826f75cfe4

World Riichi Championship. (2022). *World Riichi Championship rules 2022* (Version 1.1). https://www.worldriichi.org/s/WRC_Rules_2022_20220708_site.pdf

---

## Appendix A. Propositions and proofs

**A.1 Limit of reading.** Theorem 1 is proved in Section 6.1. Three remarks follow. First, the proof does not depend on how a method works, so that it covers human players, networks and any future program. Second, a randomised method is covered, since, given $`X = x`$, its hit rate is a weighted average of the hit rates of fixed answers. Third, let $`H(W)`$ be the set of answers that count as hits under the hidden truth $`W`$. If a method may name $`k`$ kinds, the same argument holds with $`m(x) = \max_{|S| = k} \Pr(S \cap H(W) \neq \varnothing \mid X = x)`$. The best answer is then the set most likely to contain a hit, which need not consist of the $`k`$ kinds with the highest individual hit rates.

**A.2 Product of tiles and points.** Let a hand be tenpai from the first turn, with $`k`$ winning tiles among $`N`$ unseen tiles and $`t`$ draws to come, and let it remain unchanged. If wins by the other players are disregarded and every win pays the same amount, the probability of a win by self-draw is

```math
P(k) = 1 - \binom{N-k}{t} \Big/ \binom{N}{t},
```

and the gain from one additional winning tile, $`P(k+1) - P(k) = \binom{N-k-1}{t-1} \big/ \binom{N}{t}`$, decreases as $`k`$ increases, until $`P(k)`$ reaches 1. The product $`k \cdot P(1)`$ therefore exceeds $`P(k)`$ for every $`k > 1`$ and $`t > 1`$, and the excess grows with $`k`$. With $`N = 122`$ and $`t = 18`$, $`P(4) = 0.4765`$ and $`P(8) = 0.7325`$. Eight tiles at 2,700 points are worth 1,977.7 points and four tiles at 5,200 are worth 2,477.8, a difference of 500 in favour of the wait with fewer tiles. The product of tiles and points gives 21,600 against 20,800 and favours the other wait. The two values are payments that a non-dealer can in fact receive for a win by self-draw. The higher scores for a win on the very first draw or on the last tile of the wall are disregarded; with them the result depends on the particular hands.

**A.3 A wall arranged in advance and a random choice at each draw.** Consider two ways of dealing the tiles. In the first, the 136 tiles are shuffled and arranged as a wall before the hand begins and are then turned up as the rules require. In the second there is no wall. Whenever the rules require a tile to be turned up, that is, in the deal, for a draw, for the replacement tile after a quad and for a dora indicator, one of the tiles not yet turned up is chosen at random, each with the same probability. Assume that the shuffle is uniform, so that every arrangement of the wall has the same probability, and that the players choose their actions from what they can see; their choices may be random, but not in a way that depends on the tiles not yet turned up. A tile counts as turned up even if only the player who draws it sees it.

*Proposition.* Whatever the four players do, and however claims and quads change the order of the draws, every possible course of a hand has the same probability under both ways of dealing.

*Proof.* Let $`h`$ denote the tiles turned up and the choices made up to some moment. In the second way, the next tile is by definition equally likely to be any of those not yet turned up. It therefore suffices to show that in the first way, for every $`h`$, all arrangements of the remaining tiles over the remaining positions are equally likely. This is shown by induction over the steps. At the beginning no tile has been turned up, and the statement is the uniformity of the shuffle. Suppose that it holds for $`h`$. If the next step turns up a tile, the position is determined by the rules and by $`h`$, and once the tile at this position is known, all arrangements of the other tiles over the other positions remain equally likely. If the next step is a choice $`a`$ of a player, it depends only on $`h`$ and on randomness unrelated to the remaining tiles, so that $`\Pr(a \mid h, w) = \Pr(a \mid h)`$ for every arrangement $`w`$ of these tiles. By Bayes' theorem,

```math
\Pr(w \mid h, a) = \frac{\Pr(a \mid h, w)\,\Pr(w \mid h)}{\Pr(a \mid h)} = \Pr(w \mid h),
```

and the choice has not changed the probability of any arrangement. The statement thus holds after the next step as well. The conditional probabilities of each step are the same in both ways, and so is their product, the probability of the whole course. ∎

The proposition was also verified directly on a small game. Its wall has eight tiles, three of one kind, three of a second and two of a third. Two players receive two tiles each, draw and discard in turn, and win with three tiles of one kind. A player who holds a tile of the kind just discarded may claim it once: the pair is set aside and the player discards without drawing, so that the opponent makes the next draw as well and a draw of the claiming player is skipped. Three ways of playing, one of them with random choices, combined in pairs, give nine cases; skipped draws occur in all of them except the one in which neither player ever claims. All 560 arrangements of the wall were played out, all branches of the random choices were followed, and the probabilities were calculated exactly as fractions. In every case each course has the same probability under both ways of dealing.

The central step is Lemma 1 of the companion paper (feierbuqiu, 2026a). In the analysis of randomized algorithms the same idea is known as the principle of deferred decisions: whether the random choices are all made in advance or only when they are needed, the distribution of the result is the same (Mitzenmacher & Upfal, 2005, Section 1.3). The uniformity of the shuffle has also been tested in feierbuqiu (2026a) with the records of Tenhou and Mahjong Soul. There about 2.7 billion tiles turned up on the two platforms, in deals, draws and indicators, were grouped by turn, by whether the hand was open and by the number of players in riichi, and each group was compared with the probabilities of a random choice; once an artefact of the records had been corrected, no systematic deviation was found overall.

The proposition has three consequences.

First, the first discards do not affect the luck of the later draws. Without claims and quads, each player draws the tiles at every fourth position of the wall, whatever is discarded. For as long as the hand continues, two openings on the same wall therefore lead to the same draws, and if the draws are regarded as random choices, the probability of drawing each tile is the same as well. Any difference between the two openings arises from the tiles discarded and retained, not from the luck of the draw.

Second, a claim that shifts the positions of the draws makes them neither better nor worse. The proposition holds for any order of the draws, so that the next tile is equally likely to be any of those remaining, from whatever position it is taken. What a claim changes is the hand and its melds, the tiles that are needed, whose turn it is to draw and how many draws are left. The records agree. We took 10.3 million draws from 27,717 games in the two rooms, by players who had made at least one discard and were at least one step from tenpai after the last one; everything after the first quad of a hand is left out. The share of tiles among those not yet turned up that would bring the hand closer to tenpai was calculated before each draw and compared with the share of draws that did so. Before any claim for a sequence or a triplet in the hand, the draws did so in 29.88% of cases, against 29.87% expected; in a player's first draw after the latest claim, in 22.29% against 22.25% if this claim was the player's own, and in 26.57% against 26.58% if it was made by another player. All of these differences lie within the random error. The three shares themselves differ because the hands and the remaining tiles differ; in each case the share observed agrees with the one calculated from the remaining tiles.

Third, matched replays may use the same wall for both plans. The average result of a plan depends only on the probabilities of its possible courses, not on whether the other plan is played on the same wall. One shared wall and two separate shuffles therefore have the same expected difference. The random error need not be the same: it is smaller on a shared wall if the results of the two plans rise and fall together, as in all six sets of Section 7.4 (Section 2.2). Likewise, the average result is the same whether a position is continued on the wall of the record or with the hands of all players kept and the tiles not yet turned up shuffled anew, provided that the position was selected without any knowledge of what followed, such as later draws, the winner or the length of the hand.

The tiles that are equally likely are those not yet turned up, that is, the rest of the wall and of the dead wall. For a single player, the unseen tiles also include the hands of the opponents, and opponents choose the tiles that they keep. Whether an unseen tile lies in the wall or in the hand of an opponent is therefore not a matter of equal probabilities. This is the subject of Section 5.4.

**A.4 Safety of passed tiles.** Let the hand of an opponent remain unchanged between two moments. Let tile $`t`$ be discarded by another player at the first moment without a win by the opponent. Apart from the case that $`t`$ does not complete the hand, there are only three reasons for the absence of a win: the opponent could have won and did not, was in furiten, or lacked a yaku for this tile. If these are excluded, $`t`$ does not complete the hand at the second moment either. The 129 exceptions among 455,838 cases correspond to the three reasons: in 98 the opponent could have won under the rules at that moment and did not, in 18 the opponent had been in temporary furiten, and in 13 the hand had lacked a yaku and could later win only on the last discard of the deal, which confers one.

**A.5 Interchange of suits.** The companion paper (feierbuqiu, 2026b) proves that the interchange of characters and circles yields an equivalent game (Proposition 1 of that paper).

---

## Appendix B. Definitions of the counts

Except for the check of the wall in Appendix A.3, all counts use only what an observer can know at the moment concerned, that is, the public state of the table and the observer's own hand; the truth is read from the concealed hands afterwards. Red fives count as fives. The games were divided into two halves. Rules were found and fitted on the first. The replication of Section 2.6, the counts by remaining suji in Section 4.1 and the counts of Section 5 use the second half, apart from the following, which draw on 585,934 games of the first half (see the next paragraph). Table 7, Table D19 and the numbers of clues in Section 4.2 come from regressions on the games used for fitting (Appendix C); seven of their clues are estimated again on the second half in Table D12. Table 8 uses all 585,934 games. Table 9, Table 10, the genuine and false flush hands of Section 4.4, Tables D16, D21 to D23, D25 and D26, the exceptions for passed tiles in Section 4.3 and the factors 1.72 and 1.68 of Section 5.7 use those games that had taken no part in defining the classes. The results of the reading models, the decision trees and the counting model (the shares of Section 4.1, Section 4.5, the comparisons of models in Section 5, Section 5.9, Sections 7.1 to 7.3, the columns for human games in Table D14, and Tables D18 and D33) and all replays of Section 7.4 use games that had not served for fitting. In the second half, 14,963 games are reserved for future tests. Some tables that were recounted late in the writing, such as Tables D2 and D10 to D12, and the check in Appendix A.3 do not use them, so that the numbers of games differ slightly between tables. The check in Appendix A.3 takes 28 evenly spaced blocks from the records of both halves. Counts, rates and averages marked "both rooms" combine the two rooms without giving either a weight of its own; measures of information (Section 4.1, Figure 6 and Table D14) and the factors of Table D18 are first computed within each room and then averaged over the two rooms with equal weight. Dimensions 1, 2, 3 and 5 use all of the second half, about 760,000 games. For dimensions 4, 6, 7 and 8 we took 400 of the 1,521 blocks in which the records are stored, evenly spaced, 200 from each room, which leaves about 200,000 games of the second half. Tables D7, D10, D12 and D34 were counted on smaller samples of evenly spaced blocks, 200, 80, 120 and 120 respectively, half of them from each room; for open hands, Table D12 uses only 40 of its blocks. The percentages of Section 5.7 for open hands after one end of a suji has passed use 761 evenly spaced blocks.

Our model, Table 8 and the count of karagiri draw on 585,934 games of the first half, 291,540 from the Jade Room and 294,394 from the Throne Room. Our model was trained on 410,280 of them; a further 29,263 were set aside to monitor it, one half of them to decide when the training should stop, while the other half took no part in this decision and is used for scoring in Section 5.9; the remaining 146,391 served to evaluate the model. The 9,601 positions of Sections 5.1, 5.2 and 5.4 were drawn from both halves of the monitoring games. Table 8 counts all 585,934 games. The count of karagiri in Section 7.5 uses about 454,000, the others having served to write and check its program.

1. **Tenpai status.** Each discard of a player with at least one open meld; for concealed hands, the observer's ninth, twelfth and fifteenth discards, and for the discards from the hand since the last claim, the observer's ninth discard, each opponent being counted once. The hand is tenpai if one more tile completes it, whether or not it has a yaku. The length of a run of drawn tiles is the number of tiles discarded directly from the draw since the last discard from the hand; the discard that follows a claim counts as one from the hand, so that a claim ends the run, whereas a concealed quad does not. In Table D1 every entry is converted to the mix of discard numbers of all hands in its row.
2. **Deal-in probability.** Each discard, for each opponent and each kind of tile in the hand that is not certain to be safe. A tile counts if the opponent could win on it at that moment under the rules, that is, if the hand is not in furiten and has a yaku for the tile. The danger by type of hand (Table D11) is counted after each discard of the open hand over every kind of tile that this opponent has not discarded and of which a copy is unseen, whether or not anybody holds it, each kind once. Visible copies are those on the table, the tiles of concealed quads included and those in the observer's hand not. Hands in furiten remain in the denominator and count as unable to win.
3. **Deal-in cost.** As for dimension 2, multiplied by the payment to the opponent, without the riichi bets and counters on the table. Visible dora are the dora in the open melds, red fives included, counted by the han that they add; indicators turned over after a quad are used where the record contains them. The averages by visible dora (Table D2) cover the same kinds of tile as Table D11 and treat furiten in the same way. The values of open hands by the number of melds, dora and suit in Section 5.2 refer to the observer's third, sixth, ninth, twelfth and fifteenth discards and to opponents who are tenpai, not in furiten by their own discards (temporary furiten was not examined separately), and have a yaku on at least one waiting tile; hands in which a quad had been declared are left out. The value is averaged first over the waiting tiles on which the hand can win and then over the moments.
4. **Claim probability.** Each discard, for every player who could claim it. Players who could claim it only for a sequence are separated from those who could claim it for a triplet, some of whom could also claim it for a sequence. By the best of all possible claims, the cases are further divided into those in which a claim would make the hand tenpai, would bring it one step closer, or would not advance it. A claim is counted whenever the player took the tile, in whichever way. Discards that another player won on are excluded, as are those taken by a claim with priority.
5. **Wall content.** The observer's ninth discard, for each kind from 3 to 7 of which copies are unseen. The share is the number of unseen copies in the wall, dead wall included, divided by the number of all unseen copies. Table 18 covers all kinds, under the conditions stated there.
6. **Release probability.** After a riichi: the first discard of each player after another player's riichi, for each kind in that player's hand; five discards are followed, beginning with this one, to see whether a tile of the same kind is discarded. Without a riichi: after the fourth, seventh, tenth and thirteenth discard of the dealer, as long as nobody has declared riichi, for each kind in the hand of every player at that moment; the next five discards are followed. For the dealer the five begin with the discard just made, so that the later discards observed are not exactly the same in number for the dealer and for the others. Hands that end earlier are treated as censored (Kaplan–Meier); tiles used in a claim do not count as discarded. Dora here refers to the first indicator only; red fives are not counted.
7. **Push/fold stance.** Each discard of a player who has not declared riichi, after another player has done so. The discard is classified by its safety against the riichi, by whether it was the tile just drawn, and by the number of open melds of the player. The tile with which a chasing riichi is declared is not counted.
8. **Updating after a safe passage.** The moment of the first riichi of a hand, for each pair of kinds that the riichi player has not discarded and of which copies are unseen. The danger of the second is computed twice, once without regard to the first and once on the condition that the riichi player cannot win on the first. Table D10, in contrast, follows recorded games as tiles are discarded: whenever a new kind of tile has passed after the riichi, it gives the share of the remaining kinds on which the riichi player can win, that is, of the kinds that have not passed, that the player has not discarded and of which a copy is unseen. A hand that was in furiten at the riichi, or has been since one of its waiting tiles passed, counts as unable to win; the visible copies are updated by the discards only, not by later claims, quads or newly turned indicators. In Section 5.7, the concentration of the danger on the remaining suji is measured on the games of the first half named above, whereas the percentages for open hands after one end of a suji has passed are taken after each discard of the open hand, on the 761 blocks of the second half. The latter consider every suji of which the opponent has discarded neither end and none of whose four kinds of tile is visible in all copies, whether or not any player holds the other end; concealed quads are included when the melds are classified by the yaku that they indicate.

---

## Appendix C. Statistical methods

**Intervals** are 99% throughout and, unless stated otherwise, refer to single figures; no correction for multiple comparisons has been made over whole tables. Games are the unit of resampling, since positions within a game are not independent. We use the delete-one-group jackknife with twenty groups of games, or a bootstrap over games; the average differences between plans in Section 7.4 use the variance of a ratio estimator with games as clusters; the hit rates of Section 4.5, the shares of Figure 6 and the scores of Section 4.7 use the variance of a ratio estimator with games as clusters, in which the variation of both numerator and denominator is included. The shares of Table D14 use a bootstrap over games, with 2,000 draws for the human games and 10,000 for the public benchmark. The intervals of Tables 37 and D13 were computed in two ways, by this jackknife and, in the recount, by the variance of a ratio estimator with games as clusters.

**Rounding.** Some tables were rounded to one decimal from results stored with two, for example Tables D3 and D5 to D8, so that their last digit may differ by 1.

**The classes of Section 8.2.** The waits follow the glossary, the tables and the examples of *New Scientific Mahjong* (pp. 38, 40 to 42 and 97 of the book). The three-sided class contains all waits on three or more kinds of tile; among all positions replayed, 62.4% of them are waits on exactly 1-4-7, 2-5-8 or 3-6-9 of one suit and the others different combinations, and the book does not say whether it includes the latter. This division considers only the waiting tiles and not the decomposition of the hand: a wait on 1-4-7 of characters may be the three-sided wait of 23456 or the pair wait of 1234567; two-sided waits are those on 2-5 and 5-8; a triplet wait on an honour contains at least one pair of honours. A closed wait on 2 or 8 has suji if the player who declares the chasing riichi has discarded the counterpart, the declaration tile included. A closed wait on 3 or 7 has no suji if that player has not discarded the counterpart, and at least three of its tiles are unseen; one on 4 or 6 has none if neither counterpart has been discarded by that player. Closed waits on 3 or 7 of which exactly two copies are visible form a class of their own, with or without suji. Unless stated otherwise the hands are not in furiten. The positions were obtained in two steps. In the first, whether a closed wait has suji was judged by whether the waiting tile is suji or certain to be safe against the first riichi player, and of the triplet waits on honours only those with two pairs of honours were taken, so that four classes, as defined in the book, were covered only in part. In the second, the remaining 88,817 hands were replayed in the same way: 35,686 triplet waits with exactly one pair of honours, 3,907 closed waits on 2 or 8 with suji, 20,194 closed waits on 3 or 7 without suji and 29,030 closed waits on 4 or 6 without suji on either side. The procedure and the criteria of the second step were fixed in writing before it began. Values are classified by the average payment for a win by ron after the riichi, with limits at 2,000, 4,000 and 8,000 points for a non-dealer and at 3,000, 6,000 and 12,000 for the dealer, a value equal to a limit belonging to the higher class; the tables show the representative values of the book. In the 429 cells with at least one hundred positions in both halves, the hands in the four classes average 1,403, 2,889, 5,987 and 9,010 points for a non-dealer and 2,376, 4,546, 8,999 and 13,580 for the dealer. Since each class extends up to the next limit, hands worth 3,900 and 7,700 points fall into the classes of 2,600 and 5,200 for a non-dealer, and hands worth 2,900, 5,800 and 11,600 points into those of 2,000, 3,900 and 7,700 for the dealer, so that the averages of the classes exceed their representative values. The linear interpolation in the text reduces this bias: the four published values with the same dealer status, turn, wait and tile to be discarded are interpolated at the average value of each hand; no hand lies below the lowest representative value. The 429 cells contain 376,384 hands, of which 22,752 lie above the highest class and were not used in the interpolation. The turns are grouped into discards 1 to 6, 7 to 11 and from 12, set against turns 5, 9 and 14 of the book. The tile to be discarded is classified against the first riichi player, by that player's discards and the tiles that have passed since the riichi.

**Exploration and test.** Definitions, thresholds and models are chosen on one part of the games. The rules of the test, including the interpretation of each possible outcome, are committed before the other part is examined. When a definition was changed after a test result had been seen, the report states this, and the claim is classified as exploratory. Analyses added after the main results were known are identified where they are reported.

**Matched replays.** Each position is played out under both plans with the same concealed hands and the same wall. Differences are taken position by position and then averaged. Tiles of the wall that the record does not contain are filled in at random, identically for both plans. In Section 8.2 every position is completed in two ways. In the replays of Section 7.2 all unseen tiles are reshuffled. The replays of Section 8.4 keep the hands of all four players and reshuffle the rest of the wall, sixteen or thirty-two times when the baseline program completes the hand. When PXR completes it, each occurrence is played on sixteen walls in the two rows of Table 40 in which only one of the two choices is tenpai against a riichi, on two walls in the last two rows, and on four in the others. The last two rows use a part of the qualifying occurrences only, of which there are 2,580 and 2,068. In Table 37 and in the replays of Section 8.3 with PXR, every hand is weighted by the frequency of its situation in human games.

**The replays of Section 7.4.** The positions come from the 146,391 games of the first half that had not served to train our model; hands in which a quad had been declared are excluded. *Against a riichi*: exactly one player is in riichi, the player to act is not in riichi, is one step from tenpai after the draw, can remain so only by discarding a tile that is not certain to be safe against the riichi, and holds at least one safe tile, and at least four tiles are left in the wall. This set and the next were drawn from an evenly spaced sample of 18,331 of these games, in which one qualifying moment in three (this set) or in six (the next) was retained by a pseudo-random rule fixed beforehand, and at most one per player and hand in each set. This set contains 42,187 positions. To push means to discard, among the tiles that leave the hand one step from tenpai, the one with the largest tile acceptance or, if several are equal in the number of tiles and of kinds, the one whose danger is lowest according to our model; to step back means to discard, among the safe tiles, the one that leaves the smallest shanten number and then the largest acceptance, remaining ties being broken by the order of the kinds without a further comparison of the safe tiles and without regard to dora. Safe tiles are here the tiles on which the riichi player cannot win under the rules and, in one case, some others: if the riichi was declared with the drawn tile, tiles that other players had discarded between the declarer's last discard from the hand and the riichi are also fairly safe (Section 4.6), and they were admitted as discards in stepping back, although the rules do not guarantee their safety. The plan written before the replays mentions only tiles that are certain to be safe; the difference was found when the replays were checked afterwards. The tile discarded in stepping back was of this kind in 293 positions one step from tenpai (0.7%) and in 163 positions two steps from it, in 122 and 96 of which the hand contained no tile that was certain to be safe, and it dealt in to the riichi player at once in 6 and 8 of them. Without these positions, no figure for both rooms together in Table 29 one step from tenpai changes by more than 5 points, and the thresholds are 6.59% one step and 1.20% two steps from tenpai. *Against an open hand*: no player is in riichi and exactly one opponent has open melds; the other conditions are the same, except that the safe tiles are those that this opponent has discarded and those that have passed since the last change of the opponent's hand (the latter with exceptions of about three in ten thousand, Section 4.3), 30,999 positions. *Two steps from tenpai*: the conditions and procedures are those of the first two sets, except that the hand is two steps from tenpai; 31,666 of the 146,391 games were sampled anew with a different spacing, and 30,000 positions against a riichi and 15,000 against an open hand were taken from them. The two samples have 3,905 games in common. These four sets and the two below come from 72,867 different games in all, some of which serve in more than one set; the results of the sets are therefore not independent samples. *Tiles of equal acceptance*: the first replays took the first of such tiles in the order of the kinds, without regard to safety. In the four sets, another tile of equal acceptance was safer in 35.4% and 35.3% of the positions one step from tenpai (against a riichi and against an open hand) and in 42.8% and 45.4% two steps from it; one step from tenpai against a riichi, the danger in these positions falls from 11.9% to 4.8% on average. The players, too, often chose another tile of equal acceptance: when they pushed in that set without discarding the tile first taken, 68% of their discards left the same number of accepting tiles. The text therefore uses the safer tile. Results that already existed were used, and the others were replayed, 8,583, 6,031, 9,650 and 3,933 positions in the same order; with the tile chosen in the order of Table D21, a further 3,765 positions were replayed (1,893 one step and 1,872 two steps from tenpai). Table 30 uses only results that already existed; positions in which the procedure pushes with a tile that had not been played out are left out of the averages. With the thresholds of 5% and 10% these are 29 positions when the tile is selected by Table D21 and 42 when it is selected by the formulas, and 32 and 38 with the thresholds selected on the other half. In the three rows with a separate treatment of dora they are 39, 83 and 87 with the model, the table and the formulas; in 39, 58 and 51 of these the tile selected before had been a dora. The averages of the two procedures therefore differ by 11 points with the formulas and 9 with the table, slightly more than the differences taken position by position. *Tiles actually discarded*: in 18,869, 13,586, 11,738 and 8,896 positions (one step from tenpai against a riichi and against an open hand, then two steps from it in the same order, and so below) the player had discarded neither of the two tiles first replayed; this tile was then played out on the same wall, and in the other positions the existing result was used. In 58, 89, 4 and 5 positions the player declared a quad and discarded nothing; they are left out. Whether the tiles agree was judged by their kind. In 219, 129, 199 and 19 positions of the four sets, they differ in that one is a red five and the other an ordinary one, or that one comes from the hand and the other from the draw; without these positions, none of the four averages changes by as much as one point. *Claimed tiles*: claims for a sequence or a triplet that players actually made before they were tenpai, in six classes by the effect of the claim and by whether the hand was already open, with at most 3,000 (tenpai reached), 2,000 (one step closer) or 1,000 (no advance) per class and room, 23,275 in all; one branch makes the claim, the other passes. *Two waits*: a concealed hand without any riichi on the table that can become tenpai by its discard, when the player has at least 1,000 points and at least eight tiles are left in the wall. Only the first such moment of a player in a hand is considered, and it is included if tenpai can be reached in at least two ways, with different waiting tiles, equal numbers of unseen waiting tiles, average riichi values that differ by no more than ten per cent of the higher one, and no furiten; the average value is that of a win by ron after the riichi over the waiting tiles, weighted by their unseen copies, with red fives in the hand counted as such, a winning five always counted as an ordinary one, and without ippatsu, ura dora and counters; if several pairs of waits qualified, the pair with the most waiting tiles was taken. Of 75,720 such positions, the fifth with the largest difference in the estimated number of copies left in the wall was used completely, the next three tenths at a rate of six in ten and the remaining half at a rate of fifteen in a hundred, 34,356 in all, and averages are weighted by the inverse of these rates. The danger, the tenpai probability and the content of the wall are estimates of our model. They serve only to classify the positions and to choose between the branches, and do not influence the later play. After each position was set up, the hands of all four players were compared with the record; positions that could not be reproduced were left out: 6 against a riichi and none against an open hand one step from tenpai, 14 and none two steps from tenpai, and 2 each in the sets of claimed tiles and of two waits. The intervals of the slopes and zero crossings of the linear fits were computed by a jackknife over twenty groups of games. Thresholds on the danger were sought from 0 upwards in steps of 0.25 percentage points, up to 40% for Table 30 and up to 60% for the other comparisons; the one with the highest average on one half of the games was then applied to the other half, and the intervals do not include the error that arises from this selection. For the choice of a wait by Table 19, the total column of the Jade Room was used; suji was determined by the player's own discards, including the one about to be made; 55 positions in which a waiting tile is an honour and a dora were not compared, and where the two totals are equal the difference is counted as zero. Of the 15,769 games behind this set of replays one step from tenpai, 14,817 are also among the 134,370 from which Table D21 was computed. When the table is computed anew without them, the thresholds of 5% and 10%, without the separate treatment of dora, gain 120 points per position on average (84 to 157), 2 points less than before (from 5 less to 1 more). In the comparison of the procedures for attack and defence, the danger by the table is the average of the two rooms in the cell of Table D21; the danger without a table follows the formulas of Section 4.1, with suji tiles at 2% (1 and 9), 3% (2, 8 and 4 to 6) and 5% (3 and 7), honours with three or more visible copies at 0.3%, and the 5 positions without any remaining suji treated as if one remained. The player pushes if the danger is below the threshold and steps back if it equals or exceeds it.

**Ratios in Table 7** are estimated by one Poisson regression for each type of opponent and each room, with 33 clues against riichi and 31 against open hands entered jointly (Table D19). The observations are the number tiles that players held and could have discarded, taken from the part of the first half of the games reserved for fitting. The effect of a clue is called clear when, in both rooms, it amounts to at least 5% and its interval excludes 1. Two-sided and gukei waits are fitted separately; a tile that completes the hand in more than one way is assigned to the first that applies of two-sided, closed, edge, triplet and pair waits, and seven pairs and thirteen orphans are counted among the pair waits. The comparison is made within classes of the following conditions: the rank of the tile (ranks equally far from the ends taken together), its suji, its visible copies (the observer's own included, three or more taken together), the number of combinations left for the two-sided waits on it (four classes), the number of remaining suji (three classes), the number of discards of the opponent (four classes) and of open melds, and whether the opponent is the dealer; the actual rate of each class serves as the baseline. An earlier discard is one made before the opponent's last discard from the hand; the declaration tile is treated separately.

**Rules found by search.** The 14,152 candidate statements combine the discards, their manner and order, the claims, the discards of other players and the visible copies mechanically. They were ranked first by the readings of our model and then by the actual waits in the games set aside for fitting. The eighteen rules were formulated by an AI analyst from the statements at the top of this list and tested on the evaluation games of both rooms, in what was planned as a single evaluation: for each opponent at each moment, the number of tile kinds in the hand on which this opponent could in fact win is allocated to the tiles in proportion to the danger stated by the previously known clues, and the factors of Table D18 are the number of actual hits among the tiles concerned by a rule, divided by the number allocated to them. A factor thus measures how the danger is distributed within a hand and should not be multiplied directly with a deal-in rate. A rule is confirmed if, in both rooms, the 99% interval of its factor excludes 1 in the expected direction. In addition, a Bonferroni correction for all 14,152 candidates (two-sided 1%, equivalent to 4.96 standard errors) was applied; with the two rooms combined, all eighteen rules pass it. After the first evaluation it was found that the program had treated concealed quads declared after a riichi as changes of the hand; the evaluation was repeated once with this corrected. Neither the rules nor the predicted factors were changed; some of the measured factors changed slightly, and no conclusion did.

**The steps of Figure 6.** The steps on the left, which add one clue after another, are separate boosted trees, one for each step, fitted on Jade Room games and evaluated on unseen games from both rooms with equal weight; the column on the right is the counting model of Section 4.1.

**Information** is measured by the logarithmic score, that is, by the average number of bits by which the stated probabilities shorten the description of the truth relative to a simpler model. Shares refer to the distance between two models and do not depend on the unit: if the average logarithmic losses of the starting point, of the model examined and of our model are $`L_0`$, $`L_1`$ and $`L_2`$, the share is $`(L_0 - L_1)/(L_0 - L_2)`$. It depends on the starting point, which is therefore always stated.

**Calibration.** Models state their estimates on different scales. Before a comparison by the logarithmic or the squared score, the estimates of every model, our own included, are therefore adjusted by the same simple fit: a logistic curve with two parameters for probabilities, one fitted value for each class of payment that a program distinguishes, and a single factor for the deviation of the copies left in the wall from their average. The fit uses games that do not enter the score. In Sections 4.5 and 4.7 these are separate games, with one curve for riichi and one for open hands; Table D14 uses one curve for each of its three situations; in Sections 5.1, 5.2 and 5.4 the games are divided into five groups, and each group is scored with the fit from the other four. The only exception is the information in Table 26, where each method is adjusted by a single factor selected on the scored positions themselves. The ranking of the tiles in one hand is not affected by this step.

**Accuracy in the other dimensions.** Sections 5.1, 5.3 and 5.6 evaluate the stated probability by the logarithmic score. Section 5.2 considers the tiles on which the opponent can in fact win, counts each opponent once, and uses the squared error of the logarithm of the payment. Section 5.4 uses the squared error of the number of copies left in the wall. Each result is the share of the error that is removed when the model replaces simple averages. The frequency tables behind Sections 5.3 and 5.6 were estimated on the first half of 80 blocks and tested on the second. For Sections 5.1, 5.2 and 5.4 the 9,601 positions are recorded ones on which no model was trained. Of these, 4,668 come from the games that had served to determine when the training of our model should stop, so that the set is not entirely untouched.

**The order and the origin of the discards.** The decision trees behind Table 25 judge, for every kind of tile in the hand of the player about to discard that is not certain to be safe, whether it would deal in to a given opponent. The four sets of trees differ in their view of the discards. The first sees them as they were. The second sees every tile as a discard from the hand, in the actual order. The third sees the discards of each player sorted by kind, without their order but with the origin of each tile. The fourth sees neither. The last two know who is in riichi and which tiles were claimed, but not which tile declared the riichi or when the claims were made. Each set was trained once for each of the three situations on games of the Jade Room, and scored on games of both rooms that had not served for fitting but were also used to decide at which round the trees should stop, with about 340,000 and 350,000 tiles against a riichi, 1,040,000 and 1,100,000 against an open hand without riichi, and 170,000 and 180,000 against an open hand beside a riichi. Tiles that are certain to be safe because they passed after a riichi are given in all four sets, so that the first part, the tiles that were discarded, contains a small amount of information about order.

**The common scale of Section 5.9.** The positions come from the 29,263 games that had been set aside to monitor the training (Appendix B). They were drawn at random with equal probability for every qualifying discard; discards made after the player's own riichi and those after the last tile of the wall had been drawn were excluded. These games were divided into two halves, and 60,000 positions were taken from each. The first half had served to decide when the training of our model should stop; here it supplies the frequency tables and the calibration curves. The second half had taken no part in the training or in the choice of the stopping point and is used for scoring only. The starting point of each dimension is the frequency given the following facts. Tenpai status and push/fold stance: the number of open melds, the number of discards, and whether the opponent is the dealer. Deal-in probability: the numbers of open melds and of discards. Claim probability: whether the opponent is the next player, and the number of open melds. Wall content: the numbers of tiles in the wall and in the hands of the other three players. Release probability: the number of unseen copies of the tile, and whether a player is in riichi. The frequency tables add further visible facts. For tenpai status and push/fold stance they add the number of consecutive discards of drawn tiles; for the deal-in probability the kind of tile, the number of two-sided patterns that are still possible and the visible copies; for the claim probability the kind of tile, its visible copies, whether it is a dora, the number of discards of the opponent and whether a player is in riichi; for the wall content the kind of tile, the copies visible on the table and in the player's own hand and the number of the four neighbouring kinds that the others have discarded; and for the release probability the kind of tile, whether it is a dora, whether it is safe against the riichi, the number of discards of the opponent and whether the opponent has already discarded this kind. Cells with few observations are drawn towards the frequency of the starting point. The claim probability refers to the tile actually discarded, and the release probability to the opponent's next five discards. These two judgements are made by two outputs that were added to our model and trained further on about 1.08 million hands of the training games. The whole network was adjusted in this training, so that the figures in these two rows come from a network that is not quite identical to the released weights. No other result of Sections 4 to 7 uses these outputs, and the released weights do not contain them.

**Limits** are computed by sampling, and two estimates are reported separately. One evaluates each answer by samples that took no part in choosing it and tends to be too low; the other evaluates it by all samples together and tends to be too high. Both have errors of their own, and the true limit need not lie between them. Appendix I describes the procedure.

**Points and rank points.** Points per game are totals for one player over one game. Rank points follow the table of the platform for a four-player game at Saint 1 in the Jade Room (first +125, second +60, third −5, fourth −225, plus the score term). Neither is converted into the other.

---

## Appendix D. Detailed tables for the eight dimensions

*Table D1. Tenpai rate of hands with one open meld (%), by the number of consecutive discards of the drawn tile*

| Discard number, opponents, room | 0 | 1 | 2 | 3 | 4 or more |
|---|---:|---:|---:|---:|---:|
| 7–9, no riichi, Jade | 20.4 | 23.6 | 24.9 | 25.2 | 24.6 |
| 7–9, no riichi, Throne | 21.2 | 24.2 | 25.5 | 25.9 | 25.1 |
| 7–9, one player in riichi, Jade | 13.8 | 26.2 | 34.5 | 38.8 | 39.4 |
| 7–9, one player in riichi, Throne | 14.1 | 27.6 | 36.0 | 40.4 | 41.7 |
| 10–12, no riichi, Jade | 32.6 | 39.1 | 42.6 | 44.9 | 46.5 |
| 10–12, no riichi, Throne | 33.4 | 40.2 | 43.8 | 46.0 | 47.9 |
| 10–12, one player in riichi, Jade | 18.9 | 34.8 | 47.4 | 55.8 | 61.9 |
| 10–12, one player in riichi, Throne | 19.0 | 36.1 | 49.6 | 58.0 | 64.2 |
| 13–15, no riichi, Jade | 40.6 | 50.8 | 56.4 | 60.3 | 65.2 |
| 13–15, no riichi, Throne | 40.0 | 51.2 | 57.8 | 62.2 | 66.8 |
| 13–15, one player in riichi, Jade | 21.3 | 38.2 | 52.8 | 63.7 | 75.1 |
| 13–15, one player in riichi, Throne | 20.9 | 38.4 | 54.0 | 65.8 | 77.2 |

Zero denotes that the last discard came from the hand. Every row covers three discard numbers, and every entry is converted to the mix of discard numbers of all hands in the row. Without this conversion the entries of the last column would be 0.2 to 3.2 percentage points higher.

*Table D2. Expected cost of discarding one tile that an open hand has not itself discarded (points), by the number of visible dora*

| Open hand, room | 0 | 1 | 2 | 3 or more |
|---|---:|---:|---:|---:|
| Non-dealer, Jade | 76 | 132 | 203 | 268 |
| Non-dealer, Throne | 76 | 130 | 205 | 274 |
| Dealer, Jade | 127 | 206 | 329 | 436 |
| Dealer, Throne | 129 | 204 | 329 | 449 |

Averages over tenpai and noten hands; for a tenpai hand, only waiting tiles on which it could win by ron count, that is, with a yaku and without furiten. Red fives count as dora.

*Table D3. Claim rate: share of the tiles that a player could claim and did claim (%), by the possible claims, their best effect on the hand and the number of open melds*

| Possible claim | Jade, 0 | Jade, 1 | Jade, 2 | Throne, 0 | Throne, 1 | Throne, 2 |
|---|---:|---:|---:|---:|---:|---:|
| Sequence only, no advance | 1.4 | 3.6 | 2.3 | 1.5 | 3.8 | 2.5 |
| Sequence only, one step closer to tenpai | 10.2 | 61.6 | 57.2 | 11.3 | 62.3 | 55.8 |
| Sequence only, can make the hand tenpai | 18.8 | 80.9 | 82.6 | 20.2 | 82.8 | 84.2 |
| Triplet possible, no advance | 12.9 | 19.9 | 16.9 | 12.8 | 19.6 | 15.4 |
| Triplet possible, one step closer to tenpai | 25.1 | 72.9 | 63.8 | 25.9 | 72.1 | 61.7 |
| Triplet possible, can make the hand tenpai | 31.1 | 84.6 | 86.4 | 31.8 | 84.6 | 85.8 |

Columns give the number of open melds before the claim. 'Triplet possible' includes the cases in which a claim for a sequence is possible as well, and every claim that was made is counted, whichever its form. In every row, the transition lies between none and one.

*Table D4. Share of the unseen copies of 3 to 7 that are in the wall (%), at the ninth discard of the observer*

| Opponents without a discard in the suit, room | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| none, Jade | 42.8 | 48.1 | 54.0 | 59.3 | 64.1 |
| none, Throne | 42.9 | 48.2 | 54.0 | 59.2 | 64.0 |
| one, Jade | 42.8 | 47.3 | 51.7 | 55.4 | 58.5 |
| one, Throne | 43.0 | 47.4 | 51.8 | 55.5 | 58.6 |
| two, Jade | 42.7 | 46.3 | 49.2 | 50.8 | 52.2 |
| two, Throne | 43.0 | 46.6 | 49.4 | 51.1 | 52.0 |

Columns give the number of the four neighbouring ranks that the other three players have discarded, and rows the number of these players who have discarded no tile of the suit. When an opponent has discarded none, discarded neighbours are less informative.

*Table D5. Release rate after a riichi: share of held tiles discarded within five turns (%)*

| Held tile | Jade, not dora | Jade, dora | Throne, not dora | Throne, dora |
|---|---:|---:|---:|---:|
| Honour, at least one copy visible | 79.3 | 48.0 | 77.7 | 47.9 |
| Safe against the riichi | 61.3 | 59.0 | 62.3 | 59.5 |
| Honour, no copy visible | 50.9 | 17.3 | 50.6 | 19.7 |
| Suji | 34.2 | 12.3 | 34.4 | 13.8 |
| 1, 2, 8, 9 without suji | 28.2 | 10.5 | 27.7 | 11.5 |
| 3, 7 without suji | 15.1 | 6.0 | 15.4 | 6.6 |
| 4, 5, 6 without suji | 11.4 | 5.0 | 11.6 | 5.6 |

Corrected for hands that end earlier (Kaplan–Meier).

*Table D6. Release rate without a riichi: share of held tiles discarded within five turns (%)*

| Held tile | Jade, not dora | Jade, dora | Throne, not dora | Throne, dora |
|---|---:|---:|---:|---:|
| Value honour | 51.0 | 31.9 | 51.2 | 32.4 |
| Non-value wind | 46.0 | 34.0 | 45.7 | 34.3 |
| 1, 9 | 38.7 | 20.6 | 38.7 | 21.6 |
| 2, 8 | 26.8 | 11.0 | 26.9 | 11.9 |
| 3, 7 | 18.8 | 7.0 | 18.9 | 7.7 |
| 4, 5, 6 | 15.4 | 5.6 | 15.6 | 6.2 |

Honours leave the hand first, and number tiles later the closer they are to the middle. A middle dora rarely leaves the hand.

*Table D7. Tenpai rate after another player's riichi (%), by the number of open melds, the tile discarded and the discard number. First value: discard from the hand; second value: discard of the drawn tile. Tiles with which a riichi is declared are not counted*

| Room | Hand | Tile discarded | 1st–6th | 7th–9th | 10th–12th | from the 13th |
|---|---|---|---:|---:|---:|---:|
| Jade | concealed | Safe against the riichi | 0.3 / 0.9 | 0.9 / 2.9 | 1.6 / 5.8 | 2.5 / 11.5 |
| Jade | concealed | Honour, not safe | 0.3 / 1.1 | 1.4 / 3.6 | 2.9 / 7.3 | 4.4 / 13.4 |
| Jade | concealed | Suji | 1.1 / 1.7 | 2.6 / 5.0 | 4.7 / 10.5 | 9.3 / 22.8 |
| Jade | concealed | 1, 2, 8, 9 without suji | 1.8 / 3.1 | 4.7 / 7.7 | 8.2 / 15.0 | 14.8 / 29.9 |
| Jade | concealed | 3, 7 without suji | 6.0 / 6.0 | 10.5 / 12.5 | 15.9 / 22.4 | 25.3 / 39.7 |
| Jade | concealed | 4, 5, 6 without suji | 7.4 / 5.9 | 12.8 / 13.0 | 18.3 / 23.1 | 28.3 / 42.0 |
| Jade | concealed | Dora, not safe | 4.3 / 2.7 | 9.1 / 8.1 | 15.7 / 15.9 | 29.5 / 27.7 |
| Jade | one open meld | Safe against the riichi | 2.4 / 8.2 | 5.9 / 21.0 | 9.1 / 33.2 | 11.9 / 44.5 |
| Jade | one open meld | Honour, not safe | 2.9 / 9.5 | 6.9 / 24.2 | 11.3 / 39.4 | 15.7 / 50.1 |
| Jade | one open meld | Suji | 6.8 / 17.4 | 11.8 / 30.9 | 18.8 / 46.9 | 27.6 / 62.7 |
| Jade | one open meld | 1, 2, 8, 9 without suji | 10.8 / 20.3 | 22.3 / 41.4 | 30.6 / 57.4 | 39.7 / 71.4 |
| Jade | one open meld | 3, 7 without suji | 25.8 / 38.0 | 39.2 / 55.5 | 46.4 / 69.4 | 54.2 / 81.0 |
| Jade | one open meld | 4, 5, 6 without suji | 30.5 / 40.7 | 42.5 / 57.4 | 50.6 / 70.7 | 55.7 / 81.6 |
| Jade | one open meld | Dora, not safe | n/a / n/a | 47.3 / 51.8 | 55.9 / 70.8 | 62.8 / 79.4 |
| Jade | two or more | Safe against the riichi | 12.0 / 28.7 | 18.4 / 46.4 | 21.8 / 58.7 | 22.9 / 66.3 |
| Jade | two or more | Honour, not safe | 13.2 / 29.0 | 22.2 / 49.4 | 27.5 / 62.6 | 30.7 / 70.8 |
| Jade | two or more | Suji | 29.6 / n/a | 33.0 / 57.2 | 38.6 / 68.9 | 42.4 / 77.7 |
| Jade | two or more | 1, 2, 8, 9 without suji | 31.1 / 39.9 | 44.2 / 62.9 | 51.9 / 75.8 | 55.3 / 82.9 |
| Jade | two or more | 3, 7 without suji | 50.3 / 55.9 | 61.2 / 73.2 | 66.4 / 82.7 | 65.7 / 87.8 |
| Jade | two or more | 4, 5, 6 without suji | 52.1 / 65.2 | 65.6 / 76.5 | 70.4 / 84.1 | 67.8 / 89.1 |
| Jade | two or more | Dora, not safe | n/a / n/a | 68.2 / 78.1 | 73.4 / 84.9 | 75.0 / 90.3 |
| Throne | concealed | Safe against the riichi | 0.3 / 0.9 | 0.9 / 2.9 | 1.6 / 6.0 | 2.5 / 11.8 |
| Throne | concealed | Honour, not safe | 0.3 / 1.1 | 1.4 / 3.6 | 2.7 / 8.1 | 5.1 / 15.9 |
| Throne | concealed | Suji | 1.0 / 1.7 | 2.4 / 5.6 | 4.7 / 11.0 | 9.6 / 24.6 |
| Throne | concealed | 1, 2, 8, 9 without suji | 1.6 / 2.7 | 4.9 / 8.1 | 9.1 / 16.8 | 15.8 / 33.3 |
| Throne | concealed | 3, 7 without suji | 5.7 / 5.1 | 10.8 / 12.3 | 16.3 / 23.5 | 25.4 / 42.5 |
| Throne | concealed | 4, 5, 6 without suji | 7.8 / 7.6 | 13.4 / 14.8 | 18.7 / 26.4 | 26.5 / 45.0 |
| Throne | concealed | Dora, not safe | 2.7 / 2.7 | 8.1 / 9.0 | 15.5 / 18.5 | 23.9 / 29.7 |
| Throne | one open meld | Safe against the riichi | 2.3 / 7.2 | 6.0 / 21.2 | 8.9 / 34.2 | 11.7 / 44.4 |
| Throne | one open meld | Honour, not safe | 2.8 / 9.4 | 6.9 / 26.2 | 11.1 / 41.7 | 16.6 / 53.1 |
| Throne | one open meld | Suji | 5.2 / 15.3 | 13.1 / 32.2 | 19.4 / 46.9 | 28.2 / 63.4 |
| Throne | one open meld | 1, 2, 8, 9 without suji | 12.2 / 19.8 | 24.3 / 42.1 | 32.9 / 60.1 | 41.0 / 73.6 |
| Throne | one open meld | 3, 7 without suji | 27.5 / 38.6 | 41.8 / 56.5 | 49.4 / 70.5 | 54.2 / 82.2 |
| Throne | one open meld | 4, 5, 6 without suji | 33.2 / 38.9 | 47.0 / 59.8 | 53.6 / 74.1 | 54.7 / 82.5 |
| Throne | one open meld | Dora, not safe | n/a / n/a | 43.2 / 51.3 | 57.3 / 68.8 | 57.8 / 77.2 |
| Throne | two or more | Safe against the riichi | 12.7 / 29.5 | 18.3 / 47.7 | 22.8 / 61.4 | 23.2 / 67.0 |
| Throne | two or more | Honour, not safe | 14.5 / 32.3 | 22.8 / 51.6 | 28.5 / 65.9 | 32.5 / 72.6 |
| Throne | two or more | Suji | 23.1 / n/a | 33.1 / 55.2 | 39.3 / 69.8 | 43.5 / 79.2 |
| Throne | two or more | 1, 2, 8, 9 without suji | 32.9 / 46.3 | 48.5 / 65.7 | 54.1 / 77.3 | 57.6 / 84.5 |
| Throne | two or more | 3, 7 without suji | 53.2 / 54.3 | 62.9 / 76.0 | 69.0 / 83.6 | 65.6 / 89.4 |
| Throne | two or more | 4, 5, 6 without suji | 57.6 / 58.8 | 68.7 / 77.4 | 72.2 / 84.3 | 68.7 / 89.9 |
| Throne | two or more | Dora, not safe | n/a / n/a | 67.4 / 71.4 | 78.7 / 85.1 | 77.5 / 87.8 |

With an open hand, the discard of the drawn tile is the stronger indication of tenpai in every row. With a concealed hand the rates are far lower. The drawn tile is the stronger indication there as well: at every stage for safe tiles, for honours and for 1, 2, 8 and 9 without suji, from the seventh discard for suji tiles, and from the tenth for the other number tiles without suji. For the dora the two can hardly be distinguished in most cases; only in the Throne Room from the thirteenth discard is the drawn tile clearly the stronger indication (29.7%, against 23.9% for a discard from the hand). Counted on about 100,000 games of the second half of the data, half of them from each room; n/a marks fewer than 200 discards.

*Table D8. Tenpai rate after another player's riichi (%), by the number of dangerous tiles discarded since the riichi and the number of open melds. Tiles with which a riichi is declared are not counted*

| Dangerous tiles discarded | Jade, concealed | Jade, one open meld | Jade, two or more | Throne, concealed | Throne, one open meld | Throne, two or more |
|---|---:|---:|---:|---:|---:|---:|
| none | 2.0 | 14.6 | 36.9 | 1.9 | 13.8 | 36.5 |
| one | 4.3 | 25.8 | 52.1 | 4.3 | 25.7 | 52.5 |
| two or more | 8.3 | 37.4 | 61.0 | 8.5 | 38.1 | 61.6 |

The two extreme cells are the most informative: a concealed hand without a dangerous discard is rarely tenpai, and a hand with two or more open melds and two or more dangerous discards is tenpai in about six cases out of ten.

*Table D9. Danger of the second of two kinds of tile at the moment of riichi (%), before and after the first has passed*

| Two kinds | Jade, before | Jade, after | Jade, joint | Throne, before | Throne, after | Throne, joint |
|---|---:|---:|---:|---:|---:|---:|
| Same suit, three ranks apart | 9.0 | 3.8 | 6.82 | 8.9 | 3.8 | 6.88 |
| Same suit, one rank apart | 8.5 | 9.0 | 0.28 | 8.4 | 8.9 | 0.26 |
| Same suit, two ranks apart | 8.5 | 9.1 | 0.21 | 8.4 | 9.0 | 0.20 |
| Same suit, four or more ranks apart | 7.3 | 7.5 | 0.52 | 7.2 | 7.5 | 0.51 |
| Different suits | 7.8 | 8.4 | 0.06 | 7.7 | 8.3 | 0.06 |
| A number tile and an honour | 4.9 | 5.1 | 0.24 | 4.8 | 5.0 | 0.23 |
| Two honours | 2.1 | 2.1 | 1.41 | 2.1 | 2.1 | 1.35 |

The joint frequency is the frequency with which both tiles are waited for together, relative to independence. Hands in furiten are included and count as unable to win.

*Table D10. Average danger of the remaining candidates (%), by the number of new kinds of tile that have passed since the riichi*

| Room | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Jade | 7.2 | 7.5 | 7.7 | 8.0 | 8.3 | 8.6 | 8.9 | 9.3 |
| Throne | 7.1 | 7.4 | 7.6 | 7.9 | 8.2 | 8.5 | 8.8 | 9.2 |

The danger does not recede as tiles pass. It is concentrated in the tiles that remain. A riichi in furiten, at the declaration or because a waiting tile has passed since, counts as unable to win. If the kinds that pass were drawn at random at the moment of riichi, the values would rise from 7.2 to 9.2 in the Jade Room and from 7.1 to 9.1 in the Throne Room, each riichi being weighted by the probability that all tiles drawn pass.

*Table D11. Danger of a tile against an open hand (%), by the type of the open melds and the number of visible copies*

| Open melds | Jade, 0 | Jade, 1 | Jade, 2 | Jade, 3 | Throne, 0 | Throne, 1 | Throne, 2 | Throne, 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Triplets or quads only, one meld | 1.6 | 1.4 | 0.9 | 0.4 | 1.7 | 1.5 | 0.9 | 0.3 |
| Triplets or quads only, two melds | 4.6 | 3.0 | 1.3 | 0.6 | 4.6 | 3.1 | 1.4 | 0.6 |
| Triplets or quads only, three or more | 9.3 | 4.9 | 1.6 | 0.8 | 9.1 | 5.0 | 1.6 | 0.8 |
| Two or more melds, including a sequence | 5.9 | 3.6 | 1.8 | 0.8 | 5.9 | 3.6 | 1.8 | 0.8 |

Visible copies are those on the table, the tiles of concealed quads included; the copies in the observer's own hand are not included. The danger falls with their number against all four kinds of open hand, by the most percentage points against three or more triplets or quads. As in Table D2, only waiting tiles on which the hand could win by ron count.

*Table D12. Ratios of Table 7 estimated by a different method (Jade Room, Throne Room)*

| Observation and tile | Two-sided, riichi | Two-sided, open hand | Gukei, riichi | Gukei, open hand |
|---|---:|---:|---:|---:|
| Earlier discard: one rank away | 0.90, 0.91 | 0.83, 0.85 | 0.37, 0.37 | 0.35, 0.33 |
| Earlier discard: two ranks away | 0.77, 0.80 | 0.70, 0.72 | 0.67, 0.66 | 0.62, 0.62 |
| Earlier discard: four ranks away | 1.25, 1.26 | 1.18, 1.16 | 0.97, 0.99 | 0.92, 0.95 |
| Dora is a 2: the 3 | 1.00, 0.99 | 1.09, 0.98 | 1.93, 1.79 | 1.91, 1.73 |
| Dora is a 1: the 2 or 3 | 0.97, 0.98 | 0.97, 1.01 | 1.48, 1.36 | 1.31, 1.25 |
| Red five discarded: the 3 or 7 | 0.004, 0.02 | 0.02, 0.02 | 1.02, 1.09 | 1.11, 1.03 |
| Red five discarded: the 1 or 9 | 1.24, 1.25 | 1.25, 1.17 | 1.00, 0.91 | 1.45, 1.11 |

The ratios of Table 7 come from a regression on the tiles that players held. Here, every number tile that could be among the waiting tiles is examined, whether or not anybody holds it, at the moment of riichi or after each discard of a late open hand, and compared within cells that agree in rank, suji, visible copies, possible two-sided patterns and the other six clues (Mantel–Haenszel). Only waiting tiles on which the hand could win by ron count, for riichi and open hands alike; hands in furiten remain in the denominator. The counts use 60 blocks of records from each room for riichi and 20 of them for open hands. Ratios close to 1 in either table do not prove that a kind of wait is unaffected. All 28 entries in bold in Table 7 have the same direction here. The two-sided entries of the first two rows are lower than in Table 7: two-sided waits also fall, by 9 to 17% for tiles one rank away and by 20 to 30% for tiles two ranks away, where gukei waits fall by 33 to 38%.

*Table D13. Gain of riichi over dama by stage of the hand (points), non-dealer, two disjoint halves of the hands*

| Discard | Wait | ≤1,300 | 1,301–2,000 | 2,001–2,600 | 2,601–3,900 | 3,901–5,200 | 5,201–7,700 | mangan | haneman | baiman or more |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1st–6th | two-sided | +1,516*, +1,487* | +2,067*, +1,951* | +2,172*, +2,339* | +2,443*, +2,109* | +1,583*, +1,402* | +1,624*, +1,617* | +1,068*, +963* | +263, +571 | −1,711, −657 |
| 1st–6th | gukei | +512*, +615* | +1,415*, +675 | +996*, +1,204* | +1,040*, +1,130* | +40, +238 | +336, +756 | +320, −300 | −607, −933 | −3,540*, −1,192 |
| 1st–6th | honour | +2,195*, +2,136* | +2,633*, +2,024* | +2,941*, +2,913* | +2,791*, +2,734* | +2,286*, +1,482* | +1,791*, +1,767* | +1,362*, +1,839* | +2,082*, +961 | +1,783, +363 |
| 7th–11th | two-sided | +901*, +1,064* | +1,424*, +1,399* | +1,641*, +1,770* | +1,589*, +1,792* | +1,047*, +990* | +864*, +606* | +397, +197 | −477, −408 | −1,132, −1,239 |
| 7th–11th | gukei | +798*, +449* | +667, +609 | +852*, +620* | +452, +1,237* | −199, −442 | +279, −157 | −506, −240 | −536, −1,147 | −2,077*, −1,402 |
| 7th–11th | honour | +1,283*, +1,316* | +1,528*, +1,399* | +1,597*, +1,401* | +1,930*, +1,942* | +1,204*, +1,474* | +475, +644 | +862, +1,144 | −457, +706 | +823, −438 |
| from the 12th | two-sided | +529*, +531* | +1,051*, +905* | +887*, +765* | +818*, +650* | +175, +167 | −287, −118 | −332, −241 | −1,270*, −1,068* | −1,538, −1,861 |
| from the 12th | gukei | +248, −5 | +332, +479 | +134, +290 | +94, +99 | −512*, −244 | −280, +9 | −196, −461* | −959*, −1,327* | −1,488, −974 |
| from the 12th | honour | n/a, n/a | +472, +1,021 | +684, +163 | +1,085*, +894 | −470, +454 | +495, +418 | −181, −204 | −240, −96 | n/a, n/a |

Columns give the value of the hand in dama. An asterisk marks a 99% interval that excludes zero under both methods described in Appendix C, and n/a a half with fewer than one hundred hands. Below the highest class that is clear in both halves, single classes may be clear in one half only or in neither. On the whole, the highest value at which riichi still shows a clear gain falls as the hand proceeds.

*Table D14. Share of the information of our model that is recovered by counting wait patterns (%, 99% interval), on human games and on public games between programs*

| Opponent and method | Human games | Games between programs |
|---|---:|---:|
| Riichi, combinations only | 50.3 (46.5 to 54.6) | 49.2 (45.3 to 53.2) |
| Riichi, counting model | 85.7 (82.4 to 88.9) | 84.6 (81.4 to 87.9) |
| Open hand, late, combinations only | 24.8 (21.9 to 27.5) | 24.9 (21.9 to 27.8) |
| Open hand, late, counting model | 56.8 (53.7 to 60.3) | 60.2 (56.6 to 63.8) |
| Open hand, early, combinations only | not measured | 18.4 (13.9 to 23.1) |
| Open hand, early, counting model | not measured | 38.7 (32.1 to 45.6) |

The starting point is a single probability, one for each group, for all tiles that are not certain to be safe. The parameters of the counting model are the same in both columns. For the games between programs, only the calibration curve was fitted anew, on the first of the four days and separately for the three groups, and the other three days are scored. The parameters for open hands were fitted to human hands with seven or more discards. The two columns were not tested for equality.

*Table D15. Frequency with which the declarer waits for an outer tile at the moment of riichi, relative to a comparable tile without suji, by the player who had discarded the suji counterpart*

| Discarder of the counterpart | Jade, all | Jade, 1, 9 | Jade, 2, 8 | Jade, 3, 7 | Throne, all | Throne, 1, 9 | Throne, 2, 8 | Throne, 3, 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| The declarer before the riichi | 0.38 | 0.28 | 0.35 | 0.47 | 0.40 | 0.30 | 0.37 | 0.49 |
| The declarer, as the declaration tile | 0.65 | 0.29 | 0.66 | 0.87 | 0.62 | 0.28 | 0.64 | 0.82 |
| Only another player, before the riichi | 1.03 | 1.02 | 1.02 | 1.05 | 1.03 | 1.02 | 1.02 | 1.04 |

Every outer tile that the declarer has not discarded and of which a copy is unseen on the table is counted, whether or not anybody holds it. Tiles are compared within cells of equal rank, equal number of discards by the declarer, equal number of visible copies and equal number of remaining suji, counted from the declarer's safe tiles in six classes (Mantel–Haenszel). Hands in furiten are included and count as unable to win. First riichi of each hand, second half of the games. The 99% intervals extend at most 0.02 to either side.

*Table D16. Frequency of a wait on the inner suji counterpart of the riichi declaration tile (%), when a tile of the same kind had been discarded in the run of drawn tiles immediately before it*

| Room | Declaration tile | Same kind before | None before | Difference |
|---|---|---:|---:|---:|
| Jade | 5 | 14.4 (285) | 4.9 (44,066) | +9.5 (+4.5 to +14.5) |
| Jade | 4, 6 | 12.2 (590) | 7.3 (40,625) | +4.9 (+1.4 to +8.4) |
| Jade | 3, 7 | 11.8 (612) | 6.6 (44,271) | +5.2 (+1.8 to +8.5) |
| Jade | 2, 8 | 7.8 (651) | 6.2 (40,050) | +1.7 (−1.1 to +4.4) |
| Jade | 1, 9 | 7.7 (795) | 6.5 (27,401) | +1.2 (−1.3 to +3.6) |
| Throne | 5 | 14.9 (316) | 5.0 (45,966) | +9.9 (+5.0 to +14.8) |
| Throne | 4, 6 | 11.7 (590) | 6.9 (42,384) | +4.8 (+1.4 to +8.2) |
| Throne | 3, 7 | 12.3 (649) | 6.4 (46,109) | +5.9 (+2.5 to +9.2) |
| Throne | 2, 8 | 7.9 (636) | 6.3 (41,165) | +1.6 (−1.2 to +4.3) |
| Throne | 1, 9 | 10.4 (782) | 6.5 (28,688) | +3.8 (+1.0 to +6.7) |

The inner suji counterpart lies three ranks from the declaration tile in the direction of the 5, for example 4 for a 1 and 7 for a 4; for a 5 both the 2 and the 8 are examined. The declaration tile comes from the hand, and the discards immediately before it were drawn tiles. *Same kind before*: one of them was of the same kind as the declaration tile. *None before*: no tile of that kind had been discarded at all. In parentheses the number of tiles examined, at most two for each riichi with a 5 (the 2 and the 8 are pooled), so that the 285 and 316 in the column *Same kind before* come from 171 and 191 riichi. The last column gives the difference in percentage points with its 99% interval. The figures concern the shape of the hand and disregard furiten. Games of the first half that had not served for fitting.

*Table D17. Tenpai rate of players with one open meld after another player's riichi (%), by their discards since the riichi and the discard number*

| Discards since the riichi | 1st–6th | 7th–9th | 10th–12th | from the 13th |
|---|---:|---:|---:|---:|
| None from the hand, two or more dangerous tiles | 25.6 (1,814) | 50.9 (11,679) | 71.5 (24,254) | 86.4 (35,209) |
| Two or more from the hand, all of them safe | 1.0 (2,041) | 1.8 (13,891) | 3.6 (26,593) | 6.7 (46,565) |

Exactly one player is in riichi. The discard that must follow a claim is not counted as one from the hand. In parentheses the number of discards; the same hand can appear several times. Both rooms.

*Table D18. The eighteen rules found by the automated search: actual hits among the tiles concerned, divided by the number expected from the named clues known before (99% interval)*

| Opponent | Tile | Jade | Throne |
|---|---|---:|---:|
| Riichi | Tile four ranks from an earlier discard | 1.10 (1.09 to 1.12) | 1.11 (1.10 to 1.13) |
| Riichi | Tile without suji, six ranks from a safe tile | 0.94 (0.93 to 0.95) | 0.95 (0.93 to 0.96) |
| Riichi | Red five discarded: 3 or 7 of the suit | 0.58 (0.46 to 0.69) | 0.67 (0.55 to 0.79) |
| Riichi | Red five discarded: 4 or 6 of the suit | 0.76 (0.67 to 0.86) | 0.75 (0.66 to 0.84) |
| Riichi | Red five discarded: 1 or 9 of the suit | 1.34 (1.15 to 1.52) | 1.30 (1.13 to 1.48) |
| Riichi | Dora is a 2 (8): the 3 (7) | 1.33 (1.25 to 1.41) | 1.25 (1.17 to 1.33) |
| Riichi | Dora is a 1 (9): the 2 and 3 (8 and 7) | 1.21 (1.16 to 1.27) | 1.19 (1.14 to 1.25) |
| Riichi | Riichi with the drawn tile: tile discarded by another player since the last discard from the hand | 0.46 (0.37 to 0.56) | 0.38 (0.28 to 0.48) |
| Riichi | Riichi with the drawn tile: suji of the declaration tile | 1.86 (1.54 to 2.19) | 1.94 (1.54 to 2.34) |
| Riichi | Tile discarded before the riichi by the player on the declarer's left | 0.94 (0.92 to 0.95) | 0.94 (0.93 to 0.96) |
| Open hand, late | Suji of the last discard from the hand | 1.18 (1.13 to 1.22) | 1.21 (1.17 to 1.26) |
| Open hand, late | One or two ranks from the last discard from the hand | 1.21 (1.19 to 1.23) | 1.19 (1.17 to 1.21) |
| Open hand, late | One or two ranks from an earlier discard, but not from the last discard from the hand | 0.81 (0.80 to 0.82) | 0.83 (0.82 to 0.84) |
| Open hand, late | Red five discarded: 3 to 7 of the suit | 0.51 (0.46 to 0.57) | 0.54 (0.49 to 0.59) |
| Open hand, late | Dora is a 2 (8): the 3 (7) | 1.41 (1.32 to 1.51) | 1.36 (1.27 to 1.46) |
| Open hand, late | Dora is a 1 (9): the 2 and 3 (8 and 7) | 1.13 (1.06 to 1.19) | 1.12 (1.06 to 1.19) |
| Open hand, late | Tile four ranks from any discard | 1.07 (1.06 to 1.08) | 1.07 (1.06 to 1.08) |
| Open hand, late | Open 7-8-9 (1-2-3): the 2 and 3 (8 and 7) of the suit | 1.27 (1.21 to 1.34) | 1.29 (1.23 to 1.36) |

The hits of each opponent at each moment are allocated to the tiles of the hand in proportion to the danger stated by the earlier clues (Appendix C); values below 1 mean safer than these clues suggest, values above 1 more dangerous. An earlier discard is any discard, drawn or from the hand, after which the hand has changed again; the declaration tile is not counted. Games not used in the search. The intervals are those of single rules. After a Bonferroni correction for 14,152 comparisons, all eighteen hold for the two rooms combined; in each room separately, the fifth rule for riichi and the sixth for open hands do not reach the threshold.

*Table D19. Effect of all 33 clues against riichi and all 31 clues against open hands on two-sided and on gukei waits (Jade Room, Throne Room)*

| Opponent | Clue | Two-sided | Gukei |
|---|---|---:|---:|
| Riichi | Earlier discard, 1 rank away | 1.02, 1.04 | 0.33, 0.32* |
| Riichi | Earlier discard, 2 ranks away | 0.89, 0.91* | 0.66, 0.66* |
| Riichi | Earlier discard, 3 ranks away | 0.98, 0.97 | 0.96, 0.97 |
| Riichi | Earlier discard, 4 ranks away | 1.23, 1.25* | 1.06, 1.08* |
| Riichi | Earlier discard, 5 ranks away | 1.12, 1.12* | 1.04, 1.06 |
| Riichi | Earlier discard, 6 ranks away | 0.92, 0.92* | 1.05, 1.06* |
| Riichi | Earlier discard, 7 ranks away | 1.05, 1.06* | 1.03, 1.03 |
| Riichi | Earlier discard, 8 ranks away | 1.03, 1.04 | 0.86, 0.89* |
| Riichi | Declaration tile from the hand, 1 rank away | 0.98, 0.95 | 0.77, 0.74* |
| Riichi | Declaration tile from the hand, 2 ranks away | 0.91, 0.90* | 1.07, 1.01 |
| Riichi | Declaration tile from the hand, 3 ranks away | 0.87, 0.85* | 1.53, 1.46* |
| Riichi | Declaration tile from the hand, 4 ranks away | 1.00, 0.95 | 1.00, 0.98 |
| Riichi | Declaration tile from the hand, 5 ranks away | 0.85, 0.84* | 1.07, 1.08* |
| Riichi | Declaration tile from the hand, 6 ranks away | 0.78, 0.80* | 0.99, 1.00 |
| Riichi | Declaration tile from the hand, 7 ranks away | 1.01, 0.96 | 1.04, 0.93 |
| Riichi | Declaration tile from the hand, 8 ranks away | 0.92, 0.92 | 1.09, 0.90 |
| Riichi | Declaration tile just drawn, 1 rank away | 0.94, 0.97 | 0.53, 0.51* |
| Riichi | Declaration tile just drawn, 2 ranks away | 0.84, 1.00 | 0.71, 0.68* |
| Riichi | Declaration tile just drawn, 3 ranks away | 0.99, 0.93 | 1.71, 1.47* |
| Riichi | Declaration tile just drawn, 4 ranks away | 1.08, 1.03 | 1.12, 0.91 |
| Riichi | Declaration tile just drawn, 5 ranks away | 1.06, 1.03 | 0.98, 0.84 |
| Riichi | Declaration tile just drawn, 6 ranks away | 1.02, 0.87 | 1.05, 0.98 |
| Riichi | Declaration tile just drawn, 7 ranks away | 1.18, 0.97 | 0.96, 0.76 |
| Riichi | Declaration tile just drawn, 8 ranks away | 1.03, 0.65 | 0.36, 0.61 |
| Riichi | Riichi declared with the drawn tile | 0.56, 0.59* | 1.69, 1.71* |
| Riichi | Declaration tile from the hand is an honour | 1.09, 1.10* | 0.77, 0.75* |
| Riichi | Dora is a 2 (8): the 3 (7) | 0.97, 1.03 | 1.84, 1.73* |
| Riichi | Dora is a 1 (9): the 2 and 3 (8 and 7) | 0.98, 1.01 | 1.50, 1.44* |
| Riichi | Red five discarded: 3 or 7 of the suit | 0.01, 0.05* | 0.99, 1.20 |
| Riichi | Red five discarded: 4 or 6 of the suit | 0.78, 0.81* | 0.20, 0.32* |
| Riichi | Red five discarded: 1 or 9 of the suit | 1.38, 1.40* | 0.85, 0.73 |
| Riichi | Riichi with the drawn tile: tile discarded by another player since the last discard from the hand | 0.21, 0.19* | 0.69, 0.41* |
| Riichi | Tile discarded before the riichi by the player on the declarer's left | 0.98, 0.97 | 0.87, 0.81* |
| Open hand, late | Earlier discard, 1 rank away | 1.01, 1.04 | 0.33, 0.32* |
| Open hand, late | Earlier discard, 2 ranks away | 0.85, 0.88* | 0.67, 0.67* |
| Open hand, late | Earlier discard, 3 ranks away | 0.96, 0.95 | 0.91, 0.90* |
| Open hand, late | Earlier discard, 4 ranks away | 1.18, 1.19* | 1.03, 1.01 |
| Open hand, late | Earlier discard, 5 ranks away | 1.06, 1.08* | 1.01, 1.01 |
| Open hand, late | Earlier discard, 6 ranks away | 0.93, 0.90* | 0.99, 0.94 |
| Open hand, late | Earlier discard, 7 ranks away | 0.97, 0.96 | 0.96, 0.99 |
| Open hand, late | Earlier discard, 8 ranks away | 0.88, 0.82* | 0.72, 0.72* |
| Open hand, late | Last discard from the hand, 1 rank away | 1.62, 1.52* | 1.41, 1.39* |
| Open hand, late | Last discard from the hand, 2 ranks away | 1.41, 1.30* | 1.80, 1.84* |
| Open hand, late | Last discard from the hand, 3 ranks away | 0.87, 0.95 | 1.87, 1.87* |
| Open hand, late | Last discard from the hand, 4 ranks away | 1.33, 1.30* | 1.18, 1.21* |
| Open hand, late | Last discard from the hand, 5 ranks away | 1.00, 0.99 | 1.30, 1.30* |
| Open hand, late | Last discard from the hand, 6 ranks away | 0.87, 0.91 | 1.13, 1.13* |
| Open hand, late | Last discard from the hand, 7 ranks away | 0.97, 1.06 | 1.27, 1.20* |
| Open hand, late | Last discard from the hand, 8 ranks away | 1.24, 1.20 | 1.17, 1.11 |
| Open hand, late | Drawn tile discarded since then, 1 rank away | 1.35, 1.31* | 0.86, 0.89* |
| Open hand, late | Drawn tile discarded since then, 2 ranks away | 1.22, 1.25* | 1.00, 0.94 |
| Open hand, late | Drawn tile discarded since then, 3 ranks away | 1.09, 1.10* | 1.11, 1.11* |
| Open hand, late | Drawn tile discarded since then, 4 ranks away | 1.24, 1.24* | 1.17, 1.19* |
| Open hand, late | Drawn tile discarded since then, 5 ranks away | 1.17, 1.16* | 1.17, 1.21* |
| Open hand, late | Drawn tile discarded since then, 6 ranks away | 1.13, 1.12* | 1.17, 1.15* |
| Open hand, late | Drawn tile discarded since then, 7 ranks away | 1.10, 1.14 | 1.17, 1.07 |
| Open hand, late | Drawn tile discarded since then, 8 ranks away | 1.16, 1.22 | 0.94, 0.98 |
| Open hand, late | Open melds with a terminal or honour and no value tile | 0.40, 0.40* | 0.76, 0.78* |
| Open hand, late | Dora is a 2 (8): the 3 (7) | 1.03, 0.99 | 1.77, 1.74* |
| Open hand, late | Dora is a 1 (9): the 2 and 3 (8 and 7) | 0.99, 0.95 | 1.42, 1.31* |
| Open hand, late | Red five discarded: 3 or 7 of the suit | 0.01, 0.07* | 0.94, 1.03 |
| Open hand, late | Red five discarded: 4 or 6 of the suit | 0.52, 0.54* | 0.38, 0.44* |
| Open hand, late | Red five discarded: 1 or 9 of the suit | 1.45, 1.56* | 0.99, 0.98 |
| Open hand, late | Open 7-8-9 (1-2-3): the 2 and 3 (8 and 7) of the suit | 1.22, 1.28* | 1.56, 1.53* |

Ratios of the regression behind Table 7. An asterisk marks an effect that is clear as defined in Appendix C. A tile 'k ranks away' lies in the same suit. The data are the number tiles of the part of the first half of the games reserved for fitting.

*Table D20. Gain of riichi over dama in the replays compared with the tables of two books*

| Book | Half | Cells | Difference (points) | Slope | Opposite |
|---|---|---:|---:|---:|---:|
| *New Scientific Mahjong*, Table 1-1 | first | 222 | −733 (−773 to −694) | 1.04 | 5 |
| *New Scientific Mahjong*, Table 1-1 | second | 222 | −728 (−808 to −649) | 1.03 | 5 |
| *Statistical Mahjong Tactics*, Tables 1-1, 2-1 and 5-1 | first | 71 | +22 (−77 to +121) | 1.02 | 1 |
| *Statistical Mahjong Tactics*, Tables 1-1, 2-1 and 5-1 | second | 71 | +6 (−105 to +118) | 0.98 | 0 |

Cells with at least one hundred replayed hands in both halves of the data. The difference is the replayed value minus the published one, averaged over the cells with the number of hands as weights, with its 99% interval; it need not be the same in every cell; the slope is that of the line fitted to the replayed against the published values. The 222 cells of *New Scientific Mahjong* comprise 117 for non-dealers and 105 for dealers; taken separately, the differences are −767 and −691 points in the first half and −684 and −785 points in the second. The classes of turn, value and wait correspond only approximately to those of the book; the book lists closed waits without suji on either side for 4 and 6 only, whereas the class here also contains 10,265 hands waiting for a 5, without which the differences are −739 and −726 points in the two halves. Both that table and the replays refer to situations in which none of the other players has declared riichi or has an open meld. The 71 cells of *Statistical Mahjong Tactics* are all for non-dealers. The last column counts the cells in which the interval of the replays excludes zero and lies on the other side of it than the published value.

*Table D21. Deal-in rate against a single riichi (%), by class of tile and number of remaining suji (Jade Room, Throne Room)*

| Tile | 4 or fewer | 5–6 | 7–8 | 9–10 | 11–12 | 13 or more |
|---|---:|---:|---:|---:|---:|---:|
| 4, 5, 6, neither side excluded | 31.5, 30.8 | 24.2, 23.7 | 18.9, 18.9 | 15.5, 15.3 | 13.1, 12.9 | 10.5, 10.4 |
| 3, 7, not excluded | 21.6, 20.6 | 15.8, 15.9 | 12.9, 12.3 | 10.6, 10.5 | 9.2, 9.1 | 8.0, 8.0 |
| 2, 8, not excluded | 19.6, 20.4 | 14.7, 15.5 | 11.7, 11.7 | 9.8, 9.8 | 8.1, 8.3 | 6.9, 6.9 |
| 1, 9, not excluded | 19.1, 18.9 | 14.5, 14.2 | 11.1, 11.3 | 9.1, 8.8 | 7.2, 7.4 | 5.9, 5.8 |
| 4, 5, 6, one side excluded | 18.2, 17.7 | 13.2, 12.8 | 10.6, 10.3 | 8.6, 8.5 | 7.1, 7.4 | 6.1, 6.0 |
| 4, 5, 6, both sides excluded | 4.1, 3.9 | 2.8, 3.0 | 2.5, 2.5 | 2.2, 2.2 | 2.5, 2.3 | 1.8, 2.5 |
| 3, 7, excluded | 7.8, 8.3 | 5.8, 6.3 | 5.1, 5.1 | 4.9, 5.2 | 4.9, 4.7 | 5.5, 5.2 |
| 2, 8, excluded | 5.9, 6.8 | 4.1, 4.2 | 3.7, 3.8 | 3.0, 3.5 | 3.1, 3.7 | 3.1, 3.2 |
| 1, 9, excluded | 4.6, 4.1 | 2.7, 2.9 | 2.1, 2.4 | 1.6, 1.8 | 1.7, 1.6 | 1.1, 1.8 |
| Honour, 1 copy seen | 12.9, 13.1 | 9.0, 8.0 | 7.0, 6.5 | 5.4, 4.6 | 4.0, 3.2 | 2.8, 2.8 |
| Honour, 2 copies seen | 8.8, 8.9 | 4.8, 5.2 | 3.7, 3.4 | 2.5, 2.3 | 1.7, 1.7 | 1.2, 1.2 |
| Honour, 3 or more copies seen | 1.3, 1.4 | 0.7, 0.6 | 0.4, 0.4 | 0.3, 0.3 | 0.2, 0.2 | 0.1, 0.2 |

Tiles held by a player who has to discard after the riichi. A suji is excluded if either end is certain to be safe or if all copies of one of the two tiles between its ends are visible; 18 suji exist at the start. For honours the copies seen include those in the player's own hand, so that the last row also contains tiles of which all four copies are visible. Dora are included and not listed separately; within the same cells, the tiles shown by the dora indicator deal in more often on average than the table states (Section 7.4).

*Table D22. Deal-in rate against a hand with one open meld (%), by class of tile and number of remaining suji (Jade Room, Throne Room)*

| Tile | 4 or fewer | 5–6 | 7–8 | 9–10 | 11–12 | 13 or more |
|---|---:|---:|---:|---:|---:|---:|
| 4, 5, 6, neither side excluded | 15.5, 14.1 | 9.3, 9.5 | 6.0, 6.2 | 4.0, 4.2 | 2.7, 2.8 | 1.6, 1.6 |
| 3, 7, not excluded | 11.7, 11.4 | 7.1, 7.3 | 4.7, 4.9 | 3.1, 3.2 | 2.1, 2.3 | 1.3, 1.3 |
| 2, 8, not excluded | 10.5, 11.2 | 6.2, 6.3 | 4.2, 4.1 | 2.6, 2.7 | 1.7, 1.9 | 0.9, 1.1 |
| 1, 9, not excluded | 7.0, 6.9 | 3.1, 4.0 | 2.1, 2.2 | 1.4, 1.5 | 0.8, 0.9 | 0.4, 0.4 |
| 4, 5, 6, one side excluded | 9.6, 9.8 | 5.4, 5.7 | 3.8, 3.7 | 2.4, 2.6 | 1.5, 1.6 | 0.9, 1.0 |
| 4, 5, 6, both sides excluded | 2.9, 2.9 | 1.8, 1.8 | 1.3, 1.1 | 0.9, 0.9 | 0.7, 0.6 | 0.5, 0.4 |
| 3, 7, excluded | 4.4, 4.2 | 2.8, 2.3 | 1.8, 1.9 | 1.4, 1.6 | 1.1, 1.0 | 0.7, 0.8 |
| 2, 8, excluded | 3.4, 3.3 | 1.7, 1.8 | 1.2, 1.2 | 0.8, 0.9 | 0.7, 0.8 | n/a, 0.6 |
| 1, 9, excluded | 1.9, 2.0 | 0.8, 0.9 | 0.6, 0.5 | 0.3, 0.3 | 0.2, 0.2 | n/a, n/a |
| Honour, 1 copy seen | 10.4, 10.7 | 6.1, 5.2 | 4.2, 4.2 | 2.5, 2.6 | 1.6, 1.6 | 0.9, 1.1 |
| Honour, 2 copies seen | 6.3, 5.5 | 2.9, 3.4 | 1.6, 1.5 | 1.0, 0.9 | 0.5, 0.6 | 0.3, 0.3 |
| Honour, 3 or more copies seen | n/a, n/a | n/a, n/a | n/a, 0.1 | n/a, n/a | n/a, n/a | n/a, n/a |

No player has declared riichi, and the opponent has made at least seven discards. Suji are excluded by the opponent's own discards and by tiles that have passed since the last change of its hand, with the restrictions stated in Section 5.7. Copies seen are counted as in Table D21. Cells with fewer than 300 tiles or fewer than 10 deal-ins are marked n/a.

*Table D23. Deal-in rate against a hand with two or more open melds (%), by class of tile and number of remaining suji (Jade Room, Throne Room)*

| Tile | 4 or fewer | 5–6 | 7–8 | 9–10 | 11–12 | 13 or more |
|---|---:|---:|---:|---:|---:|---:|
| 4, 5, 6, neither side excluded | 21.1, 21.8 | 13.4, 14.5 | 9.7, 10.0 | 6.8, 7.1 | 5.2, 5.3 | 4.0, 3.8 |
| 3, 7, not excluded | 15.6, 16.2 | 10.5, 10.3 | 7.2, 7.6 | 5.5, 5.5 | 4.2, 4.3 | 3.1, 3.0 |
| 2, 8, not excluded | 14.6, 15.0 | 8.7, 9.6 | 6.2, 6.4 | 4.4, 4.6 | 3.2, 3.5 | 2.4, 2.6 |
| 1, 9, not excluded | 12.0, 12.8 | 6.8, 7.6 | 4.6, 4.9 | 3.1, 3.1 | 2.3, 2.2 | 1.3, 1.3 |
| 4, 5, 6, one side excluded | 12.8, 13.4 | 8.3, 8.4 | 5.7, 5.9 | 4.4, 4.4 | 3.3, 3.2 | 2.4, 2.5 |
| 4, 5, 6, both sides excluded | 4.2, 3.7 | 2.3, 2.4 | 2.1, 1.9 | 1.5, 1.4 | 0.8, 0.9 | 0.9, 1.1 |
| 3, 7, excluded | 5.7, 5.8 | 3.6, 3.5 | 2.4, 2.7 | 2.2, 2.5 | 2.1, 2.1 | 1.8, 2.0 |
| 2, 8, excluded | 4.6, 4.6 | 2.6, 2.8 | 2.0, 2.0 | 1.5, 1.7 | 1.1, 1.3 | n/a, 1.7 |
| 1, 9, excluded | 3.6, 3.8 | 1.7, 1.7 | 1.3, 1.3 | 0.7, 0.9 | 0.7, 0.7 | n/a, n/a |
| Honour, 1 copy seen | 15.6, 16.3 | 11.0, 9.5 | 7.6, 6.9 | 5.2, 4.9 | 3.7, 3.6 | 2.4, 2.3 |
| Honour, 2 copies seen | 8.8, 7.5 | 5.8, 5.1 | 3.4, 3.3 | 2.2, 2.0 | 1.9, 1.3 | 0.9, 0.8 |
| Honour, 3 or more copies seen | 1.1, 0.7 | 0.3, 0.6 | 0.4, 0.2 | 0.2, 0.1 | n/a, n/a | n/a, n/a |

As Table D22.

*Table D24. Deal-in rate of number tiles against an open hand (%), by open melds, discards made, share of the tile in all remaining suji and number of drawn tiles discarded in succession*

| Open melds | Discards made | Share | From the hand | 1 to 2 drawn tiles | 3 to 4 | 5 or more |
|---|---:|---|---:|---:|---:|---:|
| One | 12–15 | excluded | 0.9 | 1.5 | 2.0 | 2.5 |
| One | 12–15 | below 20% | 2.3 | 4.2 | 6.1 | 7.5 |
| One | 12–15 | 20 to 45% | 4.2 | 8.0 | 11.0 | 12.7 |
| One | 12–15 | 45% or more | 5.3 | 12.0 | 16.3 | 18.8 |
| One | 16 or more | excluded | 0.8 | 1.8 | 3.0 | 4.1 |
| One | 16 or more | below 20% | 1.9 | 4.2 | 7.6 | 10.4 |
| One | 16 or more | 20 to 45% | 3.1 | 7.5 | 13.1 | 17.1 |
| One | 16 or more | 45% or more | 3.8 | 10.7 | 19.1 | 25.8 |
| Two | 12–15 | excluded | 1.5 | 2.0 | 2.4 | 2.8 |
| Two | 12–15 | below 20% | 3.8 | 5.8 | 7.3 | 8.4 |
| Two | 12–15 | 20 to 45% | 7.3 | 11.2 | 13.8 | 15.3 |
| Two | 12–15 | 45% or more | 9.5 | 15.9 | 19.8 | 22.4 |
| Two | 16 or more | excluded | 1.5 | 2.6 | 3.6 | 4.4 |
| Two | 16 or more | below 20% | 3.2 | 6.0 | 8.8 | 10.9 |
| Two | 16 or more | 20 to 45% | 5.7 | 10.9 | 15.8 | 18.9 |
| Two | 16 or more | 45% or more | 7.0 | 14.7 | 22.3 | 28.3 |

Every kind of number tile that is not certain to be safe is counted, whether or not the opponent is tenpai. The share is defined in Section 4.1; the suji of tiles that have passed since the last change of the hand count as excluded. Both rooms, second half of the data.

*Table D25. Deal-in rate against an open hand after another player's riichi (%), by the discards of the open hand since the riichi (Jade Room, Throne Room)*

| Open melds | Discards from the hand | All safe against the riichi | One dangerous tile | Two or more |
|---|---|---:|---:|---:|
| One | None | 2.6, 2.6 | 3.9, 4.1 | 6.4, 6.7 |
| One | One | 0.6, 0.6 | 1.6, 1.6 | 4.4, 4.5 |
| One | Two or more | 0.3, 0.2 | 0.6, 0.6 | 2.4, 2.4 |
| Two or more | None | 5.4, 5.6 | 6.4, 6.3 | 8.4, 8.4 |
| Two or more | One | 1.2, 1.6 | 2.7, 3.0 | 5.9, 6.2 |
| Two or more | Two or more | 0.7, 0.9 | 1.1, 1.2 | 4.0, 4.0 |

Average over the tiles held by a player that are not certain to be safe against the open hand. Dangerous tiles are those that were not certain to be safe against the riichi. The discard that must follow a claim is not counted as one from the hand.

*Table D26. Tenpai rate and deal-in rate against an open hand (%), by the number of tiles from 3 to 7 that it has discarded*

| Tiles from 3 to 7 discarded | one open meld, tenpai | one open meld, deal-in | two, tenpai | two, deal-in | three or more, tenpai | three or more, deal-in |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 13 | 1.1 | 31 | 2.3 | 71 | 5.5 |
| 1 | 25 | 2.0 | 48 | 4.1 | 77 | 6.3 |
| 2–3 | 37 | 3.0 | 58 | 4.8 | 86 | 6.7 |
| 4 or more | 41 | 3.5 | 60 | 5.2 | 85 | 6.7 |

No player has declared riichi, and 18 to 41 tiles are left in the wall. The deal-in rate is that of number tiles. At an equal number of discards and of tiles in the wall, the tenpai rate of a hand with one open meld still differs by 21.5 percentage points (20.3 to 22.7) between hands that have discarded none of these tiles and hands that have discarded two or three. Jade Room.

*Table D27. Share of possible claims for a sequence that are made (%), by the shape used and the turn*

| Hand | Effect of the claim | Turn | Two-sided shape | Closed shape | Ratio |
|---|---|---|---:|---:|---:|
| Concealed | Tenpai | 1–6 | 6.4 | 16.4 | 2.55 |
| Concealed | Tenpai | 7–12 | 13.0 | 24.3 | 1.86 |
| Concealed | Tenpai | 13 or later | 35.7 | 48.4 | 1.35 |
| Concealed | One step | 1–6 | 4.7 | 13.4 | 2.88 |
| Concealed | One step | 7–12 | 10.1 | 18.6 | 1.85 |
| Concealed | One step | 13 or later | 16.0 | 19.8 | 1.24 |
| Open | Tenpai | 1–6 | 85.4 | 91.1 | 1.07 |
| Open | Tenpai | 7–12 | 81.4 | 88.3 | 1.08 |
| Open | Tenpai | 13 or later | 70.7 | 79.0 | 1.12 |
| Open | One step | 1–6 | 65.2 | 79.3 | 1.22 |
| Open | One step | 7–12 | 57.2 | 67.8 | 1.18 |
| Open | One step | 13 or later | 28.8 | 34.0 | 1.18 |

Hands that can claim the tile in one way only. The last column divides the closed shape by the two-sided shape. Both rooms, second half of the data.

*Table D28. Average value of a riichi (points), by the number of dora visible on the table and held by the observer*

| Room, riichi player | Held by the observer | 0 on the table | 1 | 2 | 3 or more |
|---|---:|---:|---:|---:|---:|
| Jade, Non-dealer | 0 | 5,105 | 4,837 | 4,494 | 4,142 |
| Jade, Non-dealer | 1 | 4,820 | 4,536 | 4,183 | 3,795 |
| Jade, Non-dealer | 2 or more | 4,435 | 4,195 | 3,870 | 3,443 |
| Jade, Dealer | 0 | 7,222 | 6,785 | 6,225 | 5,695 |
| Jade, Dealer | 1 | 6,806 | 6,345 | 5,767 | 5,171 |
| Jade, Dealer | 2 or more | 6,230 | 5,835 | 5,315 | 4,741 |
| Throne, Non-dealer | 0 | 5,031 | 4,773 | 4,442 | 4,129 |
| Throne, Non-dealer | 1 | 4,765 | 4,489 | 4,146 | 3,800 |
| Throne, Non-dealer | 2 or more | 4,396 | 4,165 | 3,859 | 3,471 |
| Throne, Dealer | 0 | 7,073 | 6,626 | 6,131 | 5,635 |
| Throne, Dealer | 1 | 6,677 | 6,232 | 5,685 | 5,177 |
| Throne, Dealer | 2 or more | 6,132 | 5,739 | 5,238 | 4,702 |

At the moment of riichi, averaged over the waiting tiles, without ippatsu, ura dora and counters; red fives count as dora. Hands in which a quad had been declared before the riichi are left out. Second half of the data.

*Table D29. Probability that a tile appears within five turns after a riichi (%): for each unseen copy, by the turn of the riichi (Jade Room, Throne Room), and for at least one of the unseen copies of a kind, by their number (Jade Room)*

| Tile | Riichi at turns 1–6 | 7–11 | from 12 | 1 unseen copy | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Honour, none visible | 31.9, 31.7 | 29.5, 29.4 | 28.6, 28.8 | n/a | 41.3 | n/a | 62.0 |
| Honour, 1 visible | 33.9, 33.2 | 38.1, 37.3 | 47.0, 46.2 | 33.2 | n/a | 68.1 | n/a |
| Honour, 2 visible | 32.2, 31.7 | 40.5, 39.8 | 55.6, 54.8 | n/a | 62.2 | n/a | n/a |
| 1, 9 with suji | 35.1, 35.6 | 37.6, 38.1 | 44.3, 45.5 | 40.2 | 59.2 | 68.0 | 71.3 |
| 2, 8 with suji | 26.0, 25.1 | 28.1, 27.6 | 32.4, 32.1 | 29.4 | 44.3 | 53.0 | 58.3 |
| 3, 7 with suji | 19.7, 19.0 | 22.1, 21.8 | 25.8, 25.9 | 23.1 | 35.2 | 43.4 | 50.1 |
| 4, 5, 6 with suji on both sides | 18.1, 19.0 | 19.7, 20.6 | 22.5, 23.9 | 20.9 | 32.5 | 40.2 | 47.0 |
| 1, 9 without suji | 23.0, 22.6 | 26.6, 26.1 | 32.9, 32.4 | 27.5 | 41.0 | 47.8 | 51.2 |
| 2, 8 without suji | 16.1, 16.1 | 19.3, 19.3 | 23.8, 23.7 | 20.3 | 30.2 | 35.5 | 39.7 |
| 3, 7 without suji | 12.2, 12.4 | 15.2, 15.4 | 18.8, 18.9 | 15.8 | 23.6 | 28.5 | 33.8 |
| 4, 5, 6 with suji on one side | 11.9, 12.1 | 13.9, 14.2 | 16.5, 17.0 | 14.4 | 22.6 | 28.0 | 33.2 |
| 4, 5, 6 without suji | 9.7, 9.8 | 11.9, 12.0 | 14.5, 14.5 | 12.1 | 18.5 | 23.0 | 27.4 |
| Dora (number tile) | 8.6, 9.2 | 10.2, 10.9 | 11.8, 12.8 | 16.8 | 18.5 | 20.2 | 23.7 |

A tile appears when the riichi player draws it or another player discards it. Definitions as in Section 5.5; corrected for hands that end earlier. Cells with fewer than 2,000 observations are marked n/a.

*Table D30. Danger of a tile before and after the passage of a tile of the same suit three ranks away (%), by rank*

| Rank | Jade, before | Jade, after | Throne, before | Throne, after |
|---|---:|---:|---:|---:|
| 1 | 6.7 | 1.4 | 6.6 | 1.4 |
| 2 | 7.4 | 2.2 | 7.4 | 2.3 |
| 3 | 8.3 | 3.0 | 8.2 | 3.0 |
| 4 | 10.4 | 5.3 | 10.2 | 5.2 |
| 5 | 10.4 | 5.3 | 10.3 | 5.3 |
| 6 | 10.5 | 5.3 | 10.3 | 5.2 |
| 7 | 8.4 | 3.1 | 8.2 | 3.1 |
| 8 | 7.5 | 2.3 | 7.5 | 2.3 |
| 9 | 6.8 | 1.5 | 6.7 | 1.4 |

At the moment of the first riichi of a hand, over all pairs of kinds that the riichi player has not discarded and of which copies are unseen. For 4, 5 and 6 the two directions are combined. Hands in furiten are included and count as unable to win. Second half of the data.

*Table D31. Replays against a riichi: gain in points of pushing over stepping back with a safe tile, one step from tenpai, by the danger of the tile and the dora in the hand*

| Danger | Dora in the hand | Positions | Gain, both rooms | Gain, Jade | Gain, Throne | Win, push | Win, back | Deal-in, push | Deal-in, back | Players who pushed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| below 3% | none | 4,787 | +168* | +113 | +222* | 7.0 | 2.5 | 8.7 | 5.0 | 69 |
| below 3% | 1 | 5,226 | +230* | +182* | +279* | 7.7 | 2.9 | 10.1 | 5.5 | 74 |
| below 3% | 2 or more | 3,735 | +524* | +615* | +430* | 9.2 | 2.9 | 11.0 | 6.2 | 80 |
| 3 to 6% | none | 2,576 | +8 | +16 | +0 | 7.8 | 2.6 | 12.6 | 5.7 | 46 |
| 3 to 6% | 1 | 3,131 | +22 | +95 | −55 | 7.9 | 3.1 | 13.8 | 5.8 | 49 |
| 3 to 6% | 2 or more | 2,205 | +301* | +324 | +278 | 9.1 | 3.1 | 15.9 | 8.0 | 58 |
| 6 to 9% | none | 2,624 | −114 | −120 | −109 | 6.9 | 2.4 | 14.0 | 5.5 | 35 |
| 6 to 9% | 1 | 3,048 | −38 | +80 | −151 | 8.3 | 2.9 | 16.2 | 5.5 | 40 |
| 6 to 9% | 2 or more | 2,179 | +133 | +107 | +161 | 9.2 | 3.3 | 18.7 | 8.8 | 53 |
| 9 to 13% | none | 2,447 | −244* | −264* | −223 | 6.6 | 1.7 | 17.4 | 5.9 | 31 |
| 9 to 13% | 1 | 2,872 | −322* | −328* | −317* | 6.6 | 2.6 | 20.3 | 6.8 | 38 |
| 9 to 13% | 2 or more | 2,206 | −7 | +107 | −125 | 7.8 | 2.2 | 20.6 | 6.8 | 47 |
| 13% or more | none | 1,613 | −631* | −707* | −553* | 4.0 | 1.1 | 23.1 | 4.3 | 27 |
| 13% or more | 1 | 1,870 | −632* | −636* | −628* | 5.2 | 2.1 | 24.0 | 5.3 | 34 |
| 13% or more | 2 or more | 1,662 | −465* | −400 | −537* | 6.0 | 2.0 | 26.5 | 5.5 | 44 |

An asterisk marks a 99% interval that excludes zero. The next four columns give, for both rooms together, the rates (%) of winning and of dealing in when the player pushes and when the player steps back. The last column shows what the players of these games had done in the same positions: the share (%) who discarded a tile that was not safe and stayed one step from tenpai.

*Table D32. Replays against an open hand: gain in points of pushing over stepping back with a safe tile, one step from tenpai, by the estimated tenpai probability of the open hand and its visible dora*

| Tenpai probability | Visible dora | Positions | Gain, both rooms | Gain, Jade | Gain, Throne | Win, push | Win, back | Deal-in, push | Deal-in, back | Players who pushed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| below 15% | none | 10,795 | +641* | +729* | +552* | 26.0 | 15.3 | 12.8 | 10.8 | 94 |
| below 15% | 1 | 587 | +774* | +1,026* | +534 | 23.0 | 12.9 | 9.4 | 7.8 | 94 |
| below 15% | 2 or more | 232 | +931 | +1,818* | +247 | 30.6 | 12.5 | 7.8 | 6.5 | 94 |
| 15 to 30% | none | 5,810 | +557* | +557* | +558* | 19.2 | 9.5 | 13.0 | 10.4 | 94 |
| 15 to 30% | 1 | 498 | +570* | +265 | +824* | 17.5 | 7.4 | 13.3 | 9.0 | 95 |
| 15 to 30% | 2 or more | 195 | +684 | +928 | +427 | 18.5 | 7.2 | 11.8 | 8.2 | 91 |
| 30 to 45% | none | 3,976 | +516* | +506* | +527* | 16.5 | 7.5 | 13.6 | 9.5 | 94 |
| 30 to 45% | 1 | 461 | +361 | +349 | +374 | 16.9 | 7.2 | 10.6 | 5.9 | 94 |
| 30 to 45% | 2 or more | 137 | −36 | −422 | +301 | 13.1 | 8.8 | 8.8 | 2.9 | 85 |
| 45 to 60% | none | 2,749 | +538* | +628* | +453* | 14.5 | 5.9 | 13.3 | 9.5 | 93 |
| 45 to 60% | 1 | 365 | −51 | −103 | −2 | 11.5 | 7.7 | 11.5 | 6.3 | 91 |
| 45 to 60% | 2 or more | 126 | +1,182* | +718 | +1,617 | 11.9 | 4.8 | 9.5 | 6.3 | 89 |
| 60% or more | none | 4,058 | +307* | +335* | +280* | 10.9 | 4.6 | 13.3 | 7.4 | 87 |
| 60% or more | 1 | 728 | +370* | +356 | +383 | 10.7 | 4.5 | 13.2 | 4.8 | 88 |
| 60% or more | 2 or more | 282 | −226 | −430 | −42 | 10.3 | 5.0 | 13.5 | 3.5 | 71 |

No player is in riichi and exactly one opponent has open melds. Columns as in Table D31.

*Table D33. Share of the uncertainty removed in each dimension (%), with 99% intervals*

| Dimension | Judgements | Average frequency | Bits at the start | Frequency table | Our model |
|---|---:|---:|---:|---:|---:|
| 1 Tenpai status, no player in riichi | 149,598 | 7.15 | 0.223 | 0.8 (0.5 to 1.0) | 14.7 (14.0 to 15.4) |
| 2 Deal-in probability, riichi | 88,611 | 9.60 | 0.453 | 3.2 (2.8 to 3.5) | 7.1 (6.4 to 7.8) |
| 2 Deal-in probability, open hand, up to 6 discards | 81,149 | 0.53 | 0.045 | −0.8 (−2.4 to 0.8) | 10.0 (7.7 to 12.3) |
| 2 Deal-in probability, open hand, from 7 discards | 132,175 | 3.47 | 0.210 | 2.3 (1.9 to 2.7) | 15.9 (15.0 to 16.9) |
| 4 Claim probability | 166,604 | 1.44 | 0.104 | 9.5 (8.5 to 10.5) | 18.9 (17.5 to 20.2) |
| 5 Wall content | 1,961,215 | 61.04 | 0.950 | 3.1 (3.1 to 3.2) | 4.8 (4.7 to 4.9) |
| 6 Release probability | 2,770,283 | 11.84 | 0.521 | 3.3 (3.2 to 3.4) | 4.4 (4.3 to 4.5) |
| 7 Push/fold stance, one other player in riichi | 18,518 | 13.31 | 0.442 | 3.7 (2.7 to 4.8) | 31.3 (28.7 to 33.9) |

Log score on games that were not used for training or for the choice of the stopping point. The starting point of each dimension and the contents of the frequency table are given in Appendix C. The third and fourth columns give the average frequency (%) of the event and the uncertainty in bits per judgement that remains at the starting point.

*Table D34. Distance of a hand from tenpai after a discard (%), by the number of open melds and the number of discards made (Jade Room, Throne Room)*

| Open melds | Discards made | Tenpai | One step | Two steps | Three or more |
|---|---:|---:|---:|---:|---:|
| none, no riichi | 1–5 | 0.4, 0.3 | 11.5, 11.7 | 35.2, 35.2 | 53.0, 52.8 |
| none, no riichi | 6–8 | 2.7, 2.7 | 38.8, 39.8 | 43.4, 42.7 | 15.2, 14.8 |
| none, no riichi | 9–11 | 6.5, 6.8 | 54.0, 54.6 | 32.1, 31.0 | 7.4, 7.6 |
| none, no riichi | 12–14 | 12.0, 12.3 | 58.0, 57.3 | 23.4, 22.9 | 6.6, 7.4 |
| none, no riichi | 15–17 | 19.6, 19.1 | 49.6, 47.6 | 21.1, 22.1 | 9.6, 11.2 |
| none, no riichi | 18 or more | 25.8, 25.0 | 33.2, 30.6 | 28.0, 29.6 | 13.0, 14.8 |
| one | 1–5 | 4.3, 4.6 | 28.0, 28.4 | 45.9, 45.6 | 21.7, 21.5 |
| one | 6–8 | 17.0, 17.8 | 46.4, 46.9 | 31.2, 30.1 | 5.3, 5.2 |
| one | 9–11 | 32.9, 34.1 | 47.6, 47.5 | 17.5, 16.5 | 1.9, 1.9 |
| one | 12–14 | 47.0, 47.9 | 41.9, 41.2 | 10.0, 9.7 | 1.1, 1.2 |
| one | 15–17 | 57.2, 57.5 | 34.0, 33.3 | 7.4, 7.6 | 1.3, 1.7 |
| one | 18 or more | 62.4, 61.8 | 25.3, 24.1 | 10.0, 11.3 | 2.3, 2.9 |
| two | 1–5 | 17.9, 18.4 | 52.2, 52.6 | 26.3, 25.3 | 3.6, 3.7 |
| two | 6–8 | 37.0, 38.0 | 50.3, 50.2 | 11.8, 10.9 | 1.0, 0.9 |
| two | 9–11 | 53.8, 55.1 | 40.4, 39.5 | 5.5, 5.0 | 0.3, 0.4 |
| two | 12–14 | 65.6, 66.6 | 31.1, 30.2 | 3.1, 2.9 | 0.2, 0.2 |
| two | 15–17 | 72.5, 72.3 | 24.4, 24.5 | 2.8, 2.8 | 0.3, 0.3 |
| two | 18 or more | 75.2, 74.6 | 20.2, 20.1 | 4.2, 4.7 | 0.5, 0.6 |
| three or more | 1–5 | 55.0, 57.3 | 40.8, 38.8 | 4.1, 3.9 | 0.0, 0.0 |
| three or more | 6–8 | 72.4, 74.8 | 26.2, 23.7 | 1.4, 1.5 | 0.0, 0.0 |
| three or more | 9–11 | 82.4, 83.6 | 17.0, 15.7 | 0.6, 0.7 | 0.0, 0.0 |
| three or more | 12–14 | 86.9, 87.8 | 12.7, 11.7 | 0.4, 0.5 | 0.0, 0.0 |
| three or more | 15–17 | 88.7, 89.6 | 11.1, 9.9 | 0.3, 0.5 | 0.0, 0.0 |
| three or more | 18 or more | 89.1, 90.5 | 10.3, 8.7 | 0.6, 0.9 | 0.0, 0.0 |

Discards made before any player has declared riichi. Sixty evenly spaced blocks from each room, second half of the data.

*Table D35. Replays against a riichi with a hand two steps from tenpai: gain in points of pushing over stepping back with a safe tile, by the danger of the tile and the dora in the hand*

| Danger | Dora in the hand | Positions | Gain, both rooms | Gain, Jade | Gain, Throne | Win, push | Win, back | Deal-in, push | Deal-in, back |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| below 3% | none | 4,994 | −18 | +22 | −58 | 1.6 | 0.8 | 4.9 | 2.8 |
| below 3% | 1 | 5,415 | +25 | +87 | −38 | 2.3 | 1.1 | 5.3 | 3.5 |
| below 3% | 2 or more | 3,109 | +145* | +130 | +161 | 3.1 | 1.3 | 6.4 | 4.1 |
| 3 to 6% | none | 2,224 | −314* | −356* | −274* | 1.8 | 1.3 | 9.3 | 3.5 |
| 3 to 6% | 1 | 2,568 | −254* | −277* | −231* | 2.4 | 0.9 | 9.9 | 3.9 |
| 3 to 6% | 2 or more | 1,604 | −175 | −139 | −212 | 2.9 | 1.1 | 11.2 | 4.7 |
| 6 to 9% | none | 1,603 | −349* | −329* | −371* | 1.8 | 0.7 | 11.9 | 3.6 |
| 6 to 9% | 1 | 1,881 | −435* | −500* | −365* | 2.1 | 0.7 | 12.3 | 3.8 |
| 6 to 9% | 2 or more | 1,163 | −283* | −304* | −261 | 2.0 | 0.8 | 11.7 | 4.6 |
| 9 to 13% | none | 1,178 | −542* | −554* | −530* | 1.4 | 0.6 | 14.6 | 3.1 |
| 9 to 13% | 1 | 1,425 | −389* | −292 | −501* | 1.9 | 0.7 | 14.9 | 4.1 |
| 9 to 13% | 2 or more | 882 | −458* | −390* | −525* | 2.2 | 0.7 | 18.1 | 3.3 |
| 13% or more | none | 624 | −1,019* | −1,183* | −816* | 1.0 | 0.3 | 22.0 | 2.4 |
| 13% or more | 1 | 779 | −715* | −700* | −730* | 1.7 | 0.6 | 20.2 | 2.8 |
| 13% or more | 2 or more | 537 | −824* | −757* | −908* | 0.6 | 0.2 | 22.5 | 3.7 |

Columns as in Table D31, without the last one.

*Table D36. Replays against an open hand with a hand two steps from tenpai: gain in points of pushing over stepping back with a safe tile, by the estimated tenpai probability of the open hand and its visible dora*

| Tenpai probability | Visible dora | Positions | Gain, both rooms | Gain, Jade | Gain, Throne | Win, push | Win, back | Deal-in, push | Deal-in, back |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| below 15% | none | 8,880 | +258* | +239* | +278* | 15.6 | 10.5 | 11.4 | 9.3 |
| below 15% | 1 | 270 | +751* | +829 | +677 | 17.0 | 7.8 | 8.9 | 8.5 |
| below 15% | 2 or more | 174 | +282 | +359 | +213 | 16.7 | 6.9 | 10.3 | 6.3 |
| 15 to 30% | none | 2,286 | +287* | +353* | +222 | 10.6 | 5.1 | 10.8 | 6.7 |
| 15 to 30% | 1 | 133 | −17 | +181 | −317 | 7.5 | 6.0 | 12.0 | 6.0 |
| 15 to 30% | 2 or more | 57 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 30 to 45% | none | 1,169 | +31 | +44 | +18 | 6.1 | 4.7 | 10.5 | 6.2 |
| 30 to 45% | 1 | 97 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 30 to 45% | 2 or more | 38 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 45 to 60% | none | 697 | +112 | +187 | +45 | 5.0 | 3.0 | 10.6 | 6.3 |
| 45 to 60% | 1 | 80 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 45 to 60% | 2 or more | 31 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 60% or more | none | 872 | −86 | −133 | −43 | 5.0 | 1.7 | 9.4 | 4.2 |
| 60% or more | 1 | 147 | −246 | −379 | −151 | 0.7 | 2.0 | 11.6 | 5.4 |
| 60% or more | 2 or more | 69 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Columns as in Table D32, without the last one. Cells with fewer than 100 positions are marked n/a.

---

## Appendix E. Withdrawn claims

The following statements were made in working reports of this project and did not survive the review described in Section 2.3. They are listed so that the errors need not be found a second time.

| Statement | Reason for withdrawal |
|---|---|
| "A tenpai hand should never be broken against a riichi." | The cases had been selected after inspection of the results. When the opposite cases are included, 755 in all, no difference can be demonstrated |
| Several upper limits for the reading of human riichi, between 20% and 97% | They were derived for constructed tables or from loose bounds and do not apply to human players. The limit for human players is unknown |
| "Perfect reading would yield five more rank points", and similar totals | They converted one scale of Section 7 into another |
| "The use of all seven rules of thumb about suji yields 30 points per game in the Throne Room." | After hands with a quad had been removed, the difference was no longer distinguishable from zero |
| All estimates in points per game from single decisions in earlier working reports | Two of the four seats had been sampled, and the total had been divided by four instead of two. The figures were doubled, and those in this paper are the corrected ones |
| "Counting wait patterns alone recovers 67% of the reading of a late open hand." | The model had used one number from other clues, the opponent's overall level of danger. Without it the share is 49%. Against a riichi the number adds only 0.25 percentage points, and the 99% interval includes zero |
| "From the public information, a model assigns players to four types of behaviour with 81% accuracy." | The types had been defined by the discard itself, safe or not, which is visible to all players. Naming the more frequent type for safe and for unsafe discards gives the same 81% |
| "Strong players match the AI against riichi and fall behind by a factor of three to four against open hands." | The two sides had not been compared under equal conditions, because discards by attacking players had been included |
| "The danger rates of *Statistical Mahjong Tactics* count only the tiles that players discarded." | According to the author, every kind of tile in the hand is counted, discarded or not (Miinin, 2018). A recount on this basis agrees with the book more closely (Section 2.4) |
| "In the push/fold table of *New Scientific Mahjong*, closed waits on 2 or 8 with suji lie some 500 points above the replays, for reasons unknown." | Suji had been judged by the discards of the first riichi player, whereas the book judges it by the discards of the player who declares the chasing riichi. With the definition of the book, and with the class covered completely, its 6,382 hands lie 203 points below the book on average (21 to 386). With the result of the folding player set to zero whenever that player wins, they lie 114 points below it (from 296 below to 68 above), which cannot be distinguished from zero |
| "One step from tenpai against a riichi, always pushing loses 113 points on average compared with stepping back." | Among tiles of equal acceptance, the first replays took the first in the order of the kinds instead of the safest, which understated the value of pushing. After the correction, the two choices cannot be distinguished on average (+2 points, −46 to 50) (Section 7.4, Appendix C) |
| "Two steps from tenpai against a riichi, players push too often and lose 211 points on average relative to stepping back." | The figure referred to the tiles discarded in the first replays, not to those that the players had discarded. When the tiles actually discarded are played out, the pushes of the players cannot be distinguished from stepping back (−25 points, −92 to 43) (Section 7.4) |
| "With a closed wait without suji of the lowest value, one turn of defence is better than a chasing riichi", for dealers and non-dealers alike | True for non-dealers only. For the dealer the two cannot be distinguished, and one class of value higher the chasing riichi is clearly better (Section 8.2) |
| The expected cost of a discard against an open hand, and the danger by type of open melds, as first computed | Hands that were in furiten as a whole had been counted as able to win. They now remain in the count as unable to win. The correction lowers the expected cost by 0.6 to 6.1 points and the danger by less than 0.05 percentage points, and leaves every tendency unchanged (Tables D2 and D11) |

---

## Appendix F. Reproduction map

The human game records are not redistributed, and figures counted on them are provided as aggregated results. The last column distinguishes four degrees. *Reproducible from the repository* means that the repository contains the program and all its inputs. *Redrawn* means that a figure can be drawn again from the aggregated data. *Program and aggregated results* means that the program repeats the count on game records supplied by the user, in the layout described in `recounts/README.md`, and in some cases on simulated hands as well. *Aggregated results only* means that the figures are given for reference. Where an item is partly reproducible, the middle column states which part.

| Item | Program or file in `riichiaudit` | Reproducibility |
|---|---|---|
| Figure 1. Procedure for evaluating a strategic claim | `paper/tile-reading/figure-data/make_figures.py` (diagram) | Reproducible from the repository |
| Figures 2 to 14 | `paper/tile-reading/figure-data/make_figures.py` (with the CSV files in the same folder) | Redrawn from the aggregated data in the repository |
| Table 1. Types of question | definitions | Not applicable |
| Table 2, product of tiles and points | `riichiaudit.tiles.linear_approx` | Reproducible from the repository |
| Table 2, terminals and honours first; claims and the wall (Appendix A.3) | `riichiaudit.tiles.draw_mechanism`, `riichiaudit.tiles.wall_equivalence` (a small game with eight tiles in which a claim skips a draw, all 560 arrangements) | Reproducible from the repository |
| Table 2 and Appendix A.3, draws of recorded games | `riichiaudit.recounts.wall_draws`, `recounts/results/wall_draws.json` | Program and aggregated results; requires the user's own game records |
| Table 2, perfect 1-shanten hand | `riichiaudit.tiles.checks.recount_complete_rows` (and `riichiaudit.tiles.checks.recount_bounds`, a brute-force check) | Reproducible from the repository |
| Table 2, other rows | numbers in the paper | Aggregated results only |
| Table 3. Replication of the reading rules | numbers in the paper | Aggregated results only |
| Table 4. The eight dimensions | definitions | Not applicable |
| Table 5, deal-in probability | `riichiaudit.recounts.block_share`, `recounts/results/block_share.json` | Program and aggregated results; requires the user's own game records |
| Table 5, deal-in cost, claim probability, wall content, release probability, updating | `riichiaudit.recounts.eight_questions`, `recounts/results/eight_questions.json` (second count on 80 evenly spaced blocks: shares equal to within about one percentage point; expected costs within 2 points with fewer than two visible dora and within 16 points in the rare cases with more) | Program and aggregated results; requires the user's own game records |
| Table 5, push/fold stance | `riichiaudit.recounts.tenpai_after_riichi`, `recounts/results/tenpai_after_riichi.json` (all players together; the division by open melds as aggregated results) | Partly reproducible; remainder as aggregated results |
| Table 5, tenpai status | `riichiaudit.recounts.tsumogiri_run`, `recounts/results/tsumogiri_run.json` (before the conversion to equal discard numbers) | Partly reproducible; remainder as aggregated results |
| Table 6. Remaining suji and danger | numbers in the paper | Aggregated results only |
| Table 7. Selective effects of seven clues | `recounts/results/clue_multipliers.json`, `riichiaudit.recounts.clue_sides`, `riichiaudit.recounts.clue_ratios` (Poisson regression without the fitting program; count of clear clues; second method) | Partly reproducible; remainder as aggregated results |
| Table 8. Deal-in rate by origin of the suji | numbers in the paper | Aggregated results only |
| Table 9. Differences within a class of tiles | numbers in the paper | Aggregated results only |
| Table 10. Three factors of the deal-in rate | numbers in the paper | Aggregated results only |
| Table 11. Identification of one waiting tile | numbers in the paper | Aggregated results only |
| Table 12. Public benchmark | `riichiaudit.benchmark.score`, `riichiaudit.benchmark.answer` (our model and the table of tile type, suji and copies, with `benchmark/` and the released weights; PXR and Miai as scores only) | Partly reproducible; remainder as aggregated results |
| Table 13. Tenpai rate of open hands | numbers in the paper | Aggregated results only |
| Table 14. Value of a riichi and visible dora | numbers in the paper | Aggregated results only |
| Table 15. Value of a riichi by the manner of the declaration | numbers in the paper | Aggregated results only |
| Table 16. Claims by the shape used | numbers in the paper | Aggregated results only |
| Table 17. Share of discards that are claimed | numbers in the paper | Aggregated results only |
| Table 18. Wall content by kind of tile | numbers in the paper | Aggregated results only |
| Table 19. Appearance of a waiting tile after a riichi | numbers in the paper | Aggregated results only |
| Table 20. Complete waits after a riichi | numbers in the paper | Aggregated results only |
| Table 21. First discard after a riichi | numbers in the paper | Aggregated results only |
| Table 22. Discards before and after a riichi | numbers in the paper | Aggregated results only |
| Table 23. Tiles not claimed from the player on the left | numbers in the paper | Aggregated results only |
| Table 24. Extent to which each dimension can be read | numbers in the paper | Aggregated results only |
| Table 25. Order and origin of the discards | numbers in the paper | Aggregated results only |
| Table 26. Limit as the habits become more regular | numbers in the paper | Aggregated results only |
| Table 27. Limits of the other dimensions | numbers in the paper | Aggregated results only |
| Table 28. Value of single clues | numbers in the paper | Aggregated results only |
| Table 29 and Table 32. Matched replays of Section 7.4 | numbers in the paper | Aggregated results only |
| Table 30. Procedures for the decision against a riichi | numbers in the paper | Aggregated results only |
| Table 31. Numbers of suji at the two thresholds | arithmetic from the formulas of Section 4.1 | Not applicable |
| Table 33. Six further subjects | see Tables 2 and 37 and the companion paper | Partly reproducible; remainder as aggregated results |
| Table 34. Form of a 1-shanten hand and tile acceptance | `riichiaudit.tiles.checks.run_shapes`, `riichiaudit.tiles.checks.pure_rows` (several minutes) | Reproducible from the repository |
| Tables 35 and 36. Chasing riichi: weight of the factors; one turn of defence first | numbers in the paper | Aggregated results only |
| Tables 37, 38 and D13. Riichi and dama | `riichiaudit.recounts.riichi_or_dama` (the second of the two intervals described in Appendix C; an asterisk in the tables requires both) | Program and aggregated results; requires the user's own game records and simulated hands |
| Table 39. Human players and PXR | numbers in the paper | Aggregated results only |
| Table 40. Thirteen situations of disagreement | numbers in the paper | Aggregated results only |
| Table 41. Two consistency tests | `consistency/results/summary.json` (see also the reproduction table of the companion paper) | Aggregated results only |
| Table 42. Rules for use at the table | see the tables named in its last column | Partly reproducible; remainder as aggregated results |
| Table D1. Tenpai rate by consecutive drawn discards | `riichiaudit.recounts.tsumogiri_run`, `recounts/results/tsumogiri_run.json` (before the conversion to equal discard numbers) | Partly reproducible; remainder as aggregated results |
| Table D2. Expected cost by visible dora | `riichiaudit.recounts.eight_questions` (second count on a sample, within a few points; sparse dealer cells up to 16) | Program and aggregated results; requires the user's own game records |
| Table D3. Claim rate | `riichiaudit.recounts.eight_questions` (rows for claims into tenpai, within 0.6) | Partly reproducible; remainder as aggregated results |
| Table D4. Wall content | `riichiaudit.recounts.eight_questions` (rows labelled none) | Partly reproducible; remainder as aggregated results |
| Table D5. Release rate after a riichi | `riichiaudit.recounts.eight_questions` (second count, within 1.3) | Program and aggregated results; requires the user's own game records |
| Table D6. Release rate without a riichi | `riichiaudit.recounts.supplement` (number tiles, within 1) | Partly reproducible; remainder as aggregated results |
| Table D7. Tenpai rate by tile discarded | `riichiaudit.recounts.tenpai_after_riichi`, `recounts/results/tenpai_after_riichi.json` (all players together) | Partly reproducible; remainder as aggregated results |
| Table D8. Tenpai rate by dangerous discards and open melds | numbers in the paper | Aggregated results only |
| Table D9. Danger after one passed tile | `riichiaudit.recounts.eight_questions`, `riichiaudit.recounts.supplement2` (pairs three ranks apart and in different suits; another averaging, hands in furiten not removed, within 0.3) | Partly reproducible; remainder as aggregated results |
| Table D10. Danger after several passed tiles | `riichiaudit.recounts.supplement` | Program and aggregated results; requires the user's own game records |
| Table D11. Open melds and visible copies | `riichiaudit.recounts.supplement` (row for three or more triplets, within 0.3) | Partly reproducible; remainder as aggregated results |
| Table D12. Second estimate of Table 7 | `riichiaudit.recounts.clue_ratios`, `recounts/results/clue_ratios.json` | Program and aggregated results; requires the user's own game records |
| Table D14 and the counting model in Section 4.7 | `riichiaudit.benchmark.count_patterns`, `riichiaudit.benchmark.score`, `counting_model/parameters.json` (games between programs; human games as aggregated results) | Partly reproducible; remainder as aggregated results |
| Tables D15 and D16. Origin of the suji; declaration tile | numbers in the paper | Aggregated results only |
| Table D17. Discards after a riichi | numbers in the paper | Aggregated results only |
| Tables D18 and D19. Rules found by search; all clues | numbers in the paper | Aggregated results only |
| Table D20. Comparison with two books | numbers in the paper | Aggregated results only |
| Tables D21 to D36. Further tables of Sections 4, 5 and 7 | numbers in the paper | Aggregated results only |
| Tables H1 and J1 | `counting_model/parameters.json` (Table H1; Table J1 as aggregated results) | Partly reproducible; remainder as aggregated results |
| Table H2. Worked example | `riichiaudit.recounts.worked_example`, `counting_model/example.json` (the rule of Section 4.1 and the counting model; the column of our model requires the released weights) | Partly reproducible; remainder as aggregated results |
| The counting model of Section 4.1 and the steps of Figure 6 | `riichiaudit.recounts.block_share`, `recounts/results/block_share.json` (the remaining steps in `paper/tile-reading/figure-data/fig06_ladder.csv`) | Partly reproducible; remainder as aggregated results |

Figures in the running text with their own programs:

| Item | Program or file in `riichiaudit` | Reproducibility |
|---|---|---|
| Riichi declared with the drawn tile (Section 4.6) | `riichiaudit.recounts.tsumogiri_riichi`, `recounts/results/tsumogiri_riichi.json` (second count, within 0.5 percentage points) | Program and aggregated results; requires the user's own game records |
| Number of clues by direction of effect (Section 4.2) | `riichiaudit.recounts.clue_sides` | Reproducible from the repository |
| Types of open hands (Section 4.4) | `riichiaudit.recounts.supplement` | Program and aggregated results; requires the user's own game records |
| Two-sided waits of hands with three open triplets (Section 4.4) | `riichiaudit.recounts.tenpai_after_riichi` | Program and aggregated results; requires the user's own game records |
| Inference of tenpai and claims from public facts (Sections 5.3 and 5.6) | `riichiaudit.recounts.tenpai_lookup`, `riichiaudit.recounts.claim_lookup` | Program and aggregated results; requires the user's own game records |
| One-suit hands; joint waits (Sections 5.3 and 5.7) | `riichiaudit.recounts.supplement2` | Program and aggregated results; requires the user's own game records |
| Average danger after new kinds have passed (Section 5.7) | `riichiaudit.recounts.supplement` | Program and aggregated results; requires the user's own game records |
| Base frequencies of the counting model (Section 4.1) | numbers in the paper | Aggregated results only |
| Open hands compared at equal melds and discards (Section 4.4) | numbers in the paper | Aggregated results only |
| Tiles that an open hand did not claim (Section 5.8) | numbers in the paper | Aggregated results only |
| Constructed table, and inference of hands from habits (Sections 4.5 and 6.2) | `rust/habit`, `weights/habits/` (the program and the habit models; the estimates of the limit as aggregated results) | Partly reproducible; remainder as aggregated results |
| Limits of reading and value of reading (Sections 6 and 7) | numbers in the paper | Aggregated results only |
| Riichi and dama with PXR completing the hands (Section 8.3) | `recounts/results/riichi_or_dama_pxr.json` | Aggregated results only |
| Rank points of first and fourth place (Section 7.2) | `riichiaudit.recounts.rank_points` | Program and aggregated results; requires the user's own game records |
| Sample sizes (Sections 2.5 and 7) | `riichiaudit.recounts.samples` | Program and aggregated results; requires the user's own game records |

---

## Appendix G. Terminology

Terms marked E follow the rulebook of the European Mahjong Association (2025) and terms marked W the World Riichi Championship Rules (2022). Both rulebooks describe the taking of a discard as *claiming* a tile. The World Riichi Championship Rules also use *call* as a synonym, and the European rulebook uses *call* for the spoken declaration ("chii", "pon", "kan"). This paper uses *claim* throughout. The terms *push*, to continue the attack in spite of the danger (押し *oshi*), and *fold*, to give up the hand and defend (降り *ori*), follow Chapter 8 of Chiba (2016).

| Term in this paper | Japanese | Meaning | Source |
|---|---|---|---|
| claim (a discard) | 鳴き *naki* | to take another player's discard in order to complete a sequence, a triplet or a quad | E, W |
| sequence, triplet, quad | 順子 *shuntsu*, 刻子 *kōtsu*, 槓子 *kantsu* | the groups that can be completed by a claim (チー *chii*, ポン *pon*, カン *kan*); a quad can also be formed without a claim, as a concealed quad or by adding a drawn tile to an open triplet | E, W |
| open meld | 副露 *fūro* | a group completed by a claim and displayed beside the hand | E, W (melded set, melded group) |
| open hand | | a hand with at least one open meld | E, W |
| concealed hand | 門前 *menzen* | a hand without open melds | E (W: closed) |
| tenpai, noten | 聴牌, ノーテン | one tile short of a complete hand, with or without a yaku; not tenpai | E, W |
| waiting tiles | 待ち牌 *machi-hai* | the tiles that complete a tenpai hand; in furiten or without a yaku the hand cannot win on them by a discard | E |
| wait pattern | 待ち形 *machi-kei* | the part of a tenpai hand that the waiting tile completes | this paper |
| two-sided wait | 両面 *ryanmen* | 4-5 waiting for 3 and 6 | E |
| closed wait | 嵌張 *kanchan* | 4-6 waiting for 5 | E |
| edge wait | 辺張 *penchan* | 1-2 waiting for 3 | E |
| triplet wait | 双碰 *shanpon* | two pairs, waiting for a third copy of either to form a triplet | E |
| pair wait | 単騎 *tanki* | a single tile waiting to become a pair | E |
| extended pair wait | 延べ単 *nobetan* | four consecutive tiles, such as 2-3-4-5, waiting at both ends to form a pair | |
| *gukei* waits | 愚形 | all waits other than two-sided ones | |
| 1-shanten; perfect 1-shanten | 一向聴 *iishanten*; 完全一向聴 *kanzen iishanten* | one tile short of tenpai; its best common form (Section 8.1) | |
| tile acceptance | 受け入れ *ukeire* | the tiles that advance a hand, and their number, counted in unseen copies | |
| deal in; deal-in rate | 放銃 *hōjū* | to discard a tile on which an opponent wins; its frequency | (W: feed) |
| win on a discard; win by self-draw | ロン *ron*; ツモ *tsumo* | | E, W |
| furiten | 振聴 | state in which a player may not win on a discard | E, W |
| safe tile | 現物 *genbutsu* | a tile on which a given opponent cannot win: in this opponent's own discards or, if this opponent has declared riichi, discarded by any player since that declaration | |
| suji | 筋 | two tiles of one suit three ranks apart, the two ends of a two-sided wait | |
| kabe | 壁 | exclusion of the sequence shapes that would need a further copy of a tile of which all four are visible; it does not make that tile itself safe | |
| riichi declaration tile | 宣言牌 *sengen-hai* | the tile discarded with the declaration of riichi | |
| discard from the hand; discard of the drawn tile | 手出し *tedashi*; ツモ切り *tsumogiri* | | |
| karagiri | 空切り | the discard from the hand of a tile identical to the one just drawn | |
| dama | 黙聴 *damaten* | tenpai with a concealed hand without a declaration of riichi | |
| chasing riichi | 追っかけリーチ *okkake riichi* | a riichi declared after that of an opponent | |
| push/fold | 押し引き *oshihiki* | the decision between continuing to attack and turning to defence; Section 7.4 compares the present discard only, where to push means to discard a tile that does not move the hand away from tenpai but is not certain to be safe, and to step back means to discard a safe tile, which moves the hand one step away from tenpai | Chiba (2016) |
| dora, dora indicator, ura dora, red five | ドラ, ドラ表示牌, 裏ドラ, 赤五 | | E, W |
| wall, dead wall | 牌山, 王牌 | | E, W |
| exhaustive draw | 荒牌流局 | end of a hand without a win after the last tile of the wall | E, W |
| game; hand | 半荘 *hanchan*; 局 *kyoku* | | E, W |
| dealer; player to the left, to the right, across | 親; 上家, 下家, 対面 | | E |
| points; rank points | 素点; 段位ポイント | points exchanged at the table; points of the platform's rank system | |

---

## Appendix H. The wait-pattern counting model

**Weight of a pattern.** The model lists 113 local wait patterns: 18 two-sided, 21 closed, 6 edge, 34 triplet waits (each of the two pairs being counted separately) and 34 pair waits. For an opponent who is tenpai, each of them receives a weight. The weight is zero if the pattern can no longer be formed from the unseen tiles, which includes *kabe*, or if it waits for a tile on which the opponent cannot win because of furiten. Otherwise it is

```math
w(p) = n(p)^{g(p)}\,\exp\!\Big(\sum_{r,\,t} \min\{c_r(t),2\}\,\beta_r(p,t) + \alpha(p,s) + \nu(p) + \mu(p,u) + \eta(p) + \zeta(p)\Big).
```

Here $`n(p)`$ is the number of ways in which the pattern can be taken from the unseen tiles, and $`c_r(t)`$ is the number of tiles of kind $`t`$ that fall under the $`r`$-th of 24 kinds of evidence. The coefficient $`\beta_r(p,t)`$ depends on the type of wait and on the place of $`t`$ as seen from the pattern: in the pattern, waited for by it, one, two, three, or four or more ranks away, in another suit (3 to 7 and 1, 2, 8, 9 being distinguished), or an honour. The remaining terms express how common the pattern is: $`\alpha`$ depends on its class (20 classes by type and rank) and on the stage $`s`$ of the hand, $`\nu`$ on whether a waiting honour is a value tile, and $`\mu`$ on the number $`u`$ of unseen copies of the waiting tiles. For open hands, $`\eta`$ and $`\zeta`$ depend on the yaku and on the kind of melds that the open melds show; for a riichi these two terms are held at one level and act as further constants of the class. The exponential factor is the frequency factor $`\lambda(p)`$ of Section 4.1. The share of a tile is the sum of the weights of the patterns that wait for it, divided by the sum over all 113 patterns. A two-sided pattern counts towards both of its waiting tiles, so that the shares of all tiles may add up to more than 1.

**Evidence.** The 24 kinds of evidence are: the riichi declaration tile, from the hand or from the draw; the opponent's other discards from the hand, by the number of later changes of the hand; the other drawn discards, early or late; discards after a claim; the tiles discarded by the player on the opponent's left and by the other two players that the opponent let pass, by the number of later changes of the hand; the tiles of claimed sequences; the tiles of claimed triplets and of quads, concealed quads included; the dora; terminals and honours that passed since the last change of a hand whose melds consist of simples only; and discarded red fives.

*Table H1. Parameters of the counting model that can enter a computation. Some of them concern cases that did not occur in the sample used for the fit and have remained at zero; 966 against a riichi and 1,100 against an open hand are different from zero.*

| Part | Riichi | Open hand |
|---|---:|---:|
| Evidence $`\beta`$ | 860 | 946 |
| Class of pattern by stage $`\alpha`$ | 100 | 100 |
| Exponents $`g`$ | 5 | 5 |
| Value tiles $`\nu`$ | 9 | 9 |
| Unseen copies $`\mu`$ | 26 | 26 |
| Yaku shown $`\eta`$ and kind of melds $`\zeta`$ | 40 | 120 |
| Total | 1,040 | 1,206 |

**Exponents.** For two-sided, closed, edge, triplet and pair waits the fitted exponents are 0.42, 0.37, 0.44, 1.00 and 0.87 against a riichi and 0.50, 0.43, 0.68, 1.00 and 0.60 against an open hand.

**Fitting.** Each set of parameters was fitted to 300,000 pairs of a position and an opponent who could win on at least one tile, taken from the Jade Room games on which our model was trained; opponents with an open hand had made at least seven discards. For the fit the shares are divided by their sum, and the target distributes the probability equally among the tiles on which the opponent can win. The fit minimises the cross-entropy with a small quadratic penalty. No network takes part.

**From shares to probabilities.** The natural logarithm of the share of a tile enters a logistic curve with two parameters, fitted on games that are not scored, separately for riichi and open hands. The further number that raises the recovered share against a late open hand from 49 to 68% enters the same curve as a second variable. It is the weighted average log-odds, over the tiles in the observer's hand that are not certain to be safe, according to the named clues of Appendix J and, for open hands, to further factors for passed tiles, their suji, tiles that the opponent did not claim from the player on the left, and kinds shown in its melds; the weight of a tile is $`p(1-p)`$, where $`p`$ is its danger by these clues. Used alone, these clues recover 52%. The number depends on the observer's own hand, and its parameters are not among the released files. For the shares of Section 4.1, 1,500 games were drawn from each room for scoring and 350 others for the calibration curve, none of which had served for the fit. After the removal of 81 Throne Room games that had appeared in an earlier test set, and of games without a qualifying position, the figures for riichi rest on 1,489 games from the Jade Room and 1,405 from the Throne Room, with 344 and 346 for the calibration; those for late open hands rest on 1,485 and 1,411, with 344 and 349. The scoring program of the public benchmark uses the log-odds of every model's numbers, including the shares of the counting model; with the logarithm, as for the human games, the 84.6 and 60.2% of Section 4.7 become 84.6 and 59.8%, almost the same.

**Base frequencies alone.** For the shares of 58, 64 and 22% in Section 4.1, the model was fitted anew without any evidence. The share of 58% (riichi) uses a single frequency factor for each of the five types of wait, with all exponents equal to 1; those of 64% (riichi) and 22% (late open hands) use all parameters except the evidence. These fits use 120,000 of the pairs described above. When the fit is repeated with a different optimiser and all 300,000 pairs, the three shares are 58.0, 64.8 and 21.7%.

**Hands with two waits on one tile.** The model treats the hand as holding one wait pattern. If a hand waits for a tile in two ways, the two patterns share its weight. The parameters of a single pattern should therefore not be read as frequencies; the frequencies quoted in Section 4.1 were counted on hands that admit one reading only.

**A worked example.** The following position was constructed for illustration and does not come from a recorded game. It is the first hand of a Jade Room game, without counters; all four players started the hand with 25,000 points, and the dora indicator is the 3 of circles. South is the riichi player and has discarded, in this order, the north wind, the 9 of characters, the 1 of circles, the white dragon (drawn), the 2 of bamboos and the 8 of circles, has declared riichi by discarding the 6 of characters from the hand, and has then discarded the west wind (drawn). The dealer has discarded the north wind, the 1 of bamboos, the white dragon, the 9 of circles, the green dragon, the 8 of characters, the 1 of bamboos (drawn) and the 3 of characters. West has discarded the 9 of bamboos, the west wind, the south wind, the 1 of characters, the 9 of circles (drawn), the red dragon, the 5 of bamboos (drawn) and the red dragon (drawn). North, the observer, has discarded seven drawn tiles: the west wind, the south wind, the red dragon, the green dragon, the north wind, the south wind and the 9 of circles. All other discards came from the hand, and no tile has been claimed. The observer has just drawn the 8 of characters and holds 1-2-2-5-8 of characters, 6-7-7 of circles, 4-8-9-9 of bamboos and two east winds. Since the riichi the 5 of bamboos, the 9 of circles, the 3 of characters, the west wind and the red dragon have passed. The discards of the riichi player exclude five suji: 3-6 and 6-9 of characters, 1-4 and 5-8 of circles, and 2-5 of bamboos. Of the tiles that have passed since the riichi, the 9 of circles also excludes 6-9 of circles and the 5 of bamboos 5-8 of bamboos; the suji of the 3 of characters was already excluded, and the two honours have none. Seven suji are thus excluded, and eleven of the eighteen remain. By the rule of Section 4.1 a 4, 5 or 6 without suji then has a danger of about 150/11 = 13.6%, a tile on one remaining suji about 80/11 = 7.3% if it is a 1 or 9 or a 4, 5 or 6 with suji on one side, 90/11 = 8.2% if it is a 2 or 8 and 100/11 = 9.1% if it is a 3 or 7, and an honour of which two copies are visible about 25/11 = 2.3%.

*Table H2. Estimates for six tiles in the constructed position (%). The column of the counting model gives shares of the total weight of all wait patterns, before calibration; a two-sided pattern counts towards both of its waiting tiles, so that the shares of all tiles add up to more than 100%.*

| Tile | Remaining suji on which it lies | Rule of Section 4.1 | Share in the counting model | Our model |
|---|---:|---:|---:|---:|
| 5 of characters | 2 | 13.6 | 13.1 | 16.7 |
| 4 of bamboos | 2 | 13.6 | 9.0 | 10.3 |
| 6 of circles | 1 | 7.3 | 7.8 | 10.2 |
| 1 of characters | 1 | 7.3 | 4.5 | 7.6 |
| 8 of bamboos | 0 | — | 3.5 | 3.5 |
| East wind, both visible copies in the observer's hand | 0 | 2.3 | 0.7 | 1.2 |

The rule gives the order of magnitude, and the discards explain most of the deviations. The 4 and the 5 lie on two suji each. The riichi player discarded the 2 of bamboos early, so that the shape 2-3, which waits for the 4, has probably been broken up. If only the evidence of this early discard is removed from the counting model, while the 2 of bamboos still counts as a safe tile and as one visible copy, the share of the 4 is 11.8%. With the evidence it falls to 9.0%; the shares of the other patterns rise accordingly, and that of the 5 of characters increases from 12.0 to 13.1%. The 8 of bamboos is excluded from two-sided waits, and its remaining danger comes from gukei waits.

---

## Appendix I. Computation of the limits

**Habits.** The habits of human players were learned from the fitting games of both rooms, for concealed hands without any riichi. A small neural network states the probability of each discard given the 14 tiles, the tile just drawn, the player's own discards, the visible copies, the dora, the winds, the points and the stage of the hand; it was trained on 3.4 million discards and predicts the actual discard in 68.1% of cases. A set of boosted trees states whether a tenpai hand declares riichi, trained on 365,000 cases and correct in 83%. The habits do not depend on the discards of the other players beyond the visible copies.

**The constructed table.** The wall is shuffled uniformly. The declarer-to-be draws, discards according to the habits and, when tenpai, declares riichi according to the habits. The observer, the next player to act, holds fourteen random tiles, and each of the three players other than the declarer discards one random tile in every round of turns. No tile is claimed. The discard number of the riichi is first drawn from its distribution in human games, and hands are then generated until one declares riichi at exactly this discard; the average is 7.4 discards. Hands in which the declarer-to-be wins by self-draw beforehand are not used, nor are those in which no copy of the waiting tiles is left after the visible tiles, the observer's tiles and the declarer's own tiles have been subtracted; the same condition applies to the inference. Only hands of four sets and a pair and hands of seven pairs are considered. The generation did not check whether at least four tiles were left in the wall at the riichi: 6 of the 42,000 scored riichi hands violate this rule, and none of the positions used for Table 26 does.

**Hits.** An answer counts as a hit if the tile completes the hand of the riichi player and has not been discarded by this player. Hands that are in furiten because of another waiting tile are not excluded. For the average frequency in Section 6.2, the frequencies at the constructed table are those of the 42,000 scored riichi hands themselves; the 9.4% in the first row of Table 26 uses the frequencies of 40,000 of them, which do not include the positions examined, and is computed from the inferred probabilities on the 600 positions.

**Inference.** For a given record of discards, tenpai hands are drawn from the tiles that the observer cannot see, 6,000 at a time for the first row of Table 26 and 12,000 for the second and third. From the declaration tile back to the first discard, the weight of each hand is multiplied by the probability that the habits assign to the discard concerned and to the decision for or against riichi; for a discard from the hand, the tile drawn is itself sampled. Hands with negligible weight are replaced by resampling, which retains 2,500 (first row) or 5,000 hands (second and third). The procedure is repeated twelve times with independent random numbers for each position. For the last row, whose habits are the most concentrated, this sampling is not stable, and a sampling scheme that tightens step by step was used instead, repeated four times. The upper estimate of the limit names the best tile according to all repetitions and evaluates it by the same repetitions; the lower estimate leaves out one repetition at a time, names the tile according to the others, eleven in the first three rows and three in the last, and evaluates it by the one left out. Whenever repetitions are combined, they are weighted by their total sampling weights. As a rule the one is too high and the other too low, but the two do not guarantee that the true limit lies between them.

**Dependence on the discard number.** The lower and the upper estimate are 11.7 and 11.9% for a riichi within the first five discards, 15.0 and 15.3% for the sixth to the eighth, 17.5 and 18.3% for the ninth to the eleventh, and 20.3 and 22.5% from the twelfth.

**Stability.** With half the repetitions and new random numbers the estimates are 15.3 and 16.4%. With a table built from a less accurate model of the habits, which predicts 64.6% of the discards, they are 15.2 and 15.7%.

**The other dimensions.** The positions of the first seven rows of Table 27 come from games of four Mortal programs, without a riichi and before any quad, each opponent having made at least three and the three together on average at most ten discards. Two classes, up to six and seven to ten discards after rounding, are computed separately and weighted by their frequency. Positions with more discards were examined as well but are not used, because the calculation had not converged there. Starting from the actual hands of the three opponents, a Markov chain exchanges tiles between their hands and the wall. An exchange is accepted only if Mortal, replayed from the beginning of the hand, repeats every one of its recorded decisions. Eight chains of 120 rounds were run for each of 32 positions, and the first 12 rounds were discarded. The remaining rounds were divided into three consecutive parts, and the share of the uncertainty about the number of copies in the wall that can be removed was computed for each: 16.0%, 15.3% and 15.4% with up to six discards on average, and 26.2%, 24.9% and 24.0% with seven to ten. In the latter case the last part is 2.2 percentage points below the first (5.5 below to 0.7 above); the value may still have been falling slowly, and the limit for this class may be slightly too high. All eight start from the same actual hands, so that the chains are not fully independent, although the lower estimate leaves out one of them at a time. For the first row, all pairs of kinds with equal numbers of unseen copies, at least two, are compared; pairs of which equally many copies are in the wall are left out. The seventh row concerns the first action of the player on the right after drawing: each kind of discard, riichi, a quad and a win by self-draw are separate answers, and only those inferred hands are counted with which that player would neither claim nor win on the observer's discard. Whether the other two players would do so was not checked; if the hands concerned (26 of 2,643) are left out as well, the three figures change by less than 0.1 percentage points. The three rows marked with an asterisk come from a separate calculation, for 100 positions each against a riichi and against an open hand, in which the hand of one opponent is inferred while the hands of the other two are known; the waits are judged by the shape of the hand, and payments are scored where the hand can win on a discard, in 100 and 96 positions.

---

## Appendix J. Valuation of reading

**Decision rule.** For a hand with candidate tiles $`k`$ and opponents $`j`$, the player selects the tile that maximises

```math
V(k) = S(k) + \sum_j p_j(k)\,\big(L_j - S(k)\big).
```

$`S(k)`$ is the average gain of the hand when the discard is not won on, estimated by boosted trees from shanten, tile acceptance, dora, value tiles, safe tiles left, stage, wall, dealer and open melds. $`p_j(k)`$ is the probability, stated by the model under evaluation, that opponent $`j`$ can win on $`k`$, capped at 95%; if two opponents can win on the same tile and both probabilities are set to 1, the formula gives $`L_1 + L_2 - S(k)`$, which is an approximation. $`L_j`$ is the average change in the player's own points over a hand in which that player deals in to an opponent of the kind of $`j`$ (riichi or number of open melds, dealer or not, the tile a dora or not); it is negative. For opponents whose reading is not under evaluation, $`p_j`$ is taken from the reference table. $`S`$, $`L`$ and the reference table were fitted on games that are not scored. The reference table contains the deal-in rate by kind of opponent, rank, possible two-sided patterns, visible copies and stage of the wall.

**Evaluation of single decisions.** With the concealed hands revealed, $`p_j(k)`$ is replaced by 1 if an opponent of the kind under evaluation can win on the tile and by 0 otherwise; the other opponents keep the values of the reference table. The value of a decision is thus an amount according to the table of average payments and not the actual result of the hand. For each hand of 146,391 games, one moment was drawn for each of two of the four players; moments after a quad were left out, which leaves 397,112 decisions against exactly one riichi and 911,941 against open hands without a riichi. Each decision is weighted by the number of moments from which it was drawn, and the weighted sum is divided by twice the number of games, because two of the four players were sampled. The values for riichi and for open hands are added. Decisions are evaluated separately, so that later consequences do not enter.

**Replays from recorded positions.** In every hand of a recorded game, one player was chosen by a hash function, and play started at the first moment at which this player had to discard, had not declared riichi and faced a riichi or an open hand. There is at most one such moment in a hand, so that no effect is counted twice. The concealed hands are the recorded ones, the unseen tiles are shuffled anew, and all models under comparison play the same two walls to the end of the hand. Moments after a quad are left out. The other three players are PXR. PXR also decides on riichi, claims, quads and wins for the player under examination.

*Table J1. The eight experiments of Figure 11(b).*

| Player | Reading, from → to | Points per game | Room | Games |
|---|---|---:|---|---:|
| Discards like Jade Room players | table → ten named clues | 146 | Jade | 24,800 |
| Discards like Jade Room players | table → our earlier network | 264 | Jade | 24,800 |
| Discards like Jade Room players | table → our model | 492 | Jade | 24,800 |
| Decision rule above | table → our earlier combined model | 411 | both | 15,300 |
| Imitation of PXR | table → our earlier combined model | 560 | Throne | 26,000 |
| Imitation of PXR | table → the readings of PXR | 764 | Throne | 26,000 |
| PXR, altered | table → unaltered | 855 | Throne | 10,600 |
| PXR, altered | ten named clues → unaltered | 649 | Throne | 10,600 |

The first three rows use a network trained on 3.4 million discards of Jade Room players facing a riichi or an open hand; it sees the player's own tiles, the visible copies, the dora and the situation, but not the discards of the opponents, whose danger enters only through the expected cost of each tile. The figures of the last two rows are the points by which the unaltered program exceeds the altered one; as a control, a shift by the same method towards an estimate made of the actual waits and random noise costs 217 points (Section 7.2).

**Alteration of PXR.** The first part of PXR computes an internal representation of each opponent, from which the probability of tenpai and the waits can be read; the second part uses it, together with the hand, to choose a move. On 13,963 discards we determined the direction in which this representation changes when a reading changes. In the altered seat, whenever PXR was about to discard against a riichi or an open hand, the representation was moved in this direction by 1.5 times the difference between the reading of the table and the reading of PXR, with the average level of danger unchanged. The factor was chosen on separate games as the one at which no influence of the readings of PXR beyond the table on its choice of tile could be measured any longer. The control uses the same procedure with a target that combines the table with the actual waits and random noise.

**Hidden information given directly, and altered discards.** In the experiment at the end of Section 7.2 all four players were PXR, and only one of them received additional information. To tell it the waits, the tiles on which each opponent could win at that moment were computed from the actual hands, and its estimates for this opponent were moved close to the truth, to about 95% for these tiles and about 0.1% for the others; for a concealed hand without a riichi that could not win on any tile, its own estimates were kept. To tell it the content of the wall, its estimate of the number of copies of each kind that remain there, the unopened tiles of the dead wall included, was replaced by the true number, which changes its calculation of the tile acceptance and of the chances of winning. Neither the hands themselves nor the order of the wall were revealed. Each of the three variants was played for 1,000 games and compared with the average of four players without additional information (300 other games); since neighbouring games may share a wall, the intervals were widened for autocorrelation. The average of these 300 games is also the baseline for the two alterations of PXR over whole games in Section 7.2. In the experiments at the end of Section 7.3 both versions were played on the same walls, the player examined took each of the four seats in turn, and the other three players were Mortal. Two tests with 2,400 sets of walls each were made with Mortal as the player examined, and one with 1,200 each with PXR and Miai.

**Named clues.** The *ten named clues* are five against a riichi and five against an open hand. Against a riichi: the number of remaining suji; whether a discard made before the declaration breaks a two-sided wait on the tile; the unseen copies left for the patterns that wait for it; the relation of the tile to the declaration tile; and whether the tile is a dora. Against an open hand: the yaku that the open melds indicate; whether the opponent has discarded a tile of the suit; the number of tiles from 3 to 7 discarded; whether a discard breaks a two-sided wait on the tile, unless it was one of the last three; and, when another player is in riichi, the discards from the hand and the dangerous tiles discarded since then. The first four of these are the four observations of Section 7.3. The *five further clues* used there for open hands are the tiles passed since the last change of the hand and their suji; the visible copies on the table and in the hand; the tiles that the opponent did not claim before the last change of the hand; whether the last discard from the hand was a dora, a red five or an unseen value tile; and the safe tiles among the last two discards of the other players.

