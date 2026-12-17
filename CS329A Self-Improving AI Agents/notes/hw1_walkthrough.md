# Homework 1, walked through: giving the model more time at the exam

*CS329A Self-Improving AI Agents (Stanford, Autumn 2025), Homework 1: test-time compute on AIME 2025.*

**What this is.** A plain-words walk through the finished notebook [student_homework1.ipynb](../cs329a-homework1-fall2025-public/student_homework1.ipynb): what each section builds, what really happened when it ran, what that teaches, and what comes next.

**Where the numbers come from.** Every number below comes from the real run on 2026-12-16:
- **The model:** `nemotron-3.5-super-vl-120b-a12b` on NVIDIA's free API, with its "thinking" mode switched off. The course's own model (Qwen3-Next-80B-A3B-Instruct) is retired, and this is its nearest free stand-in.
- **The answer sheet:** each answer may use at most 4,096 tokens.
- **The exam:** the 30 problems of AIME 2025, a hard US maths contest whose answers are whole numbers from 0 to 999. With 30 problems, **one problem is worth 3.3 points** of accuracy.

**One picture throughout,** the same as in the [lectures 1–4 guide](lectures_01-04_agent_architectures.md): **the model is a student sitting an exam.** This homework never makes the student smarter; no weights change. It only changes *how the student sits the exam*: one try, many tries and a vote, many tries and a judge, or one try that gets marked and rewritten. The question is how much each way buys, and at what cost.

**Contents:** 1 The homework on one page · 2 Three things to know first · 3 §1 One try · 4 §2 Many tries, count the answers · 5 §3 Many tries, a judge picks · 6 §4 Get marked, then rewrite · 7 §5 Side by side · 8 What we learned · 9 What's next · 10 Glossary

---

## 1. The homework on one page

```mermaid
flowchart LR
    Q["Exam question<br>30 AIME problems"] --> S1["§1 One try<br>1 call"]
    Q --> S2["§2 16 tries,<br>count the answers<br>1 to 16 calls"]
    Q --> S3["§3 16 tries,<br>a judge reads them all<br>17 calls"]
    Q --> S4["§4 Try, get marked,<br>rewrite<br>3 calls"]
    S1 --> G{"Grader<br>checks the final answer<br>against the key"}
    S2 --> G
    S3 --> G
    S4 --> G
    G --> R["Accuracy<br>against calls per problem"]
    style Q fill:#fff3c4,stroke:#b38600,color:#000
    style S1 fill:#fdebd0,stroke:#b35900,color:#000
    style S2 fill:#d6eaf8,stroke:#2874a6,color:#000
    style S3 fill:#d6eaf8,stroke:#2874a6,color:#000
    style S4 fill:#d4edda,stroke:#28a745,color:#000
    style G fill:#e8daef,stroke:#6c3483,color:#000
    style R fill:#fff3c4,stroke:#b38600,color:#000
```

**The scoreboard.** A "call" is one request to the model and its one answer.

| Method | Calls per problem | Right (of 30) | Accuracy |
|---|---|---|---|
| §3 LLM voting: a judge reads 16 tries | 17 | 26 | 0.867 |
| §3b the same judge, my improved prompt (bonus) | 17 | 25 | 0.833 |
| §4 Self-improvement: try, critique, rewrite | 3 | 23 | 0.767 |
| §2's vote, on the judge's 16 tries | 16 | 22 | 0.733 |
| §4b Control: rewrite without the critique | 2 | 20 | 0.667 |
| §2 Majority vote, 16 tries | 16 | 19 | 0.633 |
| §1 Zero-shot: one try | 1 | 16 | 0.533 |
| §2 Majority vote, 1 try | 1 | 11 | 0.367 |

The vote at 2, 4 and 8 tries is in the chart (13, 17 and 18 right).

![Accuracy against API calls per problem](hw1_accuracy_vs_calls.png)

**The story in four sentences.**
1. One try solved 16 of 30, and almost every miss was an answer that ran out of room before its last line, not a wrong calculation.
2. Sampling 16 tries and counting helped only modestly (19 of 30), partly because nearly half the tries ran out of room too, and a vote can't count an answer that was never written.
3. Letting the model read all 16 tries as a judge worked best (26 of 30). It even beat "at least one of the 16 tries was right" (24 of 30), because the judge re-solves instead of only picking.
4. Critique-and-rewrite reached 23 of 30 with just 3 calls. A control showed that most of that gain came from simply giving the solution a second sheet of paper; the critique itself added little that 30 problems can measure.

---

## 2. Three things to know first

### 2.1 The grader only reads the end

**What it is.** The grader (the course calls it the *verifier*) gets the model's whole answer text and the answer key. It looks for the final answer in this order:
1. the last `\boxed{…}`;
2. else, whatever follows the words "the answer is";
3. else, the **last number in the text**.

Then it compares the two as maths, so `0.5` and `1/2` count as equal.

**Why it matters.** The course's instructions to the model end with `Final Answer: [your answer]`. When the model writes that line last, the last number is the answer, and all is well. When it doesn't, the grader still reads *some* last number. Three real cases from this run:
- **Unfinished answers get graded anyway.** An answer that ran out of room mid-sentence is graded on whatever number it wrote last: an angle, a step number, a 2. On problem 17, the last number in an unfinished rewrite came from "rotation of X by 60°", and 60 happened to be the answer: a lucky "right".
- **Extra text around the answer gets it misread.** One try wrote `Final Answer: 588`, then started the template over (`Problem: In triangle ABC…`) and kept writing; the grader read a later number. Another wrote "The answer is 610." and then "## Final Answer: 610"; the grader took everything after "the answer is" as the answer. Among the 480 tries behind §3, 15 stated the right answer and were graded wrong, and 4 were graded right by luck.
- **The key never leaks.** The answer key is used only to grade. It never goes into any prompt: not the judge's, not the critic's, not the rewrite's.

### 2.2 The answer sheet has a fixed size

**What it is.** Every call may write at most 4,096 tokens (a token is a piece of a word). We measured how many characters that is, on answers that ran into the limit: **2.51 characters per token**, so a full sheet holds about 10,300 characters.

**Why it matters.** It was the biggest single factor in this homework. AIME solutions written out step by step are long:
- In §1, **13 of the 30 answers ran out of room** before giving a final answer. Finished answers were 1,372 to 6,943 characters long; cut-off ones were 8,237 to 14,131.
- Of the 480 tries behind §3, **226 ran out of room** (47%): 209 never stated an answer at all, and 17 stated one, then kept writing until the limit.

Keep this in mind in every section below: a lot of what looks like "wrong maths" is really "ran out of paper".

### 2.3 Three numbers: one try, any try, the try you hand in

These come from the lectures, and the homework makes them concrete. Take the 16 tries per problem behind §3:
- **pass@1**: how often a single try is right. Here **0.469**, about 14 of 30.
- **coverage** (also called pass@k): how often *at least one* of the 16 tries is right. Here **0.800 (24/30)**. A perfect chooser that always spots a right try, when there is one, would score this.
- **picked accuracy**: how often the *one answer you hand in* is right. It depends on how you choose. Counting votes on these same tries gives **22/30**; a judge reading them gives **26/30**.

The space between "a right answer is somewhere in the pile" (coverage) and "the answer we handed in is right" is the **generation–verification gap**. Most of this homework is about closing it.

---

## 3. §1 Zero-shot: one try at the exam

**What we're doing here, and why.** Before spending more, measure the plain student: one question, one answer, no tricks. Every later method is compared with this number.

**The code** (6 lines in the zero-shot cell). Put each problem's text in a list, send the list to the model in one batch (30 calls in parallel), and grade each answer:

```python
prompts = []
for problem in test_problems:
    text = problem["problem"]
    prompts.append(text)
all_predictions = method(prompts)          # 30 lists, each holding 1 answer
for predictions, problem in zip(all_predictions, test_problems):
    prediction = predictions[0]
    right_answer = problem["answer"]
    is_correct = verifier.verify(prediction, right_answer)    # 1 or 0
    zero_shot_correctness.append(is_correct)
```

**What happened.** **16 of 30 right (0.533)**, in 60 seconds. The 14 misses split very unevenly:
- **13 ran out of room** before their final answer. None of them was graded right.
- **1 finished with a real maths error:** problem 13 ended `m + n = 27904 + 32767 = 60671`, and the key says 237.
- No API errors.

**One problem to follow through the homework: problem 0** (answer **336**). It asks for a weighted sum of arcs on the circle through the midpoints of a triangle's sides. The one-try answer was 11,831 characters long and stopped mid-sentence: *"This arc goes from H to F through"*. It never got as far as adding anything up.

**The lesson.** A score is a summary; the failures are where the information is. Here "wrong" mostly meant "unfinished". That is a budget problem, not a knowledge problem, and it changes which fixes can help.

**Before → Now → Later.**
- *Before:* the setup cells loaded the 30 problems, the model and the grader.
- *Now:* one try per problem: 0.533, and 13 of the 14 misses were cut off.
- *Later:* this is the "1 call" point of the §5 chart, the baseline every other method is measured against.

---

## 4. §2 Majority voting: many tries, count the answers

**What we're doing here, and why.** Ask the same question 16 times and hand in the answer that comes up most. The tries differ because the model samples at temperature 0.7, a setting that adds randomness to its word choices. The bet: wrong answers scatter, right answers agree. The homework scores the vote using only the first 1, 2, 4, 8 and all 16 tries, to see how accuracy grows with the budget.

**The code** (`_get_majority_answer`, section 2). Read each try's final answer, count, hand in the most common:

```python
answers = []
for response in responses:
    if response.startswith("Error:"):                                       # an API failure is not a vote
        continue
    if "final answer" not in response.lower() and "boxed" not in response:  # never stated an answer: no vote
        continue
    answer = self._parse_answer(response)                                   # "...Final Answer: 19" -> "19"
    if answer != "":
        answers.append(answer)
counts = {}
for answer in answers:
    counts[answer] = counts.get(answer, 0) + 1
majority_answer = max(counts, key=counts.get) if counts else ""            # a tie goes to the first one seen
```

**The bug the data caught (mine).** My first version skipped only API errors. So every try that ran out of room still voted, with whatever number it had written last. Those junk votes pile up on small numbers and outvote real answers. A real case, problem 4 (answer **610**), from the 16 tries behind §3:
- 12 tries ran out of room. Their "answers" were their last numbers: 2, 25, 10, 12, 1, 24, 55, 49, 1, 2, 3, 1000.
- 4 tries finished: 400, and three times 610. One of the 610s was garbled by the parser (it wrote "The answer is 610." before its final line, see §2.1), so 610 counts only 2 votes.
- **Old rule:** `2`, `1` and `610` tie with 2 votes each, and the tie goes to the first one seen: `2`. Wrong.
- **New rule:** only tries that state an answer vote, and `610` wins. Right.

Over all 30 problems, on the same 16 tries each: **17/30 with the old rule, 22/30 with the new one.** The new rule wins on 5 problems and loses on none.

**What happened** with the fixed rule, on §2's own 16 tries per problem:

| Tries (n) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Right (of 30) | 11 | 13 | 17 | 18 | 19 |
| Accuracy | 0.367 | 0.433 | 0.567 | 0.600 | 0.633 |
| Averaged over 200 random subsets of §3's tries | 0.455 | 0.502 | 0.600 | 0.688 | 0.751 |

Two things stand out:
- **The single try (n = 1) scored only 11/30, worse than §1's 16/30.** Both are one try. The average single try is 0.469, about 14 of 30. That is how big the luck of one draw is with 30 problems.
- **The gains shrink fast:** +2 and +4 problems for the first two doublings, then +1 and +1. Per extra try, the gain falls from +6.7 points (up to 4 tries) to under 1 point.

**Two things the curve hides.**
- **n = 2 is n = 1 in disguise.** With two different answers it is a 1–1 tie, and the tie goes to the first try. So two tries beat one only when the first try never stated an answer and the second did. Here that happened on 2 problems (11 → 13).
- **One draw is noisy.** The levels are the first 1, 2, 4 and 8 of one set of 16, so a lucky or unlucky first few tries shift the whole curve. The averaged row above removes that luck: it votes on 200 random picks of n tries from §3's sixteen, and averages.

**The lesson.** A vote is only as good as what you let vote. Even a clean vote can't beat coverage: if no try is right, there is nothing to vote for; and when the right tries are a minority, the vote throws them away (it did on 2 of the 24 problems that had a right try).

**Before → Now → Later.**
- *Before:* one try per problem (0.533).
- *Now:* 16 tries and a count: 0.633, with most of the gain in the first 4 tries.
- *Later:* the vote is the baseline the judge in §3 must beat on the *same* tries. And "sample many, grade each" is exactly the shape of the training methods in §9.

---

## 5. §3 LLM voting: many tries, a judge picks

**What we're doing here, and why.** Counting ignores the reasoning. Instead, give all 16 tries to the model itself, acting as a judge, and ask it to restate the solution it thinks is right (the course's prompt: *"restate the solution here that you think is most likely correct"*). The lectures call this a generative verifier: the judge *writes* its verdict instead of putting out a score. Cost: 16 tries + 1 judge call = 17 calls per problem.

**The code** (`LLMVoting.__call__`, section 3):
1. Sample 16 tries per problem.
2. Build one judge prompt per problem, leaving out API errors.
3. Call the judge at temperature 0 (no randomness).
4. Return `[judge's answer] + the 16 tries`, so later cells can study both.

**What happened.** **26 of 30 right (0.867), the best score in the homework.** Two surprises:
- **The judge beat coverage.** Only 24 problems had a try the grader marked right, yet the judge got 26. It was right on three problems where no try was graded right:
  - **Problem 7** (answer 204): no try had 204, and 15 of the 16 ran out of room. The judge wrote its own clean solution and got it. It doesn't only pick; it re-solves, using 16 drafts as notes.
  - **Problems 5 and 10:** a try had stated the right answer, but the grader misread that try (§2.1). The judge restated the answer cleanly, and the grader read it.

  It also missed one problem that had a right try. 24 + 3 − 1 = 26.
- **Problem 0 again.** Of its 16 tries, 14 ran out of room without stating an answer. One more wrote a heading "Compute Final Answer", got 264, started re-checking and ran out of room too. Only one finished, with *"## Final Answer: 336"*. The old vote handed in 72, a junk number from unfinished tries. The fixed vote had only two voters, 12 (the last number of the re-checking try) and 336, and the tie went to 12. The judge read all 16 and wrote a clean 2,689-character solution ending *"Final Answer: 336"*. Right.

**What it costs.** One extra call sounds cheap, but the judge reads all 16 tries: **about 42,546 tokens of input** per problem on average (the largest, 89,822), and it writes about 1,323. For comparison, one try writes about 2,647 tokens, so the 16 tries together write about 42,356. The judge call alone adds about as many tokens as all 16 tries, and it can't start until they are all back.

**The bonus** (2 extra points for a better judge prompt, ideally +5%). Not earned; both attempts scored 25/30 against the default's 26/30.
- **First attempt:** list and count the answers, check the top two, and *keep the response short*. 22 of its 30 responses were only the final line: "short" made it skip the checking.
- **Second attempt:** write out four steps (list each try's answer, marking the unfinished ones; group and count; check the reasoning of the leading answers; re-solve if none holds up), and end with one boxed answer. It missed one problem more than the default.
- **Why I stopped there.** To reach 28/30 the judge would need two of the four problems it missed, and no try got three of those right. Trying more and more prompts on these same 30 problems and keeping the best would be tuning on the test set: the score would rise without the judge getting any better.

**The lesson.** Choosing well can matter more than sampling more. On the very same 16 tries, the judge scored 26 and the vote 22. But a judge is a model too: it costs a long read, and a small prompt change ("keep it short") can switch off the very checking you wanted.

**Before → Now → Later.**
- *Before:* counting votes on 16 tries.
- *Now:* the model reads the 16 tries and writes the answer it believes: 0.867.
- *Later:* HW2 uses an LLM judge for code, and measures how often the judge itself is right.

---

## 6. §4 Self-improvement: get marked, then rewrite

**What we're doing here, and why.** Instead of many independent tries, take one try and improve it. A critic marks it, then the student rewrites it with the marks in hand. That is three calls, one after another:
1. **solve** (temperature 0.7);
2. **critique** (0.3);
3. **rewrite** (0.7).

The homework calls it RLEF-inspired (RLEF trains a model on the feedback that running its code produces), but nothing is trained here: it's prompting only, and the critic is the same model.

**The code** (`SelfImprovementSystem`, section 4). Each step is one prompt and one call:
- The critique prompt gives the problem and the solution. It asks the critic to check each step, say whether the final answer is right, and point out if the solution stops before the end.
- The rewrite prompt gives the problem, the old solution and the feedback. It asks for a complete new solution ending `Final Answer: \boxed{…}`.

**What happened.** First solutions **15/30 (0.500)**; rewrites **23/30 (0.767)**: **8 fixed, 0 broken.** The 30 problems ran one after another and took 30 minutes.

**Problem 0, the best story in the homework.** The first solution worked out all three arcs (72°, 72° and 24°), then ran out of room 12,213 characters in, one step before adding them up. The critic's first point:

> **The solution stops before computing the final expression.** It derives DE = 72°, FG = 72°, and HJ = 24°, but never substitutes these into DE + 2·HJ + 3·FG or states a final numerical answer.

It even did the sum in its suggestions: 72 + 48 + 216 = 336. The rewrite, 3,355 characters long, ended `Final Answer: \boxed{336}`. Right.

**Two of the 8 fixes were not real.**
- **Problem 23 was misread, not fixed.** Its first solution had already written "Final answer: 907", then kept double-checking until the limit, and the grader read a later number.
- **Problem 17 was lucky.** Its rewrite ran out of room without stating an answer, and its last number, a 60° angle, matched the key.

So the rewrites really fixed **6 problems, and every one of them was a first solution that had run out of room.**

**What the critic said.** The same model labelled each critique at temperature 0 (cell 5.0c):
- On the 15 right first solutions, the critic said "correct" 14 times and "unclear" once. Good.
- On the 15 wrong ones, it said "incorrect" only 6 times, "unclear" 6 times, and "correct" 3 times. It is much better at noticing a missing ending than at judging whether the maths is right.
- The main issue was **completeness in 14 of the 15** wrong first solutions, and it was mentioned in all 15. The other kinds were mentioned less often: logical in 10, mathematical in 5, conceptual in 4. This is no mystery: 13 of the 15 wrong first solutions had run out of room.

**The control: was it the critique, or just a second try?** The rewrite got two things the first try didn't: the feedback, and a fresh 4,096-token sheet. The control (cell 4b) keeps everything the same, but replaces the feedback with a neutral line: *"No feedback is available. Check your previous solution yourself and fix any errors you find."*

| | Right (of 30) | Against the first solution |
|---|---|---|
| First solutions | 15 | — |
| Rewrite **without** the critique (2 calls) | 20 | 6 fixed, 1 broken |
| Rewrite **with** the critique (3 calls) | 23 | 8 fixed, 0 broken |

- **The second sheet of paper did most of the work:** 5 of the 8 net gained problems come without any feedback.
- **With against without the critique:** 4 problems only the critique version got, 1 only the plain version got. That could easily be luck (p = 0.375), and one of the 4 is the lucky problem 17.
- **The one break is telling:** without feedback, the rewrite of problem 13 swapped a right answer for 60671, the very mistake the zero-shot try made.

**One real strength of going in sequence.** Problem 15 had all 16 of §3's parallel tries run out of room: the vote had nothing to count, and the judge missed it too. The rewrite, continuing from a long first solution, solved it. Parallel tries explore *wider*; a rewrite can go *further* than one sheet.

**The lesson.** Here, critique-and-rewrite mostly worked as "finish what you started". The critic's most useful sentence was "you stopped before the final answer". It wasn't reliable on whether finished maths was right: both first solutions that finished with a wrong answer stayed wrong. And without the control, the +8 would have looked like proof that feedback works.

**Before → Now → Later.**
- *Before:* parallel tries (§2, §3), 16 or 17 calls each.
- *Now:* one try, marked and rewritten, in 3 calls in a row: 0.767.
- *Later:* HW3 uses the same loop (iterative self-refinement) for an agent that calls tools. In training-time methods, a reward signal plays the critic's role (§9).

---

## 7. §5 Side by side

### 7.1 What each extra call buys

| Step | Extra calls | Gain (points) | Per extra call |
|---|---|---|---|
| Vote, 1 → 2 tries | 1 | +6.7 | +6.7 |
| Vote, 2 → 4 tries | 2 | +13.3 | +6.7 |
| Vote, 4 → 8 tries | 4 | +3.3 | +0.8 |
| Vote, 8 → 16 tries | 8 | +3.3 | +0.4 |
| Vote, 1 → 16 tries overall | 15 | +26.7 | +1.8 |
| Self-improvement, against zero-shot | 2 | +23.3 | +11.7 |
| Rewrite without critique, against its first solution | 1 | +16.7 | +16.7 |
| LLM voting, against zero-shot | 16 | +33.3 | +2.1 |

Per call, a second try is by far the best buy. Per **token** the picture changes, because calls differ in size: the judge's one call reads about 42,546 tokens.

### 7.2 Waiting time: parallel against sequential

- **Parallel:** §2's 480 calls run side by side and took about 8.5 minutes, on both runs (513 s and 517 s).
- **Sequential:** §4's 90 calls run one after another (3 per problem, one problem at a time) and took 30 minutes.

The same number of calls can cost very different waiting time.

### 7.3 How sure can we be?

With 30 problems, one problem is 3.3 points, and the usual wobble of a score (one standard error) is about 9 points. The honest way to compare two methods is to look only at the problems where they disagree, and ask how lopsided the split is (an exact sign test):

| Comparison | Only A right | Only B right | p |
|---|---|---|---|
| A = rewrite with critique, B = first solution | 8 | 0 | 0.008 |
| A = fixed vote, B = old vote (same tries) | 5 | 0 | 0.062 |
| A = judge, B = fixed vote (same tries) | 4 | 0 | 0.125 |
| A = rewrite without critique, B = first solution | 6 | 1 | 0.125 |
| A = rewrite with critique, B = without critique | 4 | 1 | 0.375 |
| A = improved judge, B = default judge | 0 | 1 | 1.000 |

Only the first row is clearly beyond luck. The next three point the same way but would need more problems to prove. The last two are what "no measurable difference" looks like.

---

## 8. What we learned

1. **Read the failures before trusting a score.** In this run, "wrong" mostly meant "ran out of room": 13 of the 14 zero-shot misses, 13 of the 15 wrong first solutions, 226 of the 480 tries. That one fact explained the vote bug, the gain from rewriting, and much of the judge's lead.
2. **The checker is part of the method.** The grader reads the last number. The old vote counted junk numbers from unfinished answers (17 → 22 on the same tries once fixed). The grader gave one lucky "right" (problem 17) and missed right answers that kept going (problems 5, 10 and 23).
3. **More tries help, with fast-shrinking returns.** The vote gained +6.7 points per call up to 4 tries, then under 1 point per call.
4. **How you choose matters as much as how many you sample.** On the same 16 tries: vote 22, judge 26, coverage 24. Coverage is a perfect picker's score, but an LLM judge isn't limited to picking: it re-solved problem 7.
5. **Every gain needs a control.** Self-improvement's +8 looked like "feedback works". The no-feedback rewrite got 5 of those 8, and one of the remaining 3 was luck.
6. **Sequential compute can go further; parallel compute goes wider.** A rewrite continues past one sheet (problem 15). Sixteen tries explore sixteen approaches (24 of 30 problems had at least one right try).
7. **Prompts are part of the method, and tuning them on the test set fools you.** "Keep it short" made the judge stop checking. Two honest attempts are fine; twenty attempts, keeping the best, would just fit these 30 problems.
8. **With 30 problems, only big differences are real.** One problem is 3.3 points, and a score wobbles by about 9. Compare methods on the problems where they disagree.

---

## 9. What's next

### 9.1 In this course

- **Lectures 5–6** (summarized in the [lectures 5–6 guide](lectures_05-06_planning_and_rl.md)) take the two roads that start here.
  - **Search:** instead of 16 independent tries, grow a tree of partial solutions and let a grader cut bad branches early (LATS).
  - **Training:** turn the test-time tricks into better weights. STaR keeps the tries that reached the right answer and fine-tunes the model on them. GRPO samples a group of tries per question, scores each try against the group's average, and makes the above-average tries more likely.
- **HW2: code instead of maths.** The grader becomes unit tests that actually run the program, in a Docker sandbox. The same ideas come back: pass@k with parallel samples, an LLM judge for code (and how often that judge is right), and unit tests written by the model as a *weak* grader.
- **HW3: an agent with tools.** The model calls search, stock-price, Wolfram Alpha and weather APIs, and routes each question to the right one. It splits questions into sub-questions, fuses the answers, and refines its own output (§4's loop again). It ends with a "deep research" agent.

### 9.2 Toward building your own LLM

HW1's recipe has three parts: **sample many tries, grade each one with a checker, prefer the good ones.** Reinforcement learning for reasoning uses the same three parts. It changes only the last one: instead of handing in the best try, it *trains the model* to make good tries more likely.

| In HW1 (test time) | In RL training (train time) |
|---|---|
| the grader | the **reward function** |
| 16 tries per problem | a **group** of samples per question |
| hand in the best try | **a training step** that makes above-average tries more likely |

- You built that last column in Build-LLM **Part 9** (GRPO: the performer "graded on a curve against the room").
- **CS336 Assignment 5** does it for real on maths:
  - its `drgrpo_grader.py` pulls the boxed final answer out of the text and compares it with the key (HW1's grader again);
  - `compute_rollout_rewards` turns the grades into rewards;
  - `compute_group_normalized_rewards_grpo` scores each sample against its group.

HW1 also shows, in our own numbers, what goes wrong there:
- **Groups that teach nothing.** GRPO learns only from groups where some tries are right and some wrong. Among §3's 30 problems, 6 had all 16 tries right and 6 had none right: 12 of 30 groups would teach nothing. DAPO (lectures 5–6 guide, Fix 2) drops such groups and draws new questions instead.
- **Cut-off answers spoil the reward.** A try that runs out of room scores 0 even when its reasoning was going well: problem 0's first solution was one addition away from 336. DAPO's Fix 4 (overlong shaping) exists for exactly this.
- **A grader that misreads answers hands out wrong rewards,** and the model being trained learns whatever the grader rewards. Here, `Final Answer: 588Problem: …` scored 0 although it was right, and an unfinished rewrite scored 1 by luck.

### 9.3 If you run HW1 again

- Give the student a bigger sheet (a larger `max_tokens`), or ask for shorter solutions. In this setup it is the single biggest lever.
- Ask for the final answer in `\boxed{}`. The grader reads the last box first, so text written after it no longer matters.
- Report coverage and the number of cut-off answers next to every accuracy.

---

## 10. Glossary

| Word | Meaning here |
|---|---|
| AIME | A US maths contest: two papers of 15 problems a year; every answer is a whole number from 0 to 999. AIME 2025 = 30 problems. |
| call | One request to the model and its one answer. The x-axis of the §5 chart. |
| token | A piece of text the model reads or writes, about 2.5 characters here. Each answer may use at most 4,096. |
| temperature | How random the model's word choices are. 0 = always the most likely word (the judge, the labelling calls); 0.7 = varied tries. |
| zero-shot | One try, no examples, no extra machinery (§1). |
| majority voting | Many tries; hand in the most common final answer (§2). Also called self-consistency. |
| LLM voting, generative verifier, LLM-as-a-judge | The model reads the tries and writes the answer it believes (§3). |
| self-improvement, self-refinement | Try, get a critique, rewrite (§4). |
| pass@1 | How often one try is right. |
| coverage, pass@k | How often at least one of k tries is right. |
| generation–verification gap | Coverage minus the accuracy of the answer actually handed in. |
| control | A run that changes only one thing, to measure what that one thing does (§4's rewrite without feedback). |
| standard error | The usual wobble of an accuracy measured on only 30 problems: about ±9 points here. |
| sign test | Count the problems only method A gets right and only method B gets right. If the two counts are close, the difference could be luck. p is the chance of a split at least that lopsided if A and B were equally good. |
| test-time compute | Spending more model calls when answering, with no training. This homework. |
| train-time compute | Spending compute to change the weights: fine-tuning, RL. Lectures 5–6 onward. |
