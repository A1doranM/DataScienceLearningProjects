# Homework 2 in plain words

Notebook: [homework.ipynb](../cs329a-homework2-fall2025-public/homework.ipynb). All numbers come from our run on 2026-12-18, on all 164 problems. The small model `nemotron-3.5-bolt-e4b` writes and judges the code; the larger `nemotron-3.5-super-vl` writes tests.

**The picture:** the same student as in [HW1](hw1_walkthrough.md), a new exam. HumanEval has 164 small programming tasks. Each gives a function's name and a description, and the student writes the function. This time the marker is a machine: unit tests run the program in a sandbox, and a problem counts as solved only if every test passes.

| Way to sit the exam | Calls per problem | Result |
|---|---|---|
| §1 One try | 1 | 100 of 164 solved (61%) |
| §2 Three tries, solved if any one passes | 3 | 126 (77%) |
| §2 Six or nine tries | 6, 9 | not measured yet |
| §2 Three tries, a judge picks one without running it | 4 | not measured yet |
| §3 The model writes the tests | 1 | the correct solution passes them on 116 of 164 |

"Not measured yet" means the free tier stopped answering; see the end.

---

## §1 One try

**What we did.** Asked each problem once and ran the tests.

**What happened.** 100 right, 64 wrong. But in 53 of the 64 the program never reached a single test:

| Failures | Cause |
|---|---|
| 35 | only the function's body, without the `def` line: the model *continued* the prompt |
| 8 | a tag such as `<execute>` on line 1, a habit from tool-use training |
| 5 | uses `List[int]` without `from typing import List` |
| 2 | a helper from the prompt left out; an answer that was all comments |
| 3 | **the tests themselves are broken**: even the official solution fails |
| 11 | real logic mistakes |

One logic mistake, `is_nested`: the model returns True as soon as two `[` are open, and never checks that they close. So `'[[[[[[[['` gives True, where the answer is False.

**Lesson.** The same as HW1 §1, where 13 of 14 wrong answers had run out of room: read *why* answers fail. Here most were packaging, not knowledge. And sometimes the checker is the one that is wrong.

---

## §2 Many tries

**pass@k** asks: is at least one of k tries right? The real tests do the finding, so this is the best any way of picking can do (*coverage*, Lecture 2).

| Tries | 1 | 3 | 6 | 9 |
|---|---|---|---|---|
| Solved, of 164 | 100 | 126 | not measured | not measured |

Three tries instead of one: 26 more problems. This is Lecture 2's *automatic checker*. Code is the lucky case where a machine can tell right from wrong, like the test `count(15) == 7` catching the wrong `count` in the [lecture guide](lectures_01-04_agent_architectures.md#running-code-rlef-write-test-read-the-error-fix).

**The judge.** Without tests, something has to pick. The judge is Lecture 3's *LLM judge*: the same small model reads the three tries and names the one it believes, without running anything. A real call from our run, on `correct_bracketing`: try 0 was a bare body that can't run, tries 1 and 2 were whole functions, and the judge chose try 1 because it "correctly implements the stack/balance check". Its score over all 164 is not measured yet. It can reach at most 126, because a right try must be in the pile, and it helps only if it beats one try's 100.

**Part 7, AlphaCode** ([lecture](https://www.youtube.com/watch?v=Uni9dqyuuDM), first 45 minutes) is this section at full size:
- sample up to a million programs per problem;
- throw away those that fail the examples in the problem statement;
- run the rest on extra *inputs* written by another model, group the programs that print the same outputs, and submit one program from each of the 10 largest groups.

Even so, "some sample is right" stayed well above what the 10 submissions solved: choosing was the bottleneck. AlphaCode 2 added a scoring model that picks inside each group, and solved 43% of the contest problems where AlphaCode had solved 25%. Our judge is a tiny version of that scoring model.

**Lesson.** Trying is easy, choosing is hard: HW1 §3's lesson again, now with code.

---

## §3 Tests written by a model

**What we did.** Most real problems come without tests. So the larger model wrote 5 tests per problem, inputs and expected outputs, without running anything. To see whether the tests are right, we ran the *correct* solution on them.

**What happened.** The correct solution passed all 5 on 116 problems. On 42, at least one test was wrong, and 6 got no usable tests.

A wrong test, `decode_shift`, which undoes "shift every character by 5". The test expects `'mjqqt btwqi'` to become `'hello world'`. But the function shifts *every* character, so the space becomes `'i'` and the right output is `'helloiworld'`. The test writer remembered the textbook Caesar cipher, which leaves spaces alone: right for a similar problem, wrong for this one.

Then we used the model's tests as the checker for our three tries, on the 116 problems where they accept the correct solution. They call 79% solved; the real tests say 77%. The model's tests are a little easier to pass: they let a few wrong programs through.

**Lesson.** A checker the model made up is a *weak verifier*: it can reject right code and accept wrong code (Lecture 3). AlphaCode sidestepped the wrong expected outputs: it asked a model only for test inputs, and compared the programs with each other.

---

## On our side: the free tier

The free NVIDIA tier answered about 650 requests to one model, then refused almost every request for hours. A refused request comes back as an error text, and the checker marks it wrong, so the blocked run scored 1 of 164 instead of 100. A checker can't tell "no answer" from "wrong answer": count the failed requests before you trust a score.

---

## Five things to keep

1. **Code is the easy case.** Tests are a real checker, so every extra try can help.
2. **Read the failures.** 53 of 64 wrong answers were packaging, not logic.
3. **Checkers are wrong too.** 3 problems have broken tests, and the model's own tests were wrong on 42 problems.
4. **Choosing is still the hard part.** One try solves 61%; finding the right one of three would solve 77%.
5. **Count the errors** before you believe a number.

---

## What's next

**From choosing to training.** `passed_all` (every test passes) is exactly the reward GRPO needs:

| HW2 | Training (GRPO, Lecture 6) |
|---|---|
| 3 tries on one problem | a *group* of tries |
| `passed_all` is 1 or 0 | the reward |
| keep the try that passes | make tries that pass more likely |

For a problem where 1 of 3 tries passes, the average reward is 0.33 and the spread 0.47. So the passing try gets +1.41, and each of the other two −0.71. Problems where all three pass, or none, teach nothing. You built this in [train_grpo.py](../../15.%20Build%20LLM%20From%20Scratch/part_9/train_grpo.py#L289) (Build-LLM Part 9), and the [Part 2 guide](lectures_05-06_planning_and_rl.md#grpo-compare-each-try-with-its-group) explains it.

**To finish this homework:** rerun notebook cells 31 (six and nine tries) and 38 (the judge) when the model answers again.

**HW3:** an agent with tools (web search, stock prices, a calculator, weather) that keeps asking them until it can answer. The second half of video Part 7, on deep-research agents, goes with it: see [Part 3 of the guide](lectures_08_17_20_search_evaluation_future.md).
