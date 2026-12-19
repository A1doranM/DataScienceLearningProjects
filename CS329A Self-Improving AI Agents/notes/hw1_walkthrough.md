# Homework 1 in plain words

Notebook: [student_homework1.ipynb](../cs329a-homework1-fall2025-public/student_homework1.ipynb). All numbers come from our run on 2026-12-16.

**The picture:** the model is a student sitting an exam of 30 hard maths problems (AIME 2025). We never make the student smarter. We only change *how they sit the exam*, and see how many more problems they get right.

| Way to sit the exam | Model calls per problem | Right, of 30 |
|---|---|---|
| §1 One try | 1 | 16 |
| §2 16 tries, hand in the most common answer | 16 | 21 |
| §3 16 tries, a judge reads them and writes the answer | 17 | **26** |
| §4 One try, get it marked, rewrite it | 3 | 23 |

![Accuracy against calls](hw1_accuracy_vs_calls.png)

---

## §1 One try

**What we did.** Asked each question once and checked the answer against the key.

**What happened.** 16 right, 14 wrong. But 13 of those 14 were not bad maths: the answer **ran out of room**. Each answer may use at most 4,096 tokens (pieces of words), and the student was still writing when the sheet ended.

**Lesson.** Look at *why* answers fail before trying to fix them. Here the problem was paper, not knowledge.

---

## §2 Many tries, count the answers

**What we did.** Asked 16 times and handed in the answer that came up most. The idea: wrong answers scatter, right answers agree.

| Tries | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Right, of 30 | 14 | 15 | 17 | 20 | 21 |

More tries help, but each extra try helps less.

**The bug worth remembering.** In my first version, unfinished answers voted too, with whatever number they had written last. On one problem the right answer was 610, and the votes were:

- `610`: 2 votes, from finished answers
- `2`: 2 votes, from unfinished answers
- `1`: 2 votes, from unfinished answers

The tie went to `2`, because it came first. Once only finished answers could vote, the score on the same 16 tries went from 17 to 23.

**Lesson.** A vote is only as good as what you allow to vote.

---

## §3 Many tries, a judge picks

**What we did.** Gave all 16 tries to the same model and asked it to write out the solution it believes.

**What happened.** 26 right, the best result. On the same 16 tries, counting votes gave 23.

**The surprise.** On one problem none of the 16 tries had the right answer, and the judge still got it. It doesn't only pick. It reads 16 drafts and can solve the problem again.

**Lesson.** How you choose matters as much as how many tries you make. The price: the judge has to read all 16 tries, about 42,500 tokens per problem.

---

## §4 Get it marked, then rewrite

**What we did.** Three calls in a row: solve, criticise, rewrite.

**What happened.** From 15 right to 23. It looks as if the criticism works. So we ran a **control**: the same rewrite, but with no criticism, only "check your solution yourself".

| | States the right answer, of 30 |
|---|---|
| First solution | 17 |
| Rewrite without criticism | 21 |
| Rewrite with criticism | 22 |

(These are lower than 23 and higher than 15 because the automatic checker misreads a few answers. This table counts what each answer really said.)

Almost the same. The criticism hardly mattered. What helped was a **second sheet of paper**: the student could finish what they had started.

**Lesson.** When something improves, change one thing at a time to find out what caused it.

---

## The five things to keep

1. **You can buy accuracy without training,** by spending more calls when answering. This is called *test-time compute*.
2. **Trying is easy, choosing is hard.** The right answer is often somewhere in the pile. The work is finding it.
3. **Read the failures.** The score said "wrong"; the texts said "ran out of paper".
4. **Use a control** before you believe an improvement.
5. **30 problems is a small exam.** A difference of one or two problems can be luck.

---

## What's next

**The big step: from choosing to training.** In HW1 we sampled 16 tries, graded them, and threw them away. Training with reinforcement learning uses the same pieces, but keeps the result:

| HW1 | Training (GRPO) |
|---|---|
| 16 tries on one question | a *group* of tries on one question |
| the checker marks an answer right or wrong | the checker gives each try a *reward* |
| hand in the best answer | change the weights so good tries become more likely |

You already built the right-hand column in Build-LLM Part 9. Lectures 5–6 explain it ([guide](lectures_05-06_planning_and_rl.md)), and CS336 Assignment 5 does it on real maths problems.

**The next homeworks:**
- **HW2:** the same ideas on code. The checker becomes unit tests that run the program. See the [HW2 walkthrough](hw2_walkthrough.md).
- **HW3:** a model that uses tools, such as search and weather, and keeps asking them until it can answer.
