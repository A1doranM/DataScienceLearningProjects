# CS329A lectures 5–6: longer tasks, and a better student

**Part 2.** It continues [Part 1: lectures 1–4](lectures_01-04_agent_architectures.md), with the same student and the same problem. Next: [Part 3: sessions 8, 17 and 20](lectures_08_17_20_search_evaluation_future.md).

```mermaid
flowchart LR
    Q["Exam question"] --> G["Make tries<br>L1, L2, L5"]
    G --> F["Get feedback<br>L3, L4"]
    F --> A["Hand in a<br>better answer"]
    F -.->|outer loop, L6| M["Train a<br>better student"]
    M -.-> G
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#555
    class G hi
    class M green
    class Q,F,A lo
```

---

## Where Part 1 left us

> **How many whole numbers from 1 to 100 are divisible by 3 or 5?**
> 33 multiples of 3, plus 20 multiples of 5, minus the 6 counted twice = **47**

The student tried 16 times: **53** six times (forgot the 6 counted twice), **47** four times, **41** three times, and three other answers once each.

We learned to find the 47 in that pile. Two things were still missing:
1. planning, for tasks with many steps → **Lecture 5**;
2. a student who gets 47 more often to begin with → **Lecture 6**.

---

## Lecture 5: planning over many steps

[Watch](https://www.youtube.com/watch?v=Ml_fp9XkB8Y)

In Part 1, *ReAct* followed one path: think, act, read, repeat. If the first step was bad, everything after it was wasted. Lecture 5 shows three ways to do better.

| Method | In one line | Changes the model? |
|---|---|---|
| **LATS** | try several paths, and keep growing the promising ones | no |
| **SPRINT** | plan first, then do the independent steps at the same time | yes, trained |
| **SWiRL** | practise every step of a tool-using task, with a mark for each step | yes, trained |

### LATS: search a tree of actions

The student keeps a map of the paths tried so far, and at each moment asks: *which one should I continue?*

```mermaid
flowchart TD
    Q["How many numbers up to 100<br>are divisible by 3 or 5?"] --> A["Use a formula<br>value 0.70 · 6 visits"]
    Q --> B["Write a program<br>value 0.40 · 1 visit"]
    Q --> C["Guess<br>value 0.10 · 3 visits"]
    B --> B1["Test it on 1 to 15:<br>gives 7, correct"]
    B1 --> B2["Run it on 1 to 100:<br>47"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    classDef grey fill:#e8e8e8,stroke:#bbb,color:#555
    class Q,A blue
    class B,B1,B2 green
    class C grey
```

**Which path next?** Each path gets a score with two parts: how good it looks, plus a bonus if it has rarely been tried.

score = value + √( ln(all visits) / visits to this path )

| Path | Value | Visits | Bonus | Score |
|---|---|---|---|---|
| Use a formula | 0.70 | 6 | 0.62 | 1.32 |
| **Write a program** | 0.40 | 1 | 1.52 | **1.92** ← next |
| Guess | 0.10 | 3 | 0.88 | 0.98 |

The program looks weaker than the formula, but it has barely been tried, so it gets its chance. (The values are made up; this score is called *UCT*.)

**One round of the search:**
1. **Pick** the path with the highest score.
2. **Grow** it: suggest a few next actions and carry them out.
3. **Judge** the new positions. A model rates them, and actions it suggests often score higher.
4. **Play on** until success, failure, or the budget runs out.
5. **Pass the result back.** The program worked, so its value rises from 0.40 to 0.70.
6. **Write a note** about what went wrong, for the next rounds: "the formula gave 8 for 1 to 15; don't count 15 twice."

- ✅ No training. In a question-answering test, accuracy rose from 44% to 61% when the number of paths went from 10 to 50. That test told the search when it had found the right answer, which real tasks rarely do.
- ❌ Many calls per question.
- ❌ You must be able to go back. That's fine for a calculation, but not for a payment.

### SPRINT: do the independent steps at the same time

A reasoning model writes one long chain, one step after another. But many steps don't need each other. In our problem the three counts are independent; only the last step needs all of them.

```mermaid
flowchart LR
    subgraph ONE["Ordinary: four steps to wait for"]
        direction LR
        a1["multiples of 3<br>33"] --> a2["multiples of 5<br>20"] --> a3["multiples of 15<br>6"] --> a4["33 + 20 − 6<br>47"]
    end
    subgraph TWO["SPRINT: two stages to wait for"]
        direction LR
        p["Plan"] --> b1["multiples of 3<br>33"]
        p --> b2["multiples of 5<br>20"]
        p --> b3["multiples of 15<br>6"]
        b1 --> b4["33 + 20 − 6<br>47"]
        b2 --> b4
        b3 --> b4
    end
    ONE ~~~ TWO
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class p blue
    class a1,a2,a3,b1,b2,b3 orange
    class a4,b4 green
```

**How it learns.** Take long solutions from a strong model. Ask another model to mark which steps depend on which, and rewrite them as "plan, then do these at once". Train a small model on the rewritten solutions.

- ✅ Less waiting: 15% fewer tokens to wait for on average, and 39% fewer on long problems.
- ✅ A little more accurate: 92.5%, against 91.0% for the same model trained on the same solutions without the parallel format.
- ❌ It saves waiting, not work: the total number of tokens goes up.
- ❌ On short problems there's nothing to gain.

### SWiRL: practise every step

Suppose the student has a calculator. A full solution is now a chain of tool calls:

| Step | Student does | Tool answers |
|---|---|---|
| 1 | `100 // 3` | 33 |
| 2 | `100 // 5` | 20 |
| 3 | `100 // 15` | 6 |
| 4 | answer: 33 + 20 − 6 = 47 | |

One mark at the end would say "right" or "wrong", but not *which step* to change. So SWiRL marks every step:
1. **Record** many such chains once, with the tools really running.
2. **Practise one step at a time.** Show the student the recorded steps 1 and 2, and ask for step 3.
3. **Mark that step.** A judge model scores `100 // 15` high, and "answer: 53" low. That score is the reward.

No tool runs during practice, so training is fast and can't break because a tool is down.

- ✅ **The skill transfers.** Trained only on maths with a calculator, the model also got better at questions that need a search engine: from 65% to 71%. It had learned how to work in steps, not just how to calculate.
- ✅ For this kind of training, good steps mattered more than a right final answer. A sensible chain that ends wrong still teaches something.
- ❌ The judge is the only teacher, so its mistakes become the student's habits.

> **Keep this:** long tasks need feedback at every step, not only at the end. It's Lecture 3's step grader, now used on actions.

**Next question:** LATS left the student unchanged, while SPRINT and SWiRL trained it. What does training do, and where does it stop working?

---

## Lecture 6: closing the loop

[Watch](https://www.youtube.com/watch?v=yVnmHSAy3ck)

In Homework 1 we made 16 tries, picked one, and threw the rest away. Lecture 6 keeps them:

```mermaid
flowchart LR
    M["Student"] --> S["Make 16 tries"]
    S --> V["Check them"]
    V --> T["Train on<br>what worked"]
    T --> M
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class M,S blue
    class V orange
    class T green
```

The lecturer says that if you remember only one thing, it should be this loop. It's called **train-time scaling**, and it works where answers can be checked, as in maths and code.

To see when it works, we need an easier and a harder problem beside ours (the counts of right tries are made up):

| | Problem | Right answer | Right tries, of 16 |
|---|---|---|---|
| **Easy** | numbers from 1 to 100 divisible by 5 | 20 | 16 |
| **Ours** | numbers from 1 to 100 divisible by 3 or 5 | 47 | 4 |
| **Hard** | numbers from 1 to 1000 divisible by 3, 5 or 7 | 543 | 0 |

### STaR: study your own right solutions

1. **Ours:** keep the 4 solutions that reach 47, drop the other 12, and train on the 4.
2. **Hard:** there is nothing to keep. So give a hint, "the answer is 543", and ask for a solution that gets there. If it does, train on it *with the hint removed*. This is called *rationalization*.
3. Repeat with the improved student.

- ✅ Simple: it needs only ordinary fine-tuning and a few worked examples to start from.
- ✅ On everyday-knowledge questions a small model reached 72.5%. The same model trained on the answers alone got 60%, and a model 30 times larger got 73%.
- ❌ It throws away every wrong try, so it never learns what *not* to do.
- ❌ A right answer can come from wrong reasoning, and STaR would study it anyway.
- ❌ After some rounds it stops improving.

### GRPO: compare each try with its group

GRPO also learns from the wrong tries. Each try gets a reward, 1 for right and 0 for wrong, and is then compared with the average of its group:

advantage = (reward − group average) / spread of the group

**Our problem:** 4 right out of 16, so the average is 0.25 and the spread (standard deviation) is 0.433.

| Try | Reward | Advantage | Effect |
|---|---|---|---|
| each of the 4 that said 47 | 1 | (1 − 0.25) / 0.433 = **+1.73** | made more likely |
| each of the 12 others | 0 | (0 − 0.25) / 0.433 = **−0.58** | made less likely |

**The easy and the hard problem teach nothing.** If all 16 are right, or all 16 wrong, every try equals the average and every advantage is 0. The student learns only from problems it *sometimes* gets right.

- ✅ It needs less memory than PPO, the older method. PPO trains a second model, the *critic*, to guess how good a try should be. GRPO uses the group average instead.
- ✅ It raised DeepSeekMath, a 7B model, from 46.8% to 51.7% on a maths benchmark.
- ❌ It needs a student that is already decent. DeepSeekMath first studied code and a huge collection of maths web pages.

**You have built this.** In [train_grpo.py](../../15.%20Build%20LLM%20From%20Scratch/part_9/train_grpo.py#L289), line 289 takes the group's average reward and line 293 subtracts it from each reward. One small difference: your code divides by the spread of the whole batch, not of a single group.

### DAPO: keep long training stable

On very long solutions plain GRPO gets stuck. DAPO adds four repairs:

| What goes wrong | Example | Repair |
|---|---|---|
| **The student stops exploring.** A rare good idea may grow only a little per update. | "…but 15 is in both lists" has a 1% chance. One update may lift it to at most 1.2%. | allow bigger steps *up*: 1.28% |
| **Wasted groups** | the easy and the hard problem give zero advantage | drop them, and draw more problems like ours |
| **Long rambling solutions get off lightly** | in a 4,000-token ramble, each token counts far less than in a short solution | every token counts the same |
| **Cut-off solutions** | a good solution that runs out of room is marked wrong | leave those out, and apply a growing penalty for length |

You met the last one yourself: in HW1, 13 of the 14 wrong one-try answers had run out of room.

Together the repairs took the same 32B model from **30 to 50** on AIME, HW1's exam (the 2024 edition).

**What to watch during such training:** not only the loss. Also the length of the solutions, how varied they are, and how many problems are already solved every time.

### What training changed, and what it didn't

Suppose that after training the student gets our problem right 11 times out of 16 (made up):

| | Before | After |
|---|---|---|
| Ours: one try is right | 25% | 69% |
| Ours: the vote hands in | 53 ✗ | **47 ✓** |
| Ours: at least one of 16 is right | yes | yes |
| Hard: at least one of 16 is right | no | **still no** |

This is the main finding of Lecture 6. The student became **more consistent, not fundamentally smarter**: it gets right more often what it could already sometimes do. Problems it could never solve mostly stay unsolved.

> **Keep this:** training on your own tries turns "sometimes right" into "usually right". It needs a good checker, and problems of the right difficulty.

### Which recipe?

| Recipe | Use it when |
|---|---|
| **STaR** | you have a few worked examples and no RL setup |
| **GRPO** | you have checkable answers, a decent model and few GPUs |
| **DAPO** | solutions are very long and problems are very hard |
| **Copy a stronger model** (*distillation*) | a stronger model exists. It is often the quickest way to improve a small one |

---

## The whole journey of one problem

| Lecture | What we did with it | Result |
|---|---|---|
| 1 | tried once | 47, one time in four |
| 2 | tried 16 times and voted | 53 ✗ |
| 2 | tried 16 times with a checker | 47 ✓ |
| 3 | graded every line | found the bad line in 53 |
| 4 | wrote a program, ran it, read the error | 47 ✓ |
| 5 | searched several paths (LATS) | the rarely tried path gave 47 ✓ |
| 5 | did the three counts at once (SPRINT) | 47 ✓, with less waiting |
| 5 | practised every tool call (SWiRL) | a student that plans its steps |
| 6 | trained on the group of 16 (GRPO) | 47 most of the time |

## Which method when?

```mermaid
flowchart TD
    S["What do you want?"] -->|a better answer now| Q1{"Can a machine<br>check the answer?"}
    Q1 -->|yes| R1["Many tries + checker<br>for code: run, read the error, fix"]
    Q1 -->|no| R2["Many tries + a grader or judge<br>vote only as a baseline"]
    S -->|facts or actions| Q2{"Many calls affordable,<br>and steps can be undone?"}
    Q2 -->|yes| R3["Search a tree: LATS"]
    Q2 -->|no| R4["One path: ReAct"]
    S -->|a better student| Q3{"Can you check<br>its answers?"}
    Q3 -->|no| R5["Build a grader first: L3"]
    Q3 -->|yes| R6["STaR, GRPO or DAPO"]
    classDef q fill:#fff3c4,stroke:#b38600,color:#000
    classDef r fill:#d4edda,stroke:#28a745,color:#000
    class S,Q1,Q2,Q3 q
    class R1,R2,R3,R4,R5,R6 r
```

---

## Where you will use this

**Homework 2: code problems.** The checker is a set of unit tests, as in Lecture 4's program.
- One try, then several tries per problem: pass@1 and pass@k.
- A model that judges code without running it: Lecture 3's LLM judge.
- Tests written by the model itself. How good is a checker that the model made up?
- What happened in our run: the [HW2 walkthrough](hw2_walkthrough.md).

**Homework 3: an agent with tools** (web search, stock prices, a calculator, weather).

| What you build | Idea |
|---|---|
| the model picks the right tool | agents, L1 |
| split a question into independent parts and ask them all | SPRINT, done with prompts |
| three models answer and one merges | fusion, L2 |
| ask, read, ask again, up to 4 rounds | ReAct (L4) and SWiRL (L5), without training |

**CS336 Assignment 5** trains a model with GRPO on real maths problems.

**Still open, according to the lecturers:** how to learn from failures instead of dropping them, how to make a model solve problems it never could, and what to use as a checker outside maths and code.

---

## Words used here

Part 1 has the rest.

| Word | Meaning |
|---|---|
| exploration, exploitation | trying what you know little about, against using what looks best |
| SFT (supervised fine-tuning) | training the model to copy given examples |
| synthetic data | training data written by a model |
| rationalization | writing a solution backwards from a known answer |
| policy | in RL, the model being trained |
| advantage | how much better a try did than expected |
| clipping | a limit on how far one update may move a probability |
| entropy | how varied the model's choices are; too low means it stopped exploring |
| maj@k | whether the vote over k tries is right (HW1 §2) |
| distillation | training a model on a stronger model's answers |

## Where to watch, and what to read

| Lecture | Topics and times | Papers |
|---|---|---|
| L5 | LATS 0:02–0:23 · SPRINT 0:24–0:50 · SWiRL 0:50–1:13 | [LATS](https://arxiv.org/abs/2310.04406) · [SPRINT](https://arxiv.org/abs/2506.05745) · [SWiRL](https://arxiv.org/abs/2504.04736) · also on the list: [ADaPT](https://arxiv.org/abs/2311.05772) · [AB-MCTS](https://arxiv.org/abs/2503.04412) |
| L6 | the loop 0:03–0:15 · STaR 0:16–0:40 · GRPO 0:40–0:52 · DAPO 0:52–1:01 · which recipe, limits 1:01–1:12 | [STaR](https://arxiv.org/abs/2203.14465) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) |
