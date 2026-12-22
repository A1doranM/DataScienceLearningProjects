# CS329A lectures 1–4: many tries, good feedback

**Part 1.** The next parts continue with the same example: [Part 2, lectures 5–6](lectures_05-06_planning_and_rl.md), and [Part 3, sessions 8, 17 and 20](lectures_08_17_20_search_evaluation_future.md).

**The picture for all six lectures:** the model is a student sitting an exam. The student makes tries, something gives feedback on them, and the feedback is used in one of two ways:
- **now**, to hand in a better answer (the *inner loop*);
- **later**, to train a better student (the *outer loop*).

```mermaid
flowchart LR
    Q["Exam question"] --> G["Make tries<br>L1, L2, L5"]
    G --> F["Get feedback<br>L3, L4"]
    F --> A["Hand in a<br>better answer"]
    F -.->|outer loop, L6| M["Train a<br>better student"]
    M -.-> G
    classDef yellow fill:#fff3c4,stroke:#b38600,color:#000
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class Q yellow
    class G blue
    class F orange
    class A,M green
```

---

## The problem we follow

> **How many whole numbers from 1 to 100 are divisible by 3 or 5?**

| Step | Work | Result |
|---|---|---|
| 1 | count the multiples of 3 | 33 |
| 2 | count the multiples of 5 | 20 |
| 3 | count the numbers in both lists (multiples of 15) | 6 |
| 4 | 33 + 20 − 6 | **47** |

The trap is step 3. Numbers such as 15 and 30 are in both lists, so they get counted twice.

Our student tries **16 times**. The maths is real; how often each answer appears is made up.

| Answer | Tries | What happened |
|---|---|---|
| 53 | 6 | forgot the numbers counted twice |
| **47** | **4** | **right** |
| 41 | 3 | subtracted them twice |
| 59, 33, 20 | 1 each | added them instead; stopped after step 1; counted only the 5s |

Keep this table in mind. Every method below gets these same 16 tries.

---

## Lecture 1: why spend effort while answering?

[Watch](https://www.youtube.com/watch?v=6YnLB0XbTnI)

**How a chatbot is made.** Three steps, all before you ask anything:
1. *Pre-training:* read a huge amount of text and learn to predict the next token (piece of a word).
2. *Fine-tuning:* study good questions with good answers, and learn to follow instructions.
3. *RLHF:* people compare answers, a *reward model* learns their taste, and the chatbot is trained to score well with it.

Bigger models still get better, but the gains are starting to level off. So the course looks at a second source of gains: **effort spent while answering**.

**Two ways to spend it**

| | What the student does | What it improves |
|---|---|---|
| **Think longer** | one long try: show the steps, check them, go back | **pass@1**: the chance that a single try is right |
| **Try many times** | 16 separate tries | **coverage** (pass@k): the chance that *at least one* of k tries is right |

- *Our problem:* pass@1 is 4 out of 16 = **25%**. Coverage is **yes**: 47 is in the pile.
- Showing the steps is called *chain of thought*. A model *trained* to check itself and go back is a *reasoning model*.

**Agents.** An agent gets a goal, works out what the user really wants, plans, acts (searches, runs code), reads the result, and corrects itself until it is done. Many products use a simpler version: a person fixes the order of the steps, and the model fills in each one.

**"Self-improving" means two things in this course:** a model that corrects itself while it answers, and a model that is trained on its own checked answers. The second one is the subject of Lecture 6.

> **Keep this:** trying many times raises coverage. Only training, or longer thinking, raises pass@1.

**Next question:** the right answer is in the pile. How do we find it?

---

## Lecture 2: many tries, but which one do you hand in?

[Watch](https://www.youtube.com/watch?v=-Ggc37xLj_Y)

With enough tries, a right answer nearly always turns up. If each try is right 25% of the time, the chance that 16 tries *all* fail is 0.75¹⁶, about 1%. In the lecture's experiments coverage kept rising all the way to 10,000 tries.

But being in the pile isn't the same as being handed in. That distance is the **generation–verification gap**.

```mermaid
flowchart LR
    P["16 tries<br>53 ×6 · 47 ×4 · 41 ×3 · others"] --> V["Vote"] --> X["53 ✗"]
    P --> C["Automatic checker"] --> Y["47 ✓"]
    P --> F["Fuse the drafts"] --> Z["probably 47"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    classDef red fill:#f8d7da,stroke:#a71d2a,color:#000
    class P blue
    class V,C,F orange
    class X red
    class Y,Z green
```

### Vote: hand in the most common answer
- *Our problem:* 53 has six votes, 47 has four. The vote hands in **53, wrong**.
- ✅ Free: no grader, no training.
- ❌ It stops improving after about 10–50 tries. When many tries share one mistake, the mistake wins.

### Automatic checker: test every try
- *Our problem:* a checker that can tell right from wrong picks out **47**.
- ✅ The best case: every extra try helps.
- ❌ It exists only where a machine can check the answer, such as code with unit tests, or formal proofs.

### Fuse: read all the drafts and write a new answer
- *Our problem:* the model sees 53, 47 and 41 side by side, notices that they disagree about the numbers counted twice, works that part out again, and writes **47**.
- ✅ It can use good parts from several drafts. On open-ended questions it even beat picking the best single draft.
- ❌ It can also mix a right draft into a wrong answer.
- *Archon* is a system that stacks such calls (write, criticise, rank, fuse) and searches for the best stack. It beat stronger single models, but it uses many calls where they use one.

### Revise: improve one draft instead of writing many
- *Our problem:* the student rereads the 53 draft, spots that 15 was counted twice, and corrects it to 47.
- Many tries run side by side. Revisions run one after another, so you wait longer.

**Which to use depends on how hard the problem is.** On easier problems, revising was the best use of effort. On the hardest ones, a bigger model still beat a small model working harder.

> **Keep this:** producing a right answer is often the easy part. Choosing it is the hard part.

**Next question:** most problems have no automatic checker. Can we build one?

---

## Lecture 3: building a grader

[Watch](https://www.youtube.com/watch?v=p7TdPUcPoik)

Four kinds of grader, all reading the same 16 tries.

### Outcome grader: reads the finished paper, gives one score
- **How it learns:** take problems with known answers, collect many solutions, mark each one right or wrong by its final answer, and train a model to predict that mark. After that it works without the answer key.
- *Our problem:* it can pick **47** although 53 is more common, because it scores each paper on its own.
- ❌ It can be fooled. In one well-known study accuracy rose up to about 400 tries and *fell* at 800: the more papers you show it, the more likely one wrong paper looks perfect.
- ❌ It can't see a right answer reached by wrong reasoning.

### Step grader: marks every line
- The score of a paper is the product of its line scores, so one bad line sinks it.

| Solution | Line scores (made up) | Product |
|---|---|---|
| "33, then 20, so 33 + 20 = **53**" | 0.98 × 0.98 × 0.10 | **0.10** |
| "33, then 20, 6 are in both, so **47**" | 0.98 × 0.98 × 0.95 × 0.97 | **0.89** |

- ✅ It finds *where* a solution went wrong, and copes best with new kinds of problems.
- ✅ It can judge half a solution. So it can steer the writing: suggest four next lines, keep the best two, continue (*beam search*).
- ❌ It needs a label for every line. One project paid people for 800,000 of them.
- **Labels without people (*Math-Shepherd*):** stop after a line and let the model finish the solution a few times. If 2 of 3 finishes reach 47, the line scores 2/3.

### LLM judge: just ask a model
- *Our problem:* "Here are 16 solutions. Which one is right?"
- ✅ No training, and it works on anything.
- ❌ It is overconfident, and it prefers solutions written in its own style.

### A panel of graders (*Weaver*)
- Ask several weak graders, and give the reliable ones more weight.
- *Our problem:* grader A says 47 and is usually right (90%). Graders B and C say 53 and are barely better than a coin (55% and 60%). A plain vote says 53. A weighted vote says **47**.
- ✅ Small models with such a panel matched much larger models that only voted.
- ❌ Every grader has to read every try, so it costs more. A small model trained to copy the panel removes most of that cost.

**A warning for later.** Using a grader to *pick* is fairly safe, because the student doesn't change. *Training* the student to please the grader is riskier: the student may learn to trick it. This is called **reward hacking**.

> **Keep this:** everything after this lecture is only as good as its feedback.

**Next question:** where else can feedback come from?

---

## Lecture 4: feedback from tools, code and rules

[Watch](https://www.youtube.com/watch?v=Lxh9RF5S-K0)

### Tools (*ReAct*): think, act, read, repeat
- *Our problem:*
  - **Think:** "I should count, not guess."
  - **Act:** run a small program that counts.
  - **Read:** `47`.
  - **Think:** "Done." Hand in 47.
- The same loop with a search engine answers questions about facts.
- ✅ The answer rests on something real instead of memory, and you can read how it got there.
- ❌ Tools can be wrong too, and small errors add up over long tasks.

### Running code (*RLEF*): write, test, read the error, fix
*Our problem, as a program.* The public test says: from 1 to 15 the answer is 7.

```python
def count(n):
    return n // 3 + n // 5             # count(15) gives 8, the test wants 7

def count(n):
    return n // 3 + n // 5 - n // 15   # count(15) gives 7, and count(100) gives 47
```

```mermaid
flowchart LR
    W["Write the program"] --> T{"Public test:<br>count 15 = 7?"}
    T -->|"no, got 8"| E["Read the error"]
    E --> W
    T -->|yes| H["Hidden test:<br>count 100 = 47?"]
    H --> R["Reward:<br>right or wrong"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class W blue
    class T,E orange
    class H,R green
```

- The hidden test is never shown to the student, so memorising answers doesn't help.
- **The surprise:** ordinary models gained little from reading the error. They got good at it only after being *trained* on this loop. Using feedback is a skill.

### A rulebook (*Constitutional AI*): criticise and rewrite by written rules
- People write a short list of principles instead of labelling thousands of answers.
- *Our problem:* with the rule "check that nothing is counted twice", the model criticises its own 53, rewrites it to 47, and is then trained on the rewrite. (The real project used rules about harmless behaviour, not maths.)
- In a second stage, an AI compares answers using the rules, and its choices become the reward for training.
- ✅ Far fewer human labels.
- ❌ A model is a lenient judge of its own work, and more harmless answers were often a little less helpful.

> **Keep this:** the more the feedback comes from outside the model, the more you can trust it. From strongest to weakest: tests, trained graders, the model's own opinion.

---

## Our problem so far

| Method | Lecture | Hands in | Why |
|---|---|---|---|
| One try | 1 | 47, one time in four | luck of the draw |
| Vote | 2 | **53 ✗** | the common mistake wins |
| Automatic checker | 2 | 47 ✓ | it recognises the right one |
| Fuse | 2 | probably 47 | works out the part the drafts disagree on |
| Outcome grader | 3 | probably 47 | scores each paper on its own |
| Step grader | 3 | probably 47 | sees the bad line in 53 |
| Weighted panel | 3 | 47 ✓ | the reliable grader counts more |
| Tools | 4 | 47 ✓ | counts instead of guessing |
| Run the code | 4 | 47 ✓ | the small test exposes the mistake |

---

## Where you used this: Homework 1

The full story is in the [HW1 walkthrough](hw1_walkthrough.md). Every score is out of 30 problems.

| HW1 | Idea | Result |
|---|---|---|
| §1 one try | pass@1 | 16 |
| §2 vote over 16 tries | voting | 21 |
| §3 a judge reads 16 tries | LLM judge and fusion in one call | **26** |
| §4 criticise, then rewrite | revising with feedback | 23, but a rewrite without criticism did almost as well |

The §4 result fits Lecture 4: a model that wasn't trained to use feedback gains little from it.

---

## What comes next

Two things are still missing:
1. **Longer tasks.** Our problem takes four steps. Real tasks take dozens, with choices at each one. → Lecture 5
2. **A better student.** After all this work, the student still gets 47 only one time in four. → Lecture 6

Continue with [Part 2: lectures 5–6](lectures_05-06_planning_and_rl.md).

---

## Words used here

| Word | Meaning |
|---|---|
| pass@1 | the chance that one try is right |
| coverage, pass@k | whether at least one of k tries is right |
| verifier, grader | anything that judges an answer |
| ORM, PRM | the papers' names for the outcome grader and the step grader (outcome / process *reward model*) |
| self-consistency | another name for voting |
| test-time compute | effort spent while answering, without changing the model |
| RL (reinforcement learning) | training by reward: make what scored well more likely |
| reward hacking | pleasing the grader instead of being right |

## Where to watch, and what to read

| Lecture | Topics and times | Papers |
|---|---|---|
| L1 | making a chatbot 0:02–0:19 · many tries 0:20–0:28 · reasoning models 0:29–0:37 · agents 0:41–0:57 | none |
| L2 | many tries and coverage 0:01–0:14 · the gap and voting 0:14–0:18 · revising, step-guided search, difficulty 0:26–0:43 · Archon 0:45–1:02 | [Large Language Monkeys](https://arxiv.org/abs/2407.21787) · [its power laws](https://arxiv.org/abs/2502.17578) · [Archon](https://arxiv.org/abs/2409.15254) · [Scaling test-time compute](https://arxiv.org/abs/2408.03314) |
| L3 | outcome grader 0:03–0:20 · step grader 0:22–0:36 · Math-Shepherd 0:38–0:48 · judges and Weaver 0:51–1:06 | [Training Verifiers](https://arxiv.org/abs/2110.14168) · [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) · [Math-Shepherd](https://arxiv.org/abs/2312.08935) · [Weaver](https://arxiv.org/abs/2506.18203) |
| L4 | ReAct 0:02–0:24 · RLEF 0:28–0:44 · Constitutional AI 0:47–1:00 | [ReAct](https://arxiv.org/abs/2210.03629) · [RLEF](https://arxiv.org/abs/2410.02089) · [Constitutional AI](https://arxiv.org/abs/2212.08073) |
