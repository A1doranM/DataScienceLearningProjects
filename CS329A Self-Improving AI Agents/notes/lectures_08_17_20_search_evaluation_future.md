# CS329A sessions 8, 17 and 20: searching, testing, what's next

**Part 3.** It continues [Part 2: lectures 5–6](lectures_05-06_planning_and_rl.md), with the same problem:

> **How many whole numbers from 1 to 100 are divisible by 3 or 5?**
> 33 + 20 − 6 = **47**. The usual mistake is **53**: it counts 15, 30, 45… twice.

| Session | Question |
|---|---|
| 8 | How do you find a right answer in a big pile, or on the web? |
| 17 | How good are agents at real work? |
| 20 | What stops a model from improving itself further? |

---

## Session 8: finding the right answer

**Watch** [video Part 7](https://www.youtube.com/watch?v=Uni9dqyuuDM): [AlphaCode 0:01](https://www.youtube.com/watch?v=Uni9dqyuuDM&t=71s) · [AlphaCode 2 0:24](https://www.youtube.com/watch?v=Uni9dqyuuDM&t=1485s) · [Search-o1 0:46](https://www.youtube.com/watch?v=Uni9dqyuuDM&t=2793s)

**Papers:** [AlphaCode](https://arxiv.org/abs/2203.07814) · [AlphaCode 2](https://storage.googleapis.com/deepmind-media/AlphaCode2/AlphaCode2_Tech_Report.pdf) · [Search-o1](https://arxiv.org/abs/2501.05366)

### In a big pile of programs (*AlphaCode*)

In a programming contest, a model can write a million programs for one problem, but it may hand in only 10. Which 10?

Take our problem as a contest task: write `count(n)`, which counts the numbers from 1 to n that are divisible by 3 or 5. The task gives one example: `count(15)` is 7. Here are five of the model's programs:

| Program | `count(15)` | `count(30)`, `count(100)` | Group |
|---|---|---|---|
| `n//3 + n//5` | 8 ✗ | | out |
| `n//3 + n//5 - n//15` | 7 | 14, 47 | A |
| a loop that checks every number | 7 | 14, 47 | A |
| `n//3 + n//5 - 1` | 7 | 15, 52 | B |
| `n//2` | 7 | 15, 50 | C |

1. **Filter.** Run every program on the example. The usual mistake gives 8, so it's out.
2. **Group.** Four programs passed, but two of them only by luck. Run the four on new inputs, such as 30 and 100, and group the programs that give the same results. You don't need to know the right results for this, because you only compare the programs with each other.
3. **Hand in one program per group**, starting with the biggest group. Right programs all behave the same, while wrong ones are wrong in different ways, so the biggest group is the best bet.

In Lecture 2 a plain vote picked 53, the most common mistake. Here the example removes that mistake before the groups are counted.

**AlphaCode 2** kept these steps and changed three things:
- it starts from a strong ready-made model (Gemini Pro);
- several versions of that model write the programs, so the pile is more varied;
- a second model scores the programs and picks the best one in each group.

With a million programs per problem it solved 43% of the contest problems, where the first AlphaCode solved 25%. With only about 100 programs it already matched the first AlphaCode's million. So a better model and a better choice helped more than extra tries.

[HW2 §2](hw2_walkthrough.md) was a small version of this: three tries, and a judge that picks one.

### On the web (*Search-o1*)

Some questions can't be solved by trying more often, because a fact is missing:

> King Kong climbs a building in the 1933 film. It has N floors. How many numbers from 1 to N are divisible by 3 or 5?

The building is the Empire State Building. It has 102 floors, so the answer is 34 + 20 − 6 = **48**.

There are four ways to handle a missing fact. What each one does on our question is made up. The last column is real: the same model on GPQA, a test of hard science questions.

| Way | On our question | Answer | GPQA |
|---|---|---|---|
| Only think | "perhaps 100 floors" | 47 ✗ | 58.1% |
| Search once, at the start (*RAG*) | finds pages about the film, which don't mention floors, and guesses 100 | 47 ✗ | 58.6% |
| Search whenever unsure, paste in whole pages (*agentic RAG*) | finds a long page about the building, and picks up the 86th-floor viewing deck | 40 ✗ | 61.6% |
| Search whenever unsure, keep short notes (*Search-o1*) | notes "Empire State Building", then "102 floors" | **48 ✓** | 63.6% |

One search at the start isn't enough, because the second search depends on the first. You can't look up the floors before you know the building.

**How Search-o1 works:**
1. The model thinks until it isn't sure of something. A typical sign is the word "perhaps".
2. It writes a search query.
3. A separate step reads the pages and writes down only what the question needs: "102 floors".
4. The note goes into the model's thinking, and it continues until the next doubt.

All of this is done with prompts, without training. "Perhaps" came up half as often: 16 times per question instead of 30.

**Weak point:** the model has to notice that it doesn't know. Models tend to be too sure of themselves. The lecturer's example is a model that is right 50% of the time and says it's 80% sure.

You will build this loop in HW3: ask, read, ask again.

---

## Session 17: how good are agents at real work?

**Watch** [video Part 8](https://www.youtube.com/watch?v=8JAqLnTaZu4): [METR 0:04](https://www.youtube.com/watch?v=8JAqLnTaZu4&t=272s) · [GDPval 0:27](https://www.youtube.com/watch?v=8JAqLnTaZu4&t=1673s) · [DeepScholar-Bench 0:51](https://www.youtube.com/watch?v=8JAqLnTaZu4&t=3094s) · [all three together 1:01](https://www.youtube.com/watch?v=8JAqLnTaZu4&t=3663s)

**Papers:** [METR](https://arxiv.org/abs/2503.14499) · [GDPval](https://arxiv.org/abs/2510.04374) · [DeepScholar-Bench](https://arxiv.org/abs/2508.20033)

An agent works for a while, uses tools, and hands in a finished piece of work. A short question with one right answer can't test that. The lecture shows three tests that can. The results are from 2025.

| Test | What it asks | Best result |
|---|---|---|
| METR | How long a task can it finish? | 1-hour tasks, half of the time |
| GDPval | Is the work as good as a professional's? | yes, 48% of the time |
| DeepScholar-Bench | Can it write a report with the right sources? | 31 points out of 100 |

### How long a task? (*METR*)

The length of a task is the time a skilled person needs for it. METR took 170 tasks, from picking the shell script out of four files (3 seconds) to speeding up a program with custom GPU code (8 hours). They timed people on them, and then let models try each task several times.

The longer the task, the less often a model finishes it. This is Claude 3.7 Sonnet, from early 2025. The bold values are the paper's, and the other two come from the curve through them.

| The task takes a person | The model finishes it |
|---|---|
| 1 minute | 98% of the time |
| 15 minutes | **80%** |
| 1 hour | **50%** |
| 8 hours | 11% |

The length at 50% is called the *time horizon*. It doubles about every 7 months: 2 seconds for GPT-2 in 2019, 1 hour in early 2025. If this continues, models will finish month-long tasks at some point between 2028 and 2031.

But 50% is a coin flip, so a person still has to check everything. If you need 80%, the same model can only take tasks of 15 minutes.

**Why agents fail:** a bad plan or the wrong tool, a mistake in the reasoning, giving up too early, or repeating an action that has already failed.

### Is the work good enough? (*GDPval*)

OpenAI collected 1,320 real tasks from 44 jobs: a sales brochure for a house, a nurse's report, a check of purchase orders for wrong prices. A task takes a professional about 7 hours on average. Then another professional compares two results, one from a person and one from a model, without knowing which is which.

| Model | Judged as good as the person's, or better |
|---|---|
| GPT-4o (2024) | 12% |
| GPT-5 (2025) | 39% |
| Claude Opus 4.1 (2025) | 48% |

- **Why models lose:** most often they don't follow all the instructions, for example they ignore an attached file. GPT-5 lost mainly on formatting.
- **What the test leaves out:** every task comes with a full description. In a real job you first have to find out what needs to be done. When parts of the description were removed, the model did worse.
- **What already pays off:** let the model try, check its work, and do the task yourself only if it keeps failing. With GPT-5 the paper estimates this as 1.4 times faster and 1.6 times cheaper than a professional alone.

### Are the sources right? (*DeepScholar-Bench*)

Here the agent writes the *related work* section of a new research paper: it finds the earlier papers that matter and says what they showed. That's the King Kong question with dozens of facts instead of two. Three things are marked:

| What is marked | On the King Kong question |
|---|---|
| **Sources:** did it find the important ones? | a page about the building itself |
| **Key facts:** are they in the text? | "102 floors" |
| **Proof:** does the cited page really say so? | open the link and look for 102 |

No system got more than 31 points out of 100. (The lecture says 19, from the first version of the paper.) The reports read well, so the gaps are easy to miss. Even a system that was handed exactly the right papers put only about half of the key facts into its text.

### The three together

Models finish longer and longer tasks, but finishing a task doesn't make the result good, and a well-written report can still be wrong. So before you give an agent a job, ask all three questions.

---

## Session 20: what's next

**Watch** [video Part 9](https://www.youtube.com/watch?v=AyO6wyu4DEg): [① tries 0:06](https://www.youtube.com/watch?v=AyO6wyu4DEg&t=411s) · [② checker 0:14](https://www.youtube.com/watch?v=AyO6wyu4DEg&t=887s) · [③ problems 0:23](https://www.youtube.com/watch?v=AyO6wyu4DEg&t=1394s) · [energy 0:40](https://www.youtube.com/watch?v=AyO6wyu4DEg&t=2428s) · [open questions 0:52](https://www.youtube.com/watch?v=AyO6wyu4DEg&t=3132s)

**Papers:** ① [Multiagent finetuning](https://arxiv.org/abs/2501.05707) · ② [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570) · ③ [Absolute Zero](https://arxiv.org/abs/2505.03335) · [Intelligence per watt](https://arxiv.org/abs/2511.07885)

Lecture 6 trained the student on its own tries, in a loop. After some rounds the loop stops helping. This lecture shows three places where it gets stuck, with one paper for each:

```mermaid
flowchart LR
    T["Tries<br>① all look the same"] --> C["Check<br>② the checker is wrong"]
    C --> R["Train on<br>what worked"]
    R --> P["New problems<br>③ nobody writes them"]
    P -.-> T
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    classDef yellow fill:#fff3c4,stroke:#b38600,color:#000
    class T blue
    class C orange
    class R green
    class P yellow
```

### ① The tries all look the same (*multiagent finetuning*)

A model trained on its own solutions soon writes the same solution every time, and then it has nothing new to learn from.

The repair is to use several copies of the model. Each one solves the problem, reads what the others wrote, and answers again. Then they vote.

| Copy | First answer | After reading the others |
|---|---|---|
| A adds the two counts | 53 | **47** |
| B writes a program | 47 | 47 |
| C lists the numbers | 47 | 47 |

The vote says 47, and that is used as the right answer, so no answer key is needed. Then the copies are trained on different things. Some learn to write solutions, from first answers that agree with the vote. Others learn to correct, from discussions that end at the right answer, like A's. This keeps the copies different from each other.

On maths problems, a small model (Phi-3) kept improving for all five rounds, from 59% to 66%. A single copy trained on its own answers stopped improving after one round, and then got worse.

**Weak point:** if most copies say 53, they all learn 53.

### ② The checker is wrong (*DeepSeekMath-V2*)

Lecture 3 warned that a right answer can come from wrong reasoning. In a proof only the reasoning counts, so someone has to read it. A model can do that: it lists the errors it finds and gives 0, 0.5 or 1 point. But sometimes it invents an error:

| Who | Says |
|---|---|
| Student | "33 + 20 − 6 = 47. I subtract 6 because those numbers are in both lists." |
| Checker | "0.5 points: 15 is counted twice." |
| Checker of the checker | "That error isn't there. The − 6 already fixes it." |

The third role is called the *meta-verifier*. It asks two questions: is the reported error really there, and does it justify the score? It learned this from examples marked by experts.

A model trained this way can check its own proofs and repair them. On hard olympiad problems, the average score of a proof rose from 0.15 to 0.27 when the model could check and rewrite it up to 7 times. Picking its best of 32 proofs gave 0.42.

### ③ Nobody writes new problems (*Absolute Zero*)

Training needs problems that are neither too easy nor too hard, and people can't write enough of them. Here the model writes the problems itself and then solves them.

For writing a problem it gets 0 points if no try solves it. Otherwise it gets 1 minus the share of tries that solve it. With the three problems from Lecture 6:

| Problem | Right tries, of 16 | Points for writing it |
|---|---|---|
| **Easy:** divisible by 5, up to 100 | 16 | 1 − 16/16 = 0 |
| **Ours** | 4 | 1 − 4/16 = **0.75** |
| **Hard:** divisible by 3, 5 or 7, up to 1000 | 0 | 0 |

So it pays to write problems that the solver *sometimes* gets right. Those are also the only ones GRPO learns from.

All problems are about small programs, so a computer can check every answer. There are three kinds:

| Given | Find | With our `count` |
|---|---|---|
| program and input | the output | `count(15)` is ? → 7 |
| program and output | an input | `count(?)` is 7 → 15, 16 or 17 |
| inputs and outputs | the program | 15 → 7, 30 → 14, 100 → 47: write `count` |

No person wrote a single training problem, and the model still did as well on code as models trained on human-made problems. It practised only on code, but its maths scores rose too, by 11 to 15 points.

### The bill: energy (*intelligence per watt*)

More tries and longer thinking need more computers and more electricity, and today almost all of it runs in data centres. A paper by one of the lecturers asks how much could run on your laptop. It measures the share of right answers per watt of power.

- On a million real chat and reasoning questions, small models did as well as the best big ones 88.7% of the time, if each question goes to the small model that suits it best.
- From 2023 to 2025, right answers per watt grew 5.3 times: 3.1 times from better models and 1.7 times from better chips.
- For the same model, a laptop chip still gives about 1.5 times less per watt than a data-centre chip.

The lecturers expect a mix: easy questions stay on the laptop, hard ones go to the data centre.

### Questions still open

- Does training on things we can check (maths, code) also help with things we can't, such as writing?
- What do you do when one check takes days, as in chemistry or chip design? You can train a model to predict the result, but its predictions can be wrong.
- How can a model learn while it works, instead of in separate training rounds (*continual learning*)? The lecturers' rule of thumb: a new fact can go into a database that the model reads, but a new skill has to go into the model itself.
