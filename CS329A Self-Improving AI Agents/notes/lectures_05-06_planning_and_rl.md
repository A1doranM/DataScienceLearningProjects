# CS329A · Lectures 5–6 — Planning, multi-step reasoning and train-time RL, end to end

A map of Lectures 5 and 6 of Stanford CS329A *Self-Improving AI Agents* (Autumn 2025): every method they cover, how it works, its pros and cons, and where the homeworks use it. It continues [the Lectures 1–4 guide](lectures_01-04_agent_architectures.md) and keeps its family letters A–G, so each new method takes the next free number in its family.

**How to read it**
- **L5 [0:16:35]** means Lecture 5, 16 min 35 s into the video. Every lecture claim carries one, so you can jump to it.
- *(my note)* marks my own explanation or estimate, or a fact taken from a paper rather than the lecture.
- The running examples use made-up numbers. Lecture results use the lecturers' numbers.
- Where the paper contradicts the lecture, or a number looks like a slip, a **Watch out** box says so. The collapsed *What the paper adds* blocks are optional details from the papers.
- The official captions misspell some names: "LATs" is LATS, "UTC" is UCT, "Amy" is AIME, "soil" is SWiRL, "CS320A" is CS329A, "quantity to be model" is the Qwen-32B model, and "batch script" is a bash script.

| Lecture | Video | The one-line takeaway |
|---|---|---|
| L5 · Planning and Multi-Step Reasoning | [watch](https://www.youtube.com/watch?v=Ml_fp9XkB8Y) | Long tasks need reasoning, acting and searching together: search a tree of actions at answer time (LATS), or train the model to plan in parallel (SPRINT) and to use tools step by step (SWiRL). |
| L6 · Train Time Scaling / Scaling RL | [watch](https://www.youtube.com/watch?v=yVnmHSAy3ck) | Train the model on its own answers that passed a check. It works where answers can be verified and problems are sometimes solved, and it makes the model more consistent rather than smarter. |

**Contents:** 1 The whole block in one picture · 2 Two examples to carry through · 3 E2 LATS · 4 A4 SPRINT · 5 G9 SWiRL · 6 Lecture 6: train-time scaling closes the loop · 7 G10 STaR · 8 G11 DeepSeekMath and GRPO · 9 G12 DAPO · 10 SFT or RL, and which recipe · 11 Side-by-side comparison · 12 Ten lessons that cut across the lectures · 13 Which approach when? · 14 Homework map · 15 Open questions · 16 Glossary · 17 Official readings

---

## 1. The whole block in one picture

**What we're doing here, and why.** Lectures 1–4 built one loop: the model makes attempts, something gives feedback, and the feedback either improves this answer (the *inner loop*) or trains a better model (the *outer loop*). Lecture 5 makes the *attempts* long: many steps of reasoning, acting with tools and searching (L5 [0:00:05]–[0:02:11]). Lecture 6 is the outer loop itself: "we will see how we can close the loop to improve the models even further" (L6 [0:00:05]).

The metaphor stays the same: **the model is a student sitting an exam.** Lecture 5's exam has multi-part questions where the student has to look things up. Lecture 6 is about how the student studies between exams.

```mermaid
flowchart LR
    Q["Exam question"] --> G["Make attempts<br>plan · act · search · in parallel"]
    G --> F["Get feedback<br>step judge · vote share · environment · answer key"]
    F --> U["Use the feedback<br>choose the next step · back up values · reflect"]
    U --> A["Hand in one answer"]
    U -.->|outer loop: study what worked| M["Better student<br>SPRINT · SWiRL · STaR · GRPO · DAPO"]
    M -.-> G
    classDef yellow fill:#fff3c4,stroke:#b38600,color:#000
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef purple fill:#e8daef,stroke:#6c3483,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class Q yellow
    class G blue
    class F orange
    class U purple
    class A,M green
```

The first guide's three questions, with what Lectures 5–6 add:

| Question | What Lectures 5–6 add |
|---|---|
| **How are attempts made?** | as a tree of actions, grown where it looks promising or has been tried little (LATS) · as plans whose independent parts run at the same time (SPRINT) · one step at a time against a recorded history (SWiRL's training) |
| **Where does the feedback come from?** | an LLM judge scoring each new state or step · how often the same action is sampled (self-consistency) · the environment's observations · the model's own written reflection · the answer key or a reward model, for training |
| **What is the feedback used for?** | choosing which branch to grow · backing values up the tree · filtering training data · **training the model with supervised fine-tuning or RL** |

Where the six new methods sit among the first guide's seven families:

```mermaid
flowchart LR
    Q["Exam question"] --> A1["A · Answer once<br>new: A4 SPRINT"]
    Q --> B1["B · Many attempts,<br>hand in one"]
    Q --> C1["C · Many drafts,<br>one final copy"]
    Q --> D1["D · One draft,<br>improve it"]
    Q --> E1["E · Explore step by step<br>new: E2 LATS"]
    Q --> F1["F · Act in<br>the world"]
    A1 --> H["Hand in"]
    B1 --> H
    C1 --> H
    D1 --> H
    E1 --> H
    F1 --> H
    H -.->|outer loop| G1["G · Train a better student<br>new: G9 SWiRL · G10 STaR<br>G11 GRPO · G12 DAPO"]
    G1 -.-> Q
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#777
    class A1,E1,F1,G1 hi
    class Q,B1,C1,D1,H lo
```

- **E2 LATS** joins family E (search) with family F (actions): the branches of its tree are real actions with real observations.
- **A4 SPRINT** still answers once, but inside that one answer the independent steps run at the same time. It learns this in training, through family G.
- **G9 SWiRL, G10 STaR, G11 GRPO and G12 DAPO** belong to family G, the outer loop. SWiRL trains agents that use tools (family F). The other three train reasoners on questions with checkable answers: math for all three, and for STaR also everyday multiple-choice questions.

---

## 2. Two examples to carry through

**Example 1, for Lecture 5: a question that needs two look-ups.** The numbers are made up.

> Which city was windier yesterday, Chicago or Boston?

| Step | What | Result (made up) |
|---|---|---|
| 1 | look up Chicago's wind yesterday | 24 km/h |
| 2 | look up Boston's wind yesterday | 31 km/h |
| 3 | compare | Boston |

HW3 asks a dated version of this question ("Which city was windier on August 1, 2025: Chicago or Boston?"), and its answer key also says Boston. Part 2a quotes the question as its example of a query that needs several API calls *(my note, from the HW3 files)*.

Two things make it a planning problem:
- Steps 1 and 2 don't depend on each other; step 3 needs both. That is SPRINT's opening (§4).
- There is a tempting shortcut: answer "Chicago" because its nickname is "the Windy City". Here that is wrong. On a day when Chicago happens to be windier it would be right — by luck, and a check of the final answer alone couldn't tell the difference. LATS (§3) and SWiRL (§5) both judge individual steps, so they have a chance to tell a lucky shortcut from a sound plan *(my note)*.

The lecture's own example has the same shape: "Who is older, Glenn … or Ross Lynch?" Search one age, search the other, compare (L5 [0:58:44]).

**Example 2, for Lecture 6: the AIME problem from the first guide.** The model solves it 16 times, and 4 of the attempts reach the true answer **108** (pass@1 = 25%). Lecture 6 trains on attempts like these, so two more made-up problems join it:

| Problem | Right attempts out of 16 | Used to show |
|---|---|---|
| P1, the first guide's problem (answer 108) | 4 | every method |
| P2, hard (answer 250) | 0 | STaR's rationalization; DAPO's filter |
| P3, easy | 16 | why easy problems teach nothing |

---

## 3. E2 · LATS — search a tree of actions (L5)

```mermaid
flowchart LR
    Q["Exam question"] --> A1["A · Answer once<br>new: A4 SPRINT"]
    Q --> B1["B · Many attempts,<br>hand in one"]
    Q --> C1["C · Many drafts,<br>one final copy"]
    Q --> D1["D · One draft,<br>improve it"]
    Q --> E1["E · Explore step by step<br>new: E2 LATS"]
    Q --> F1["F · Act in<br>the world"]
    A1 --> H["Hand in"]
    B1 --> H
    C1 --> H
    D1 --> H
    E1 --> H
    F1 --> H
    H -.->|outer loop| G1["G · Train a better student<br>new: G9 SWiRL · G10 STaR<br>G11 GRPO · G12 DAPO"]
    G1 -.-> Q
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#777
    class E1,F1 hi
    class Q,A1,B1,C1,D1,H,G1 lo
```

**What we're doing here, and why.** A multi-step task such as planning a trip needs three kinds of step (L5 [0:00:05]–[0:02:11]):
- *reasoning*: what is the budget, what is the plan;
- *acting*: browse the web, write a search query, read Reddit or a travel blog;
- *searching*: use what came back to refine the plan, for example by considering other destinations.

ReAct (first guide, F2) follows one path: think, act, observe, repeat. *Language Agent Tree Search* (ICML 2024) keeps a tree of the paths it has tried. It picks the next one to grow by mixing exploitation (the most promising) with exploration (the least tried), using Monte Carlo tree search (MCTS), a technique from reinforcement learning (L5 [0:02:11]–[0:03:11], [0:05:15]). The goal is to "encourage diversification and exploration of different types of plans".

The lecture's first picture: for "plan a trip to Hawaii", the model samples actions such as asking friends who have been there or reading subreddits. Each action gets a score, the best-scored one is expanded (ask friend A, ask friend B), and so on down the tree (L5 [0:03:11]–[0:04:13]).

It joins three ideas (L5 [0:07:17]): step-by-step reasoning (chain of thought), a tree of choices, and ReAct's habit of feeding each action's observation back into the next decision. How it differs from work seen earlier in this course (L5 [0:05:15]–[0:06:17]):
- Math-Shepherd (first guide, G5) uses a verifier to score *reasoning steps* and guide the search. LATS scores the *outcomes of actions* taken in the environment, and adds the model's reflection on how the attempt went. *(my note: this contrast is the lecture's; the LATS paper never mentions Math-Shepherd, which appeared two months after LATS's first version.)*
- Compared with ReAct, it adds planning, memory of what was tried, and reflection.

```mermaid
flowchart LR
    S1["1 Selection<br>pick the node with the best UCT"] --> S2["2 Expansion<br>sample actions, run them"]
    S2 --> S3["3 Evaluation<br>LLM judge + self-consistency"]
    S3 --> S4["4 Simulation<br>continue to an end or the budget"]
    S4 --> S5["5 Backpropagation<br>pass the result up the path"]
    S5 --> S6["6 Reflection<br>write down why it failed or worked"]
    S6 --> S1
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef purple fill:#e8daef,stroke:#6c3483,color:#000
    class S1,S2,S4 blue
    class S3 orange
    class S5,S6 purple
```

**How — the six stages, on the lecture's maze** ("navigate through a maze to reach an exit"; the start is a dimly lit room with a door on the left and one on the right) (L5 [0:07:17]–[0:16:35]):
1. **Selection.** Choose which node to grow next, by its UCT score (below) (L5 [0:08:20]).
2. **Expansion.** Sample several actions from that node — here three: open the left door, open the right door, inspect the room for clues. Run each one in the environment and append its observation, such as "dark corridor with paintings", to the context (L5 [0:08:20]–[0:09:21]).
3. **Evaluation.** Give each new state a value built from two scores (L5 [0:09:21]–[0:11:26]):
   - an **LM score**: an LLM judge is asked how promising the state is, on a scale from 0 to 1;
   - a **self-consistency score**: sample many actions (say 50), group the similar ones, and score an action by how often it came up — 75% of the time in the lecture's example.

   The lecture says the two are added up, and also calls the result a weighted average (L5 [0:10:25], [0:12:30]). *(my note, from the paper: V = λ · LM + (1 − λ) · SC, with λ a setting you choose.)*
4. **Simulation.** From the best new state, keep expanding — greedily, in the lecture's example — until the episode ends in success or failure, or the budget runs out. Down the staircase: "the exit door clearly marked" (L5 [0:11:26]–[0:12:30]).
5. **Backpropagation.** Send the episode's result back up the path, updating each state's value as a running average (L5 [0:15:34]):

   V(s) ← ( V_old(s) · (N(s) − 1) + r ) / N(s)

   N(s) counts the visits to state s, and r is the episode's result. This is not neural-network backpropagation: no weights change *(my note)*.
6. **Reflection.** After a success or a failure, the model writes down what led to it, and the note is kept for later attempts. "This apparently has been very helpful in overall increasing the quality of this approach" (L5 [0:16:35]). *(my note, from the paper: there, a simulation that succeeds simply ends the search with its answer. Backpropagation and reflection run only after a failure or a partial success, and the reflection is shown to both the agent and the judge in later iterations.)*

**The UCT score** (*upper confidence bounds applied to trees*) is taken straight from the MCTS literature. It balances *exploitation*, growing what looks best now, against *exploration*, trying what has been tried little, because a branch that looks weak now may pay off later (L5 [0:13:31]–[0:14:34]):

UCT(s) = V(s) + w · √( ln N(parent) / N(s) )

The first term is the value. The second grows when a child has been visited rarely compared with its parent; w is a hyperparameter. There is "some math and theoretical intuitions behind it", but "no proof that this is the optimal" balance (L5 [0:15:34]).

<details>
<summary>UCT and the update, worked with made-up numbers (optional)</summary>

In a separate made-up tree, a parent has been visited 10 times. Child x has value 0.70 after 6 visits; child y has value 0.40 after 1 visit; w = 1.
- UCT(x) = 0.70 + √(ln 10 / 6) = 0.70 + 0.619 = **1.319**
- UCT(y) = 0.40 + √(ln 10 / 1) = 0.40 + 1.517 = **1.917**

So y is grown next, although its value is lower: it has barely been tried.

If a later simulation through x fails (r = 0), that is x's 7th visit, and V(x) drops to (0.70 · 6 + 0) / 7 = **0.600**.
</details>

- ✅ Unifies reasoning, acting and planning, and brings a known technique, MCTS, into language models (L5 [0:18:38]).
- ✅ Turns more compute at answer time into better answers. On HotPotQA, whose questions need facts from at least two Wikipedia pages, accuracy rose significantly with more sampled trajectories, and reflection "gives a lot of boost" (L5 [0:16:35]–[0:17:37]).
- ✅ Needs no fine-tuning. On WebShop — shopping tasks such as "a small portable folding desk that's already fully assembled" — it came "even close to human experts" (L5 [0:17:37]–[0:18:38]).
- ✅ Test-time and modular, so it is "very portable and relatively easy to create" (L5 [0:18:38]). Sampled actions can run in parallel (L5 [0:04:13]).
- ❌ **Cost.** Every expansion, judge call and simulation adds calls, and the lecturer says the paper did not really analyse cost against benefit (L5 [0:19:42]).
- ❌ **Assumes actions can be undone.** Trying a branch and backing out is fine in a maze, but not when the action is running a transaction or paying for a service (L5 [0:19:42]).
- ❌ UCT is one exploration rule among many from the multi-armed bandit literature, and the paper compared none of the others. Its main contribution is a platform that others can plug them into (L5 [0:20:42]–[0:21:45]).
- ❌ It builds a tree, not a graph. An action repeated under a parent raises that action's visit count, which feeds into UCT, but "this is a tree that you're forming. Not some fully connected graph" — the method's assumption (L5 [0:22:49]). So the same state reached by two different paths is kept twice *(my note)*.

> **Watch out** — the paper qualifies four of the points above *(my note, from the paper and its code)*:
> - **The HotPotQA runs use an answer checker.** The paper runs an "oracle setup": when the agent submits an answer, the environment says whether it matches the answer key, and the search stops at the first match. So a question counts as solved if any explored path hit the key — the oracle trap from the first guide (B7). Read the HotPotQA gains as gains with an answer checker in the loop. In WebShop, the environment grades every purchase against the request, and the code reports the best-graded purchase of up to 30 trajectories. Only the programming tasks avoid peeking: the search is rewarded by tests the model wrote itself, and the real tests run once, at the end.
> - **"Close to human experts" on WebShop holds for the average score** (75.9 against the experts' 82.1), not for the success rate (38% against 59.6%; a fine-tuned model reached 45%). The score is the share of requested attributes that the bought item matches; success needs all of them.
> - **Reflection's measured effect is small.** Removing it cost 0.05 on HotPotQA (0.63 → 0.58), less than the 0.19 that Reflexion adds over ReAct. The LM score mattered most: without it, accuracy fell to 0.37.
> - **Cost was not ignored.** The paper counts tokens and nodes on HotPotQA, though only for the tree searches and only for searches that succeeded, and it names cost and the need to revert to earlier states as its two main limitations.

- **Example:** at the root, three sampled actions: a, search "Chicago wind yesterday"; b, search "Boston wind yesterday"; c, answer "Chicago" from the nickname. The judge rates a and b higher than c, and a and b came up more often among the samples, so c gets the lowest value. Simulating from a (search Boston, compare) reaches the right answer, Boston. If c is tried, it answers "Chicago" and fails: backpropagation lowers its value, and the reflection — "a nickname is not data; look up both cities" — goes into the context of later attempts *(my note: a made-up run)*.
- **HW3:** Part 2d's refinement loop follows a single path of such a tree; HW3 asks for no tree search.

<details>
<summary>What the paper adds (optional; my notes, from the LATS paper)</summary>

- **Settings.** λ is 0.5 on HotPotQA and 0.8 on programming and WebShop. The judge's prompt asks for "an integer from 1 to 10" (the lecture says 0 to 1). Each expansion samples n = 5 actions; the lecture's "say 50" illustrates the self-consistency score.
- **The exploration weight.** LATS uses w = 1. On HotPotQA, w = 0.5 did worse and w = 2.0 did no better: "the optimal setting depends on the particular environment".
- **Scaling.** HotPotQA accuracy rose from 0.44 to 0.61 as the number of trajectories went from 10 to 50.
- **Undoing.** LATS limits itself to tasks "where reverting between iterations is feasible", going back by "copy-pasting historical text input", and admits some environments "might not easily support rollbacks".
</details>

---

## 4. A4 · SPRINT — plan, then run the independent steps at once (L5)

```mermaid
flowchart LR
    Q["Exam question"] --> A1["A · Answer once<br>new: A4 SPRINT"]
    Q --> B1["B · Many attempts,<br>hand in one"]
    Q --> C1["C · Many drafts,<br>one final copy"]
    Q --> D1["D · One draft,<br>improve it"]
    Q --> E1["E · Explore step by step<br>new: E2 LATS"]
    Q --> F1["F · Act in<br>the world"]
    A1 --> H["Hand in"]
    B1 --> H
    C1 --> H
    D1 --> H
    E1 --> H
    F1 --> H
    H -.->|outer loop| G1["G · Train a better student<br>new: G9 SWiRL · G10 STaR<br>G11 GRPO · G12 DAPO"]
    G1 -.-> Q
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#777
    class A1 hi
    class Q,B1,C1,D1,E1,F1,H,G1 lo
```

**What we're doing here, and why.** Reasoning models (first guide, A3) think longer on harder problems, and longer thinking goes with higher accuracy: during DeepSeek-R1's training, its AIME accuracy and its average response length rose together — "it seems like there is a correlation" (L5 [0:23:50]–[0:24:50]). But many steps of a long trace seem to be independent of each other. The model tries alternative approaches, splits the task into subtasks, and checks earlier steps, and there is no need to wait for all of those one after another (L5 [0:24:50]). SPRINT (NeurIPS 2025) teaches a reasoning model to spot such steps and run them in parallel (L5 [0:25:52]).

The model works in two roles: a *planner* writes a set of plans for how to approach the problem, and *executors* carry them out in parallel. Planning and parallel execution then alternate, again and again, and that interleaving is what speeds up the reasoning (L5 [0:25:52]–[0:26:55]). The waiting matters: multi-step reasoning makes inference a "huge burden" in cost and delay (L5 [0:31:03]–[0:32:04]).

*(my note)* The lecturer worked on SPRINT and on SWiRL (§5) and speaks of both as "we" — "when we started the project, the goal was to maximize parallelism" (L5 [0:36:09]) — so §4 and §5 are an author's account. Also, in the DeepSeek-R1 paper, the training plots of accuracy and response length are of DeepSeek-R1-Zero, the version trained with RL alone.

```mermaid
flowchart TB
    subgraph SEQ["An ordinary reasoning model: one thing after another"]
        direction LR
        a1["Plan 1"] --> a2["Execute 1"] --> a3["Plan 2"] --> a4["Execute 2"] --> a5["Answer"]
    end
    subgraph PAR["SPRINT: independent plans first, executions at once"]
        direction LR
        b1["Plan 1 + Plan 2"] --> b2["Execute 1"]
        b1 --> b3["Execute 2"]
        b2 --> b4["Answer"]
        b3 --> b4
    end
    SEQ ~~~ PAR
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class a1,a3,b1 blue
    class a2,a4,b2,b3 orange
    class a5,b4 green
```

**How — the training data is made with an LLM.** The lecturer stresses the general trick, well beyond this paper: when you want a behaviour, use an LLM to create the fine-tuning data that shows it (L5 [0:26:55]).
1. DeepSeek-R1 writes reasoning traces for MATH problems (L5 [0:27:58], [0:36:09]).
2. GPT-4o splits each trace into steps and marks, inside each step, the planning part and the execution part. One plan can have several executions (L5 [0:27:58]–[0:29:00]).
3. An LLM also says which steps depend on which — "the model does a really good job here" — giving a dependency graph (a *DAG*). For example, steps 2 and 4 both follow step 1 but not each other (L5 [0:29:00]).
4. Independent steps are packed into the same stage: step 1 first, then steps 2 and 3 together (L5 [0:29:00]).
5. About 6K traces are generated, the ones with more parallelism are kept, and DeepSeek-R1-Distill-Qwen-7B is fine-tuned on them with plain supervised fine-tuning: the same reasoning, now split into stages and marked with plan and execution tags (L5 [0:30:01], [0:36:09]).

```mermaid
flowchart LR
    T["R1 reasoning trace<br>on a MATH problem"] --> A["GPT-4o marks steps,<br>plan and execution parts"]
    A --> D["Dependency graph<br>which step needs which"]
    D --> P["Pack independent steps<br>into one stage"]
    P --> F["Fine-tune R1-Distill-Qwen-7B<br>on the kept traces"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef purple fill:#e8daef,stroke:#6c3483,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class T blue
    class A,D,P purple
    class F green
```

**How — at answer time** (L5 [0:31:03], [0:33:06], [0:47:24]). The model writes the plans of a stage with special tags — plan 1, plan 2 — and each execution starts as soon as its plan has been written. The executions run in parallel; the lecture adds that an execution could call a tool such as a calculator or Python (L5 [0:33:06]). Their results go back into the context, and the model plans the next stage. In the training data, a stage's plans sit next to each other, followed by their executions one after another; only at answer time do the executions really run at the same time, and stages still come one after another (L5 [0:47:24]–[0:49:26]). It is still ordinary next-token prediction with the same network architecture — only the weights were fine-tuned — and the tags tell the system what can run in parallel (L5 [0:35:07]–[0:36:09]).

- ✅ **Fewer sequential tokens** — the tokens you have to wait for. On MATH, about 40% fewer than methods with comparable accuracy (L5 [0:44:18]).
- ✅ **Also more accurate**, which was not the goal: a jump of about 3.5% over its R1-Distill-7B baseline, while becoming "much more efficient than a 32B" in sequential tokens. "The model seems to like these more structured way of thinking" (L5 [0:37:10]).
- **Why more accurate?** A student suggested that parallel plans leave room to explore more approaches within a fixed compute budget. "It could be," the lecturer said, and the model does explore more and think in parallel more. Thinking in parallel "inherently seems to help the model"; the saving in sequential tokens then comes "as a side effect" (L5 [0:37:10]–[0:38:10]).
- ✅ **Generalizes out of domain.** Trained only on MATH, it also found more to run in parallel, and reached higher accuracy, on Countdown and GPQA Diamond, which it was never trained on (L5 [0:38:10]).
- ✅ Saves the most on problems that need the most thinking (L5 [0:45:19]).
- ✅ It can still change course: everything stays in the context, so a later plan can revise an earlier one (L5 [0:34:06]–[0:35:07]).
- ❌ **Task-dependent.** The gain needs parallel structure. The lecturer found it in many reasoning problems, such as MATH and GPQA, but "it is true that this is going to be task-dependent" (L5 [0:44:18]). When the reasoning is short there is little to parallelize, and SPRINT can then need *more* sequential tokens than its RFT baseline, not fewer (L5 [0:45:19]).
- ❌ **Stragglers.** Nothing guarantees that the executions of a stage take similar times. A stage takes as long as its slowest execution — still less than running them one after another: "step 4, not step 4 plus step 2 runtime". Executions that are too simple get merged into the plan, to make bigger chunks to run in parallel, and balancing the work across stages is a further optimization (L5 [0:41:15]–[0:42:15]).
- ❌ It saves waiting, not compute *(my note, from the paper: on MATH-500, SPRINT wrote 3,622 tokens in total but only 2,440 in sequence; RFT wrote 2,880, all in sequence — about 26% more tokens in total)*.
- ❌ Contradictions between parallel branches have to be resolved by the model before its final answer, a risk that sequential traces share. In what the lecturer has seen, the parallel plans were mostly different steps of one solution rather than different approaches to it (L5 [0:39:13]–[0:40:14]).
- ❌ So far only supervised fine-tuning. RL such as GRPO might give more and generalize better; overlapping tool calls, and turning the saved sequential tokens into real wall-clock speed-ups in the implementation, are left for future work (L5 [0:49:26]).
- Two observations (L5 [0:40:14]–[0:41:15]): harder problems need more rounds of planning and execution; and the model branches most in the early stages, then converges on fewer plans — explore first, then go deep.

> **Watch out** — the paper puts the lecture's headline numbers in a smaller light *(my note, from the SPRINT paper)*:
> - **Most of the accuracy gain comes from the training traces.** On MATH-500 the 7B model went from 89.1% to 92.5%. Its matched baseline, RFT — the same 7B model fine-tuned on the same R1 traces, left sequential — reached 91.0%. So 1.9 of the 3.4 points come from the traces and 1.5 from the parallel format: "slightly higher accuracy", in the paper's words.
> - **Against the 32B model, SPRINT wins on accuracy, not on waiting.** In the paper's own plot, R1-Distill-32B reaches 91.5% with about 2,300 sequential tokens, a little fewer than SPRINT's 2,440. The untuned 7B model needs fewer still, about 2,000.
> - **The average saving against RFT is 15%** (2,440 against 2,880 sequential tokens). The "about 40%" fits the comparison with Skeleton-of-Thought, which plans once and runs the parts in parallel with the untuned 7B model (36% fewer), and the 39% the paper reports on problems where RFT needs more than 8,000 tokens. On short problems SPRINT needs about 5% more, because of its extra tags.
> - **"RFT" here is not rejection fine-tuning.** The lecture expands it that way (L5 [0:45:19]), but in the paper it is the "reasoning fine-tuned model" above, "a standard continued distillation".
> - **Out of domain, the accuracy margins are small:** 85.9% against RFT's 84.9% on Countdown and 51.0% against 50.5% on GPQA Diamond, "on par" in the paper's words. The sequential-token savings are larger: 53.5% and 10.8%.

- **Example:** stage 1 holds two plans, "look up Chicago" and "look up Boston", and both look-ups run at the same time. Stage 2 compares. Three sequential stages become two *(my note)*.
- **Context:** the lecturer quotes the Claude Sonnet 4.5 system card, whose prompt encourages the model to use tools as much as possible, "at least, 100 times". Problems now run far beyond 8–10K tokens, which is where this kind of saving matters (L5 [0:45:19]–[0:46:22]). *(my note: Anthropic's launch post gives it as a prompt addition for its SWE-bench Verified score: "You should use tools as much as possible, ideally more than 100 times.")*
- **HW3:** Parts 2a–2b do the same thing with prompts instead of training: split the query into independent sub-queries, call the APIs, then combine the results.

<details>
<summary>What the paper adds (optional; my notes, from the SPRINT paper)</summary>

- **Training data.** The 6,000 R1 traces came from the open-r1 release. After checking the final answers and dropping traces with fewer than 1.5 steps per stage, about 1,700 were used for training.
- **The dependency graph** (step 3) was made with the smaller GPT-4o-mini.
- **Executors.** In SPRINT every executor is the same fine-tuned model writing its own chain of thought. Running tools in parallel is listed as future work.
- **Parallel plans can be alternative strategies too.** The paper counts "simultaneously exploring multiple strategies" as parallel work, and its early stages hold more plans "as the model explores multiple strategies".
- **Wall-clock time.** Turning fewer sequential tokens into less waiting "requires hardware-aware optimizations", such as optimized key-value caching.
</details>

---

## 5. G9 · SWiRL — train an agent on recorded multi-step trajectories (L5)

```mermaid
flowchart LR
    Q["Exam question"] --> A1["A · Answer once<br>new: A4 SPRINT"]
    Q --> B1["B · Many attempts,<br>hand in one"]
    Q --> C1["C · Many drafts,<br>one final copy"]
    Q --> D1["D · One draft,<br>improve it"]
    Q --> E1["E · Explore step by step<br>new: E2 LATS"]
    Q --> F1["F · Act in<br>the world"]
    A1 --> H["Hand in"]
    B1 --> H
    C1 --> H
    D1 --> H
    E1 --> H
    F1 --> H
    H -.->|outer loop| G1["G · Train a better student<br>new: G9 SWiRL · G10 STaR<br>G11 GRPO · G12 DAPO"]
    G1 -.-> Q
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#777
    class F1,G1 hi
    class Q,A1,B1,C1,D1,E1,H lo
```

**What we're doing here, and why.** Real tasks need several rounds of reasoning and tool use: multi-hop questions answered with a search engine, math problems, software projects, trip planning, data analysis (L5 [0:50:29]). Three things make training for that hard (L5 [0:51:31]–[0:52:31]):
- errors compound over the steps;
- tools used live during training are slow, can fail and can have bugs;
- RLHF, RLAIF and RLEF are mostly built for single-step tasks: one reward for the final answer, pushed back over all the actions.

SWiRL (*Step-Wise Reinforcement Learning*, from the paper "Synthetic Data Generation & Multi-Step RL for Reasoning & Tool Use", COLM 2025) wants a model that knows when to call a tool, writes the right query, keeps its steps accurate, recovers from errors and knows when to stop and answer. It should learn this without running tools during training, and carry it over to new tools and tasks (L5 [0:52:31]–[0:53:32]).

```mermaid
flowchart LR
    G["Generate trajectories<br>one step at a time, tools run"] --> J["Judge every step<br>prompted LLM, offline"]
    J --> Fi["Filter<br>process · outcome · both · none"]
    Fi --> RL["RL on single steps<br>no tools run"]
    RL --> M["A model that plans,<br>calls tools and stops"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef purple fill:#e8daef,stroke:#6c3483,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class G blue
    class J orange
    class Fi,RL purple
    class M green
```

**How** (L5 [0:54:34]–[1:05:58]):
1. **Make multi-step data by iterative prompting.** At each step the model is told it may reason, call a tool, or give the final answer. Its action is run, the environment's response is appended, and it is prompted again with everything so far. A trajectory has from 1 to 3 or 5 steps (L5 [0:54:34]–[0:55:37]).
2. **Label every step.** A prompted LLM judge, not a trained one, scores each step given the context before it. This happens offline, for many questions in parallel (L5 [0:56:40], [1:00:48]). *(my note, from the paper: the judge is a larger model, Gemini 1.5 Pro.)*
3. **Filter**, in one of four ways: keep trajectories in which every step was judged good (*process-filtered*), those whose final answer was correct (*outcome-filtered*), those that pass both, or all of them (L5 [0:56:40]–[0:57:43], [1:05:58]).
4. **RL on single steps.** Show the model the question plus the recorded steps and tool outputs up to step k − 1. It proposes step k, the judge scores that one step, and the score is the reward. The proposed tool call is never run (L5 [0:59:44]–[1:00:48]). The objective is the expected reward of each single action given all the context before it, for every step from 1 to K (L5 [1:02:50]–[1:03:52]).
5. **At answer time the tools do run.** The model writes a calculator or search query inside tags, gets the result, and is prompted again, until it writes its final answer inside answer tags (L5 [1:03:52]–[1:05:58]).

```mermaid
flowchart LR
    C["Recorded context<br>question + earlier steps + tool outputs"] --> P["Model proposes<br>the next step"]
    P --> J["Judge scores<br>that one step"]
    J --> U["RL update"]
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class C,P blue
    class J orange
    class U green
```

**How can the judge score a search whose result it never sees?** It judges the *query*, not the tool's output. "Age of the first person" is a sensible thing to search for whatever the answer turns out to be (L5 [1:01:48]–[1:02:50]).

**Setup** (L5 [1:05:58]): Gemma-2-27B made the data; the questions came from HotPotQA and GSM8K; something like 50K examples. *(my note, from the paper: Gemma-2-27B is also the model being trained.)*

- ✅ **No live tools in training**, so training is fast and not at the mercy of failing tools (L5 [1:00:48]).
- ✅ **A reward for every step**, not only for the final answer: Lecture 3's process reward, applied to agents (L5 [1:02:50]).
- ✅ **Transfers across tasks and tools.** Trained on GSM8K with a calculator (SymPy), its HotPotQA accuracy rose from 65 to 71; trained on HotPotQA itself, with a search tool, from 65 to 73. It worked the other way round too (L5 [1:08:02]–[1:09:03]). *(my note, from the paper: trained on HotPotQA, its GSM8K accuracy rose from 65 to 76; trained on GSM8K itself, to 79.)* "The model is learning how to think in steps and how to learn how to invoke a tool" (L5 [1:09:03]).
- ✅ **More synthetic data keeps helping**, even on another task: trained on HotPotQA, its GSM8K accuracy kept rising as the training data grew from 100 to 10,000 examples — "the most important graph from this paper". The lecturer's lesson: make multi-step data in environments where it is easy to make, and the behaviour carries over to entirely new tools and domains (L5 [1:09:03]–[1:10:04]).
- ✅ Its steps got better: the average process reward per step rose, both in distribution and out of it (L5 [1:11:05]).
- ✅ Multi-step RL beat supervised fine-tuning on the same data "by a good amount" (L5 [1:12:07]). *(my note, from the paper: SFT even ended below the untrained base model.)*
- **Surprise: for RL, process-only filtering worked best** — better than keeping only trajectories with a correct final answer, or with both. The lecturer's explanation, offered with a "perhaps": trajectories that already end correctly are problems the model can already solve, so they may not help it with new ones; good steps on problems it got wrong can (L5 [1:07:00]–[1:08:02]). *(my note, from the paper: filtering for correct answers usually did worse than no filtering at all. The paper's hypothesis is that SWiRL "benefits from having access to both positive and negative examples".)*
- **For supervised fine-tuning, the opposite:** it needed data that was both process- and outcome-correct. Fine-tuning imitates, so wrong trajectories teach wrong behaviour; RL instead lets the model take a *new* action in the recorded context and rewards that (L5 [1:12:07]–[1:13:09]).
- ❌ The judge's opinion is the whole reward. It never sees whether a query worked, so its mistakes become training targets *(my note)*.
- ❌ Each step is trained against a history recorded once, before training, by the starting model — not one the model produces as it improves — and the model never sees the consequences of its new action *(my note)*.
- **Example:** recorded step 1 is the search "Chicago wind speed yesterday" with its result. Shown that, the model proposes step 2, "Boston wind speed yesterday"; the judge rates it highly; no search runs. A trajectory that answered from the nickname fails the process filter, even on a day when its answer happens to be right. One with two good searches, where the second search returned a wrong figure so that the final answer came out wrong, passes it: every step was sensible given what it saw *(my note)*.
- **HW3:** Part 2d's iterative refinement — at each step, either issue a new sub-query or give the final answer — is SWiRL's answer-time loop, built with prompts and no training.

<details>
<summary>What the paper adds (optional; my notes, from the SWiRL paper)</summary>

- **The data.** The 50K are trajectories: 50,000 from 10,000 HotPotQA training questions, five each, with the "easy" one-search questions removed. GSM8K adds 37,500 from its 7,500 training questions. Trajectories are capped at 5 steps for HotPotQA and 10 for GSM8K, whose problems typically take 2 to 8.
- **The judges.** Gemini 1.5 Pro Thinking gives each step a yes-or-no "reasonable" label for filtering, and Gemini 1.5 Pro scores the steps during RL. Neither sees the answer key; only the outcome filter does. The trained Gemma later beat Gemini 1.5 Pro on two benchmarks, CofCA and BeerQA, so SWiRL is not just copying its judge.
- **Grading.** The reported accuracies are graded by an LLM judge, not by exact match. The transfer held for the 27B model; the 2B and 9B models gained in-domain, but their out-of-domain results were mixed.
- **SFT.** Fine-tuning on trajectories written by Gemini 1.5 Pro did not help either.
- **Better steps, in numbers.** The share of steps the judge called sound rose from 82.5% to 91.0% on HotPotQA, and from 87.5% to 91.6% on GSM8K.
</details>

---

## 6. Lecture 6: train-time scaling closes the loop

```mermaid
flowchart LR
    Q["Exam question"] --> A1["A · Answer once<br>new: A4 SPRINT"]
    Q --> B1["B · Many attempts,<br>hand in one"]
    Q --> C1["C · Many drafts,<br>one final copy"]
    Q --> D1["D · One draft,<br>improve it"]
    Q --> E1["E · Explore step by step<br>new: E2 LATS"]
    Q --> F1["F · Act in<br>the world"]
    A1 --> H["Hand in"]
    B1 --> H
    C1 --> H
    D1 --> H
    E1 --> H
    F1 --> H
    H -.->|outer loop| G1["G · Train a better student<br>new: G9 SWiRL · G10 STaR<br>G11 GRPO · G12 DAPO"]
    G1 -.-> Q
    classDef hi fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef lo fill:#e8e8e8,stroke:#bbb,color:#777
    class G1 hi
    class Q,A1,B1,C1,D1,E1,F1,H lo
```

**What we're doing here, and why.** The motivating slide (L6 [0:01:06]–[0:02:06]) uses AIME, the benchmark of HW1, because MATH is now "saturated and contaminated": most models have been trained on it. GPT-3.5, believed to have 175B parameters, gets about 5%, while far smaller models trained with train-time scaling score far higher. Lecture 1 said that bigger models get better; this lecture asks how small ones got so good (L6 [0:02:06]).

> **Watch out** at L6 [0:02:06]: on that slide, DeepSeekMath's 51.7% and 60% "with additional tricks" are scores on MATH, not AIME; the lecture itself later gives the 51.7% as a MATH score (L6 [0:45:25]). The 51.7% is one answer per problem, with no tools and no voting. The "tricks" are most likely majority voting over 64 samples, which gives 60.9% — HW1's maj@k. On MATH, GPT-3.5 scores 34.1%, so the slide sets an AIME score beside MATH scores. DAPO's 50 is on AIME 2024, averaged over 32 tries per problem *(my note, from the papers)*.

**The three paradigms, and the loop** (L6 [0:04:07]–[0:05:11]):

| Paradigm | What it does | Lectures |
|---|---|---|
| Pre-training | train the model on the internet | L1 |
| Fine-tuning | instruction tuning, and RLHF or RLAIF on preference data: how you get a chatbot | L1, L4 |
| Test-time scaling | sample many times and combine the outputs, e.g. majority voting in HW1 | L2, L3 |
| **Train-time scaling** | take the outputs that test-time scaling selected, and fine-tune on them | **L6** |

"If you take nothing away from this entire lecture, but you just remember this loop, then you have learned the basics of what train time scaling does" (L6 [0:05:11]):

```mermaid
flowchart LR
    M["Model"] --> S["Sample many answers<br>test-time scaling"]
    S --> V["Keep the good ones<br>answer key · tests · reward model"]
    V --> T["Fine-tune on them<br>SFT or RL"]
    T --> M
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class M,S blue
    class V orange
    class T green
```

**Three key insights** (L6 [0:03:07]–[0:04:07]):
1. A model can learn from its own outputs if they are cleverly filtered — "hence the class is called self-improving AI agents class".
2. Compute spent training a model on its own outputs can substitute for parameters. This parallels earlier results where training smaller models on more data improved benchmarks.
3. RL is not supervised learning: as it is scaled up, small implementation details become extremely important. RL on reasoning often fails because those details are hard to get right (L6 [0:03:07]).

**Both kinds of compute help.** In o1's AIME plot, pass@1 rises log-linearly both with train-time compute and with test-time compute (L6 [0:06:13]). A student noticed that in this plot test-time compute seems to help more. The lecturer called it "one instantiation": "there is no intuition around these things as to like one should be better than the other" (L6 [0:11:18]–[0:12:18]). "Both serve their goals": a pre-trained model has a certain level of capability, from the domains whose data it has seen, and the end of the lecture comes back to this (L6 [0:14:20]).

**Why it works in math: answers can be checked.** The loop has to know which outputs are correct, so it works better in domains with verifiability (L6 [0:07:13]). Against GPT-4o, o1's win rate was above 50% in programming, data analysis and mathematical calculation, while personal writing and editing text gained much less (L6 [0:10:17]–[0:11:18]). *(my note, from OpenAI's o1 post: the model compared was o1-preview, and it "is not preferred on some natural language tasks".)*

These slides repeat Lecture 1's on reasoning models (first guide, A3) (L6 [0:07:13]).

**What the extra thinking tokens do** (L6 [0:08:14]–[0:10:17]), with o1 examples:
- *problem analysis*: work out the input and output formats before solving, for a bash script that prints a matrix's transpose;
- *task decomposition*: parse the input, build the matrix, transpose it, print it;
- *self-evaluation, backtracking and self-correction*: the model checks a step, goes back and fixes it — "wait, the correct formula is different", in a chemistry pH problem. It corrects itself with knowledge it already has (L6 [0:08:14], [0:10:17]);
- *trying different approaches*, a kind of parallel search, when the current one isn't working.

**Test time against train time** (L6 [0:12:18]–[0:14:20]):
- Test-time compute is cheap once the model is trained. With a good verifier you can scale it almost without limit, because repeated sampling usually contains a correct solution. "I'm going to throw spaghetti at the wall, and I know where it should land."
- That only works where verification is robust. Otherwise the model itself has to reason better. Train-time scaling raises pass@1, so the right answer comes out more often — but the loop still needs verification, and enough successes to learn from (L6 [0:13:19]).

**Does training on hard problems hurt easy ones?** Typically not, unless the reasoning chains break, for example into repetitive chains — "overthinking" (L6 [0:15:24]). §8 returns to this.

---

## 7. G10 · STaR — learn from your own correct reasoning (L6)

**What we're doing here, and why.** Chain of thought (first guide, A2) makes a model's reasoning readable and improves its math (L6 [0:16:24]). To *train* a model to reason you need reasoning data, and every source is weak (L6 [0:16:24]–[0:17:26]):
- internet-scale data rarely contains written-out reasoning;
- having humans write it is very expensive;
- generating it from known solution patterns works only in very specific domains;
- few-shot prompting with a handful of reasoning examples still loses to fine-tuning on a larger dataset without reasoning.

STaR, done at Stanford (L6 [0:00:05]), lets the model write its own (L6 [0:17:26]). *(my note, from the paper: its full name is "Self-Taught Reasoner", by Zelikman et al., 2022.)* Without rationalization (step 4 below), STaR is a form of the first guide's data engine (G4): keep the attempts that match the answer key, fine-tune, repeat. Rationalization is what it adds *(my note)*.

```mermaid
flowchart TD
    Q["Training questions<br>with answers, no reasoning"] --> G["Write reasoning + answer<br>few-shot prompted"]
    G --> C{"Answer right?"}
    C -->|yes| K["Keep it"]
    C -->|no| H["Rationalize: give the answer as a hint,<br>write reasoning that reaches it"]
    H --> K2["Keep it if it reaches the answer,<br>hint removed"]
    K --> F["Fine-tune"]
    K2 --> F
    F -->|repeat| G
    classDef blue fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef orange fill:#fdebd0,stroke:#b35900,color:#000
    classDef green fill:#d4edda,stroke:#28a745,color:#000
    class Q,G blue
    class C,H orange
    class K,K2,F green
```

**How** (L6 [0:17:26]–[0:19:29], [0:24:43]–[0:26:45]):
1. Start with a small **rationale set** of questions with written reasoning (*rationales*) and answers — for example "Where do you put your grapes just before checking out?", a rationale, and the answer (b) grocery cart — and a large **training set** with questions and answers only (L6 [0:24:43]–[0:25:45]).
2. Few-shot prompt the model with the rationale set, and have it write a rationale and an answer for each training question — say 10K problems.
3. **Keep only the rationales that reach the correct answer.** That filter is what is new compared with test-time scaling (L6 [0:17:26]).
4. **Rationalize the failures.** Trained only on its own correct answers, the model sees only problems it already solves, mostly ones it is already confident about, so "the model is not able to learn how to solve new problems" (L6 [0:18:27], [0:31:56]). Where it got the answer wrong there is "no signal". So give it the answer as a hint ("the answer is 42") and ask it to explain backwards. If the rationale reaches that answer, keep it, but train on it *without* the hint, as if the model had solved the problem directly. This brings harder problems into the training data (L6 [0:18:27], [0:26:45]).
5. Fine-tune on both sets, then repeat the whole process with the improved model (L6 [0:26:45]). *(my note, from the paper: each round, the newest model writes one rationale per question, decoded greedily, but fine-tuning restarts from the original pre-trained model "to avoid overfitting".)*

The lecturer calls it "very bare bones": "you can almost call it an off-policy reinforcement learning technique" (L6 [0:19:29]).

**Its three assumptions** (L6 [0:19:29]–[0:20:30]):
1. A correct final answer is a proxy for good reasoning — generally true in math — so filtering out wrong answers filters out poorer reasoning. The price is that it never learns from incorrect chains; the gain is higher-quality training data.
2. Given the answer as a hint, the model can produce valid reasoning.
3. The starting model is strong enough to bootstrap from a few examples. If the problems are far beyond it, it makes little progress. It is enough that some of them are within reach: as the model improves over the iterations, it can start handling the others (L6 [0:22:33]).

**Setup and results** (L6 [0:26:45]–[0:30:55]):
- GPT-J, an open-source 6B model in the GPT-3 style. A small warm-up, a constant learning rate, and more inner-loop training steps in each outer iteration: a slow start, then more (L6 [0:26:45]).
- Datasets: GSM8K (grade-school math, about 9K problems), CommonsenseQA (multiple choice about everyday situations), and generated multi-digit addition problems (L6 [0:27:49]).
- On CommonsenseQA, STaR with rationalization reached 72.5%, training on 86% of the data; the lecturer framed this as fine-tuning's accuracy reached with much less data. "So this was a very small model. So this was the first signs of life that was shown for reasoning" (L6 [0:29:53]).
- Human raters compared its CommonsenseQA rationales with others and found them pretty reasonable (L6 [0:28:50]–[0:29:53]).
- On GSM8K, rationalization added little (L6 [0:29:53]–[0:30:55]). The lecturer added that fine-tuning directly on good data "can actually improve it similarly", since the problems were simple enough to be within the model's reach, though STaR with rationalization still showed some gain (L6 [0:30:55]).

> **Watch out** — three numbers in this part of the lecture don't match the paper *(my note, from the STaR paper)*:
> - **L6 [0:27:49]:** the "51.7%" mentioned there is not a STaR result; it is DeepSeekMath's MATH score. The "70% to 87% of the data" matches the shares of training data that STaR's CommonsenseQA runs used: 69.7% without rationalization, 86.7% with it.
> - **L6 [0:29:53]:** GPT-J fine-tuned directly on all the answers reached only 60.0%, so STaR's 72.5% is 12.5 points higher — not the same accuracy with less data. The model it matches is GPT-3 fine-tuned directly, at 73.0%: a model 30 times larger. That is training compute standing in for parameters, the lecture's second insight (§6). Without rationalization, STaR reached 68.8%.
> - **L6 [0:30:55]:** GPT-J scored 3.1% few-shot with rationales and 5.8% fine-tuned directly on all the answers. STaR reached 10.1% training on 25% of the problems, and 10.7% with rationalization (on 28.7%). So STaR nearly doubled direct fine-tuning; only the rationalization step added little. At about 10%, GSM8K was far from within GPT-J's reach.

- ✅ No human-written reasoning, high sample efficiency, and it applies to symbolic, natural-language and mathematical problems (L6 [0:32:57]).
- ✅ Needs no RL infrastructure. With about 100 reasoning examples, it is "a pretty good way for you to start getting the model to reason" (L6 [1:01:56]).
- ❌ A right answer can hide invalid steps (false positives), and rationales can't be evaluated well without humans or a process reward model (L6 [0:32:57]).
- ❌ A rationalized explanation can be wrong yet still reach the given answer, and STaR checks only the answer; follow-up papers filter rationales, for example with a process reward model (L6 [0:21:31], [0:23:41]–[0:24:43]).
- ❌ The style of the few-shot rationales biases the rationales it produces, and so what it trains on (L6 [0:31:56]–[0:32:57]).
- ❌ It throws away data it cannot solve, and after a while it plateaus: "it's not really true RL". You have to watch how many iterations to run, and some tweaking is needed (L6 [0:27:49]–[0:28:50]).
- ❌ It is bounded by the base model. In the class discussion: STaR can't make logical leaps beyond what the model can already do, and if the model can't reason even with the hint, rationalization adds nothing (L6 [0:38:07]–[0:40:20]). Another student added that some answers are easier to rationalize than others: an answer of 225 hints at 15 × 15, while other numbers give no such clue; and many problems that need rationalizing may call for more data. The lecturer called all the answers "fairly valid" (L6 [0:39:17]–[0:40:20]). "A lot of the magic in this particular domain is like, what can the base model do."
- **Learning from mistakes is unsolved:** "learning from negative examples has not been nailed. Learning from positive examples has been." Any non-zero reward lets you close the loop (L6 [0:23:41]).
- **Follow-ups** (L6 [0:36:01]–[0:37:05]): a student asked why STaR isn't "full-fledged RL"; "You're leading me to my next slide," the lecturer said. In STaR, checking against the known answer is "like a proxy for a verifier where you already know the answer". Add a verifier to the loop and you get V-STaR: "a generator and a verifier training in a loop". Quiet-STaR adds internal thinking; the lecture describes it as reasoning in the latent space, with MLPs. *(my note, from the paper: Quiet-STaR's thoughts are still generated tokens — a short rationale after every token, hidden from the output — and a small MLP head decides how much they change the next-token prediction.)*
- **Why not just distil?** A student pointed out that to improve a small model, say 7B, a frontier model's outputs give higher-quality data. That is distillation, the lecturer agreed, and it isn't covered here (L6 [0:34:01]–[0:36:01]). The exchange named two cases where self-improvement is still needed: the next frontier model ("the next, I don't know, 1 trillion parameter model"), which needs more data, and capabilities that existing models lack (L6 [0:35:01]). The small models only show the method; the course builds it "from scratch" to show what that takes (L6 [0:34:01], [0:36:01]).
- **Example:** P1: keep the 4 rationales that reach 108 and drop the other 12. P2: nothing is right, so prompt with the hint "the answer is 250", keep the rationale if it gets there, and train on it without the hint. P3: already solved every time, so it adds little new. *(my note: the original STaR writes one greedy rationale per problem, so keeping 4 of 16 attempts is a later variant. The paper found that sampling more answers at a higher temperature backfired: it gave more right answers reached by wrong reasoning.)*

<details>
<summary>What the paper adds (optional; my notes, from the STaR and V-STaR papers)</summary>

- **Schedule.** The first round trains for 40 steps, and each later round for 20% more. On GSM8K the results came after 36 rounds, plus 10 more with rationalization.
- **Prompt size.** The CommonsenseQA prompt held just 10 worked examples, fewer than the lecture's rough 100.
- **Human ratings.** 20 crowdworkers ranked rationales for questions that both methods answered correctly. They were 30% more likely to rank STaR's rationales above the ones the model wrote when only few-shot prompted (p = .039), and 74% more likely to prefer them over human-written rationales from an earlier dataset (p < .001). The authors read this as a sign of how hard good rationales are to get, not as human-level rationales.
- **V-STaR.** Each round the generator is retrained on the correct solutions, as in STaR, but every solution, right or wrong, is kept. A verifier is trained on them with DPO and, at answer time, picks the best of many candidates. So V-STaR uses the wrong answers that STaR throws away, though only to train the verifier; by default the verifier stays out of the training loop.
</details>

---

## 8. G11 · DeepSeekMath and GRPO — RL without a critic (L6)

**What we're doing here, and why.** On the MATH benchmark, accuracy had grown with model size — until DeepSeekMath's 7B model jumped far above the trend. The lecture names the main leap: it got the RL part of the train-time loop right (L6 [0:40:20]–[0:41:21]). Its RL algorithm, GRPO, "has become quite popular" (L6 [0:40:20]).

**Step 1 — make the model strong at math before any RL** (L6 [0:41:21]–[0:43:23]):
- An earlier paper improved PaLM on STEM by training on lots of science and math data, typically arXiv *(my note: that paper is Minerva, which further trained PaLM on 21.0B tokens of arXiv papers and 17.5B tokens of math web pages)*. DeepSeek found that arXiv papers were "not the trick": they didn't really help.
- Instead it started from a code model, DeepSeek-Coder. Starting from code helped math significantly, because it helped the model reason and use tools — "the first time that this was shown".
- It curated math content from Common Crawl web pages, because arXiv papers often lack enough math content to cover the field. That gave far more math tokens and better coverage of math topics (L6 [0:42:22]).
- The general point: if a model is weak in a domain, first make it strong there (L6 [0:42:22]).

**Step 2 — GRPO** (L6 [0:43:23]–[0:45:25]):
- PPO, the RL algorithm used in RLHF, keeps four models in memory: an old and a new copy of the policy, a **critic** (value model) that gives feedback, and a reward model that assigns rewards. That is fine at 7B, but a memory problem when RL is scaled up (L6 [0:43:23]–[0:44:24]). *(my note: the DeepSeekMath paper draws the four as the policy, reference, value and reward models.)*
- GRPO drops the critic, leaving three models. For each question it samples a group of answers, scores each with the reward model, and uses the **group** as the baseline (L6 [0:44:24]):

  advantage = ( reward − mean of the group's rewards ) / standard deviation of the group's rewards

  Answers better than their group get pushed up, worse ones down.
- Why a comparison makes sense: DPO and similar techniques compare rewards too, and reward models are trained on comparisons anyway (L6 [0:45:25]).
- Where does a graded score come from? From a trained reward model, which scores each answer. Plain 0/1 correctness "can be a proxy", and averaging over the group still gives a baseline (L6 [0:51:34]). The P1 example below uses 0/1 rewards.
- Result: MATH rose from 46.8% to 51.7%: "the first open source model at 7B scale that crossed like 50% without having a critic" (L6 [0:45:25]).

> **Watch out** at L6 [0:41:21]: the paper credits two factors, its math data and GRPO, and most of the MATH score came before RL. The base model already scored 36.2%, above Minerva 540B's 33.6%; instruction tuning raised it to 46.8%; GRPO added the last 4.9 points, to 51.7%. "The first open-source model above 50%" also needs the paper's qualifier: without tools or voting. With a Python tool, ToRA-34B already had 50.8% *(my note, from the papers)*.

> *(my note)* The lecture calls the group trick "some sort of a generalized advantage estimation" (L6 [0:44:24]). Strictly, generalized advantage estimation (GAE) is what PPO computes *with* its critic; GRPO replaces it with the group average.

<details>
<summary>The formulas behind it (optional; my note, from the papers)</summary>

For each token of an answer, let ratio = π_new(token) / π_old(token), how much more likely the updated model makes it.
- **PPO** maximizes min( ratio · A, clip(ratio, 1 − ε, 1 + ε) · A ). The *advantage* A comes from the critic. The clip stops one update from moving a probability too far.
- **GRPO** uses the same clipped objective, but every token of answer i gets the advantage A_i = (r_i − mean(r)) / std(r) over its group, and a KL penalty keeps the policy close to a frozen reference model.
- **DAPO** (§9) clips asymmetrically, clip(ratio, 1 − ε_low, 1 + ε_high) with ε_high > ε_low; averages the loss over all tokens in the batch; keeps only groups where the number of right answers is above 0 and below the group size; and drops the KL penalty, because a model learning long reasoning can drift far from where it started, so the restriction isn't needed. Its reward is a plain rule, +1 if the final answer is right and −1 otherwise, with no reward model, since reward models invite reward hacking.
</details>

**One view of many methods** (L6 [0:46:25]–[0:47:29]). RL variants differ in where the data comes from and in the *gradient coefficient*, how strongly each answer is pushed:

| Method | Where the answers come from | How hard each answer is pushed |
|---|---|---|
| STaR | generated once, offline | 1 if correct, 0 if wrong |
| Online rejection fine-tuning | generated by the current model | 1 if correct, 0 if wrong: wrong ones are rejected |
| GRPO | generated by the current model | its reward compared with its group's |

The group baseline "worked well for a single-step problem where you're just trying to get the answer" (L6 [0:46:25]). Sampling online from the current model beats STaR-style offline data (L6 [0:51:34]).

**The headline finding: more consistent, not smarter** (L6 [0:51:34]–[0:52:34]). RL raised maj@k, whether the majority answer of k samples is right, but not pass@k, whether any of them is; the lecture's example is k = 32 tries. "The model actually became more consistent, not fundamentally smarter."

**Why easy problems teach nothing** (L6 [0:47:29]–[0:50:32]). If every answer in a group gets reward 1, or every one gets 0, every reward equals the group mean and the standard deviation is 0, so "the normalization doesn't work" (L6 [0:48:30]). *(my note: code adds a tiny constant to the standard deviation to avoid dividing by zero, so every advantage comes out 0: there is nothing to learn.)* Learning needs a spread of rewards across the problems, and problems that are all very hard give "no reward at any point". A student added that the KL term keeps the model from drifting away from what it could already solve; the lecturer agreed, and mentioned recent blog posts suggesting you may not need to update all the weights (the captions say "lower updates") *(my note: probably low-rank updates such as LoRA; Thinking Machines' post "LoRA Without Regret", 29 September 2025, reports that "LoRA performs equivalently to FullFT for reinforcement learning even with small ranks")*.

- ✅ Saves memory by dropping the critic, so RL scales on a limited number of GPUs (L6 [0:44:24], [1:01:56]).
- ✅ Well proven on standard math reasoning (L6 [1:01:56]).
- ❌ Needs a good enough base model, primed with good instruction data (L6 [1:01:56]).
- ❌ Groups where every answer is right, or every answer wrong, waste compute: zero advantage, no gradient. DAPO fixes this (L6 [0:48:30]).
- ❌ Improves consistency (maj@k), not the set of problems the model can solve (pass@k) (L6 [0:52:34]).
- **Example:** P1's group has rewards 1, 1, 1, 1 and twelve 0s. The mean is 0.25 and the standard deviation 0.433, so each attempt that reached 108 gets **+1.73** and each wrong one **−0.58**; the advantages sum to zero. P3's group is all 1s: the standard deviation is 0, so with the tiny constant added every advantage comes out 0, and nothing is learned. *(my note: with a single right answer out of 16, it would get +3.87 — the rarer a success, the harder it is pushed. Using the sample standard deviation instead gives +1.68 and −0.56 for P1.)*
- **HW1:** your §2 majority vote measures maj@k — exactly what RL improved here.

<details>
<summary>What the paper adds (optional; my notes, from the DeepSeekMath paper)</summary>

- **The math corpus.** OpenWebMath, an existing collection of math web pages, was only the seed for a fastText classifier that mined Common Crawl over four rounds: 35.5M pages, 120B tokens, about 9 times the size of OpenWebMath. DeepSeek-Coder-Base-v1.5 7B was then trained on 500B tokens, 56% of them from this corpus, and instruction-tuned on 776K worked solutions before RL.
- **Code first.** The paper calls its code result "a partial answer" to a long-standing question, based on experiments with a 1.3B model, rather than claiming to be first.
- **The methods table.** Its Table 10 has no STaR row. The closest is RFT, rejection-sampling fine-tuning: the SFT model's own samples, collected once and offline, filtered for correct answers, then used to fine-tune it — one round of STaR without rationalization. The table also covers SFT, DPO and PPO, and splits each method into its data source, its reward function (a rule or a reward model) and its gradient coefficient. In runs on a 1.3B model, Online RFT beat RFT, and GRPO beat Online RFT, because GRPO also pushes wrong answers down.
- **maj@k against pass@k.** Its Figure 7 compares the instruction-tuned and RL models for k from 1 to 64, at temperature 0.7. The authors suggest one cause: RL used only questions from the instruction-tuning data and plain nucleus sampling; they plan to try out-of-distribution questions and tree-search sampling.
</details>

---

## 9. G12 · DAPO — making long-chain RL stable (L6)

**What we're doing here, and why.** Naive GRPO on Qwen-32B reaches only 30% on AIME, while DeepSeek reported 47% (L6 [0:52:34]–[0:53:36]). *(my note, from the DAPO paper: the 47 is DeepSeek-R1-Zero-Qwen-32B, RL on the same Qwen-32B base.)* Three things go wrong with long reasoning chains (L6 [0:53:36]):
- **entropy collapse**: the model becomes too confident and stops exploring;
- training becomes unstable;
- the response length grows out of control.

DAPO, as a published paper, "tries to make explicit" the RL techniques that plain GRPO doesn't cover (L6 [0:53:36]). *(my note, from the paper: its stated motive is that "key technical details of state-of-the-art reasoning LLMs are concealed", in the o1 blog and the DeepSeek-R1 report, so the community "still struggles to reproduce their RL training results".)*

**Fix 1 — Clip-Higher** (L6 [0:53:36]–[0:54:38]). PPO limits how far one update can move a token's probability, and treats increases and decreases alike. A rare token can then rise only a little, so exploration collapses. An asymmetric clip with a higher upper limit kept entropy stable and gave much higher accuracy. "Entropy is a proxy for how much exploration is possible in the model."

*(my note, from the paper)* With the usual limit ε = 0.2, a token at probability 0.01 can rise at most to 0.012 in one update, while one at 0.9 is effectively not held back. DAPO raises the upper limit to 0.28 and keeps the lower one at 0.2.

**Fix 2 — Dynamic sampling** (L6 [0:54:38]–[0:55:40]). Oversample: draw more than needed, drop every group whose answers are all right or all wrong, and keep only the groups that carry a signal. This keeps the effective batch size up, since all-right and all-wrong groups give no gradient anyway. The lecture's 64 samples per question is only an example; the right number depends on the benchmark's difficulty and the base model (L6 [0:56:43]). *(my note, from the papers: 64 answers per question is DeepSeekMath's GRPO setting; DAPO draws 16, as in our running example, with 512 questions per batch. Its oversampling is over questions, not answers: it keeps drawing questions "until the batch is fully filled" with groups whose accuracy is neither 0 nor 1.)*

**Fix 3 — Token-level loss** (L6 [0:56:43]–[0:57:44]). With a sample-level loss, each answer counts the same in total, so "a very long garbage answer" gets the same weight as a short good one. Averaging the loss over tokens instead gives every token the same weight. Without it, entropy and response length grew in unhealthy ways.

*(my note)* Made-up numbers: a 4,096-token rambling answer and a 500-token correct one. Averaged per answer, each token of the short answer weighs 8.2 times as much as each token of the long one. Averaged per token, they weigh the same, so the ramble gets its full share of the penalty.

**Fix 4 — Overlong shaping** (L6 [0:57:44]–[0:58:48]). On hard problems the model thinks for a long time and gets cut off at the length limit, and those truncated chains add a lot of noise. DAPO adds "a gradual penalty in the tokens", which made training stable. Other papers instead raise the context length during RL. *(my note, from the paper: the noise is in the reward — by default a cut-off answer is scored wrong even when its reasoning was sound. "Overlong filtering", the first row below, leaves truncated answers out of the loss altogether; the paper's plot of stable training is for this step. The "soft overlong punishment" then adds no penalty up to 16,384 tokens, and a penalty that grows linearly to −1 over the next 4,096, up to the hard limit of 20,480.)*

| Step | AIME 2024 score (avg@32), Qwen2.5-32B base |
|---|---|
| naive GRPO | 30 |
| + overlong filtering | 36 |
| + clip-higher | 38 |
| + soft overlong punishment | 41 |
| + token-level loss | 42 |
| + dynamic sampling (= DAPO) | 50 |

(L6 [0:59:49])

> **Watch out** at L6 [0:59:49]: the lecture says 50 beat "DeepSeek-R1 distilled down to Qwen-32B". It did not: in the DeepSeek-R1 paper, DeepSeek-R1-Distill-Qwen-32B scores 72.6 on AIME 2024 — distilling a stronger model (§7) beat RL from scratch at this size. The DAPO paper compares with DeepSeek-R1-Zero-Qwen-32B, RL from the same base model, at 47 — the number from L6 [0:53:36] — and beat it in half as many training steps. All these scores are on AIME 2024; DAPO's are averaged over 32 tries *(my note, from the DAPO and DeepSeek-R1 papers)*.

**What to watch while training** (L6 [0:59:49]–[1:00:52]):
- The loss alone is "not a reasonable enough proxy".
- Watch the response length: if it explodes, you have to control the loss and the entropy.
- Keep the entropy neither too low nor too high.
- Watch the share of samples whose accuracy is 1: it tells you how much you need to sample.
- If nothing improves after a number of steps, the reward model may be saturated.

- ✅ Takes an open Qwen-32B from 30 to 50 on AIME with its own RL (L6 [0:59:49]).
- ✅ What you need for state-of-the-art results where reasoning chains are long — competition-level problems such as AIME and IMO (L6 [1:01:56]–[1:02:58]).
- ❌ You have to control every variable of the RL algorithm and infrastructure (L6 [1:02:58]).
- ❌ Every fix adds settings to tune, and oversampling generates more answers *(my note)*. The paper reports that total training time was not significantly affected, because the model converged in fewer steps *(my note, from the paper)*.
- **Example:** dynamic sampling keeps P1's group (4 of 16 right), drops P2's (none right) and P3's (all right), and samples more problems until the batch is full of groups like P1's. STaR's rationalization could have rescued P2 — combining the two is one of the open directions (L6 [1:07:04]).
- **HW1:** in our HW1 run of 2026-11-27, 12 of 30 zero-shot answers hit the 4,096-token cap and scored 0 — Fix 4's truncation problem in miniature.

---

## 10. SFT or RL, and which recipe (L6)

**SFT against RL**, the lecturer's answer to a student's question at L6 [0:36:01]: when to train with SFT or with RL, and how much data or compute each needs (L6 [1:00:52]):

| | Supervised fine-tuning | RL |
|---|---|---|
| Needs | a lot of high-quality data | a strong reward signal |
| Strength | often the faster way to improve performance, "in certain cases" | hill-climbs with fewer examples |
| Weakness | "doesn't bring reasoning capabilities or boost them in certain ways" | takes a lot of work to get right: "the optimization in the RL loop is harder" |

Lecture 5 adds the multi-step case: SWiRL's multi-step RL beat supervised fine-tuning, and fine-tuning needed data that was both process- and outcome-correct (L5 [1:12:07]–[1:13:09]).

**What if the data is scarce, as with AIME?** (L6 [1:11:12]–[1:12:12]) RL is more data-efficient, so you don't need much data to begin with: "a certain number of enough examples is good enough to hill climb". The verification signal comes from a good set of verifiers, several rather than one, as in Weaver (first guide, B6). The lecturer's reframing: the question is not "is there enough data?" but "is there enough data to hill-climb on?" Dynamic sampling, for example, filters part of it out.

**Which recipe** (L6 [1:01:56]–[1:02:58]):

| Recipe | When to use it | What it needs |
|---|---|---|
| STaR | a few reasoning examples (around 100), no RL infrastructure, simple tasks like GSM8K | a task within the model's reach. Expect "a reasonable amount of improvement", "maybe not phenomenal": it stays within what the model was already capable of |
| GRPO (DeepSeekMath) | standard math reasoning, a limited number of GPUs | a good base model, primed with good instruction data |
| DAPO | long reasoning chains, hard problems, state-of-the-art results (AIME, IMO) | control of every variable of the RL algorithm and infrastructure |

**What all three improve, and what none of them does yet** (L6 [1:02:58]–[1:04:02]):
- ✅ maj@k as compute grows; answer formatting; coherence over multiple steps.
- ❌ fundamental capability: solving new problems, or generalizing far out of domain. Step jumps in capability have come from a breakthrough or from scaling in some dimension (L6 [1:04:02]).
- Raising pass@k would mean improving "the fundamental capability of the model to solve new problems". A student asked, partly inaudibly, whether the all-right and all-wrong problems were behind this; "That's not the reason," the lecturer said (L6 [1:02:58]–[1:04:02]).
- In the closing Q&A, a student suggested that RL can't give a model knowledge it has never seen, such as calculus, and the exchange concluded that RL is "getting better at something you already can do". The lecturer added that it is "basically able to explore better in the design space of what it knows, and by exploration and search, it's able to arrive at the solution" (L6 [1:09:10]–[1:10:11]). *(my note, from the DAPO paper: its case study claims more. Early in training there was "virtually no occurrence of checking and reflecting on previous reasoning steps"; as training went on, reflection and backtracking appeared. Whether such behaviour is new or only became more frequent is one of the open questions in §15.)*

**Everything rests on the reward** (L6 [1:05:02]–[1:06:03]). STaR's rationales and every RL loop depend on the model's ability to reason and on a verifier or reward model. If the model being trained is too capable for its reward model, the rewards "will get hacked" (reward hacking: see the first guide's glossary). If the reward model gives too little signal, the loop can't hill-climb. So RL is "a harder optimization problem". Math and code are the easy cases: a final answer to match, execution feedback (RLEF, first guide G7) and unit tests. How many domains have such a signal at all is an open question.

---

## 11. Side-by-side comparison

Calls are per question at answer time; training is paid once, beforehand.

| | Method | Lecture | Calls per question | Training needed? | Shape | Best when | Main weakness |
|---|---|---|---|---|---|---|---|
| E2 | LATS | L5 | many: sampled actions × (judge + tool) per expansion, plus simulations | no | tree of actions | multi-step tasks whose actions can be undone | cost; irreversible actions |
| A4 | SPRINT | L5 | one planner run per stage, plus one executor run per plan; a stage's executors run at the same time | yes, SFT on traces restructured by an LLM | plans, then parallel executions, repeated | long reasoning with independent steps | little gain on short reasoning; task-dependent |
| G9 | SWiRL | L5 | steps × (call + tool) | yes, multi-step RL on recorded data | outer loop, offline | tool use that must carry over to new tools | the step judge is the whole reward |
| G10 | STaR | L6 | 1 | yes, repeated SFT | outer loop | little data, no RL setup | plateaus; a right answer ≠ sound reasoning |
| G11 | GRPO (DeepSeekMath) | L6 | 1 | yes, online RL without a critic | outer loop | standard math, few GPUs | needs mixed groups; pass@k stays flat |
| G12 | DAPO | L6 | 1 | yes, online RL at scale | outer loop | long reasoning, competition math | many settings to control |

---

## 12. Ten lessons that cut across the lectures

1. **A long task is reasoning, acting and searching together.** Planning means choosing among paths, not writing out one (L5 [0:00:05]–[0:02:11]).
2. **The parallel-or-sequential choice comes back inside one answer.** LATS can run sampled actions in parallel; SPRINT runs the independent steps of a single trace at once (L5 [0:04:13], [0:25:52]). It is the first guide's lesson 5, one level down.
3. **On long tasks, give feedback at every step.** LATS evaluates every new state, and SWiRL rewards every action: Lecture 3's process reward, moved to agents (L5 [0:09:21], [1:02:50]).
4. **Let LLMs make the training data, offline.** GPT-4o annotated SPRINT's traces, Gemma-2-27B generated SWiRL's trajectories and a prompted LLM judge scored every step, and STaR's model writes its own rationales (L5 [0:26:55], [0:56:40], [1:05:58]; L6 [0:17:26]). Running the tools once, while the data is made, keeps slow and failing tools out of RL training (L5 [0:53:32], [1:00:48]).
5. **Multi-step skills transfer.** SWiRL trained on math with a calculator improved multi-hop questions with search, and the other way round; SPRINT trained on MATH also found more to run in parallel on Countdown and GPQA Diamond (L5 [0:38:10], [1:08:02]–[1:10:04]).
6. **Train-time scaling is test-time scaling plus a filter plus fine-tuning** (L6 [0:05:11]), and it works where answers can be checked (L6 [0:07:13], [0:10:17]).
7. **No mixed results, no signal.** Learning needs problems the model sometimes solves. STaR rationalizes the all-wrong ones; GRPO gives all-same groups zero advantage; DAPO drops them (L6 [0:18:27], [0:48:30], [0:55:40]).
8. **What to filter on depends on how you train.** RL learned best from process-filtered data, while supervised fine-tuning needed data correct in both process and outcome (L5 [1:07:00], [1:12:07]).
9. **RL sharpens what the model can already do.** maj@k rises, pass@k doesn't, and the base model sets the ceiling — so strengthen it first, as DeepSeekMath did (L6 [0:42:22], [0:52:34], [1:10:11]).
10. **At scale, the details decide.** Watch entropy, response length and the share of all-right groups, not only the loss (L6 [0:59:49]–[1:00:52]).

---

## 13. Which approach when?

```mermaid
flowchart TD
    S["A multi-step task<br>at answer time"] --> Q1{"Many calls affordable,<br>and actions can be undone?"}
    Q1 -->|yes| R1["Search a tree of actions:<br>LATS E2"]
    Q1 -->|no| Q2{"Can you train the model?"}
    Q2 -->|no| R2["A prompted loop: ReAct F2,<br>or decompose and combine as in HW3"]
    Q2 -->|yes| R3["Train the behaviour:<br>SWiRL G9 for tools,<br>SPRINT A4 for parallel reasoning"]
    T["Make the model<br>itself better"] --> Q3{"Answers you can check?"}
    Q3 -->|no| R4["First build a verifier<br>or reward model: L3"]
    Q3 -->|yes| Q4{"RL infrastructure?"}
    Q4 -->|no| R5["STaR G10"]
    Q4 -->|yes| Q5{"Long reasoning chains?"}
    Q5 -->|no| R6["GRPO G11"]
    Q5 -->|yes| R7["DAPO G12"]
    classDef q fill:#fff3c4,stroke:#b38600,color:#000
    classDef r fill:#d4edda,stroke:#28a745,color:#000
    class Q1,Q2,Q3,Q4,Q5 q
    class R1,R2,R3,R4,R5,R6,R7 r
```

The lower half follows the lecturer's own comparison of the three recipes (L6 [1:01:56]–[1:02:58]). The upper half is my summary of Lecture 5 *(my note)*.

---

## 14. Homework map

No homework trains a model: all three call hosted models. So Lecture 5 shows up in the homework directly, and Lecture 6 as background.

**HW3** builds an agent from tools, decomposition, fusion and iterative refinement — Lecture 5's ideas done with prompts:

| Part | Points | What you build | Idea from the lectures |
|---|---|---|---|
| 0 | 5 | one model call, no tools | the baseline (first guide, A1) |
| 1a–1d | 20 | wrappers for web search, stock data, Wolfram Alpha and weather | tools as actions (F) |
| 1e | 15 | an LLM router that picks the API and its parameters | routing (first guide, F5) |
| 1f | 5 | an answer grounded in one API result | one ReAct step (F2) |
| 2a | 10 | split a query into independent sub-queries and run each | SPRINT's independent plans (A4), done by prompting |
| 2b | 5 | a synthesis prompt that gathers every sub-result | SPRINT's step that syncs results back into the context |
| 2c | 5 | three models answer, and a fuser merges them | Archon's fuser (first guide, C1) |
| 2d | 20 | a loop: a new sub-query or the final answer, up to 4 rounds | SWiRL's answer-time loop (G9), ReAct (F2) |
| 3 | 15 | a pipeline that adapts to each question's complexity; above 70% on the full set of 15 questions (11 or more right) earns full points, less earns partial credit | routing; ADaPT's "decompose only when needed" (a reading) |
| 4 | 20 | a deep research agent | first guide, F6 |

Notebook settings worth knowing *(my notes, from the HW3 files)*: every accuracy, Part 3's included, is judged by an LLM — `evaluate_qa` asks gemma-3n-E4B-it whether the response matches the answer key — so the score itself comes from a weak verifier (first guide, B5). Part 2c names its three models: gemma-3n-E4B-it, Llama-3.1-8B-Instruct-Turbo and gpt-oss-20B.

**What Lecture 5 tells you about HW3** *(my notes)*
- HW3's tools only read information, so retrying a call is harmless. LATS's warning about actions that can't be undone (L5 [0:19:42]) would matter for an agent that pays or books.
- Tools fail and are slow — the reason SWiRL kept them out of training (L5 [0:51:31]). In HW3 they run live, so handle failed calls; the notebook asks for that error handling.
- Independent sub-queries can run at the same time, which is SPRINT's point. HW3 recommends it without grading it: Part 2a's note suggests a `ThreadPoolExecutor` for the API calls, and Part 2c says to sample the three models in parallel.
- Setup is a separate step. HW3 needs five keys: a Google API key and search-engine ID, Polygon, Together and Wolfram Alpha. Google's Custom Search JSON API is closed to new customers and stops for existing ones on January 1, 2027, so Part 1a's search wrapper needs another search backend.
- Trap: the bar-graph cell after Part 2d divides each accuracy by 100, but the accuracies are already fractions from 0 to 1, so the bars come out 100 times too small. Drop the `/ 100`.

**Lecture 6 in the earlier homeworks**
- **HW1 §2:** majority voting measures maj@k, which RL improved in DeepSeekMath while pass@k stayed flat (L6 [0:52:34]).
- **HW1's 4,096-token cap:** in our run of 2026-11-27, 12 of 30 zero-shot answers were cut off and scored 0 — the truncation DAPO's overlong shaping deals with (L6 [0:57:44]–[0:58:48]).
- **HW2:** pass@k with unit tests, and LLM-written tests as weak verifiers. These are the verification signals that train-time scaling needs; noisy tests would be noisy rewards, which the lecture names as the bottleneck (L6 [1:05:02], [1:08:09]).

---

## 15. Open questions the lectures leave open

- How much does LATS-style search cost for what it gains, and what replaces it when actions can't be undone? (L5 [0:19:42])
- Would exploration rules other than UCT work better? (L5 [0:20:42])
- SPRINT trained with RL instead of supervised fine-tuning, with overlapping tool calls, and with its token savings turned into real wall-clock speed-ups (L5 [0:49:26]).
- How far does scaling synthetic multi-step data go? "Perhaps, scaling this up could be a very powerful methodology" (L5 [1:10:04]).
- How should compute be split between training and answering? Asked at L6 [0:05:11] and held "until the third paper", but never answered. The closing SFT-or-RL comparison (L6 [1:00:52]) answers a different question, asked at L6 [0:36:01] *(my note)*.
- Why does RL raise maj@k but not pass@k? (L6 [1:06:03])
- What would it take for these methods to improve fundamental capability: solving new problems and generalizing out of domain? (L6 [1:02:58])
- Which verification signals are good enough, and how many domains have them at all? (L6 [1:06:03])
- Are backtracking and self-correction new behaviours, or old ones that became statistically more frequent? (L6 [1:06:03]–[1:07:04])
- How can a model learn from its failures instead of filtering them out? (L6 [0:23:41], [1:07:04])
- How to check rationales without humans (L6 [0:21:31], [0:32:57]).
- How to generate better training data, the data side of the promising directions (L6 [1:07:04]).
- Which rewards to use, how to make RL robust to noisy rewards, and whether an ensemble of verifiers can fill one verifier's gaps (L6 [1:06:03]–[1:07:04]).
- Combining STaR's rationalization with DAPO's techniques (L6 [1:07:04]).
- How much RL against pre-training? The lecturer's estimate: about 1% RL last year, perhaps 5% now. Grok-4 claimed 50% RL without a matching jump, because weak or noisy rewards bottleneck it (L6 [1:08:09]–[1:09:10]).

---

## 16. Glossary

New terms only; the first guide's glossary covers the rest.

| Term | Meaning |
|---|---|
| MCTS (Monte Carlo tree search) | grows a tree of choices by repeatedly selecting a node, expanding it, simulating to the end and backing up the result |
| UCT | the score MCTS uses to pick a node: its value plus a bonus for being rarely visited |
| multi-armed bandit | choosing again and again among options with unknown payoffs, balancing trying new ones against using the best so far; UCT comes from this literature (L5 [0:20:42]) *(my note)* |
| exploration vs exploitation | trying less-known options vs using the best-known one |
| simulation (rollout) | playing a branch forward to the end to see whether it succeeds |
| backpropagation, in MCTS | passing a simulation's result back up its path to update values; no weights change |
| reflection | the model's written note on why an attempt failed or worked (in the LATS paper, only after failures), kept for later attempts |
| self-consistency score | how often an action comes up among many samples |
| LRM (large reasoning model) | the SPRINT paper's name for a reasoning model (first guide, A3); "all LLMs are now inherently reasoning models" (L5 [0:30:01]) |
| sequential tokens | tokens that must be generated one after another: what you wait for |
| DAG | a dependency graph without cycles: which steps need which |
| planner, executor | the part that decides what to do, and the parts that carry it out |
| synthetic data | training data generated by a model rather than written by people |
| process vs outcome filtering | keeping trajectories whose every step was judged good, vs those whose final answer was right |
| on-policy, off-policy | learning from the current model's own samples, vs from data made earlier or by something else |
| rationale | the written reasoning before an answer |
| rationalization | writing a rationale backwards from a given answer (STaR) |
| RFT (rejection fine-tuning) | sample, reject the wrong answers, fine-tune on the rest; *online* RFT samples from the current model. In the SPRINT paper, "RFT" names a different baseline: the reasoning fine-tuned model of §4 |
| policy | in RL, the model being trained |
| critic (value model) | a second model that predicts how good an answer is likely to turn out; PPO needs one, GRPO doesn't |
| advantage | how much better an answer did than expected; its sign decides whether it is pushed up or down |
| group baseline | GRPO's "expected": the average reward of the answers to the same question |
| KL penalty | a term that keeps the trained model close to a frozen reference copy |
| clipping | PPO's limit on how far one update can change a token's probability |
| entropy | how spread out the model's choices are; collapse means it keeps picking the same thing |
| dynamic sampling | DAPO's oversampling that keeps only groups mixing right and wrong answers |
| token-level loss | averaging the loss over all tokens instead of over answers |
| overlong shaping | handling answers cut off at the length limit: leave them out, or penalize length gradually |
| maj@k | whether the majority answer of k samples is right (HW1 §2) |
| avg@32 | accuracy averaged over 32 independent tries per problem |
| train-time scaling | spending training compute on the model's own selected outputs |
| distillation | training a model on a stronger model's outputs |
| overthinking | long, repetitive reasoning chains that go nowhere |
| contamination | benchmark problems that leaked into training data |
| win rate | how often human raters prefer one model's answer over another's |

---

## 17. Official readings

From the course schedule ([cs329a.stanford.edu](https://cs329a.stanford.edu/#schedule)).

- **L5:** [Language Agent Tree Search](https://arxiv.org/abs/2310.04406) (LATS) · [SPRINT](https://arxiv.org/abs/2506.05745) · [SWiRL](https://arxiv.org/abs/2504.04736) · [ADaPT](https://arxiv.org/abs/2311.05772) · [Wider or Deeper? Scaling LLM Inference-Time Compute with Adaptive Branching Tree Search](https://arxiv.org/abs/2503.04412) (AB-MCTS)
  - The lecture presents only the first three. The other two, in brief *(my note, from the papers)*:
    - **ADaPT**: the executor first tries a task directly and says itself whether it succeeded. Only if it failed does a planner split the task into sub-tasks joined by "and" or "or", and each sub-task gets the same treatment, down to a maximum depth: decomposition only as needed.
    - **AB-MCTS**: a tree search that decides at each node whether to go wider (a fresh answer) or deeper (refine an existing one), based on feedback scores such as public test results. It chooses by Thompson sampling instead of UCT, because its number of branches keeps growing — one answer to the lecture's question about other exploration rules (L5 [0:20:42]).
- **L6:** [STaR](https://arxiv.org/abs/2203.14465) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476)
  - Also mentioned: [V-STaR](https://arxiv.org/abs/2402.06457) and [Quiet-STaR](https://arxiv.org/abs/2403.09629) as STaR's follow-ups (L6 [0:37:05]), and [Minerva](https://arxiv.org/abs/2206.14858), the PaLM-on-STEM paper (L6 [0:41:21]).
