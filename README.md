# SmartSched AI

**Constraint-based intelligent university timetable generator**

AI Theory (PBL) · Prof. Dr. Wajahat M. Qazi · Superior University Lahore · BSCS 6th-C

Universities still build class timetables by hand. It takes days and still ends in clashes: the same teacher or room booked twice, overlapping classes for a section, wasted rooms. SmartSched AI generates a **clash-free weekly timetable** automatically, then **optimises it for preferences**:

| Stage | Technique | Goal |
|---|---|---|
| 1 | **CSP**: backtracking search + MRV / degree / LCV + forward checking + AC-3 / MAC | Satisfy **all hard constraints** (0 clashes) |
| 2 | **Genetic Algorithm** (with **Simulated Annealing** as a baseline) | Minimise the **soft-constraint penalty** |

All the AI algorithms are implemented **from scratch** in plain Python; no solver or optimisation library is used.

![Home](docs/screenshots/home.jpg)

---

## 1. Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py            # open http://localhost:8501
pytest                          # run the test suite
python -m smartsched.benchmark  # regenerate results/ (tables + charts)
python -m smartsched.sample_data  # regenerate data/sample_*.json
```

To show your group name and members in the sidebar, edit `group.json`.

**Optional: Claude for the Assistant page.** The assistant works offline without any setup. To let Claude
answer (it understands free-form questions much better), sign in once with the Anthropic CLI, `ant auth login`,
or set an API key from the Claude Console: `set ANTHROPIC_API_KEY=...` (Windows) / `export ANTHROPIC_API_KEY=...`,
then restart Streamlit. Calls are billed to that Console account.

## 2. Using the app

| Page | What you can do |
|---|---|
| **Data Input** | Load the small / medium / large sample, upload JSON or CSVs, edit teachers / rooms / sections / courses in tables, change the time grid, save to and load from SQLite. |
| **Constraints** | See every hard constraint and how it is enforced, edit soft-constraint weights, mark each teacher's **unavailable** (hard) and **preferred** (soft) slots on a grid. |
| **Generate** | Turn MRV, degree, LCV, forward checking, AC-3 and MAC on or off; choose GA, SA or both and their parameters; watch the progress bar; see CSP statistics, optimizer results, convergence charts, the penalty breakdown and the final board. |
| **Timetable View** | A weekly **board** per **section, teacher or room**, where a 2-period lab is one tall block. Pick a class to highlight it and see **why it is there**, or click a cell in the grid tab. A room-utilisation heatmap shows how busy each period is. Export to Excel, PDF or CSV, or save to SQLite. |
| **Benchmark** | Run every algorithm on the three datasets: key findings (for example, the speed-up of forward checking over plain backtracking), a results table (time, nodes, backtracks, penalty, hard violations) and charts. |
| **Student View** | The read-only page students and teachers open, with no login. Pick a section (or your name if you are a teacher) to see the week, today's classes, the class happening now and the next one, and download your own PDF. It shows only the timetable the admin **published** from Timetable View. Open it with `http://localhost:8501/?view=student`, which hides every admin page. The link remembers the selection, for example `/?view=student&section=BSCS6C`. |
| **Assistant** | A chatbot for everyone, in English or Roman Urdu: "BSCS-6C ki aaj ki classes?", "free rooms on Tuesday period 3", "why is CS-351 on Monday?", "MRV kya hai?". Students reach it from the student link (published timetable, read-only); the admin can also ask it to suggest or make clash-free moves. Each answer shows the agent's tool calls. Uses Claude when credentials are set, otherwise an offline rule-based assistant. |

| Generate (options) | Generate (results) |
|---|---|
| ![](docs/screenshots/generate_options.jpg) | ![](docs/screenshots/generate_results.jpg) |

| Timetable view | Explanation of a cell |
|---|---|
| ![](docs/screenshots/timetable_view.jpg) | ![](docs/screenshots/explanation.jpg) |

## 3. Problem model

| Entity | Fields |
|---|---|
| Teacher | id, name, max periods per day, unavailable slots, preferred slots |
| Room | id, name, capacity, type (`lecture` \| `lab`) |
| Section | id, name (e.g. BSCS-6C), student count |
| Course | id, code, title, teacher, section, type, sessions per week, duration (a lab takes 2 slots) |
| Slot | (day, period) on a configurable grid; the default is 5 days × 6 periods, 08:00–17:00 |

Each **session** of a course (e.g. *AI Theory, lecture 1 of 2*) is one **CSP variable**. Its **value** is a *(start slot, room)* pair; a 2-slot lab starting at Mon-3 also occupies Mon-4 in the same room.

### Hard constraints (Stage 1)

| # | Constraint | How it is enforced |
|---|---|---|
| H1 | A teacher cannot teach two sessions in the same slot | binary constraint (constraint graph) |
| H2 | A room cannot host two sessions in the same slot | binary constraint |
| H3 | A section cannot have two sessions in the same slot | binary constraint |
| H4 | Room capacity ≥ section student count | unary: pruned from the domain |
| H5 | Room type matches course type (lab → lab room) | unary: pruned from the domain |
| H6 | A teacher is never scheduled in an unavailable slot | unary: pruned from the domain |
| H7 | A lab takes 2 consecutive slots, same day, same room | value encoding + unary (must fit before the end of the day) |
| H8 | Two sessions of the same course are not on the same day | binary constraint |

### Soft constraints (Stage 2)

These weights are the defaults and can be edited on the Constraints page.

| Soft constraint | Weight | Measured as |
|---|---|---|
| Teacher preferred slots not respected | 3 | per session outside the teacher's preferred slots |
| Gaps in a section's day | 2 | per free period between a section's first and last class |
| Teacher exceeds max periods per day | 5 | per period above the limit |
| Section has more than 4 sessions in a day | 3 | per extra session |
| Classes in the last period | 1 | per session |
| Uneven spread of a section's load | 2 | × standard deviation of periods per day |
| Room underused | 1 | per session in a room with capacity > 2 × the section size |

## 4. AI techniques, mapped to AI Theory topics

### 4.1 Problem formulation as a CSP (topic: **Constraint Satisfaction Problems**)
`smartsched/csp/variables.py`
* **X** (variables) = course sessions; **D** (domains) = (slot, room) values left after the **unary** constraints (node consistency); **C** (constraints) = the binary constraints H1–H3 and H8.
* The **constraint graph** links two sessions that share a teacher or section (`PERSON`), share possible rooms (`ROOM`), or belong to the same course (`COURSE`).
* For each value, a pre-computed **conflict set** lists the neighbour values it rules out. Forward checking and AC-3 therefore reduce to fast set operations.

### 4.2 Backtracking search (topic: **uninformed search / depth-first search**)
`smartsched/csp/solver.py`. This is recursive depth-first search over partial assignments: assign a variable, recurse, and on failure **undo** the assignment and restore every pruned domain. The solver records nodes expanded, backtracks, consistency checks, domain reductions and time. A time or node limit stops runaway searches.

### 4.3 Variable and value ordering (topic: **heuristics / informed search**)
`smartsched/csp/heuristics.py`
* **MRV (minimum remaining values)** is "fail-first": it picks the session with the fewest legal values left. Without forward checking, the legal values are recounted against the current assignment.
* **Degree heuristic** (tie-breaker): it prefers the session with the most constraints on *unassigned* sessions. These are teacher, section and course links; the room link connects almost every pair, so it does not distinguish variables.
* **LCV (least constraining value)** is "fail-last": it tries first the (slot, room) that removes the fewest values from the neighbours' domains.

### 4.4 Constraint propagation (topic: **inference: forward checking, arc consistency**)
`smartsched/csp/propagation.py`
* **Forward checking**: after `X = v`, it deletes conflicting values from every unassigned neighbour and fails immediately if a domain becomes empty.
* **AC-3**: it makes every arc `Xi → Xj` consistent by removing the values of Xi that have no support in Xj, then re-queues `(Xk, Xi)` whenever D(Xi) shrinks. It runs once as **preprocessing**. It can also run after every assignment, which is **MAC (Maintaining Arc Consistency)**.
  An optimisation, provably safe: if |D(Xj)| is larger than the biggest conflict set a single value can have, `revise` cannot remove anything, so it is skipped.
* **Infeasibility explanation**: counting arguments such as *"Teacher X has 7 periods of sessions but only 6 available slots"*, empty-domain reasons, AC-3 domain wipe-outs, and the most-conflicted sessions when the search is exhausted.

### 4.5 Local search and optimisation (topic: **local search: simulated annealing**)
`smartsched/optimize/moves.py`, `annealing.py`
* **Neighbourhood**: *relocate* one session to another valid (slot, room), or *swap* two compatible sessions. Every move keeps all hard constraints, using an O(duration) occupancy index.
* **Simulated Annealing**: it always accepts a better neighbour, and accepts a worse one with probability `exp(-Δ/T)`. The temperature follows geometric cooling `T = T0 · αᵏ`. It returns the best timetable seen.

### 4.6 Evolutionary algorithm (topic: **genetic algorithms**)
`smartsched/optimize/genetic.py`, `fitness.py`
* **Chromosome**: a complete timetable, one gene per session.
* **Initial population**: the CSP solution, plus CSP re-runs with **shuffled value order**, plus random valid mutations of these.
* **Fitness**: `1 / (1 + soft_penalty)`. A hard violation would add 1000 per violation, but children are **repaired** instead, so this never happens.
* **Selection**: tournament (k = 3). **Crossover**: uniform or day-based, followed by **repair**: keep the genes that fit, then try the other parent's gene, then any valid value from the domain. **Mutation**: relocate or swap. **Elitism**: the top 2 survive, so the best penalty never increases.
* The best and average fitness of every generation are recorded for the convergence chart.

### 4.7 Explainability (topic: **explainable AI**)
`smartsched/explain.py`. For any cell it reports:
- which room-type and capacity rule left which rooms (e.g. *"Lab-2 chosen because it is the only lab with capacity ≥ 50"*);
- the unavailable times excluded, the other days of the same course, and why there is no clash;
- the search trace: the order of assignment, **how many values were left in its domain when MRV picked it**, its degree, and its LCV rank;
- whether the optimizer moved it;
- its contribution to the soft penalty.

### 4.8 Agents (topic: **intelligent agents**)
SmartSched is built from three agents. Described with PEAS (Performance, Environment, Actuators, Sensors):

| Agent | Type | Performance measure | Environment | Actuators | Sensors |
|---|---|---|---|---|---|
| **Scheduler** (`csp/solver.py`) | Goal-based | Every class placed with 0 hard violations | Teachers, rooms, sections, courses, time grid | Assign / undo a (slot, room) | Domains, constraint graph, propagation results |
| **Optimizer** (`optimize/`) | Utility-based | Fitness = 1 / (1 + soft penalty) | A clash-free timetable | Relocate / swap moves, crossover | Soft-penalty breakdown |
| **Assistant** (`assistant/`) | Online: LLM tool-using agent. Offline: simple reflex agent | Correct, grounded answers; never a clash | The timetable and the user's question | Tool calls (lookups; for the admin, clash-free moves) and the reply | The question, the current time, tool results |

The assistant's tools (`assistant/tools.py`) are plain functions over the timetable: schedule lookup, next class,
free rooms, common free periods, explain a placement, timetable summary, and (admin only) suggest moves / move a class.
**Online**, Claude (`claude-opus-5-5`, Anthropic Messages API) reads the question, chooses tools, reads their results
and answers (`assistant/llm.py`); it sees only what the tools return. **Offline**, condition-action rules on
keywords map the question to the same tools (`assistant/local.py`). `move_class` re-checks every hard
constraint before changing anything, so neither brain can introduce a clash. The scheduling itself is still done
by the from-scratch CSP and GA/SA; the LLM is only an interface on top.

## 5. Results

Produced by `python -m smartsched.benchmark` (raw numbers in [`results/benchmark.csv`](results/benchmark.csv)). Times are in seconds, measured on a laptop with Python 3.13. The CSP time limit is 20 s; GA ran 150 generations with population 30, and SA ran 4000 iterations.

**Datasets**

| Dataset | Courses | Sessions | Teachers | Rooms (lecture + lab) | Sections |
|---|---|---|---|---|---|
| small | 10 | 16 | 7 | 4 + 2 | 2 |
| medium | 40 | 68 | 16 | 6 + 3 | 6 |
| large | 100 | 174 | 31 | 10 + 5 | 14 |

### 5.1 CSP: with vs without heuristics (large dataset)

| Configuration | Status | Time (s) | Nodes | Backtracks | Domain reductions |
|---|---|---|---|---|---|
| Plain backtracking | **timeout** | > 20.0 | 73,910 | 73,899 | 0 |
| MRV + Degree | solved | 10.97 | 174 | 0 | 0 |
| MRV + Degree + FC | solved | **0.55** | 174 | 0 | 14,086 |
| MRV + Degree + LCV + FC | solved | 1.95 | 174 | 0 | 13,603 |
| MRV + Degree + LCV + FC + AC-3 | solved | 2.14 | 174 | 0 | 13,603 |
| Full + MAC | solved | 3.63 | 174 | 0 | 13,603 |

On the medium dataset, every configuration solves the problem in under 1 s, and on the small one in under 0.05 s. Every solved run has **0 hard violations**.

![CSP heuristics](results/csp_heuristics.png)

**Why plain backtracking fails on the large dataset.** Visiting faculty (Technopreneurship, Islamic Studies, Communication Skills, Professional Practices) are on campus only two mornings a week. Their sessions therefore have tiny domains, and they come *last* in input order. By then, chronological backtracking has already filled those mornings with the section's other classes. It then thrashes, retrying unrelated recent sessions, and after 20 s it has placed only 11 of 174 sessions. **MRV** places these sessions *first*. **Forward checking** keeps every domain up to date, which also makes MRV cheap: without it, MRV must recount legal values at every step (10.97 s vs 0.55 s).

**Honest observations for the viva**
* On these instances, MRV + forward checking already finds a solution with **zero backtracks**, so LCV, AC-3 and MAC have nothing left to save and only add overhead. They pay off on tighter instances; `tests/test_ac3.py` shows AC-3 proving infeasibility before any search.
* LCV deliberately keeps the timetable "spread out", which happens to raise the starting soft penalty. Stage 2 removes that difference anyway.

### 5.2 Optimizers (starting from the MRV + Degree + FC solution)

| Dataset | CSP penalty | GA penalty | GA improvement | GA time (s) | SA penalty | SA improvement | SA time (s) | Hard violations |
|---|---|---|---|---|---|---|---|---|
| small | 23.23 | 1.96 | 91.6 % | 2.7 | 1.96 | 91.6 % | 1.8 | 0 |
| medium | 144.80 | 20.33 | 86.0 % | 8.8 | 15.48 | 89.3 % | 4.6 | 0 |
| large | 410.23 | 155.42 | 62.1 % | 18.9 | 87.53 | 78.7 % | 10.2 | 0 |

The **GA measurably reduces the soft penalty** (62–92 %), and neither optimizer ever breaks a hard constraint. With a similar number of fitness evaluations (about 4000), SA reaches lower penalties than this GA. A single, well-tuned trajectory with small valid moves suits this landscape well. The GA keeps improving with more generations (see its curve), at a higher cost per generation because of crossover and repair.

| GA convergence | SA penalty |
|---|---|
| ![](results/ga_convergence.png) | ![](results/sa_penalty.png) |

## 6. Testing

`pytest` runs 70 tests (plus 1 optional cross-check that needs `python-constraint`):

| File | Covers |
|---|---|
| `test_constraints.py` | each hard constraint with a valid and a violating case; soft-penalty terms and weights |
| `test_ac3.py` | AC-3 prunes a hand-made example correctly, detects inconsistency, and agrees with `revise`; optional python-constraint cross-check |
| `test_csp.py` | 0 hard violations on all 3 datasets; every heuristic configuration; "no solution" on an impossible dataset; MRV, degree and LCV behaviour; heuristics beat plain backtracking |
| `test_genetic.py` | GA and SA never violate hard constraints and never end worse than the CSP; elitism; crossover repair; moves |
| `test_end_to_end.py` | load → solve → optimise → explain → export (Excel, PDF and CSV files exist); JSON, SQLite and DataFrame round-trips |
| `test_student_view.py` | publishing round-trip; today's classes; class happening now and the next one (wrapping to next week); one-section PDF |
| `test_assistant.py` | each assistant tool; `move_class` refuses clashes; editing tools hidden from students; offline intent matching; the Claude tool-use loop and refusals with a fake client (no network) |

## 7. Project structure

```
app.py                     Streamlit entry point (navigation + home page)
pages/                     1_Data_Input · 2_Constraints · 3_Generate · 4_Timetable_View · 5_Benchmark
                           6_Student_View (read-only link) · 7_Assistant (chatbot)
smartsched/
  models.py                dataclasses: Teacher, Room, Section, Course, Session, Slot, Placement, Problem
  loader.py                JSON / CSV / SQLite
  sample_data.py           deterministic generator for data/sample_*.json
  constraints.py           hard-constraint checkers, soft penalty, occupancy index
  csp/variables.py         variables, domains, constraint graph, conflict sets
  csp/heuristics.py        MRV, degree, LCV
  csp/propagation.py       forward checking, AC-3
  csp/solver.py            backtracking search, statistics, infeasibility diagnostics
  optimize/fitness.py      penalty and fitness
  optimize/moves.py        valid relocate / swap moves
  optimize/genetic.py      Genetic Algorithm
  optimize/annealing.py    Simulated Annealing
  explain.py               "why this slot" explanations
  agenda.py                today's classes, class now / next (Student View)
  assistant/tools.py       the assistant's timetable tools (shared by both brains)
  assistant/llm.py         Claude tool-use agent loop
  assistant/local.py       offline rule-based assistant
  benchmark.py             algorithm comparison + charts
  export.py                grid views, Excel / PDF / CSV export
  charts.py, ui.py         Streamlit helpers
data/                      sample_small.json · sample_medium.json · sample_large.json
results/                   benchmark.csv + charts
tests/                     pytest suite
```
