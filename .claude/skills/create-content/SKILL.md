---
name: create-content
description: Creates a complete interactive lesson as a marimo notebook for this repository's GitHub Pages site, from a prompt describing a concept or paper in machine learning, math, statistics, finance, trading, algorithms or software. Plans the key ideas and how they connect, then teaches them with manipulable diagrams, examples and step-by-step proofs, runnable sample code for programming topics, minimal text, and collapsible refreshers for prerequisites. Use when the user asks to "create content about X", "make a lesson on X", "teach X in a notebook", or "add X to the curriculum". Do NOT use for editing or fixing an existing notebook (use marimo-notebook), converting Jupyter files (use jupyter-to-marimo), or answering a question about a concept in chat.
argument-hint: "[what the content should teach]"
---

# Create content

Build one published-quality lesson about:

> $ARGUMENTS

If the line above is empty, take the topic from the conversation, or ask for it.

The content and technical rules in the repository's `CLAUDE.md` apply. Read
`notebooks/training-neural-networks/muon_optimizer.py` first: match its format and its density.
Decide scope, level and examples yourself. Ask only if the topic itself is ambiguous. For a paper,
read the paper before planning; never explain it from memory.

## 1. Gather reference material

The user's private notes in `../obsidian_vault/` (next to this repository) often cover the topic.
Search only the four folders below. Everything else in the vault is off limits: never open or list
it, whatever the lesson is about and however relevant a folder's name sounds. For finance, the
study notes are in `questions/finance/` and in the other three folders, nowhere else.

```bash
(cd ../obsidian_vault && grep -rliE "<term>|<synonym>" --include="*.md" \
    curriculum knowledge questions videos)
```

Read the few best matches, `curriculum/` first. If there are none, or the vault is missing, go on
without it.

- Use the notes for facts, structure and examples, and write the lesson in your own words.
- This repository is public: never link to, name, or copy files from the vault in a notebook. When
  a source needs credit, link the original public one, often in the note's `source:` field.
- Notes can be wrong or outdated. Check what you use against the original source or with code.

## 2. Plan the ideas before writing code

Write this plan in your reply, briefly, then continue without waiting for approval:

1. **Destination**: the one thing the reader can do or explain at the end.
2. **Ideas**: the 3-5 ideas needed to get there, in order. Split a topic that needs more, and say
   what you left out.
3. **Links**: for each neighbouring pair, a verb phrase saying how one leads to the next. If you
   can't name the link, the order is wrong or an idea is missing.
4. **Per idea**: what the reader manipulates, what they see change, and what is proved.
5. **Refreshers**: everything used beyond high school math and basic programming.

Example, for "Bayes' theorem":

| Idea | Reader does | Sees | Proof |
| --- | --- | --- | --- |
| 1. Probability is counting | sets how many of 1000 people are sick | a dot grid recolours | none |
| 2. Conditioning shrinks the world | switches "only positive tests" on | other dots fade; the fraction changes | $P(A \mid B)$ from counts |
| 3. Swapping the condition | steps through the proof | each term lights up its dots | Bayes' rule in 3 steps |

Links: 1 → 2 "keep only some of the people"; 2 → 3 "count the same overlap two ways".
Refresher: fractions of a group.

Use **one running example** through the whole lesson, so each idea adds to a picture the reader
already knows.

## 3. Write the notebook

Create `notebooks/<topic>/<snake_case_name>.py`. Never put a notebook directly in `notebooks/`, or
deeper than one topic folder: the build rejects both. The topics are the keys of `SUBJECTS` in
`scripts/build.py`, and the index page is grouped by them. Use the closest existing topic, and
prefer a specialized one: `machine-learning` is only for basics that fit none of the others. Only if
none fits, add a broad one (`"signal-processing": "Signal processing"`) that could hold several
lessons, and tell the user.

The header is described in `README.md`; its `title` and `summary` become the card on the index
page. If a notebook on the topic exists, ask whether to extend it.

Order of the lesson:

1. **Title** and one sentence, plus a **concept map** of the ideas and their links.
2. **Refreshers**, collapsed, each with a small picture or control of its own.
3. **One section per idea**: something to manipulate, then the example, then the proof. Open with
   a line that uses the link from the plan ("Section 1 counted everyone. Now keep only...").
4. **Putting it together**: one view where changing an early idea visibly changes the final result.
5. Optionally, one or two **challenges** the reader solves with the controls, with instant feedback.

For programming and algorithm topics, include **sample code the reader can use**: short, correct,
idiomatic, and tied to the picture. Step through it line by line, or let the reader edit it and run
tests. The published page hides the notebook's own code, so code must be displayed on purpose; see
"Sample code" in the patterns. Code in a language other than Python can be shown but not run in the
page: compile and run it yourself first, or say that it is untested.

For finance and trading topics, also follow [references/FINANCE.md](references/FINANCE.md).

For each part, copy the matching recipe from [references/PATTERNS.md](references/PATTERNS.md).
Load the `dataviz` skill, if available, for charts.

**Use custom widgets liberally.** For each idea, first ask what the reader would do with their hands
if the idea were an object on the table, then find or build that. Choose from the installed widgets
in [references/WIDGETS.md](references/WIDGETS.md), and write your own (`marimo-anywidget` skill) when
none fits. Most lessons should have at least one widget made for their central idea. Plain sliders
and dropdowns are for simple parameters, or when a widget would only decorate.

Quality bar:

- **Interaction shows the idea.** Changing a control changes the structure of the picture, not
  just a number. Prefer dragging the object itself to moving a slider beside it.
- **Good starting values.** Before any input, the picture already shows something interesting.
  The full range includes the case where things break, handled on purpose.
- **Proofs are real.** Each step follows from the previous one, with its reason in a few words.
  State assumptions. Call an intuition or a numerical check that, not a proof.
- **Colour means one thing** through the whole lesson, in charts, diagrams and formulas.
- **Text**: at most two sentences between visuals. If a paragraph seems necessary, draw it.

## 4. Verify the content

- Recompute every number and claim with code, independently of the notebook. For a proof, test the
  identity on random inputs, or with `sympy`.
- Run all sample code, including edge cases such as empty input.
- Reread as someone with only high school math: is each symbol and term introduced before use, or
  covered by a refresher?

## 5. Verify the page

```bash
uv run ruff check notebooks scripts & uv run marimo check --strict notebooks & wait
uv run scripts/build.py <name>
uv run --script .claude/skills/create-content/scripts/check_page.py \
    site/<topic>/<name>.html <scratch-dir>/shots
```

The last script takes about a minute. It runs the page in a real browser, moves each slider to both
ends and presses widget buttons. It is needed because on a published page a failing cell shows no
error: its output just vanishes.

Also run `grep -rn "obsidian" notebooks`: it must find nothing. Then **look at every screenshot** for overlaps, cut-off formulas, empty charts, unreadable labels
and walls of text. Test what the script lists as never pushed (dropdowns, switches, dragging) by
calling the notebook's functions with those values, or in a browser if you have one.
Fix and repeat until clean.

| Problem | Do this |
| --- | --- |
| `Executable doesn't exist` | `uv run --with playwright playwright install --only-shell chromium` |
| `error while loading shared libraries` | Needs root. Ask the user to run `! sudo env "PATH=$PATH" uv run --with playwright playwright install-deps chromium` |
| "Python did not start" or `Timeout` on load | Retry once. Then look for a package that isn't in Pyodide or pure Python, and replace it |
| "this output disappeared" | Run the cell's code with the value it names; fix the maths or the control's range |
| Browser check impossible | Say plainly that the page was not tested in a browser |

`runtime = "static"` pages have no live Python, so skip `check_page.py` and look at the page itself.

## 6. Hand over

Report the file, the ideas covered, which notes were used, what was checked and what wasn't, and how to preview it:
`uv run python -m http.server -d site`. Don't commit or push: pushing to `main` publishes the
lesson, so leave that to the user (`/commit-push`).
